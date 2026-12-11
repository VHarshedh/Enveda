"""Pytest suite for Phase 08b v3 (notebooks/08b_oof_enrich_spec2smiles.ipynb)."""
from __future__ import annotations

import ast
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest


def _find_notebook() -> Path:
    for cand in (
        Path("notebooks/08b_oof_enrich_spec2smiles.ipynb"),
        Path("08b_oof_enrich_spec2smiles.ipynb"),
    ):
        if cand.exists():
            return cand
    pytest.fail("Could not locate 08b_oof_enrich_spec2smiles.ipynb in notebooks/ or repo root.")


@pytest.fixture(scope="session")
def nb_ns() -> Dict[str, Any]:
    nb_path = _find_notebook()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    ns: Dict[str, Any] = {"__name__": "test_08b_v3_ns"}
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        ast.parse(src, filename=f"cell_{idx + 1:02d}.py")
        exec(compile(src, f"cell_{idx + 1:02d}.py", "exec"), ns)
    return ns


def test_ast_and_84_col_schema(nb_ns: Dict[str, Any]) -> None:
    schema = nb_ns["get_enriched_oof_arrow_schema"]()
    expected_base = nb_ns["EXPECTED_BASE_OOF_COLS"]
    new_cols = nb_ns["NEW_ENRICHED_COLS"]
    assert len(expected_base) == 28
    assert len(new_cols) == 56
    assert len(schema.names) == 84
    assert schema.names[:28] == expected_base
    assert schema.names[28:] == new_cols
    v3_expected = {
        "s2s_tta_mean_lp06", "s2s_tta_lse_lp06", "s2s_tta_std_lp06", "s2s_tta_min_nll",
        "s2s_tta_rank_in_q", "s2s_tta_margin_to_best", "z_s2s_tta_within_formula",
        "s2s_gen_count", "s2s_gen_prob_share", "s2s_gen_max_tanimoto",
        "s2s_gen_mean_top5_tanimoto", "s2s_gen_valid_frac",
        "s2fp_tta_fp_std", "s2fp_tta_nb_ll_std",
        "s2s_enc_vs_s2fp_cos_gap", "consensus_z_s2s_s2fp_fpnet", "disagreement_std_z_within_formula",
    }
    assert v3_expected.issubset(set(schema.names))


def test_cuda_safe_to_numpy_1d(nb_ns: Dict[str, Any]) -> None:
    import torch

    to_np = nb_ns["_to_numpy_1d"]
    assert to_np(None) is None
    arr = to_np(torch.ones((1, 4), dtype=torch.float16))
    assert isinstance(arr, np.ndarray) and arr.dtype == np.float32 and arr.shape == (4,)
    if torch.cuda.is_available():
        gpu_t = torch.ones((4096,), dtype=torch.float16, device="cuda:0")
        out = to_np(gpu_t)
        assert isinstance(out, np.ndarray) and out.shape == (4096,) and np.allclose(out, 1.0)


def test_spec2fp_shape_guards_and_3x_tta(nb_ns: Dict[str, Any]) -> None:
    import torch
    import torch.nn as nn

    class _DummyS2FPMod:
        @staticmethod
        def tensorize_spectrum(mzs, ints, pmz, add, ce, inst, pol, top_k=128, mz_dim=64):
            return {"n_peaks": min(len(mzs), top_k), "top_k": top_k}

        @staticmethod
        def collate_spectra(items, top_k=128, feat_dim=129):
            B = len(items)
            pad_mask = torch.zeros((B, top_k), dtype=torch.bool)
            for bi, it in enumerate(items):
                if it["n_peaks"] < top_k:
                    pad_mask[bi, it["n_peaks"] :] = True
            return {"pad_mask": pad_mask, "top_k_val": top_k}

    class _DummyS2FPModel(nn.Module):
        def __init__(self, squeeze_b1: bool = False):
            super().__init__()
            self.squeeze_b1 = squeeze_b1

        def forward(self, pad_mask, top_k_val):
            B = pad_mask.shape[0]
            dev = pad_mask.device
            gen = torch.Generator(device="cpu").manual_seed(int(top_k_val))
            fp_l = torch.randn((B, 4096), generator=gen).to(dev)
            mc_l = torch.randn((B, 167), generator=gen).to(dev)
            ep_l = torch.randn((B, 10), generator=gen).to(dev)
            ec_l = torch.full((B, 10), 2.0, device=dev)
            hv = torch.full((B, 1), 18.0, device=dev)
            rg = torch.full((B, 1), 3.0, device=dev)
            if self.squeeze_b1 and B == 1:
                fp_l, mc_l, ep_l, ec_l = fp_l[0], mc_l[0], ep_l[0], ec_l[0]
            return {
                "fp_logits": fp_l,
                "maccs_logits": mc_l,
                "elem_presence": ep_l,
                "elem_count": ec_l,
                "heavy_atoms": hv,
                "ring_count": rg,
            }

    reps = [
        {
            "ms2_mzs": np.linspace(50.0, 200.0, 40, dtype=np.float32),
            "ms2_normalized_intensities": np.ones(40, dtype=np.float32),
            "precursor_mz": 250.0,
            "adduct": "[M+H]+",
            "collision_energy_ev": 20.0,
            "instrument_type": "Orbitrap",
            "polarity": "positive",
        }
        for _ in range(5)
    ]
    adapter = nb_ns["RealSpec2FPAdapter"](
        _DummyS2FPModel(), {"fp_bits": 4096}, _DummyS2FPMod, None, device="cpu", use_fp16=False, tta_topks=[96, 128, 192]
    )
    pred = adapter.predict_molecule_fp(reps)
    assert abs(pred["heavy_pred"] - 18.0) < 1e-4, f"Expected 18.0, got {pred['heavy_pred']}"
    assert abs(pred["ring_pred"] - 3.0) < 1e-4, f"Expected 3.0, got {pred['ring_pred']}"
    assert pred["fp_tta_std"] > 0.0
    assert len(pred["fp_probs_per_budget"]) == 3

    adapter_b1 = nb_ns["RealSpec2FPAdapter"](
        _DummyS2FPModel(squeeze_b1=True), {"fp_bits": 4096}, _DummyS2FPMod, None, device="cpu", use_fp16=False, tta_topks=[96, 128]
    )
    pred_b1 = adapter_b1.predict_molecule_fp(reps[:1])
    assert pred_b1["fp_probs"].shape == (4096,)


def test_multi_smiles_tta_enumerator(nb_ns: Dict[str, Any]) -> None:
    if not nb_ns.get("HAS_RDKIT", False):
        pytest.skip("RDKit not installed")
    enum_fn = nb_ns["enumerate_random_noniso_smiles"]
    can_ik = nb_ns["canonical_ik14"]

    aspirin = "CC(=O)Oc1ccccc1C(=O)O"
    rands = enum_fn(aspirin, n_random=4, seed=42)
    assert len(rands) >= 2
    base_ik = can_ik(aspirin)
    for rs in rands:
        assert can_ik(rs) == base_ik
        assert "@" not in rs and "/" not in rs and "\\" not in rs
    assert enum_fn("C", n_random=4, seed=42) == ()


def test_multi_smiles_tta_determinism_and_vocab(nb_ns: Dict[str, Any]) -> None:
    if not nb_ns.get("HAS_RDKIT", False):
        pytest.skip("RDKit not installed")
    enum_fn = nb_ns["enumerate_random_noniso_smiles"]
    regex = nb_ns["SMILES_REGEX"]

    for smi in ("CC(=O)Oc1ccccc1C(=O)O", "c1ccc(cc1)c2ccccc2", "c1ccccc1"):
        enum_fn.cache_clear()
        r1 = enum_fn(smi, n_random=4, seed=42)
        enum_fn.cache_clear()
        r2 = enum_fn(smi, n_random=4, seed=42)
        assert r1 == r2, f"Non-deterministic TTA SMILES for {smi}: {r1} != {r2}"
        for rs in r1:
            assert "".join(regex.findall(rs)) == rs
            assert "@" not in rs and "/" not in rs and "\\" not in rs

    vocab_path = Path("artifacts/stage07/smiles_vocab.json")
    if vocab_path.exists():
        tok = nb_ns["StrictSmilesTokenizer"].from_vocab_file(str(vocab_path))
        for smi in ("CC(=O)Oc1ccccc1C(=O)O", "c1ccc(cc1)c2ccccc2"):
            assert tok.encode_strict_canonical(smi, max_len=128) is not None
            for rs in enum_fn(smi, n_random=4, seed=42):
                assert tok.encode_raw_smiles(rs, max_len=128) is not None

        oof_path = Path("artifacts/cv_oof_features_np_fold0.parquet")
        if oof_path.exists():
            df_smi = pd.read_parquet(oof_path, columns=["smiles"])
            uniq = pd.unique(df_smi["smiles"].dropna().astype(str))[:2000]
            rejected_rand = 0
            checked_rand = 0
            for smi in uniq:
                can_ids = tok.encode_strict_canonical(smi, max_len=128)
                if can_ids is None:
                    continue
                for rs in enum_fn(smi, n_random=4, seed=42):
                    checked_rand += 1
                    if tok.encode_raw_smiles(rs, max_len=128) is None:
                        rejected_rand += 1
            assert checked_rand > 0
            assert (rejected_rand / max(1, checked_rand)) < 0.01


def test_thread_local_rdkit_helpers(nb_ns: Dict[str, Any]) -> None:
    if not nb_ns.get("HAS_RDKIT", False):
        pytest.skip("RDKit not installed")
    import threading

    barrier = threading.Barrier(2, timeout=5.0)
    held: list[tuple[Any, Any]] = []
    lock = threading.Lock()

    def _grab() -> None:
        te = nb_ns["get_tautomer_enumerator"]()
        un = nb_ns["get_uncharger"]()
        barrier.wait()
        with lock:
            held.append((te, un))

    threads = [threading.Thread(target=_grab), threading.Thread(target=_grab)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert len(held) == 2
    assert held[0][0] is not held[1][0]
    assert held[0][1] is not held[1][1]


def test_decode_sample_hits_kv_fast_path_no_fallback(nb_ns: Dict[str, Any]) -> None:
    src_dir = Path("src").resolve()
    if not (src_dir / "spec2smiles.py").exists() or not (src_dir / "spec2smiles_infer.py").exists():
        pytest.skip("src/ modules not found")
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    import torch
    import spec2fp as s2fp_mod
    import spec2smiles as s2s_mod
    import spec2smiles_infer as s2s_inf_mod

    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3, "C": 4, "O": 5, "N": 6, "=": 7}
    tokenizer = nb_ns["StrictSmilesTokenizer"](vocab)
    model_cfg = {
        "encoder": {
            "d_model": 320, "n_layers": 1, "n_heads": 4, "dropout": 0.0,
            "feat_dim": 17, "fp_bits": 4096, "maccs_bits": 167, "n_elements": 10,
        },
        "decoder_layers": 1, "vocab_size": len(vocab), "top_k_peaks": 8, "mz_dim": 8,
        "length_penalty": 0.6,
    }
    model = s2s_mod.Spec2SmilesModel(model_cfg).eval()
    assert s2s_inf_mod._has_kv_decoder(model)

    adapter = nb_ns["RealSpec2SmilesAdapter"](
        model=model,
        model_cfg=model_cfg,
        tokenizer=tokenizer,
        s2fp_mod=s2fp_mod,
        s2s_inf_mod=s2s_inf_mod,
        device="cpu",
        use_fp16=False,
    )
    memories = [torch.randn(1, 12, 320), torch.randn(1, 10, 320)]
    masks = [torch.zeros(1, 12, dtype=torch.bool), torch.tensor([[False] * 8 + [True, True]])]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        samples = adapter.generate_samples_batch(
            memories, masks, temps=(0.7, 1.0), n_samples_per_temp=4, top_p=0.95, max_len=16
        )

    assert len(samples) == 2
    assert all(len(s) == 8 for s in samples)
    assert adapter._sample_ext_calls == 2
    assert adapter._sample_fb_calls == 0
    assert not any("decode_sample KV path failed" in str(w.message) for w in caught)


def test_tautomer_decoy_leakage_and_consensus(nb_ns: Dict[str, Any]) -> None:
    if not nb_ns.get("HAS_RDKIT", False):
        pytest.skip("RDKit not installed")
    k1 = nb_ns["canonical_ik14"]("Oc1ccccn1")
    k2 = nb_ns["canonical_ik14"]("O=c1cccc[nH]1")
    assert k1 == k2 and len(k1) == 14

    cons, dis = nb_ns["_compute_consensus_and_disagreement"]([
        np.array([1.0, np.nan, 2.0]),
        np.array([1.0, 0.5, -2.0]),
        np.array([1.0, np.nan, 0.0]),
    ])
    assert abs(cons[0] - 1.0) < 1e-9 and abs(dis[0] - 0.0) < 1e-9
    assert abs(cons[1] - 0.5) < 1e-9 and abs(dis[1] - 0.0) < 1e-9
    assert abs(cons[2] - 0.0) < 1e-9 and dis[2] > 1.0


def test_run_hash_invalidation(nb_ns: Dict[str, Any]) -> None:
    base_cfg = dict(nb_ns["CONFIG"])
    h1 = nb_ns["compute_run_hash"](base_cfg, {"s2s": "abc"}, 100, split3_attached=True)
    cfg_same = dict(base_cfg, USE_MULTI_GPU=not base_cfg["USE_MULTI_GPU"], RESUME_FROM_CHECKPOINT=False, CACHE_DIR="/tmp/other")
    assert nb_ns["compute_run_hash"](cfg_same, {"s2s": "abc"}, 100, split3_attached=True) == h1
    for k, v in (
        ("TF_NUM_RANDOM_SMILES", 2),
        ("BEAM_SIZE", 8),
        ("SAMPLE_NUM_PER_TEMP", 16),
        ("S2FP_TTA_TOPKS", [128]),
    ):
        cfg_diff = dict(base_cfg, **{k: v})
        assert nb_ns["compute_run_hash"](cfg_diff, {"s2s": "abc"}, 100, split3_attached=True) != h1


def test_real_checkpoints_25q_smoke(nb_ns: Dict[str, Any], tmp_path: Path) -> None:
    assets = nb_ns["discover_phase08b_assets"](roots=["src", "artifacts", "data", "."])
    required = ("oof_parquet", "s2s_ckpt", "s2s_config", "s2s_tokenizer", "s2s_code", "s2s_infer_code", "evalkit_code", "s2fp_code")
    missing = [k for k in required if not assets.get(k)]
    if missing:
        pytest.skip(f"Real local repo artifacts missing: {missing}")

    if not assets.get("train_parquet"):
        oof_25 = nb_ns["load_base_oof_table"](assets["oof_parquet"], max_queries=25)
        mids = list(pd.unique(oof_25["molecule_id"]))
        syn_rows = []
        for qi, mid in enumerate(mids):
            sub = oof_25[oof_25["molecule_id"] == mid]
            true_sub = sub[sub["is_true"] == 1]
            smi = str(true_sub["smiles"].iloc[0]) if len(true_sub) else str(sub["smiles"].iloc[0])
            for ce in (20.0, 40.0):
                syn_rows.append({
                    "molecule_id": str(mid),
                    "inchikey14": str(mid)[:14],
                    "normalized_smiles": smi,
                    "ingest_lib": "gnps",
                    "precursor_mz": 250.0 + qi * 0.5,
                    "adduct": "[M+H]+",
                    "polarity": "positive",
                    "collision_energy_ev": ce,
                    "instrument_type": "Orbitrap",
                    "ms2_mzs": np.linspace(55.0, 240.0, 45, dtype=np.float32).tolist(),
                    "ms2_normalized_intensities": np.linspace(0.05, 1.0, 45, dtype=np.float32).tolist(),
                })
        syn_train = tmp_path / "syn_train_25q.parquet"
        pd.DataFrame(syn_rows).to_parquet(syn_train, index=False)
        assets["train_parquet"] = str(syn_train)

    cfg = dict(
        nb_ns["CONFIG"],
        MAX_QUERIES=25,
        USE_MULTI_GPU=False,
        TF_NUM_RANDOM_SMILES=2,
        BEAM_SIZE=4,
        BEAM_BATCH_SIZE=8,
        SAMPLE_TEMPS=[0.7, 1.0],
        SAMPLE_NUM_PER_TEMP=4,
        SAMPLE_BATCH_SIZE=8,
        S2FP_TTA_TOPKS=[96, 128, 192],
        CHECKPOINT_EVERY_QUERIES=15,
        N_BOOTSTRAP=100,
        OUTPUT_DIR=str(tmp_path / "out"),
        CACHE_DIR=str(tmp_path / "cache"),
    )
    Path(cfg["OUTPUT_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["CACHE_DIR"]).mkdir(parents=True, exist_ok=True)

    report = nb_ns["run_phase08b_pipeline"](assets=assets, cfg=cfg)
    out_p = Path(cfg["OUTPUT_DIR"]) / cfg["OOF_OUTPUT_FILENAME"]
    assert out_p.exists()
    df = pd.read_parquet(out_p)
    assert df.shape[1] == 84

    fin_tta = np.isfinite(df["s2s_tta_lse_lp06"]) & np.isfinite(df["s2s_tta_mean_lp06"])
    assert fin_tta.any()
    assert np.all(df.loc[fin_tta, "s2s_tta_lse_lp06"] >= df.loc[fin_tta, "s2s_tta_mean_lp06"] - 1e-9)

    if assets.get("s2fp_ckpt") and df["s2fp_heavy_atom_err"].notna().any():
        assert float(df["s2fp_heavy_atom_err"].median()) < 25.0
        assert df["s2fp_tta_fp_std"].notna().any()

    assert "fold0_np_all" in report["scorecard"]
    assert report["clean_split_cv_ablation"]["status"] in ("ok", "skipped")
