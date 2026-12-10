"""CPU unit & notebook-contract tests for parallel/src/private_safe_v2.py and casmi26_private_safe_v2.ipynb."""
from __future__ import annotations

import ast
import json
import sys
from collections import Counter
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
BUILDER_DIR = Path(__file__).resolve().parents[1] / "builders"
ROOT_DIR = Path(__file__).resolve().parents[2]

for _p in (str(SRC_DIR), str(BUILDER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import private_safe_v2 as psv2  # noqa: E402
from build_private_safe_v2 import DONOR_NB, GUARDED_NB, OUT_NB, decode_cell_source  # noqa: E402


def _make_chem_smile(idx: int) -> str:
    chains = [
        "CCO", "CCCO", "CCCCO", "CC(=O)O", "CC(=O)N", "c1ccccc1", "c1ccncc1",
        "c1ccc(O)cc1", "c1ccc(N)cc1", "CC(C)O", "CCN(C)C", "c1cnc2ccccc2c1",
        "CC1=CC(=O)CC(=O)C1", "O=C(O)c1ccccc1", "COc1ccccc1", "Fc1ccccc1",
        "Clc1ccccc1", "CC(C)(C)O", "c1ccc2[nH]ccc2c1", "O=Cc1ccccc1",
        "CS(=O)(=O)C", "OP(=O)(O)O", "CC(N)C(=O)O", "c1ccoc1", "c1ccsc1",
        "CC(=O)Oc1ccccc1", "NC(=O)c1ccccc1", "COc1ccc(O)cc1", "c1ccc(CO)cc1",
        "O=C1CCCCC1",
    ]
    if idx < len(chains):
        return chains[idx]
    return f"C{'C' * (idx - len(chains) + 6)}O"


def test_meta_ranker_loads_and_scores() -> None:
    rk = psv2.load_meta_ranker_v2()
    assert len(rk["features"]) == 30
    assert len(rk["boosters"]) == 5
    X = np.random.RandomState(42).randn(16, 30).astype(np.float32)
    preds = psv2.predict_meta_ranker_scores(X, ranker=rk)
    assert preds.shape == (16,)
    assert np.isfinite(preds).all()

    # Verify LogReg fallback when boosters absent
    rk_lr = dict(rk, boosters=[])
    preds_lr = psv2.predict_meta_ranker_scores(X, ranker=rk_lr)
    assert preds_lr.shape == (16,)
    assert np.isfinite(preds_lr).all()


def test_rerank_post_c2_keep1_preserves_r1_dedups_and_rescues(tmp_path: Path) -> None:
    smi_lead = "c1ccccc1"
    smi_enol = "Oc1ccccn1"
    smi_keto = "O=c1cccc[nH]1"
    smi_strong = "c1ccc(O)cc1"
    smi_ext = "COc1ccc(O)cc1"

    inp = tmp_path / "inp"
    inp.mkdir()
    k_strong = psv2.canon_k14(smi_strong)
    k_ext = psv2.canon_k14(smi_ext)
    k_keto = psv2.raw_k14(smi_keto)
    k_enol = psv2.canon_k14(smi_enol)
    assert k_strong and k_ext and k_keto and k_enol

    pd.DataFrame([
        {
            "inchikey14": k_strong,
            "pop": 15.0,
            "src_spectral_library": 1.0,
            "np_coconut": 1,
            "np_lotus": 1,
            "np_npatlas": 1,
            "log1p_mesh": 5.0,
            "log1p_pubmed": 4.0,
            "log1p_patents": 2.0,
            "log1p_substances": 3.0,
            "src_natural_product": 1,
            "src_metabolite_pathway": 1,
            "src_chemical_vendor": 0,
        },
        {
            "inchikey14": k_ext,
            "pop": 10.0,
            "src_spectral_library": 0.0,
            "np_coconut": 1,
            "np_lotus": 1,
            "np_npatlas": 0,
            "log1p_mesh": 3.0,
            "log1p_pubmed": 2.0,
            "log1p_patents": 1.0,
            "log1p_substances": 1.0,
            "src_natural_product": 1,
            "src_metabolite_pathway": 1,
            "src_chemical_vendor": 0,
        },
        {
            "inchikey14": k_keto,
            "pop": 1.0,
            "src_spectral_library": 0.0,
            "np_coconut": 0,
            "np_lotus": 0,
            "np_npatlas": 0,
            "log1p_mesh": 0.0,
            "log1p_pubmed": 0.0,
            "log1p_patents": 0.0,
            "log1p_substances": 0.0,
            "src_natural_product": 0,
            "src_metabolite_pathway": 0,
            "src_chemical_vendor": 1,
        },
    ]).to_csv(inp / "pool_popularity.csv", index=False)

    priors = psv2.load_enriched_priors(inp)
    base_df = pd.DataFrame([
        {"molecule_id": "m1", "smiles": smi_lead, "v1_score": -1.0, "v80_score": -1.0, "fpnet5_score": -1.0},
        {"molecule_id": "m1", "smiles": smi_enol, "v1_score": 0.0, "v80_score": 0.0, "fpnet5_score": 0.0},
        {"molecule_id": "m1", "smiles": smi_keto, "v1_score": 0.0, "v80_score": 0.0, "fpnet5_score": 0.0},
        {"molecule_id": "m1", "smiles": "CC(=O)O", "v1_score": -0.5, "v80_score": -0.5, "fpnet5_score": -0.5},
        {"molecule_id": "m1", "smiles": smi_strong, "v1_score": 4.0, "v80_score": 5.0, "fpnet5_score": 6.0},
        {"molecule_id": "m_dummy", "smiles": "C", "v1_score": -5.0, "v80_score": -5.0, "fpnet5_score": -5.0},
    ])
    out_df = pd.DataFrame([
        {"molecule_id": "m1", "smiles": smi_ext, "v1_score": 2.0, "v80_score": 2.5, "fpnet5_score": 3.0, "source": "superpool_np"},
        {"molecule_id": "m_dummy", "smiles": smi_ext, "v1_score": 3.0, "v80_score": 3.5, "fpnet5_score": 4.0, "source": "superpool_np"},
    ])
    q_df = pd.DataFrame([
        {"molecule_id": "m1", "precursor_mz": 95.037, "adduct": "[M+H]+", "ionization_mode": "positive", "ms2_mzs": [50.0], "ms2_normalized_intensities": [1.0]},
        {"molecule_id": "m_dummy", "precursor_mz": 125.05, "adduct": "[M+H]+", "ionization_mode": "positive", "ms2_mzs": [50.0], "ms2_normalized_intensities": [1.0]},
    ])

    lists = {
        "m1": [smi_lead, smi_enol, smi_keto, "CC(=O)O", smi_strong],
        "m_dummy": ["C"],
    }
    updated, stats = psv2.rerank_post_c2_keep1(
        lists,
        base_features_df=base_df,
        outsider_features_df=out_df,
        queries_df=q_df,
        priors=priors,
        spec2fp_scores={("m1", smi_strong): 0.92},
        dreams_cos_map={("m1", k_strong): 0.88},
    )
    # KEEP1: smi_lead MUST stay Rank 1 even though smi_strong has top neural/prior scores
    assert updated["m1"][0] == smi_lead
    # smi_strong should jump up to Rank 2
    assert updated["m1"][1] == smi_strong
    # Tautomer twin (smi_enol / smi_keto) deduplicated to 1 copy, slot backfilled by smi_ext
    c_keys = [psv2.canon_k14(s) for s in updated["m1"]]
    assert len(c_keys) == len(set(c_keys))
    assert smi_ext in updated["m1"]
    assert stats["dedup_slots_reclaimed"] >= 1
    assert stats["outsider_backfills"] >= 1
    # Dummy leader 'C' replaced when real outsider rescue exists
    assert updated["m_dummy"][0] == smi_ext


def test_formula_isomers_map_and_optional_workers(tmp_path: Path) -> None:
    pool_dir = tmp_path / "casmi26-v2-pool"
    pop_dir = tmp_path / "casmi26-pubchem-popularity-prior"
    pool_dir.mkdir()
    pop_dir.mkdir()
    pd.DataFrame({"formula": ["C6H6O", "C2H6O", "C6H6O"]}).to_parquet(pool_dir / "pool_meta.parquet", index=False)
    np.save(pop_dir / "pool_formula_isomers.npy", np.array([120, 3, 120], dtype=np.int64))
    iso = psv2.load_formula_isomers_map(tmp_path)
    assert iso == {"C6H6O": 120, "C2H6O": 3}

    # Optional workers skip cleanly when checkpoints are absent
    q_p = tmp_path / "q.parquet"
    c_p = tmp_path / "c.parquet"
    o_p1 = tmp_path / "o1.parquet"
    o_p2 = tmp_path / "o2.parquet"
    pd.DataFrame([{"molecule_id": "m1", "precursor_mz": 200.0, "ms2_mzs": [100.0], "ms2_normalized_intensities": [1.0]}]).to_parquet(q_p, index=False)
    pd.DataFrame([{"molecule_id": "m1", "smiles": "CCO", "ik14": "LFQSCWFLJHTTHZ"}]).to_parquet(c_p, index=False)
    rep1 = psv2._score_spec2fp_worker(tmp_path, c_p, q_p, o_p1, device="cpu")
    rep2 = psv2._score_dreams_worker(tmp_path, c_p, q_p, o_p2, device="cpu")
    assert rep1["status"] == "skipped_assets_missing"
    assert rep2["status"] == "skipped_assets_missing"
    assert o_p1.is_file() and o_p2.is_file()


def test_calibrated_rank1_swap_respects_cap_15_and_soft_veto() -> None:
    # All C7H8O isomers with distinct InChIKey14 so formula filter passes
    cands = [
        "COc1ccccc1",
        "Cc1ccccc1O",
        "Cc1cccc(O)c1",
        "Cc1ccc(O)cc1",
        "OCc1ccccc1",
    ]
    lists = {"m1": list(cands)}
    # Give _v80_fp_out realistic spread so cands[1] is slightly below cands[0] (-0.014 z-margin >= -0.05)
    v80fp_ok = {cands[0]: 0.0, cands[1]: -0.01, cands[2]: -1.0, cands[3]: 1.0, cands[4]: 0.5}
    base_state = {
        "_v10_out": {"m1": {s: float(i == 1) * 2.0 for i, s in enumerate(cands)}},
        "_v9_out": {"m1": {s: float(i == 1) * 2.0 for i, s in enumerate(cands)}},
        "_cp_out": {"m1": {s: float(i == 1) * 2.0 for i, s in enumerate(cands)}},
        "_v11_out": {"m1": {s: float(i == 1) * 2.0 for i, s in enumerate(cands)}},
        "_v80_fp_out": {"m1": v80fp_ok},
        "_ice_out": {},
        "_gl_out": {},
    }
    updated, audit = psv2.calibrated_rank1_swap(lists, base_state, cap=15, min_agreed_a=0.0, min_v80fp_margin_a=-0.05)
    assert audit["swapped"] == 1
    assert updated["m1"][0] == cands[1]
    assert Counter(updated["m1"]) == Counter(lists["m1"])

    # Soft veto: strongly negative v80fp z-margin (< -0.05) blocks the swap
    vetoed_state = dict(base_state)
    vetoed_state["_v80_fp_out"] = {
        "m1": {cands[0]: 0.5, cands[1]: -2.0, cands[2]: 0.5, cands[3]: 0.5, cands[4]: 0.5}
    }
    updated_veto, audit_veto = psv2.calibrated_rank1_swap(lists, vetoed_state, cap=15, min_agreed_a=0.0, min_v80fp_margin_a=-0.05)
    assert audit_veto["swapped"] == 0
    assert audit_veto["total_eligible"] == 0
    assert updated_veto["m1"][0] == cands[0]


def test_generated_v2_notebook_contract() -> None:
    assert OUT_NB.is_file()
    assert DONOR_NB.is_file() and GUARDED_NB.is_file()
    nb = nbformat.read(str(OUT_NB), as_version=4)
    nbformat.validate(nb)

    all_sources = []
    for idx, cell in enumerate(nb.cells):
        if cell["cell_type"] != "code":
            continue
        src = cell["source"]
        if src.startswith("%%writefile "):
            ast.parse(src.split("\n", 1)[1], filename=f"v2_cell_{idx}_writefile")
        else:
            ast.parse(src, filename=f"v2_cell_{idx}")
        kind, decoded, _ = decode_cell_source(src)
        if kind != "plain":
            ast.parse(decoded, filename=f"v2_cell_{idx}_{kind}")
        all_sources.append(decoded)

    joined = "\n".join(all_sources)
    assert "V1_WEIGHT = 0.50" in joined
    assert "OVERWRITE_NEURAL_SCORE = False" in joined
    assert "E160_W_SPEC_FC = 0.0" in joined
    assert "C2_CAP = 15" in joined
    assert "ENABLE_NPF = True" in joined
    assert "ENABLE_META_RANK2_25 = True" in joined
    assert "rerank_post_c2_keep1(" in joined
    assert "KEEP1 violated" in joined
    total_src_bytes = sum(len((c["source"] if isinstance(c["source"], str) else "".join(c["source"])).encode("utf-8")) for c in nb.cells)
    assert total_src_bytes < 1_048_576, f"Notebook source {total_src_bytes} exceeds Kaggle 1MB limit"


def test_rules_score_parity_and_missing_vec_penalty() -> None:
    units_idx = {
        "unit_cols": ["hexose", "galloyl"],
        "vectors": {
            psv2.canon_k14("CCO"): np.array([1.0, 1.0], dtype=np.float32),
            psv2.canon_k14("c1ccccc1"): np.array([0.0, 1.0], dtype=np.float32),
        },
        "alias": {},
    }
    nl_counts = {"hexose": 2, "galloyl": 1}

    # Uncapped 0.15 per matched unit -> 2 * 0.15 = 0.30
    assert psv2.score_pool_units(units_idx, nl_counts, "CCO") == pytest.approx(0.30)
    # 1 non-sugar match with strong_sugar_nl (hexose >= 2) -> 0.15 - 0.04 = 0.11
    assert psv2.score_pool_units(units_idx, nl_counts, "c1ccccc1") == pytest.approx(0.11)
    # Missing from pool_units (vec is None) still receives -0.04 under strong_sugar_nl
    assert psv2.score_pool_units(units_idx, nl_counts, "CC(=O)O") == pytest.approx(-0.04)
    # Zero counts -> 0.0
    assert psv2.score_pool_units(units_idx, {"hexose": 0, "galloyl": 0}, "CC(=O)O") == 0.0


def test_in_superpool_base_parity_and_multi_outsider_dummy_leader(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_X = []
    orig_predict = psv2.predict_meta_ranker_scores

    def _spy_predict(X: np.ndarray, ranker=None) -> np.ndarray:
        captured_X.append(X.copy())
        return orig_predict(X, ranker=ranker)

    monkeypatch.setattr(psv2, "predict_meta_ranker_scores", _spy_predict)

    smi_lead = "c1ccccc1"
    smi_alt = "CCO"
    smi_weak_out = "CC(=O)O"
    smi_best_out = "COc1ccc(O)cc1"

    base_df = pd.DataFrame([
        {"molecule_id": "m_base", "smiles": smi_lead, "v1_score": 1.0, "v80_score": 1.0, "fpnet5_score": 1.0},
        {"molecule_id": "m_base", "smiles": smi_alt, "v1_score": 0.5, "v80_score": 0.5, "fpnet5_score": 0.5},
        {"molecule_id": "m_dummy", "smiles": "C", "v1_score": -5.0, "v80_score": -5.0, "fpnet5_score": -5.0},
    ])
    out_df = pd.DataFrame([
        {"molecule_id": "m_dummy", "smiles": smi_weak_out, "v1_score": -1.0, "v80_score": -1.0, "fpnet5_score": -1.0, "source": "superpool_np"},
        {"molecule_id": "m_dummy", "smiles": smi_best_out, "v1_score": 5.0, "v80_score": 6.0, "fpnet5_score": 7.0, "source": "superpool_np"},
    ])
    lists = {
        "m_base": [smi_lead, smi_alt],
        "m_dummy": ["C"],
    }
    updated, _ = psv2.rerank_post_c2_keep1(
        lists,
        base_features_df=base_df,
        outsider_features_df=out_df,
    )
    assert len(captured_X) == 2
    idx_inv2 = psv2.META_FEATURES_V2.index("in_v2_pool")
    idx_insp = psv2.META_FEATURES_V2.index("in_superpool")
    X_base = captured_X[0]
    assert np.all(X_base[:, idx_inv2] == 1.0)
    assert np.all(X_base[:, idx_insp] == 1.0)
    # Multi-outsider dummy leader selects top-scoring outsider rather than first insertion-order outsider
    assert updated["m_dummy"][0] == smi_best_out


def test_spec2fp_worker_finds_spec2fp_py_in_work_dir(tmp_path: Path) -> None:
    inp = tmp_path / "input"
    wrk = tmp_path / "working"
    inp.mkdir()
    wrk.mkdir()
    q_p = wrk / "q.parquet"
    c_p = wrk / "c.parquet"
    o_p = wrk / "o.parquet"
    pd.DataFrame([{"molecule_id": "m1", "precursor_mz": 200.0, "ms2_mzs": [100.0], "ms2_normalized_intensities": [1.0]}]).to_parquet(q_p, index=False)
    pd.DataFrame([{"molecule_id": "m1", "smiles": "CCO", "ik14": "LFQSCWFLJHTTHZ"}]).to_parquet(c_p, index=False)

    # Dummy config + torch checkpoint only in input, spec2fp.py in working dir
    torch_mod = pytest.importorskip("torch")
    (inp / "spec2fp_config.json").write_text(json.dumps({"TOP_K_PEAKS": 16, "MZ_DIM": 8, "FEAT_DIM": 17}))
    torch_mod.save({}, inp / "spec2fp_model.pt")
    (wrk / "spec2fp.py").write_text(
        "import torch, numpy as np\n"
        "class _M(torch.nn.Module):\n"
        "    def forward(self, peaks, pad_mask, adduct, instrument, polarity, ce, prec_mz):\n"
        "        B = peaks.shape[0]\n"
        "        return {'fp_logits': torch.zeros((B, 4096)), 'maccs_logits': torch.zeros((B, 167))}\n"
        "def load_model(cfg_p, ckpt_p, device='cpu'):\n"
        "    import json\n"
        "    return _M().to(device), json.loads(open(cfg_p).read())\n"
        "def tensorize_spectrum(mzs, ints, prec, adduct, ce, inst, pol, top_k=16, mz_dim=8):\n"
        "    return (mzs, ints)\n"
        "def collate_spectra(items, top_k=16, feat_dim=17):\n"
        "    B = len(items)\n"
        "    return {'peaks': torch.zeros((B, top_k, feat_dim)), 'pad_mask': torch.zeros((B, top_k), dtype=torch.bool),\n"
        "            'adduct': torch.zeros(B, dtype=torch.long), 'instrument': torch.zeros(B, dtype=torch.long),\n"
        "            'polarity': torch.zeros(B, dtype=torch.long), 'ce': torch.zeros(B), 'prec_mz': torch.zeros(B)}\n"
    )

    rep = psv2._score_spec2fp_worker(inp, c_p, q_p, o_p, device="cpu", work_dir=wrk)
    assert rep["status"] == "ok"
    assert rep["scored_rows"] == 1
    out_df = pd.read_parquet(o_p)
    assert len(out_df) == 1 and np.isfinite(out_df["spec2fp_score"].iloc[0])
