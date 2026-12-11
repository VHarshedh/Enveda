"""CPU unit & notebook-contract tests for parallel/src/private_safe_v3.py and casmi26_private_safe_v3.ipynb."""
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

import private_safe_v3 as psv3  # noqa: E402
from build_private_safe_v3 import (  # noqa: E402
    DONOR_NB,
    GUARDED_NB,
    KAGGLE_MAX_SRC_BYTES,
    OUT_NB,
    build_notebook,
    decode_cell_source,
)


def test_v3_meta_ranker_loads_and_scores() -> None:
    rk = psv3.load_meta_ranker_v2()
    assert len(rk["features"]) == 30
    assert len(rk["boosters"]) == 5
    X = np.random.RandomState(42).randn(16, 30).astype(np.float32)
    preds = psv3.predict_meta_ranker_scores(X, ranker=rk)
    assert preds.shape == (16,)
    assert np.isfinite(preds).all()


def test_v3_spec2fp_worker_pw_shift_tta_logit_pool_and_elem_heads(tmp_path: Path) -> None:
    torch_mod = pytest.importorskip("torch")
    inp = tmp_path / "input"
    wrk = tmp_path / "working"
    inp.mkdir()
    wrk.mkdir()
    q_p = wrk / "q.parquet"
    c_p = wrk / "c.parquet"
    o_p_nopw = wrk / "o_nopw.parquet"
    o_p_pw = wrk / "o_pw.parquet"

    # Optional worker skips cleanly when assets missing
    rep_miss = psv3._score_spec2fp_worker(tmp_path / "empty", c_p, q_p, o_p_nopw, device="cpu", work_dir=wrk)
    assert rep_miss["status"] == "skipped_assets_missing"

    # Two replicate spectra for phenol (c1ccc(O)cc1 -> C6H6O -> C=6, H=6, O=1, heavy=7, rings=1)
    pd.DataFrame([
        {
            "molecule_id": "m1", "precursor_mz": 95.049, "adduct": "[M+H]+",
            "collision_energy_ev": 20.0, "instrument_type": "QTOF", "polarity": "positive",
            "ms2_mzs": [65.0, 77.0], "ms2_normalized_intensities": [1.0, 0.5],
        },
        {
            "molecule_id": "m1", "precursor_mz": 95.049, "adduct": "[M+H]+",
            "collision_energy_ev": 40.0, "instrument_type": "QTOF", "polarity": "positive",
            "ms2_mzs": [55.0, 65.0, 77.0, 95.0], "ms2_normalized_intensities": [0.3, 0.9, 0.8, 1.0],
        },
    ]).to_parquet(q_p, index=False)
    pd.DataFrame([
        {"molecule_id": "m1", "smiles": "c1ccc(O)cc1", "ik14": psv3.canon_k14("c1ccc(O)cc1")},
        {"molecule_id": "m1", "smiles": "CCc1ccccc1", "ik14": psv3.canon_k14("CCc1ccccc1")},
    ]).to_parquet(c_p, index=False)

    (inp / "spec2fp_config.json").write_text(json.dumps({
        "training": {"TOP_K_PEAKS": 64, "MZ_DIM": 16},
        "model": {"feat_dim": 33},
    }))
    torch_mod.save({}, inp / "spec2fp_model.pt")
    # elem_count matching C6H6O ([C=6, H=6, N=0, O=1, S=0, P=0, F=0, Cl=0, Br=0, I=0])
    # Test heavy_atoms with 1D (B,) vs 2D (B,1) reshape(-1) compatibility
    (wrk / "spec2fp.py").write_text(
        "import torch\n"
        "SEEN_TOPK = []\n"
        "class _M(torch.nn.Module):\n"
        "    def forward(self, peaks, pad_mask, adduct, instrument, polarity, ce, prec_mz):\n"
        "        B = peaks.shape[0]\n"
        "        elem = torch.tensor([[6., 6., 0., 1., 0., 0., 0., 0., 0., 0.]], dtype=torch.float32).repeat(B, 1)\n"
        "        ep = torch.tensor([[5., 5., -5., 5., -5., -5., -5., -5., -5., -5.]], dtype=torch.float32).repeat(B, 1)\n"
        "        return {\n"
        "            'fp_logits': torch.full((B, 4096), 1.0, dtype=torch.float32),\n"
        "            'maccs_logits': torch.zeros((B, 167), dtype=torch.float32),\n"
        "            'elem_count': elem,\n"
        "            'elem_presence': ep,\n"
        "            'heavy_atoms': torch.full((B, 1), 7.0, dtype=torch.float32),\n"
        "            'ring_count': torch.full((B,), 1.0, dtype=torch.float32),\n"
        "        }\n"
        "def load_model(cfg_p, ckpt_p, device='cpu'):\n"
        "    import json\n"
        "    return _M().to(device), json.loads(open(cfg_p).read())\n"
        "def tensorize_spectrum(mzs, ints, prec, adduct, ce, inst, pol, top_k=128, mz_dim=64):\n"
        "    SEEN_TOPK.append(int(top_k))\n"
        "    return (len(mzs), top_k)\n"
        "def collate_spectra(items, top_k=128, feat_dim=33):\n"
        "    B = len(items)\n"
        "    pad = torch.zeros((B, top_k), dtype=torch.bool)\n"
        "    for bi, (n_pk, _) in enumerate(items):\n"
        "        pad[bi, min(n_pk, top_k):] = True\n"
        "    return {\n"
        "        'peaks': torch.zeros((B, top_k, feat_dim)),\n"
        "        'pad_mask': pad,\n"
        "        'adduct': torch.zeros(B, dtype=torch.long),\n"
        "        'instrument': torch.zeros(B, dtype=torch.long),\n"
        "        'polarity': torch.zeros(B, dtype=torch.long),\n"
        "        'ce': torch.zeros(B),\n"
        "        'prec_mz': torch.zeros(B),\n"
        "    }\n"
    )
    rep1 = psv3._score_spec2fp_worker(inp, c_p, q_p, o_p_nopw, device="cpu", work_dir=wrk)
    assert rep1["status"] == "ok"
    assert rep1["top_k_cfg"] == 64
    assert rep1["pw_shift"] is False
    df1 = pd.read_parquet(o_p_nopw)
    row_phenol = df1.loc[df1["smiles"] == "c1ccc(O)cc1"].iloc[0]
    assert row_phenol["s2fp_elem_scaled_loss"] == pytest.approx(0.0, abs=1e-6)
    assert row_phenol["s2fp_heavy_atom_err"] == pytest.approx(0.0, abs=1e-6)
    assert row_phenol["s2fp_ring_count_err"] == pytest.approx(0.0, abs=1e-6)
    assert row_phenol["s2fp_elem_pres_l1"] < 0.05
    assert np.isfinite(row_phenol["s2fp_nb_ll"])
    assert np.isfinite(df1["z_s2fp_nb_within_formula"]).all()

    # Now add spec2fp_pos_weights.npy > 1.0 -> pw_shift shifts fp_logits down and changes s2fp_nb_ll
    np.save(inp / "spec2fp_pos_weights.npy", np.full((4096,), 12.0, dtype=np.float32))
    rep2 = psv3._score_spec2fp_worker(inp, c_p, q_p, o_p_pw, device="cpu", work_dir=wrk)
    assert rep2["pw_shift"] is True
    df2 = pd.read_parquet(o_p_pw)
    row_pw = df2.loc[df2["smiles"] == "c1ccc(O)cc1"].iloc[0]
    assert row_pw["s2fp_nb_ll"] != pytest.approx(row_phenol["s2fp_nb_ll"], abs=1e-3)


def test_v3_spec2smiles_worker_deterministic_tta_encode_and_beam(tmp_path: Path) -> None:
    torch_mod = pytest.importorskip("torch")
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    # Verify deterministic variants preserve canonical ik14 cleanly
    vars_phenol = psv3._deterministic_smiles_variants_v3("c1ccc(O)cc1", max_variants=5)
    assert 2 <= len(vars_phenol) <= 5
    assert len({psv3.canon_k14(v) for v in vars_phenol}) == 1

    inp = tmp_path / "input"
    wrk = tmp_path / "working"
    inp.mkdir()
    wrk.mkdir()
    q_p = wrk / "q.parquet"
    c_p = wrk / "c.parquet"
    l_p = wrk / "lib.parquet"
    o_p = wrk / "s2s_out.parquet"
    dn_p = wrk / "s2s_dn.parquet"

    rep_miss = psv3._score_spec2smiles_worker(tmp_path / "empty", c_p, q_p, l_p, o_p, dn_p, device="cpu", work_dir=wrk)
    assert rep_miss["status"] == "skipped_assets_missing"

    phenol_mw = float(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles("c1ccc(O)cc1")))
    ethanol_mw = float(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles("CCO")))
    pd.DataFrame([
        {
            "molecule_id": "m_starved", "precursor_mz": phenol_mw + 1.007276,
            "adduct": "[M+H]+", "collision_energy_ev": 25.0, "instrument_type": "Orbitrap",
            "ionization_mode": "positive", "ms2_mzs": [65.0, 95.0], "ms2_normalized_intensities": [1.0, 0.8],
        },
        {
            "molecule_id": "m_matched", "precursor_mz": ethanol_mw + 1.007276,
            "adduct": "[M+H]+", "collision_energy_ev": 20.0, "instrument_type": "QTOF",
            "ionization_mode": "positive", "ms2_mzs": [45.0], "ms2_normalized_intensities": [1.0],
        },
    ]).to_parquet(q_p, index=False)
    pd.DataFrame([
        {"molecule_id": "m_starved", "smiles": "Oc1ccccc1", "ik14": psv3.canon_k14("Oc1ccccc1")},
        {"molecule_id": "m_matched", "smiles": "CCO", "ik14": psv3.canon_k14("CCO")},
    ]).to_parquet(c_p, index=False)
    pd.DataFrame([
        {"molecule_id": "m_starved", "library_max": 0.40},
        {"molecule_id": "m_matched", "library_max": 0.85},
    ]).to_parquet(l_p, index=False)

    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3, "c": 4, "1": 5, "C": 6, "O": 7, "(": 8, ")": 9}
    (inp / "spec2smiles_config.json").write_text(json.dumps({"max_length": 128, "vocab_size": len(vocab)}))
    (inp / "smiles_vocab.json").write_text(json.dumps({"vocab": vocab}))
    torch_mod.save({}, inp / "spec2smiles_model.pt")
    (wrk / "spec2fp.py").write_text("X = 1\n")
    (wrk / "evalkit.py").write_text("def canon_ik14(m): return ''\n")

    # De novo beam returns:
    # 1) "CC1(O)..."? Let's make beam emit "Oc1cccc(O)" invalid or wrong-mass "OCCCC1" vs exact-mass isomer "c1ccc(O)cc1" vs novel exact isomer!
    # Wait: Oc1ccccc1 is phenol; let's emit novel valid C6H6O exact isomer "O=C1CC=CC=C1" or "c1ccoc1C" (Wait: c1ccoc1 is C4H4O; "Oc1ccc1" is C5? Wait: C6H6O exact isomer != Oc1ccccc1:
    # Let's include tokens for "Cc1ccco1" -> C5H6O, wait: C6H6O exact-mass novel isomer using vocab {c,1,C,O,(,),=} -> add "c", "C", "=", "2", "3", etc.:
    # Actually simplest C6H6O valid isomer = "CC1=CC(=O)C=C1"? Or "C#CC(=O)CCC"? Let's just add '=' '#' to vocab!
    # Wait: phenol is C6H6O; cyclohexadienone "O=C1C=CCC=C1" is a keto tautomer (different canon_k14? No, same tautomer of phenol!).
    # What has exact mass C6H6O and DIFFERENT canon_k14 from phenol? "CC1=C2OC2=CC1" or oxepin? Easiest: "Cc1occc1" + "=C"? Wait:
    # "C#CC(C)=CC=O" -> C6H6O, open-chain ketone! Distinct InChIKey14 from phenol! And exact same molecular formula & mass!
    # Wait: "C=Cc1ccoc1" -> C6H6O (2-vinylfuran)! Distinct InChIKey14 from phenol, exact same exact mass! And uses only C, c, 1, o, =!
    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3, "C": 4, "c": 5, "1": 6, "o": 7, "O": 8, "(": 9, ")": 10, "=": 11}
    (inp / "smiles_vocab.json").write_text(json.dumps({"vocab": vocab}))

    def _tok_ids(s: str) -> list[int]:
        return [vocab[ch] for ch in s] + [vocab["<eos>"]]

    good_ids = _tok_ids("C=Cc1ccoc1")    # C6H6O exact mass == phenol_mw, novel vs Oc1ccccc1!
    wrong_mass_ids = _tok_ids("CCO")     # C2H6O wrong mass (>10 ppm) -> must be filtered!
    (wrk / "spec2smiles.py").write_text(
        f"VOCAB_N = {len(vocab)}\n"
        "import torch\n"
        "class Spec2SmilesModel(torch.nn.Module):\n"
        "    def __init__(self, cfg):\n"
        "        super().__init__()\n"
        "        self.positions = torch.zeros((64, 8))\n"
        "    def load_state_dict(self, sd, strict=True):\n"
        "        return None\n"
        "    def decode(self, inp, mem, mask):\n"
        "        B, L = inp.shape\n"
        "        return torch.zeros((B, L, VOCAB_N), dtype=torch.float32)\n"
    )
    (wrk / "spec2smiles_infer.py").write_text(
        "import torch\n"
        "LAST_BEAM_CFGS = []\n"
        "def encode_group(model, gdf, dev):\n"
        "    # Assert aligned column names required by src/spec2smiles_infer.py\n"
        "    for col in ('mz', 'inten', 'ce', 'instrument', 'polarity', 'adduct', 'precursor_mz'):\n"
        "        assert col in gdf.columns, f'Missing column {col}'\n"
        "    return (\n"
        "        torch.zeros((1, 4, 8), device=dev),\n"
        "        torch.zeros((1, 4), dtype=torch.bool, device=dev),\n"
        "        torch.full((4096,), 0.25, device=dev),\n"
        "        torch.full((167,), 0.25, device=dev),\n"
        "    )\n"
        "def decode_beam(model, mem_b, mask_b, cfg):\n"
        "    LAST_BEAM_CFGS.append((mem_b.shape[0], dict(cfg)))\n"
        f"    return [[({good_ids!r}, -1.2), ({wrong_mass_ids!r}, -0.5)] for _ in range(mem_b.shape[0])]\n"
    )

    rep = psv3._score_spec2smiles_worker(inp, c_p, q_p, l_p, o_p, dn_p, device="cpu", beam_size=12, work_dir=wrk)
    assert rep["status"] == "ok"
    assert rep["starved_beam_queries"] == 1
    assert rep["denovo_candidates"] == 1
    import spec2smiles_infer as _inf_chk
    assert len(_inf_chk.LAST_BEAM_CFGS) == 1
    assert _inf_chk.LAST_BEAM_CFGS[0][0] == 1  # only m_starved (lib_max=0.40 < 0.70)
    assert _inf_chk.LAST_BEAM_CFGS[0][1]["beam"] == 12
    assert _inf_chk.LAST_BEAM_CFGS[0][1]["max_length"] == 64  # clamped to model.positions.shape[0]
    assert _inf_chk.LAST_BEAM_CFGS[0][1]["use_kv"] is True

    sc_df = pd.read_parquet(o_p)
    assert np.isfinite(sc_df["s2s_tta_lse_lp06"]).all()
    assert np.isfinite(sc_df["s2s_enc_fp_nb_ll"]).all()
    dn_df = pd.read_parquet(dn_p)
    assert len(dn_df) == 1
    assert dn_df.iloc[0]["molecule_id"] == "m_starved"
    assert dn_df.iloc[0]["cand_source"] == "s2s_denovo"
    assert psv3.canon_k14(dn_df.iloc[0]["smiles"]) == psv3.canon_k14("C=Cc1ccoc1")


def test_v3_dreams_worker_multi_replicate_pooling(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    inp = tmp_path / "input"
    inp.mkdir()
    q_p = tmp_path / "q.parquet"
    c_p = tmp_path / "c.parquet"
    o_p = tmp_path / "drm.parquet"

    ik_hit = psv3.canon_k14("c1ccccc1")
    ik_miss = psv3.canon_k14("CCO")
    pd.DataFrame([
        {"molecule_id": "m1", "precursor_mz": 200.0, "ms2_mzs": [100.0], "ms2_normalized_intensities": [1.0]},
        {"molecule_id": "m1", "precursor_mz": 200.0, "ms2_mzs": [101.0], "ms2_normalized_intensities": [1.0]},
    ]).to_parquet(q_p, index=False)
    pd.DataFrame([
        {"molecule_id": "m1", "ik14": ik_hit},
        {"molecule_id": "m1", "ik14": ik_miss},
    ]).to_parquet(c_p, index=False)

    (inp / "embedding_model_state_dict.pt").write_bytes(b"stub")
    pd.DataFrame([
        {"inchikey14": ik_hit, "precursor_mz": 200.0},
        {"inchikey14": ik_miss, "precursor_mz": 200.0},
    ]).to_parquet(inp / "Enveda180_DreaMS_index.parquet", index=False)
    # Ref0 (ik_hit): [1, 0, 0, 0], Ref1 (ik_miss): [0, 0, 1, 0]
    np.save(inp / "Enveda180_DreaMS_embeddings.npy", np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float32))
    # Spec0 (mz[0]=100) -> cos with Ref0 = 0.50; Spec1 (mz[0]=101) -> cos with Ref0 = 0.90!
    # Combined should see BOTH replicates (max=0.90 >= 0.70, mean=0.70, combined=0.80)
    (inp / "dreams_minimal_model.py").write_text(
        "import numpy as np\n"
        "def load_model(p, device='cpu'): return {'device': device}\n"
        "def preprocess_batch(specs): return specs\n"
        "def embed_preprocessed(model, arr):\n"
        "    out = []\n"
        "    for mzs, ints, prec in arr:\n"
        "        if float(mzs[0]) < 100.5:\n"
        "            out.append([0.5, float(np.sqrt(1.0 - 0.25)), 0.0, 0.0])\n"
        "        else:\n"
        "            out.append([0.9, float(np.sqrt(1.0 - 0.81)), 0.0, 0.0])\n"
        "    return np.asarray(out, dtype=np.float32)\n"
    )
    rep = psv3._score_dreams_worker(inp, c_p, q_p, o_p, device="cpu")
    assert rep["status"] == "ok"
    assert rep["molecules_embedded"] == 1
    assert rep["spectra_embedded"] == 2
    df = pd.read_parquet(o_p)
    assert len(df) == 1
    assert df.iloc[0]["ik14"] == ik_hit
    assert df.iloc[0]["dreams_cos_max"] == pytest.approx(0.90, abs=1e-4)
    assert df.iloc[0]["dreams_cos_mean"] == pytest.approx(0.70, abs=1e-4)
    assert df.iloc[0]["dreams_cos"] == pytest.approx(0.80, abs=1e-4)


def test_v3_rerank_post_c2_keep1_e160_guard_and_upper_rescue() -> None:
    # Distinct C6H6O isomers + outsiders around MW 94.0419 (phenol MW)
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    smi_lead = "c1ccccc1"
    smi_r2_e160 = "Oc1ccccc1"        # C6H6O (~94.0419) strong in e160, kept in Ranks 2-4 if not unanimously dissented
    smi_r3 = "C#CC(C)=CC=O"          # C6H6O (~94.0419)
    smi_r4 = "C=Cc1ccoc1"            # C6H6O (~94.0419)
    smi_r5 = "CC(=O)O"
    smi_out_good = "C1=CC(=O)CC1"    # wait check C6H6O? Use valid C5H6O or C6H6O exact-mass!
    # Pick a clean third C6H6O exact-mass outsider != r2/r3/r4 -> "CC#CC(=O)C=C" -> C6H6O!
    smi_out_good = "CC#CC(=O)C=C"
    smi_out_badppm = "c1ccc(C)cc1"   # toluene C7H8, wrong mass >> 8 ppm vs 94.0419!

    phenol_mw = float(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(smi_r2_e160)))
    assert abs(float(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(smi_out_good))) - phenol_mw) < 1e-4

    lists = {
        "m_guard": [smi_lead, smi_r2_e160, smi_r3, smi_r4, smi_r5],
        "m_rescue": [smi_lead, smi_r2_e160, smi_r3, smi_r4, smi_r5],
    }
    # For m_guard: smi_r2_e160 has slightly weaker GBDT/fp5 than smi_r4, BUT higher v80 than smi_r4 (no unanimous dissent!)
    base_df = pd.DataFrame([
        {"molecule_id": "m_guard", "smiles": smi_lead, "v1_score": 0.0, "v80_score": 0.0, "fpnet5_score": 0.0},
        {"molecule_id": "m_guard", "smiles": smi_r2_e160, "v1_score": -1.0, "v80_score": 3.0, "fpnet5_score": -1.0},
        {"molecule_id": "m_guard", "smiles": smi_r3, "v1_score": 1.0, "v80_score": 1.0, "fpnet5_score": 1.0},
        {"molecule_id": "m_guard", "smiles": smi_r4, "v1_score": 2.0, "v80_score": 0.5, "fpnet5_score": 2.0},
        {"molecule_id": "m_guard", "smiles": smi_r5, "v1_score": 1.5, "v80_score": 0.0, "fpnet5_score": 1.5},
        {"molecule_id": "m_rescue", "smiles": smi_lead, "v1_score": 0.0, "v80_score": 0.0, "fpnet5_score": 0.0},
        {"molecule_id": "m_rescue", "smiles": smi_r2_e160, "v1_score": 1.0, "v80_score": 0.5, "fpnet5_score": 0.5},
        {"molecule_id": "m_rescue", "smiles": smi_r3, "v1_score": 0.5, "v80_score": 0.3, "fpnet5_score": 0.3},
        {"molecule_id": "m_rescue", "smiles": smi_r4, "v1_score": 0.2, "v80_score": 0.2, "fpnet5_score": 0.2},
        {"molecule_id": "m_rescue", "smiles": smi_r5, "v1_score": 0.1, "v80_score": 0.1, "fpnet5_score": 0.1},
    ])
    # Outsiders for m_rescue:
    # - smi_out_good beats all base incumbents on v80 + fp5 + s2fp_nb + s2s_tta AND passes formula loss <= incumbent (0.50 <= 0.60)
    # - smi_out_badppm has even higher v80/fp5 but wrong mass (> 8 ppm) so must be blocked from upper rescue
    out_df = pd.DataFrame([
        {"molecule_id": "m_rescue", "smiles": smi_out_good, "v1_score": 5.0, "v80_score": 6.0, "fpnet5_score": 6.0, "source": "s2s_denovo"},
        {"molecule_id": "m_rescue", "smiles": smi_out_badppm, "v1_score": 9.0, "v80_score": 9.0, "fpnet5_score": 9.0, "source": "superpool_np"},
    ])
    q_df = pd.DataFrame([
        {"molecule_id": "m_guard", "precursor_mz": phenol_mw + 1.007276, "adduct": "[M+H]+", "ionization_mode": "positive", "ms2_mzs": [50.0], "ms2_normalized_intensities": [1.0]},
        {"molecule_id": "m_rescue", "precursor_mz": phenol_mw + 1.007276, "adduct": "[M+H]+", "ionization_mode": "positive", "ms2_mzs": [50.0], "ms2_normalized_intensities": [1.0]},
    ])
    e160_state = {
        "_ice_out": {"m_guard": {smi_lead: 0.0, smi_r2_e160: 2.5, smi_r3: 0.2, smi_r4: -0.5, smi_r5: -0.5}},
        "_gl_out": {},
        "_v10_out": {},
    }
    s2fp_feats = {
        ("m_rescue", smi_r2_e160): {"s2fp_nb_ll": -2.0, "s2fp_elem_scaled_loss": 0.60},
        ("m_rescue", smi_out_good): {"s2fp_nb_ll": 3.0, "s2fp_elem_scaled_loss": 0.50},
        ("m_rescue", smi_out_badppm): {"s2fp_nb_ll": 4.0, "s2fp_elem_scaled_loss": 0.10},
    }
    s2s_feats = {
        ("m_rescue", smi_r2_e160): {"s2s_tta_lse_lp06": -3.0},
        ("m_rescue", smi_out_good): {"s2s_tta_lse_lp06": -0.5},
        ("m_rescue", smi_out_badppm): {"s2s_tta_lse_lp06": -0.1},
    }
    updated, stats = psv3.rerank_post_c2_keep1(
        lists,
        base_features_df=base_df,
        outsider_features_df=out_df,
        queries_df=q_df,
        e160_state=e160_state,
        s2fp_features=s2fp_feats,
        s2s_features=s2s_feats,
        guard_ranks_2_4=True,
        upper_rescue_cap=3,
        max_outsider_ppm=8.0,
        max_elem_scaled_loss=0.35,
    )
    assert updated["m_guard"][0] == smi_lead
    assert updated["m_guard"].index(smi_r2_e160) in (1, 2, 3)  # protected in Ranks 2-4!
    assert updated["m_rescue"][0] == smi_lead
    assert updated["m_rescue"][1] == smi_out_good  # rescued directly to Rank 2!
    assert smi_out_badppm not in updated["m_rescue"][:5]  # bad-ppm blocked from upper rescue
    assert stats["upper_rescued"] >= 1


def test_v3_calibrated_rank1_swap_arm_b_gate() -> None:
    cands = [
        "COc1ccccc1",
        "Cc1ccccc1O",
        "Cc1cccc(O)c1",
        "Cc1ccc(O)cc1",
        "OCc1ccccc1",
    ]
    lists = {"m_b": list(cands)}
    base_state = {
        "_v10_out": {"m_b": {s: float(i == 1) * 2.0 for i, s in enumerate(cands)}},
        "_v9_out": {"m_b": {s: float(i == 1) * 2.0 for i, s in enumerate(cands)}},
        "_cp_out": {"m_b": {s: float(i == 1) * 2.0 for i, s in enumerate(cands)}},
        "_v11_out": {"m_b": {s: float(i == 1) * 2.0 for i, s in enumerate(cands)}},
        "_v80_fp_out": {"m_b": {cands[0]: -0.5, cands[1]: 2.0, cands[2]: 0.0, cands[3]: 0.0, cands[4]: 0.0}},
        "_ice_out": {"m_b": {s: float(i == 1) * 2.0 for i, s in enumerate(cands)}},
        "_gl_out": {"m_b": {s: float(i == 1) * 2.0 for i, s in enumerate(cands)}},
    }
    lib = {"m_b": 0.65}

    # Default enable_arm_b=False preserves exact 0.531 arm=('a',) spine
    u_off, a_off = psv3.calibrated_rank1_swap(lists, base_state, lib_max_by_mid=lib, enable_arm_b=False)
    assert a_off["swapped"] == 0
    assert u_off["m_b"][0] == cands[0]

    # Enabled arm='b' with disagreement in s2fp_nb_by_mid blocks swap
    u_dis, a_dis = psv3.calibrated_rank1_swap(
        lists, base_state, lib_max_by_mid=lib, enable_arm_b=True, cap_b=10, lib_guard_b=0.80,
        v80_by_mid={"m_b": {cands[0]: 0.0, cands[1]: 2.0}},
        fp5_by_mid={"m_b": {cands[0]: 0.0, cands[1]: 2.0}},
        s2fp_nb_by_mid={"m_b": {cands[0]: 1.0, cands[1]: -1.0}},
        s2s_tta_by_mid={"m_b": {cands[0]: -2.0, cands[1]: -0.5}},
    )
    assert a_dis["swapped"] == 0

    # Enabled arm='b' with unanimous agreement across all scorers swaps cleanly
    u_ok, a_ok = psv3.calibrated_rank1_swap(
        lists, base_state, lib_max_by_mid=lib, enable_arm_b=True, cap_b=10, lib_guard_b=0.80,
        v80_by_mid={"m_b": {cands[0]: 0.0, cands[1]: 2.0}},
        fp5_by_mid={"m_b": {cands[0]: 0.0, cands[1]: 2.0}},
        s2fp_nb_by_mid={"m_b": {cands[0]: -1.0, cands[1]: 1.0}},
        s2s_tta_by_mid={"m_b": {cands[0]: -2.0, cands[1]: -0.5}},
    )
    assert a_ok["swapped"] == 1
    assert u_ok["m_b"][0] == cands[1]


def test_generated_v3_notebook_contract(tmp_path: Path) -> None:
    assert DONOR_NB.is_file() and GUARDED_NB.is_file()
    built_tmp = build_notebook(out_path=tmp_path / "v3_check.ipynb")
    if not OUT_NB.is_file():
        build_notebook(out_path=OUT_NB)
    nb = nbformat.read(str(built_tmp), as_version=4)
    nbformat.validate(nb)

    all_sources = []
    total_src_bytes = 0
    for idx, cell in enumerate(nb.cells):
        src = cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])
        total_src_bytes += len(src.encode("utf-8"))
        if cell["cell_type"] != "code":
            continue
        if src.startswith("%%writefile "):
            ast.parse(src.split("\n", 1)[1], filename=f"v3_cell_{idx}_writefile")
        else:
            ast.parse(src, filename=f"v3_cell_{idx}")
        kind, decoded, _ = decode_cell_source(src)
        if kind != "plain":
            ast.parse(decoded, filename=f"v3_cell_{idx}_{kind}")
        all_sources.append(decoded)

    joined = "\n".join(all_sources)
    assert "private_safe_v2" not in joined
    assert "private_safe_v3" in joined
    assert "V1_WEIGHT = 0.50" in joined
    assert "OVERWRITE_NEURAL_SCORE = False" in joined
    assert "E160_W_SPEC_FC = 0.0" in joined
    assert "C2_CAP = 15" in joined
    assert "ENABLE_NPF = True" in joined
    assert "ENABLE_CONFIRMATORY_ARM_B = False" in joined
    assert "ENABLE_OPT_SPEC2SMILES = True" in joined
    assert "SPEC2SMILES_BEAM_SIZE = 12" in joined
    assert "GUARD_RANKS_2_4 = True" in joined
    assert "UPPER_RESCUE_CAP = 3" in joined
    assert "rerank_post_c2_keep1(" in joined
    assert "collect_v3_enrichments(" in joined
    assert "KEEP1 violated" in joined
    assert total_src_bytes < KAGGLE_MAX_SRC_BYTES, (
        f"Notebook source {total_src_bytes} exceeds Kaggle 1MB limit ({KAGGLE_MAX_SRC_BYTES})"
    )
