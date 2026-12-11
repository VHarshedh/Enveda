"""Pytest suite for Phase 09 Lean Dense Meta-Fusion (notebooks/09_dense_meta_fusion.ipynb)."""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
from typing import Any, Dict, List

import lightgbm as lgb
import nbformat
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks" / "09_dense_meta_fusion.ipynb"
PSV3_PATH = ROOT / "parallel" / "src" / "private_safe_v3.py"
ENRICHED_REAL_PATH = ROOT / "artifacts" / "cv_oof_features_np_fold0_enriched.parquet"

# Real valid SMILES pool for synthetic 84-col OOF testing
_SMILES_POOL = [
    "CC(=O)Oc1ccccc1C(=O)O",          # aspirin
    "COc1ccc(C=O)cc1O",               # vanillin
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",   # caffeine
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",     # ibuprofen
    "O=C(O)c1ccccc1O",                # salicylic acid
    "Oc1ccc(cc1)C(=O)O",              # 4-hydroxybenzoic acid
    "COc1cc(C=O)ccc1O",               # isovanillin
    "Cc1ccc(O)cc1",                   # p-cresol
    "Oc1ccccc1O",                     # catechol
    "O=c1cccc[nH]1",                  # 2-pyridone (tautomer test)
    "Oc1ccccn1",                      # 2-hydroxypyridine (tautomer equiv)
    "c1ccc2ccccc2c1",                 # naphthalene
    "CC(=O)Nc1ccc(O)cc1",             # acetaminophen
    "O=C(O)c1cccnc1",                 # nicotinic acid
]

_COLS_84 = [
    "molecule_id", "smiles", "ik14", "is_true",
    "v1_score", "v80_score", "ens_score", "fpnet_f0_score", "dreams_knn_score",
    "mass_err_ppm", "pop",
    "log1p_substances", "log1p_pubmed", "log1p_patents", "log1p_mesh",
    "np_coconut", "np_lotus", "np_npatlas",
    "src_natural_product", "src_metabolite_pathway", "src_chemical_vendor",
    "rules_score", "in_v2_pool", "in_superpool", "is_enveda180_only",
    "is_np_verified", "ingest_lib", "cand_source",
    "in_split3_train", "s2s_nll", "s2s_logprob_sum", "s2s_score",
    "s2s_rank_in_q", "s2s_zscore_in_q", "s2s_margin_to_best",
    "s2s_beam_hit", "s2s_beam_rr", "s2s_beam_logprob", "s2s_beam_max_tanimoto", "s2s_beam_valid_frac",
    "s2fp_cosine", "s2fp_tanimoto", "s2fp_nb_ll", "s2fp_maccs_cos", "s2fp_maccs_tan",
    "s2fp_elem_l1", "s2fp_heavy_atom_err", "s2fp_ring_count_err",
    "z_fpnet_within_formula", "z_v80_within_formula", "z_s2fp_nb_within_formula", "z_s2s_within_formula",
    "cand_in_split3_train", "s2s_tok_len", "s2s_score_lp06",
    "s2s_enc_fp_nb_ll", "s2s_enc_fp_cos", "s2s_enc_fp_tan", "s2s_enc_maccs_cos",
    "s2fp_elem_scaled_loss", "s2fp_elem_pres_l1", "s2fp_nb_rank_in_q",
    "s2fp_nb_margin_to_best", "s2fp_elem_margin_to_best", "z_s2s_lp06_within_formula",
    "n_same_formula_in_q", "n_cands_in_q",
    "s2s_tta_mean_lp06", "s2s_tta_lse_lp06", "s2s_tta_std_lp06", "s2s_tta_min_nll",
    "s2s_tta_rank_in_q", "s2s_tta_margin_to_best", "z_s2s_tta_within_formula",
    "s2s_gen_count", "s2s_gen_prob_share", "s2s_gen_max_tanimoto",
    "s2s_gen_mean_top5_tanimoto", "s2s_gen_valid_frac",
    "s2fp_tta_fp_std", "s2fp_tta_nb_ll_std",
    "s2s_enc_vs_s2fp_cos_gap", "consensus_z_s2s_s2fp_fpnet", "disagreement_std_z_within_formula",
]


@pytest.fixture(scope="session")
def nb_ns() -> Dict[str, Any]:
    assert NB_PATH.is_file(), f"Missing notebook: {NB_PATH}"
    nb = nbformat.read(str(NB_PATH), as_version=4)
    ns: Dict[str, Any] = {"__name__": "test_09_dense_ns"}
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        src = cell.source if isinstance(cell.source, str) else "".join(cell.source)
        ast.parse(src, filename=f"cell_{idx:02d}.py")
        exec(compile(src, f"cell_{idx:02d}.py", "exec"), ns)
    return ns


def test_ast_nbformat_cell_length_and_size_guard() -> None:
    nb = nbformat.read(str(NB_PATH), as_version=4)
    nbformat.validate(nb)
    total_bytes = 0
    code_cells = 0
    for idx, cell in enumerate(nb.cells):
        src = cell.source if isinstance(cell.source, str) else "".join(cell.source)
        total_bytes += len(src.encode("utf-8"))
        if cell.cell_type == "code":
            code_cells += 1
            ast.parse(src, filename=f"cell_{idx:02d}.py")
            assert len(src.splitlines()) < 60, f"Cell {idx} exceeds 59 lines"
    assert code_cells >= 10
    assert total_bytes < 1_048_576, f"Notebook source {total_bytes} exceeds 1MB limit"


def test_clean_dense_contract_and_no_killed_heuristics(nb_ns: Dict[str, Any]) -> None:
    nb_ns["validate_feature_contract"]()
    fcols = nb_ns["FEATURE_COLS"]
    assert len(fcols) == 45
    assert {"s2s_tta_lse_lp06", "s2s_enc_fp_nb_ll", "s2fp_nb_ll",
            "z_s2s_tta_within_formula", "z_s2fp_nb_within_formula"}.issubset(set(fcols))
    for c in fcols:
        assert not c.startswith("s2s_gen_")
        assert not c.startswith("s2s_beam_")
        assert c not in {"in_split3_train", "cand_in_split3_train", "s2fp_elem_l1",
                         "s2fp_elem_scaled_loss", "s2fp_elem_pres_l1",
                         "s2fp_heavy_atom_err", "s2fp_ring_count_err"}
    raw_text = NB_PATH.read_text(encoding="utf-8")
    for banned in ("tanimoto_matrix", "Expected-MRR", "0.5 * (p2", "MurckoScaffold", "packbits", "elem_pres_l1 >"):
        assert banned not in raw_text, f"Found banned heuristic marker {banned!r} in notebook"


def test_v3_serving_parity_against_private_safe_v3(nb_ns: Dict[str, Any]) -> None:
    assert PSV3_PATH.is_file()
    spec = importlib.util.spec_from_file_location("_psv3_ref", str(PSV3_PATH))
    assert spec is not None and spec.loader is not None
    psv3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(psv3)

    rng = np.random.default_rng(7)
    for arr in (
        rng.normal(0.0, 3.0, size=18),
        np.array([1.0, np.nan, 4.0, -2.0, np.nan, 0.5]),
        np.array([3.0, 3.0, 3.0]),
        np.array([np.nan, np.nan]),
    ):
        z0, g0, p0 = nb_ns["within_stats_v3"](arr)
        z1, g1, p1 = psv3._within_stats_v2(arr)
        assert np.allclose(z0, z1, atol=1e-12)
        assert np.allclose(g0, g1, atol=1e-12)
        assert np.allclose(p0, p1, atol=1e-12)


def test_canon_ik14_dedup_and_keep1_invariant(nb_ns: Dict[str, Any]) -> None:
    ek = nb_ns["load_evalkit_module"](str(ROOT / "src" / "evalkit.py"))
    # Two tautomer forms of 2-pyridone -> identical canon_ik14, deduplicated to 1 slot
    df = pd.DataFrame({
        "molecule_id": ["q1", "q1", "q1"],
        "smiles": ["O=c1cccc[nH]1", "Oc1ccccn1", "CC(=O)Oc1ccccc1C(=O)O"],
        "is_true": [0, 0, 1],
        "ingest_lib": ["gnps", "gnps", "gnps"],
        "is_np_verified": [1, 1, 1],
        "cand_in_split3_train": [0, 0, 0],
    })
    cmap = nb_ns["compute_canon_map"](df["smiles"].unique(), ek, str(ROOT / "src" / "evalkit.py"), n_jobs=1)
    assert cmap["O=c1cccc[nH]1"] == cmap["Oc1ccccn1"]
    qi = nb_ns["QueryIndex"](df, cmap)
    # Scores put both tautomer forms above aspirin, so after canon_ik14 dedup aspirin is Rank 2 (MRR=0.5)
    sc = np.array([10.0, 9.0, 1.0])
    mrr, t1, _, _ = nb_ns["eval_mrr25_scores"](qi, sc)
    assert abs(mrr[0] - 0.5) < 1e-12 and t1[0] == 0.0

    # KEEP1 keeps Rank 1 fixed to O=c1cccc[nH]1 even if meta gives aspirin highest score
    k1_ref = np.array([10.0, 1.0, 2.0])
    meta_sc = np.array([0.0, 0.0, 100.0])
    mrr_k, t1_k, _, _ = nb_ns["eval_mrr25_scores"](qi, meta_sc, keep1_scores=k1_ref)
    assert t1_k[0] == 0.0 and abs(mrr_k[0] - 0.5) < 1e-12


def _make_synthetic_84col_oof(seed: int = 123, poison_sparse: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, Any]] = []
    libs = ["gnps"] * 12 + ["pluskal_ms2"] * 12 + ["mona"] * 12
    # Generate 48 distinct valid SMILES so libraries have disjoint truth molecules
    # (except q_idx=12 shares q_idx=0's true SMILES to verify LOLO molecule-disjointness).
    distinct_true = [f"{'C' * (i + 1)}c1ccc(O)cc1C(=O)O" for i in range(48)]
    distinct_true[12] = distinct_true[0]
    # 36 clean queries (in_split3_train=0) + 12 leaked queries (in_split3_train=1)
    for q_idx in range(48):
        in_split3 = 1 if q_idx >= 36 else 0
        lib = libs[q_idx] if in_split3 == 0 else "gnps"
        mid = f"Q_{q_idx:03d}"
        true_pos = q_idx % 8
        cand_smis = list(_SMILES_POOL[:10])
        cand_smis[true_pos] = distinct_true[q_idx]
        for ci, smi in enumerate(cand_smis):
            is_t = 1 if ci == true_pos else 0
            sig = 2.0 * is_t if in_split3 == 0 else -5.0 * is_t
            row: Dict[str, Any] = {c: 0.0 for c in _COLS_84}
            row.update({
                "molecule_id": mid,
                "smiles": smi,
                "ik14": f"IK{ci:012d}",
                "is_true": is_t,
                "v1_score": float(sig * 0.5 + rng.normal(0, 1.0)),
                "v80_score": float(sig * 0.6 + rng.normal(0, 1.0)),
                "ens_score": float(sig * 0.3 + rng.normal(0, 1.0)),
                "fpnet_f0_score": float(sig * 0.8 + rng.normal(0, 1.0)),
                "dreams_knn_score": float(0.75 * is_t if rng.random() < 0.25 else rng.uniform(0.0, 0.3)),
                "mass_err_ppm": float(rng.uniform(0.1, 8.0)),
                "pop": float(rng.uniform(0.0, 5.0)),
                "log1p_substances": float(rng.uniform(0.0, 3.0)),
                "log1p_pubmed": float(rng.uniform(0.0, 3.0)),
                "log1p_patents": float(rng.uniform(0.0, 3.0)),
                "log1p_mesh": float(rng.uniform(0.0, 3.0)),
                "np_coconut": int(is_t and rng.random() < 0.5),
                "np_lotus": int(rng.random() < 0.2),
                "np_npatlas": 0,
                "src_natural_product": 1.0,
                "src_metabolite_pathway": 0.0,
                "src_chemical_vendor": 0.0,
                "rules_score": float(0.2 * is_t),
                "in_v2_pool": 1,
                "in_superpool": 1,
                "is_enveda180_only": 0,
                "is_np_verified": 1 if (q_idx % 2 == 0) else 0,
                "ingest_lib": lib,
                "cand_source": "v2_pool",
                "in_split3_train": in_split3,
                "cand_in_split3_train": 1 if (not is_t and ci % 4 == 0) else 0,
                "s2s_tta_lse_lp06": float(-4.0 + sig * 1.1 + rng.normal(0, 0.8)),
                "s2s_enc_fp_nb_ll": float(-0.07 + 0.02 * sig + rng.normal(0, 0.02)),
                "s2fp_nb_ll": float(-0.06 + 0.02 * sig + rng.normal(0, 0.02)),
                "z_s2s_tta_within_formula": float(sig + rng.normal(0, 0.7)),
                "z_s2fp_nb_within_formula": float(0.7 * sig + rng.normal(0, 0.7)),
                "s2s_gen_count": float(999.0 * is_t if poison_sparse else 0.0),
                "s2s_gen_max_tanimoto": float(1.0 * is_t if poison_sparse else 0.2),
                "s2s_beam_hit": float(1.0 * is_t if poison_sparse else 0.0),
                "s2fp_elem_scaled_loss": float(9.0 * (1 - is_t) if poison_sparse else 0.1),
            })
            rows.append(row)
    df = pd.DataFrame(rows, columns=_COLS_84)
    return df


def test_synthetic_84col_end_to_end_and_poison_invariance(nb_ns: Dict[str, Any], tmp_path: Path) -> None:
    p_clean = tmp_path / "syn_clean.parquet"
    p_poison = tmp_path / "syn_poison.parquet"
    _make_synthetic_84col_oof(seed=123, poison_sparse=False).to_parquet(p_clean, index=False)
    _make_synthetic_84col_oof(seed=123, poison_sparse=True).to_parquet(p_poison, index=False)

    ek_path = str(ROOT / "src" / "evalkit.py")
    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"

    base_cfg = dict(
        nb_ns["CFG"],
        SMOKE_TEST=False,
        n_bootstrap=100,
        min_lib_n=10,
        n_jobs=1,
        pos_alpha_grid=[0.0, 0.40, 0.55],
        meta_w_grid=[0.50, 0.85],
    )
    rep_a = nb_ns["run_phase09_pipeline"](
        cfg=dict(base_cfg, output_dir=str(out_a)),
        assets={"oof_parquet": str(p_clean), "evalkit_py": ek_path},
    )
    rep_b = nb_ns["run_phase09_pipeline"](
        cfg=dict(base_cfg, output_dir=str(out_b)),
        assets={"oof_parquet": str(p_poison), "evalkit_py": ek_path},
    )

    assert rep_a["data_audit"]["total_oof_queries"] == 48
    assert rep_a["data_audit"]["clean_queries"] == 36

    # Poisoning s2s_gen_*, s2s_beam_*, s2fp_elem_* must produce IDENTICAL outputs
    bnd_a = json.loads((out_a / "phase09_dense_bundle.json").read_text(encoding="utf-8"))
    bnd_b = json.loads((out_b / "phase09_dense_bundle.json").read_text(encoding="utf-8"))
    assert bnd_a["plackett_luce_weights"] == bnd_b["plackett_luce_weights"]
    assert bnd_a["blend_weights"] == bnd_b["blend_weights"]
    assert "safe_position_blend" in bnd_a["blend_weights"]
    assert "pos_alpha" in bnd_a["blend_weights"]["safe_position_blend"]
    assert "meta_w" in bnd_a["blend_weights"]["safe_position_blend"]
    assert set(bnd_a["v3_serving_map"].keys()) == set(nb_ns["FEATURE_COLS"])

    # Verify Strong-Anchor KEEP1 preserves Rank 1 identically (0 wins, 0 losses)
    k1_sa = rep_a["strong_anchor_keep1"]["blend_logit_avg"]["overall"]
    assert k1_sa["r1_wlt"].startswith("0/0/")

    # Verify exported LightGBM boosters reload cleanly
    assert (out_a / "phase09_dense_report.json").is_file()
    assert len(bnd_a["lgb_cls_boosters"]) == 3
    assert len(bnd_a["lgb_rank_boosters"]) == 3
    for entry in bnd_a["lgb_cls_boosters"] + bnd_a["lgb_rank_boosters"]:
        b = lgb.Booster(model_file=str(out_a / entry["file"]))
        assert b.num_feature() == len(nb_ns["FEATURE_COLS"])


def test_real_oof_smoke_if_present(nb_ns: Dict[str, Any], tmp_path: Path) -> None:
    if not ENRICHED_REAL_PATH.is_file():
        pytest.skip("Real enriched OOF parquet not present")
    out_dir = tmp_path / "real_smoke"
    cfg = dict(
        nb_ns["CFG"],
        SMOKE_TEST=True,
        max_smoke_queries=150,
        n_bootstrap=100,
        min_lib_n=10,
        n_jobs=2,
        output_dir=str(out_dir),
        pos_alpha_grid=[0.0, 0.55],
        meta_w_grid=[0.50, 0.85],
    )
    rep = nb_ns["run_phase09_pipeline"](
        cfg=cfg,
        assets={"oof_parquet": str(ENRICHED_REAL_PATH), "evalkit_py": str(ROOT / "src" / "evalkit.py")},
    )
    assert rep["data_audit"]["clean_queries"] == 150
    assert (out_dir / "phase09_dense_bundle.json").is_file()
    assert (out_dir / "phase09_dense_report.json").is_file()
