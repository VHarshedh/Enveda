#!/usr/bin/env python3
"""
Export clean Stage A 3-family meta-reranking bundle (artifacts/stage_a_bundle/):
  - idea2_cls (LOLO LGBMClassifier boosters)
  - idea2_rnk (LOLO LGBMRanker lambdarank boosters)
  - idea3_pl_mlp (LOLO pure-NumPy Plackett-Luce + Top-1 Margin Residual MLP JSON weights)
  - stage_a_bundle.json & stage_a_report.json

Hard invariants:
  - Strictly trained on in_split3_train == 0 with molecule-disjoint (canon_ik14) LOLO CV.
  - Explicitly forbids dreams_knn_score / dreams_knn_score_z (eliminates OOF self-exclusion inversion).
  - Explicitly excludes OOF-only columns (ens_score, is_enveda180_only, s2s_gen_*, s2s_beam_*, split3 leaks)
    and uses scale-invariant qz/qgap/qpct/fz/fgap/fpct for v1/v80/fpnet so fold0 OOF matches 5-fold Kaggle serving.
  - MLP blend weight strictly capped at <= 0.40 inside the 3-family blend.
  - Total exported artifact directory stays < 5 MB for lightweight Kaggle Dataset attachment.
"""
from __future__ import annotations

import json
import math
import multiprocessing
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scratch"))
import verify_novel_ideas as vni  # noqa: E402

OUT_DIR = ROOT / "artifacts" / "stage_a_bundle"
FML_CACHE_PATH = Path("/tmp/casmi26_audit_formula_cache.pkl")
TEST_RESULTS_JSON = ROOT / "scratch" / "test_discovered_ideas_results.json"

SEED = 42
N_BOOT = 1000
N_JOBS = 4
MAX_BUNDLE_BYTES = 5 * 1024 * 1024
MLP_MAX_WEIGHT = 0.40

FORBIDDEN_COLS = frozenset({
    "dreams_knn_score",
    "dreams_knn_score_z",
    "ens_score",
    "is_enveda180_only",
    "in_split3_train",
    "cand_in_split3_train",
    "is_np_verified",
    "is_true",
    "molecule_id",
    "smiles",
    "ik14",
    "ingest_lib",
    "cand_source",
})
FORBIDDEN_PREFIXES = ("s2s_beam_", "s2s_gen_")

# Exact list of candidate-level features computable 1-to-1 identically in OOF and private_safe_v4
STAGE_A_FEATURE_COLS: Tuple[str, ...] = (
    # Raw calibrated base & prior channels (exact parity with test_discovered_ideas.py)
    "v1_score",
    "v80_score",
    "fpnet5_score",
    "abs_ppm",
    "mass_err_ppm_sq",
    "pop",
    "log1p_substances",
    "log1p_pubmed",
    "log1p_patents",
    "log1p_mesh",
    "np_coconut",
    "np_lotus",
    "np_npatlas",
    "has_np",
    "src_natural_product",
    "src_metabolite_pathway",
    "src_chemical_vendor",
    "rules_score",
    "in_v2_pool",
    "in_superpool",
    "n_cands_in_q",
    "n_same_formula_in_q",
    # Enriched dense Stage 07 Spec2Smiles channels (raw model scale from exact same ckpt)
    "s2s_tta_lse_lp06",
    "s2s_tta_mean_lp06",
    "s2s_tta_std_lp06",
    "s2s_tta_min_nll",
    "s2s_score_lp06",
    "s2s_tok_len",
    "s2s_enc_fp_nb_ll",
    "s2s_enc_fp_cos",
    "s2s_enc_fp_tan",
    "s2s_enc_maccs_cos",
    "s2s_is_missing",
    # Enriched dense Stage 05b Spec2FP channels (raw model scale from exact same ckpt)
    "s2fp_nb_ll",
    "s2fp_cosine",
    "s2fp_tanimoto",
    "s2fp_maccs_cos",
    "s2fp_maccs_tan",
    "s2fp_elem_l1",
    "s2fp_elem_scaled_loss",
    "s2fp_elem_pres_l1",
    "s2fp_heavy_atom_err",
    "s2fp_ring_count_err",
    "s2fp_tta_fp_std",
    "s2fp_tta_nb_ll_std",
    # Cross-model interactions & gaps
    "v80_fp_min",
    "v80_fp_diff",
    "s2s_enc_vs_s2fp_cos_gap",
    "consensus_z_s2s_s2fp_fpnet",
    "disagreement_std_z_within_formula",
    # Within-query stats: z, gap-to-best, pct (9 score channels + pop + mesh)
    "v1_score_qz", "v1_score_qgap", "v1_score_qpct",
    "v80_score_qz", "v80_score_qgap", "v80_score_qpct",
    "fpnet5_score_qz", "fpnet5_score_qgap", "fpnet5_score_qpct",
    "ens_qz",
    "s2s_tta_lse_lp06_qz", "s2s_tta_lse_lp06_qgap", "s2s_tta_lse_lp06_qpct",
    "s2s_tta_mean_lp06_qz", "s2s_tta_mean_lp06_qgap", "s2s_tta_mean_lp06_qpct",
    "s2s_enc_fp_nb_ll_qz", "s2s_enc_fp_nb_ll_qgap", "s2s_enc_fp_nb_ll_qpct",
    "s2s_enc_fp_cos_qz", "s2s_enc_fp_cos_qgap", "s2s_enc_fp_cos_qpct",
    "s2fp_nb_ll_qz", "s2fp_nb_ll_qgap", "s2fp_nb_ll_qpct",
    "s2fp_cosine_qz", "s2fp_cosine_qgap", "s2fp_cosine_qpct",
    "pop_qz",
    "log1p_mesh_qz",
    # Within-formula isomer discrimination (RDKit CalcMolFormula grouping)
    "v1_score_fz", "v1_score_fgap", "v1_score_fpct",
    "v80_score_fz", "v80_score_fgap", "v80_score_fpct",
    "fpnet5_score_fz", "fpnet5_score_fgap", "fpnet5_score_fpct",
    "ens_fz",
    "s2fp_nb_ll_fz", "s2fp_nb_ll_fgap", "s2fp_nb_ll_fpct",
    "s2s_tta_lse_lp06_fz", "s2s_tta_lse_lp06_fgap", "s2s_tta_lse_lp06_fpct",
    "s2s_enc_fp_nb_ll_fz", "s2s_enc_fp_nb_ll_fgap", "s2s_enc_fp_nb_ll_fpct",
    "neg_absppm_fz",
    # Robust cross-scorer consensus & popularity de-biasing
    "spec_fz_min",
    "spec_fz_med",
    "spec_fz_max",
    "spec_fz_std",
    "spec_fz_trimmed",
    "spec_fz_votes_top",
    "spec_qz_med",
    "spec_qz_min",
    "spec_qz_trimmed",
    "s2_avg_fz",
    "fpnet_vs_s2_fz_diff",
    "pop_fz",
    "pub_fz",
    "spec_minus_pop_fz",
    "spec_minus_pub_fz",
    "np_x_spec",
    "nonvendor_x_spec",
)


def validate_feature_contract(cols: Sequence[str] = STAGE_A_FEATURE_COLS) -> None:
    seen = set()
    for c in cols:
        if c in FORBIDDEN_COLS or any(c.startswith(p) for p in FORBIDDEN_PREFIXES):
            raise AssertionError(f"Forbidden feature column in Stage A bundle: {c}")
        if c in seen:
            raise AssertionError(f"Duplicate feature column: {c}")
        seen.add(c)


def _worker_formula(smis: List[str]) -> List[Tuple[str, str]]:
    RDLogger.DisableLog("rdApp.*")
    out: List[Tuple[str, str]] = []
    for s in smis:
        m = Chem.MolFromSmiles(s) if s else None
        out.append((s, rdMolDescriptors.CalcMolFormula(m) if m is not None else ""))
    return out


def build_formula_cache(u_smiles: Sequence[str], n_workers: int = 8) -> Dict[str, str]:
    smis = [str(s) for s in u_smiles]
    if FML_CACHE_PATH.is_file():
        try:
            with open(FML_CACHE_PATH, "rb") as f:
                m = pickle.load(f)
            if len(m) >= len(smis) and all(s in m for s in smis[:200]):
                return m
        except Exception:
            pass
    chunk_sz = max(1, (len(smis) + n_workers - 1) // (n_workers * 4))
    chunks = [smis[i : i + chunk_sz] for i in range(0, len(smis), chunk_sz)]
    ctx = multiprocessing.get_context("spawn")
    res_map: Dict[str, str] = {}
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        for ch in ex.map(_worker_formula, chunks):
            for s, fm in ch:
                res_map[s] = fm
    try:
        with open(FML_CACHE_PATH, "wb") as f:
            pickle.dump(res_map, f)
    except Exception:
        pass
    return res_map


def within_group_stats_vec(
    values: np.ndarray,
    group_bounds: Sequence[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Deterministic (z_clipped [-5, 5], gap_to_max [-8, 0], pct_rank [0, 1]) within arbitrary groups.
    Identical semantics for OOF export and private_safe_v4 serving.
    """
    n = len(values)
    z_out = np.zeros(n, dtype=np.float64)
    gap_out = np.zeros(n, dtype=np.float64)
    pct_out = np.full(n, 0.5, dtype=np.float64)
    for idxs in group_bounds:
        if len(idxs) < 2:
            continue
        v = values[idxs]
        ok = np.isfinite(v)
        if ok.sum() < 2:
            continue
        vo = v[ok]
        mu = float(np.mean(vo))
        sd = max(float(np.std(vo)), 1e-6)
        mx = float(np.max(vo))
        z_out[idxs[ok]] = np.clip((vo - mu) / sd, -5.0, 5.0)
        gap_out[idxs[ok]] = np.clip((vo - mx) / sd, -8.0, 0.0)
        order = np.argsort(vo, kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(len(vo), dtype=np.float64) / max(1, len(vo) - 1)
        pct_out[idxs[ok]] = ranks
    return z_out, gap_out, pct_out


def build_stage_a_features_from_frame(
    df: pd.DataFrame,
    slices: Sequence[Tuple[int, int]],
    formulas: np.ndarray,
) -> np.ndarray:
    """
    Compute the exact STAGE_A_FEATURE_COLS matrix from raw candidate columns + RDKit formulas.
    Works identically on OOF parquet (`fpnet_f0_score`/`mass_err_ppm`) and serving frames (`fpnet5_score`/`abs_ppm`).
    """
    validate_feature_contract(STAGE_A_FEATURE_COLS)
    n = len(df)
    q_bounds = [np.arange(a, b, dtype=np.int64) for a, b in slices]
    qf_bounds: List[np.ndarray] = []
    n_cands_q = np.zeros(n, dtype=np.float64)
    n_same_f_q = np.ones(n, dtype=np.float64)
    for a, b in slices:
        n_cands_q[a:b] = float(b - a)
        fm_sub = formulas[a:b]
        uniq, inv = np.unique(fm_sub, return_inverse=True)
        for u_i, fm_str in enumerate(uniq):
            idxs = a + np.flatnonzero(inv == u_i)
            qf_bounds.append(idxs)
            if fm_str:
                n_same_f_q[idxs] = float(len(idxs))

    def _col(*names: str, default: float = math.nan) -> np.ndarray:
        for nm in names:
            if nm in df.columns:
                return pd.to_numeric(df[nm], errors="coerce").to_numpy(dtype=np.float64)
        return np.full(n, default, dtype=np.float64)

    raw_v1 = _col("v1_score")
    raw_v80 = _col("v80_score", "neural_score")
    raw_fp5 = _col("fpnet5_score", "fpnet_f0_score")
    abs_ppm = np.abs(np.where(np.isfinite(_col("abs_ppm", "mass_err_ppm")), _col("abs_ppm", "mass_err_ppm"), 10.0))
    mass_err_ppm_sq = np.clip(abs_ppm, 0.0, 20.0) ** 2

    pop = np.nan_to_num(_col("pop", default=0.0), nan=0.0)
    log1p_substances = np.nan_to_num(_col("log1p_substances", default=0.0), nan=0.0)
    log1p_pubmed = np.nan_to_num(_col("log1p_pubmed", default=0.0), nan=0.0)
    log1p_patents = np.nan_to_num(_col("log1p_patents", default=0.0), nan=0.0)
    log1p_mesh = np.nan_to_num(_col("log1p_mesh", default=0.0), nan=0.0)
    np_coconut = np.nan_to_num(_col("np_coconut", default=0.0), nan=0.0)
    np_lotus = np.nan_to_num(_col("np_lotus", default=0.0), nan=0.0)
    np_npatlas = np.nan_to_num(_col("np_npatlas", default=0.0), nan=0.0)
    src_natural_product = np.nan_to_num(_col("src_natural_product", default=0.0), nan=0.0)
    src_metabolite_pathway = np.nan_to_num(_col("src_metabolite_pathway", default=0.0), nan=0.0)
    src_chemical_vendor = np.nan_to_num(_col("src_chemical_vendor", default=0.0), nan=0.0)
    has_np = (
        (np_coconut > 0) | (np_lotus > 0) | (np_npatlas > 0) | (src_natural_product > 0)
    ).astype(np.float64)
    rules_score = np.nan_to_num(_col("rules_score", default=0.0), nan=0.0)
    in_v2_pool = np.nan_to_num(_col("in_v2_pool", default=0.0), nan=0.0)
    in_superpool = np.nan_to_num(_col("in_superpool", default=0.0), nan=0.0)

    s2s_tta_lse_lp06 = _col("s2s_tta_lse_lp06")
    s2s_tta_mean_lp06 = _col("s2s_tta_mean_lp06")
    s2s_tta_std_lp06 = _col("s2s_tta_std_lp06")
    s2s_tta_min_nll = _col("s2s_tta_min_nll")
    s2s_score_lp06 = _col("s2s_score_lp06")
    s2s_tok_len = _col("s2s_tok_len")
    s2s_enc_fp_nb_ll = _col("s2s_enc_fp_nb_ll")
    s2s_enc_fp_cos = _col("s2s_enc_fp_cos")
    s2s_enc_fp_tan = _col("s2s_enc_fp_tan")
    s2s_enc_maccs_cos = _col("s2s_enc_maccs_cos")
    s2s_is_missing = (~np.isfinite(s2s_tta_lse_lp06)).astype(np.float64)

    s2fp_nb_ll = _col("s2fp_nb_ll")
    s2fp_cosine = _col("s2fp_cosine")
    s2fp_tanimoto = _col("s2fp_tanimoto")
    s2fp_maccs_cos = _col("s2fp_maccs_cos")
    s2fp_maccs_tan = _col("s2fp_maccs_tan")
    s2fp_elem_l1 = _col("s2fp_elem_l1")
    s2fp_elem_scaled_loss = _col("s2fp_elem_scaled_loss")
    s2fp_elem_pres_l1 = _col("s2fp_elem_pres_l1")
    s2fp_heavy_atom_err = _col("s2fp_heavy_atom_err")
    s2fp_ring_count_err = _col("s2fp_ring_count_err")
    s2fp_tta_fp_std = _col("s2fp_tta_fp_std")
    s2fp_tta_nb_ll_std = _col("s2fp_tta_nb_ll_std")

    feat_map: Dict[str, np.ndarray] = {
        "v1_score": raw_v1,
        "v80_score": raw_v80,
        "fpnet5_score": raw_fp5,
        "abs_ppm": abs_ppm,
        "mass_err_ppm_sq": mass_err_ppm_sq,
        "pop": pop,
        "log1p_substances": log1p_substances,
        "log1p_pubmed": log1p_pubmed,
        "log1p_patents": log1p_patents,
        "log1p_mesh": log1p_mesh,
        "np_coconut": np_coconut,
        "np_lotus": np_lotus,
        "np_npatlas": np_npatlas,
        "has_np": has_np,
        "src_natural_product": src_natural_product,
        "src_metabolite_pathway": src_metabolite_pathway,
        "src_chemical_vendor": src_chemical_vendor,
        "rules_score": rules_score,
        "in_v2_pool": in_v2_pool,
        "in_superpool": in_superpool,
        "n_cands_in_q": n_cands_q,
        "n_same_formula_in_q": n_same_f_q,
        "s2s_tta_lse_lp06": s2s_tta_lse_lp06,
        "s2s_tta_mean_lp06": s2s_tta_mean_lp06,
        "s2s_tta_std_lp06": s2s_tta_std_lp06,
        "s2s_tta_min_nll": s2s_tta_min_nll,
        "s2s_score_lp06": s2s_score_lp06,
        "s2s_tok_len": s2s_tok_len,
        "s2s_enc_fp_nb_ll": s2s_enc_fp_nb_ll,
        "s2s_enc_fp_cos": s2s_enc_fp_cos,
        "s2s_enc_fp_tan": s2s_enc_fp_tan,
        "s2s_enc_maccs_cos": s2s_enc_maccs_cos,
        "s2s_is_missing": s2s_is_missing,
        "s2fp_nb_ll": s2fp_nb_ll,
        "s2fp_cosine": s2fp_cosine,
        "s2fp_tanimoto": s2fp_tanimoto,
        "s2fp_maccs_cos": s2fp_maccs_cos,
        "s2fp_maccs_tan": s2fp_maccs_tan,
        "s2fp_elem_l1": s2fp_elem_l1,
        "s2fp_elem_scaled_loss": s2fp_elem_scaled_loss,
        "s2fp_elem_pres_l1": s2fp_elem_pres_l1,
        "s2fp_heavy_atom_err": s2fp_heavy_atom_err,
        "s2fp_ring_count_err": s2fp_ring_count_err,
        "s2fp_tta_fp_std": s2fp_tta_fp_std,
        "s2fp_tta_nb_ll_std": s2fp_tta_nb_ll_std,
        "s2s_enc_vs_s2fp_cos_gap": s2s_enc_fp_cos - s2fp_cosine,
    }

    q_sources = {
        "v1_score": raw_v1,
        "v80_score": raw_v80,
        "fpnet5_score": raw_fp5,
        "s2s_tta_lse_lp06": s2s_tta_lse_lp06,
        "s2s_tta_mean_lp06": s2s_tta_mean_lp06,
        "s2s_enc_fp_nb_ll": s2s_enc_fp_nb_ll,
        "s2s_enc_fp_cos": s2s_enc_fp_cos,
        "s2fp_nb_ll": s2fp_nb_ll,
        "s2fp_cosine": s2fp_cosine,
    }
    for k, arr in q_sources.items():
        z, g, p = within_group_stats_vec(arr, q_bounds)
        feat_map[f"{k}_qz"] = z
        feat_map[f"{k}_qgap"] = g
        feat_map[f"{k}_qpct"] = p

    pop_qz, _, _ = within_group_stats_vec(pop, q_bounds)
    mesh_qz, _, _ = within_group_stats_vec(log1p_mesh, q_bounds)
    feat_map["pop_qz"] = pop_qz
    feat_map["log1p_mesh_qz"] = mesh_qz
    feat_map["ens_qz"] = 0.5 * (feat_map["v1_score_qz"] + feat_map["v80_score_qz"])
    feat_map["v80_fp_min"] = np.minimum(feat_map["v80_score_qz"], feat_map["fpnet5_score_qz"])
    feat_map["v80_fp_diff"] = np.clip(feat_map["fpnet5_score_qz"] - feat_map["v80_score_qz"], -5.0, 5.0)

    f_sources = (
        ("v1_score", raw_v1),
        ("v80_score", raw_v80),
        ("fpnet5_score", raw_fp5),
        ("s2fp_nb_ll", s2fp_nb_ll),
        ("s2s_tta_lse_lp06", s2s_tta_lse_lp06),
        ("s2s_enc_fp_nb_ll", s2s_enc_fp_nb_ll),
    )
    fz_list: List[np.ndarray] = []
    fgap_list: List[np.ndarray] = []
    for k, arr in f_sources:
        fz, fgap, fpct = within_group_stats_vec(arr, qf_bounds)
        feat_map[f"{k}_fz"] = fz
        feat_map[f"{k}_fgap"] = fgap
        feat_map[f"{k}_fpct"] = fpct
        fz_list.append(fz)
        fgap_list.append(fgap)

    feat_map["ens_fz"] = 0.5 * (feat_map["v1_score_fz"] + feat_map["v80_score_fz"])

    neg_absppm_fz, _, _ = within_group_stats_vec(-abs_ppm, qf_bounds)
    feat_map["neg_absppm_fz"] = neg_absppm_fz

    # 4-channel consensus & disagreement (s2s_tta, s2fp_nb, fpnet5, v80)
    z4 = np.column_stack([fz_list[4], fz_list[3], fz_list[2], fz_list[1]])
    feat_map["consensus_z_s2s_s2fp_fpnet"] = np.mean(z4, axis=1)
    feat_map["disagreement_std_z_within_formula"] = np.std(z4, axis=1)

    # 6-channel robust consensus within formula & query
    fz_mat = np.column_stack(fz_list)
    fgap_mat = np.column_stack(fgap_list)
    qz_mat = np.column_stack([
        feat_map["v1_score_qz"], feat_map["v80_score_qz"], feat_map["fpnet5_score_qz"],
        feat_map["s2fp_nb_ll_qz"], feat_map["s2s_tta_lse_lp06_qz"], feat_map["s2s_enc_fp_nb_ll_qz"],
    ])
    feat_map["spec_fz_min"] = np.min(fz_mat, axis=1)
    feat_map["spec_fz_med"] = np.median(fz_mat, axis=1)
    feat_map["spec_fz_max"] = np.max(fz_mat, axis=1)
    feat_map["spec_fz_std"] = np.std(fz_mat, axis=1)
    feat_map["spec_fz_trimmed"] = np.mean(np.sort(fz_mat, axis=1)[:, 1:-1], axis=1)
    feat_map["spec_fz_votes_top"] = np.mean(fgap_mat >= -0.35, axis=1)
    feat_map["spec_qz_med"] = np.median(qz_mat, axis=1)
    feat_map["spec_qz_min"] = np.min(qz_mat, axis=1)
    feat_map["spec_qz_trimmed"] = np.mean(np.sort(qz_mat, axis=1)[:, 1:-1], axis=1)
    feat_map["s2_avg_fz"] = (fz_list[3] + fz_list[4] + fz_list[5]) / 3.0
    feat_map["fpnet_vs_s2_fz_diff"] = np.clip(fz_list[2] - feat_map["s2_avg_fz"], -5.0, 5.0)

    pop_fz, _, _ = within_group_stats_vec(pop, qf_bounds)
    pub_fz, _, _ = within_group_stats_vec(log1p_pubmed, qf_bounds)
    feat_map["pop_fz"] = pop_fz
    feat_map["pub_fz"] = pub_fz
    feat_map["spec_minus_pop_fz"] = feat_map["spec_fz_trimmed"] - 0.30 * pop_fz
    feat_map["spec_minus_pub_fz"] = feat_map["spec_fz_trimmed"] - 0.25 * pub_fz
    feat_map["np_x_spec"] = has_np * feat_map["spec_fz_med"]
    feat_map["nonvendor_x_spec"] = (1.0 - src_chemical_vendor) * feat_map["spec_fz_med"]

    return np.column_stack([feat_map[c] for c in STAGE_A_FEATURE_COLS]).astype(np.float32)


def train_lolo_lgbm_models(
    qi: vni.QueryIndex,
    folds: List[Tuple[str, np.ndarray, np.ndarray]],
    X: np.ndarray,
    objective: str,
    n_estimators: int = 240,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    oof = np.full(len(qi.df), np.nan, dtype=np.float64)
    y = qi.is_true_canon.astype(np.int32)
    models: List[Dict[str, Any]] = []
    for fi, (lib, tr_q, te_q) in enumerate(folds):
        if len(te_q) == 0:
            continue
        tr_rows, _ = vni._rows_for_queries(qi, tr_q)
        te_rows, _ = vni._rows_for_queries(qi, te_q)
        if objective == "lambdarank":
            kq = np.array([q for q in tr_q if y[qi.slices[q][0] : qi.slices[q][1]].sum() > 0], dtype=np.int64)
            tr_k, gr_k = vni._rows_for_queries(qi, kq)
            m = lgb.LGBMRanker(
                objective="lambdarank", metric="ndcg", ndcg_eval_at=[1, 5, 25],
                n_estimators=n_estimators, learning_rate=0.04, num_leaves=31, min_child_samples=40,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
                reg_alpha=1.0, reg_lambda=5.0, random_state=SEED + fi, n_jobs=N_JOBS, verbose=-1,
            )
            m.fit(X[tr_k], y[tr_k], group=gr_k)
            oof[te_rows] = m.predict(X[te_rows])
        else:
            m = lgb.LGBMClassifier(
                n_estimators=n_estimators, learning_rate=0.04, num_leaves=31, min_child_samples=40,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
                reg_alpha=1.0, reg_lambda=5.0, random_state=SEED + fi, n_jobs=N_JOBS, verbose=-1,
            )
            m.fit(X[tr_rows], y[tr_rows])
            probs = np.clip(m.predict_proba(X[te_rows])[:, 1], 1e-6, 1.0 - 1e-6)
            oof[te_rows] = np.log(probs) - np.log1p(-probs)
        models.append({"fold": fi, "lib": str(lib), "booster": m.booster_})
    return oof, models


def train_lolo_pl_mlp_models(
    qi: vni.QueryIndex,
    folds: List[Tuple[str, np.ndarray, np.ndarray]],
    X: np.ndarray,
    hidden: int = 48,
    epochs: int = 24,
    lr: float = 8e-3,
    weight_decay: float = 1e-2,
    pairwise_w: float = 0.25,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    oof = np.full(len(qi.df), np.nan, dtype=np.float64)
    y_all = qi.is_true_canon.astype(np.float64)
    d = X.shape[1]
    mlp_weights: List[Dict[str, Any]] = []

    for fi, (lib, tr_q, te_q) in enumerate(folds):
        if len(te_q) == 0:
            continue
        rng = np.random.default_rng(SEED + fi)
        tr_rows, _ = vni._rows_for_queries(qi, tr_q)
        te_rows, _ = vni._rows_for_queries(qi, te_q)

        X_tr_raw = X[tr_rows].astype(np.float64)
        col_med = np.nanmedian(X_tr_raw, axis=0)
        col_med = np.where(np.isfinite(col_med), col_med, 0.0)
        X_tr_imp = np.where(np.isfinite(X_tr_raw), X_tr_raw, col_med)
        mu = np.mean(X_tr_imp, axis=0)
        sd = np.maximum(np.std(X_tr_imp, axis=0), 1e-4)

        def transform(sub_x: np.ndarray) -> np.ndarray:
            arr = sub_x.astype(np.float64)
            nan_mask = ~np.isfinite(arr)
            if nan_mask.any():
                arr = np.where(nan_mask, col_med, arr)
            return np.clip((arr - mu) / sd, -8.0, 8.0)

        X_tr_std = transform(X[tr_rows])
        row_to_local = np.full(len(qi.df), -1, dtype=np.int64)
        row_to_local[tr_rows] = np.arange(len(tr_rows), dtype=np.int64)

        valid_q: List[Tuple[np.ndarray, np.ndarray]] = []
        for q in tr_q:
            a, b = qi.slices[q]
            if y_all[a:b].sum() <= 0:
                continue
            loc = row_to_local[a:b]
            yt = y_all[a:b].copy()
            yt /= max(float(yt.sum()), 1.0)
            valid_q.append((X_tr_std[loc], yt))

        w_skip = np.zeros(d, dtype=np.float64)
        W1 = rng.normal(0.0, 1.0 / math.sqrt(d), size=(d, hidden))
        b1 = np.zeros(hidden, dtype=np.float64)
        w2 = np.zeros(hidden, dtype=np.float64)
        params = [w_skip, W1, b1, w2]
        m_adam = [np.zeros_like(p) for p in params]
        v_adam = [np.zeros_like(p) for p in params]
        step_t = 0
        batch_q = 128

        for ep in range(epochs):
            cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, epochs)))
            perm = rng.permutation(len(valid_q))
            for st in range(0, len(perm), batch_q):
                b_idx = perm[st : st + batch_q]
                xs = [valid_q[i][0] for i in b_idx]
                ys = [valid_q[i][1] for i in b_idx]
                q_lens = np.array([len(x) for x in xs], dtype=np.int64)
                starts = np.zeros(len(xs), dtype=np.int64)
                if len(xs) > 1:
                    starts[1:] = np.cumsum(q_lens[:-1])
                q_ids = np.repeat(np.arange(len(xs), dtype=np.int64), q_lens)

                Xb = np.vstack(xs)
                yb = np.concatenate(ys)
                z1 = Xb @ W1 + b1
                h = np.tanh(z1)
                drop = (rng.random(h.shape) >= 0.15).astype(np.float64) / 0.85
                h_d = h * drop
                logits = Xb @ w_skip + h_d @ w2

                mx_q = np.maximum.reduceat(logits, starts)
                ex = np.exp(logits - mx_q[q_ids])
                sm_q = np.add.reduceat(ex, starts)
                probs = ex / sm_q[q_ids]
                d_logits = probs - yb

                if pairwise_w > 0.0:
                    pos_logits = np.where(yb > 0, logits, -1e9)
                    neg_logits = np.where(yb == 0, logits, -1e9)
                    pos_mx = np.maximum.reduceat(pos_logits, starts)
                    neg_mx = np.maximum.reduceat(neg_logits, starts)
                    active_q = (1.0 - (pos_mx - neg_mx)) > 0.0
                    if np.any(active_q):
                        is_pos_max = (yb > 0) & (logits == pos_mx[q_ids]) & active_q[q_ids]
                        is_neg_max = (yb == 0) & (logits == neg_mx[q_ids]) & active_q[q_ids]
                        p_cnt = np.maximum(np.add.reduceat(is_pos_max.astype(np.float64), starts), 1.0)
                        n_cnt = np.maximum(np.add.reduceat(is_neg_max.astype(np.float64), starts), 1.0)
                        d_logits += pairwise_w * ((is_neg_max / n_cnt[q_ids]) - (is_pos_max / p_cnt[q_ids]))

                d_logits /= float(len(xs))
                g_skip = Xb.T @ d_logits + weight_decay * w_skip
                g_w2 = h_d.T @ d_logits + weight_decay * w2
                d_h = np.outer(d_logits, w2) * drop * (1.0 - h * h)
                g_W1 = Xb.T @ d_h + weight_decay * W1
                g_b1 = np.sum(d_h, axis=0)

                step_t += 1
                b1_c = 1.0 - 0.9 ** step_t
                b2_c = 1.0 - 0.999 ** step_t
                for p, g, m_a, v_a in zip(params, [g_skip, g_W1, g_b1, g_w2], m_adam, v_adam):
                    gn = float(np.linalg.norm(g))
                    if gn > 5.0:
                        g = g * (5.0 / gn)
                    m_a[:] = 0.9 * m_a + 0.1 * g
                    v_a[:] = 0.999 * v_a + 0.001 * (g * g)
                    p -= cur_lr * (m_a / b1_c) / (np.sqrt(v_a / b2_c) + 1e-8)

        X_te_std = transform(X[te_rows])
        h_te = np.tanh(X_te_std @ W1 + b1)
        oof[te_rows] = X_te_std @ w_skip + h_te @ w2
        mlp_weights.append({
            "fold": fi,
            "lib": str(lib),
            "col_med": [round(float(v), 6) for v in col_med],
            "mu": [round(float(v), 6) for v in mu],
            "sd": [round(float(v), 6) for v in sd],
            "w_skip": [round(float(v), 6) for v in w_skip],
            "W1": [[round(float(x), 6) for x in row] for row in W1],
            "b1": [round(float(v), 6) for v in b1],
            "w2": [round(float(v), 6) for v in w2],
        })
    return oof, mlp_weights


def tune_capped_3family_blend(
    qi: vni.QueryIndex,
    folds: List[Tuple[str, np.ndarray, np.ndarray]],
    s_cls: np.ndarray,
    s_rnk: np.ndarray,
    s_mlp: np.ndarray,
) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """
    Tune capped 3-family weights (w_cls, w_rnk, w_mlp) with w_mlp <= 0.40 strictly inside LOLO CV.
    Returns OOF scores and median global deployment weights.
    """
    zc = vni.within_query_z_fast(s_cls, qi.slices)
    zr = vni.within_query_z_fast(s_rnk, qi.slices)
    zm = vni.within_query_z_fast(s_mlp, qi.slices)
    grid = [
        (0.50, 0.50, 0.00),
        (0.40, 0.40, 0.20),
        (0.35, 0.40, 0.25),
        (0.30, 0.40, 0.30),
        (0.25, 0.40, 0.35),
        (0.25, 0.35, 0.40),
        (0.30, 0.30, 0.40),
        (0.20, 0.40, 0.40),
    ]
    assert all(w[2] <= MLP_MAX_WEIGHT + 1e-9 for w in grid)
    oof = np.zeros(len(qi.df), dtype=np.float64)
    chosen: List[Tuple[float, float, float]] = []
    for lib, tr_q, te_q in folds:
        if len(te_q) == 0:
            continue
        best_w = (0.25, 0.35, 0.40)
        best_mrr = -1.0
        for w in grid:
            sc = w[0] * zc + w[1] * zr + w[2] * zm
            mrr, _, _, _ = qi.eval_scores(sc)
            mv = float(np.mean(mrr[tr_q]))
            if mv > best_mrr:
                best_mrr = mv
                best_w = w
        chosen.append(best_w)
        sc_te = best_w[0] * zc + best_w[1] * zr + best_w[2] * zm
        for q in te_q:
            a, b = qi.slices[q]
            oof[a:b] = sc_te[a:b]
    w_arr = np.median(np.array(chosen, dtype=np.float64), axis=0)
    w_arr = w_arr / max(float(np.sum(w_arr)), 1e-9)
    if float(w_arr[2]) > MLP_MAX_WEIGHT:
        excess = float(w_arr[2]) - MLP_MAX_WEIGHT
        w_arr[2] = MLP_MAX_WEIGHT
        w_arr[0] += 0.5 * excess
        w_arr[1] += 0.5 * excess
    global_w = tuple(round(float(x), 4) for x in w_arr)
    return oof, global_w  # type: ignore[return-value]


def sweep_strong_anchor_keep1(
    qi: vni.QueryIndex,
    strong_anchor: np.ndarray,
    meta_scores: np.ndarray,
) -> Dict[str, Any]:
    mrr_anc, t1_anc, _, _ = qi.eval_scores(strong_anchor)
    z_meta = vni.within_query_z_fast(meta_scores, qi.slices)
    r0_arr = np.zeros(len(qi.df), dtype=np.float64)
    for a, b in qi.slices:
        sc = np.where(np.isfinite(strong_anchor[a:b]), strong_anchor[a:b], -1e18)
        order = np.argsort(-sc, kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(len(order), dtype=np.float64)
        r0_arr[a:b] = ranks
    neg_log_r0 = -np.log1p(r0_arr)

    npv = qi.q_np_verified == 1
    results: List[Dict[str, Any]] = []
    best_safe: Optional[Dict[str, Any]] = None
    best_delta = -1e9
    for pa, mw in [(0.55, 0.50), (0.55, 0.85), (0.70, 0.85), (0.70, 0.50), (0.90, 0.50), (0.90, 0.85)]:
        sc = pa * neg_log_r0 + mw * z_meta
        m_k1, t1_k1, _, _ = qi.eval_scores(sc, keep1_scores=strong_anchor)
        ov = vni.paired_bootstrap_summary(m_k1, mrr_anc, t1_k1, t1_anc, qi.q_libs, n_boot=N_BOOT)
        npv_s = vni.paired_bootstrap_summary(m_k1, mrr_anc, t1_k1, t1_anc, qi.q_libs, q_mask=npv, n_boot=N_BOOT)
        entry = {"pos_alpha": pa, "meta_w": mw, "overall": ov, "np_verified": npv_s}
        results.append(entry)
        if ov["delta_mrr25"] > best_delta and (ov["worst_lib_delta"] is None or ov["worst_lib_delta"] >= -0.005):
            best_delta = ov["delta_mrr25"]
            best_safe = entry
    if best_safe is None:
        best_safe = results[1]
    return {"best_safe": best_safe, "sweep": results}


def main() -> None:
    t0 = time.time()
    validate_feature_contract(STAGE_A_FEATURE_COLS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old_f in OUT_DIR.glob("stage_a_*"):
        old_f.unlink()

    print("=== [Stage A Exporter] Loading clean enriched OOF (in_split3_train == 0) ===", flush=True)
    df_all = pd.read_parquet(vni.ENRICHED_PATH)
    df_clean = df_all[df_all["in_split3_train"] == 0].copy()
    del df_all

    u_smis = df_clean["smiles"].astype(str).unique()
    chem_cache = vni.build_chem_cache(u_smis, n_workers=8)
    fml_cache = build_formula_cache(u_smis, n_workers=8)
    qi = vni.QueryIndex(df_clean, chem_cache)
    folds = vni.make_lolo_folds(qi)
    formulas = np.array([fml_cache[s] for s in qi.df["smiles"].astype(str)], dtype=object)

    X = build_stage_a_features_from_frame(qi.df, qi.slices, formulas)
    print(f"[Stage A] Built serving-aligned feature matrix: {X.shape} (0 dreams/OOF-only features)", flush=True)

    # StrongAnchor baseline reconstruction
    X_no08b, _ = vni.build_feature_matrix(qi.df, qi.slices, vni.BASE_FEATS)
    base_no08b_rnk = vni.train_lolo_lgbm_oof(qi, folds, X_no08b, objective="lambdarank")
    strong_anchor, _ = vni.simulate_strong_anchor(qi, base_no08b_rnk)

    # Train true leak-free Phase09 comparison + clean 3-family Stage A models
    col_idx = {c: i for i, c in enumerate(STAGE_A_FEATURE_COLS)}
    p09_clean_cols = [
        "v1_score_qz", "v80_score_qz", "fpnet5_score_qz",
        "v1_score_qgap", "v80_score_qgap", "fpnet5_score_qgap",
        "v1_score_qpct", "v80_score_qpct", "fpnet5_score_qpct",
        "v80_fp_min", "v80_fp_diff", "abs_ppm",
        "pop", "pop_qz", "log1p_pubmed", "log1p_patents", "log1p_mesh", "log1p_mesh_qz", "log1p_substances",
        "np_coconut", "np_lotus", "np_npatlas", "has_np",
        "src_natural_product", "src_metabolite_pathway", "src_chemical_vendor",
        "rules_score", "in_v2_pool", "in_superpool",
        "s2s_tta_lse_lp06", "s2s_enc_fp_nb_ll", "s2fp_nb_ll",
        "s2s_tta_lse_lp06_fz", "s2fp_nb_ll_fz",
        "s2s_tta_lse_lp06_qz", "s2s_tta_lse_lp06_qgap", "s2s_tta_lse_lp06_qpct",
        "s2s_enc_fp_nb_ll_qz", "s2s_enc_fp_nb_ll_qgap", "s2s_enc_fp_nb_ll_qpct",
        "s2fp_nb_ll_qz", "s2fp_nb_ll_qgap", "s2fp_nb_ll_qpct",
    ]
    X_p09 = X[:, [col_idx[c] for c in p09_clean_cols]]
    oof_p09_cls, _ = train_lolo_lgbm_models(qi, folds, X_p09, objective="binary", n_estimators=165)
    oof_p09_rnk, _ = train_lolo_lgbm_models(qi, folds, X_p09, objective="lambdarank", n_estimators=165)
    oof_p09_blend = 0.5 * vni.within_query_z_fast(oof_p09_cls, qi.slices) + 0.5 * vni.within_query_z_fast(oof_p09_rnk, qi.slices)

    oof_cls, cls_models = train_lolo_lgbm_models(qi, folds, X, objective="binary", n_estimators=165)
    oof_rnk, rnk_models = train_lolo_lgbm_models(qi, folds, X, objective="lambdarank", n_estimators=165)
    oof_mlp, mlp_models = train_lolo_pl_mlp_models(qi, folds, X, hidden=48, epochs=24, pairwise_w=0.25)

    oof_blend, global_weights = tune_capped_3family_blend(qi, folds, oof_cls, oof_rnk, oof_mlp)
    assert global_weights[2] <= MLP_MAX_WEIGHT + 1e-6, f"MLP weight exceeded cap: {global_weights}"

    # Export compact compressed artifacts (< 5 MB total)
    import lzma as _lzma
    cls_payload = [
        {"fold": e["fold"], "lib": e["lib"], "model_str": e["booster"].model_to_string()}
        for e in cls_models
    ]
    rnk_payload = [
        {"fold": e["fold"], "lib": e["lib"], "model_str": e["booster"].model_to_string()}
        for e in rnk_models
    ]
    boosters_xz = OUT_DIR / "stage_a_boosters.json.xz"
    boosters_raw = json.dumps({"cls": cls_payload, "rank": rnk_payload}, separators=(",", ":")).encode("utf-8")
    boosters_xz.write_bytes(_lzma.compress(boosters_raw, preset=6))

    mlp_path = OUT_DIR / "stage_a_pl_mlp.json"
    mlp_path.write_text(json.dumps({"folds": mlp_models, "hidden": 48, "in_dim": X.shape[1]}, separators=(",", ":")), encoding="utf-8")

    # Metrics & StrongAnchor parity check
    clean_cand_mask = qi.cand_leaked == 0
    npv_mask = qi.q_np_verified == 1
    m_p09_b, _, _, _ = qi.eval_scores(oof_p09_blend)
    ref_base_mrr = float(np.mean(m_p09_b))
    ref_path = TEST_RESULTS_JSON if TEST_RESULTS_JSON.is_file() else None
    ref_summary = {}
    if ref_path is not None:
        ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
        ref_summary = {
            "note": "test_discovered_ideas.py included OOF-only is_enveda180_only/ens_score; Stage A excludes both.",
            "oof_ref_idea2_blend": ref_data["models"]["idea2_blend"]["abs_mrr25"],
            "oof_ref_idea3_pl_mlp": ref_data["models"]["idea3_pl_mlp"]["abs_mrr25"],
            "oof_ref_idea3_3family_blend": ref_data["models"]["idea3_3family_blend"]["abs_mrr25"],
        }

    sa_sweep = sweep_strong_anchor_keep1(qi, strong_anchor, oof_blend)
    safe_blend_cfg = {
        "pos_alpha": sa_sweep["best_safe"]["pos_alpha"],
        "meta_w": sa_sweep["best_safe"]["meta_w"],
    }

    metrics: Dict[str, Any] = {}
    for mname, sc in [
        ("true_clean_p09_cls", oof_p09_cls),
        ("true_clean_p09_rnk", oof_p09_rnk),
        ("true_clean_p09_blend", oof_p09_blend),
        ("stage_a_cls", oof_cls),
        ("stage_a_rnk", oof_rnk),
        ("stage_a_pl_mlp", oof_mlp),
        ("stage_a_3family_blend", oof_blend),
    ]:
        m, t1, t5, t25 = qi.eval_scores(sc)
        mc, _, _, _ = qi.eval_scores(sc, mask_rows=clean_cand_mask)
        metrics[mname] = {
            "overall_mrr25": round(float(np.mean(m)), 5),
            "overall_top1": round(float(np.mean(t1)), 5),
            "overall_top5": round(float(np.mean(t5)), 5),
            "np_ver_mrr25": round(float(np.mean(m[npv_mask])), 5),
            "cand_clean_mrr25": round(float(np.mean(mc)), 5),
            "delta_vs_true_clean_p09_blend": round(float(np.mean(m)) - ref_base_mrr, 5),
        }

    bundle = {
        "version": "stage_a_clean_3family_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_features": len(STAGE_A_FEATURE_COLS),
        "feature_cols": list(STAGE_A_FEATURE_COLS),
        "forbidden_cols": sorted(FORBIDDEN_COLS),
        "forbidden_prefixes": list(FORBIDDEN_PREFIXES),
        "blend_weights": {
            "w_cls": global_weights[0],
            "w_rnk": global_weights[1],
            "w_mlp": global_weights[2],
            "mlp_cap": MLP_MAX_WEIGHT,
        },
        "keep1_blend": safe_blend_cfg,
        "dreams_post_weight": 0.20,
        "boosters_xz_file": boosters_xz.name,
        "n_cls_folds": len(cls_payload),
        "n_rank_folds": len(rnk_payload),
        "mlp_weights_file": mlp_path.name,
        "metrics": metrics,
        "strong_anchor_keep1": sa_sweep["best_safe"],
    }
    (OUT_DIR / "stage_a_bundle.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    report = {
        "runtime_sec": round(time.time() - t0, 2),
        "n_queries": int(qi.n_queries),
        "n_features": len(STAGE_A_FEATURE_COLS),
        "global_weights": bundle["blend_weights"],
        "keep1_blend": safe_blend_cfg,
        "metrics": metrics,
        "test_discovered_ideas_ref": ref_summary,
        "strong_anchor_sweep": sa_sweep,
    }
    (OUT_DIR / "stage_a_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    total_bytes = sum(p.stat().st_size for p in OUT_DIR.iterdir() if p.is_file())
    assert total_bytes < MAX_BUNDLE_BYTES, f"Bundle size {total_bytes:,} exceeds 5 MB limit!"
    report["total_bundle_bytes"] = total_bytes
    (OUT_DIR / "stage_a_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"[Stage A] Exported to {OUT_DIR} ({total_bytes / 1e6:.2f} MB) in {report['runtime_sec']}s", flush=True)
    print(json.dumps({"metrics": metrics, "weights": bundle["blend_weights"], "keep1_blend": safe_blend_cfg, "strong_anchor": sa_sweep["best_safe"]["overall"]}, indent=2))


if __name__ == "__main__":
    main()
