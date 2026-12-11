"""Private-safe CASMI 2026 inference helpers (v3: Calibrated Spec2FP + Spec2Smiles + DreaMS + Late-Stage Aware Reranker).

Pure-Python / CPU+GPU-safe library staged into /kaggle/working/private_safe_v3.py
for casmi26_private_safe_v3.ipynb.

Key design principles vs private_safe_v1 (which regressed from overwriting Rank 1):
  1. Preserves the proven 0.531 Stage 2->3->Parallax->pxm_merge->e160->STRAT->C2 Rank-1 spine:
     `V1_WEIGHT = 0.50` (`0.5*z(v1) + 0.5*z(v80)`), `neural_score` NOT overwritten before Stage 3,
     `E160_W_SPEC_FC = 0.0` (`vanilla_fc=True`), `ENABLE_NPF = True`, `C2_CAP = 15`.
  2. Runs 5-fold fold-safe FPNet (`fpnet_fold0..4.pt`) in an isolated CUDA-freeing subprocess as
     sidecar features (`v1_score`, `v80_score`, `fpnet5_score`) without breaking upstream ranks.
  3. Runs a strictly Rank-1-preserving (`KEEP1 = True`) 5-fold LightGBM LambdaRanker post-C2 on
     Ranks 2-25, combining `v1`, `v80`, `fpnet5`, mass error, tautomer-aligned (`canon_k14` +
     `natural_products` `alias_map`) enriched PubChem/LOTUS/NPAtlas/MeSH priors, `pool_units`
     sugar/acyl neutral-loss matching (`tol_da = 0.02`, `rel_int >= 0.02`), and
     `pool_formula_isomers.npy` ambiguity penalty.
  4. Expands bounded `SuperPool` (`natural_products` + `coconut_index` + `dreams_np`) strictly for
     starved/thin queries and `<25` / tail slot reclamation after `canon_k14` deduplication.
  5. Auto-discovers optional Stage 05b `Spec2FP` (`spec2fp_model.pt`) and `DreaMS` (`cos >= 0.70`
     gated) models in isolated subprocesses for extra Ranks 2-25 diversity when attached.
"""
from __future__ import annotations

import base64
import glob
import json
import lzma
import math
import os
import re
import subprocess
import sys
import time
import types
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    import torch
except ImportError:  # pragma: no cover - CPU tests may omit torch if not needed
    torch = None  # type: ignore[assignment]

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover
    lgb = None  # type: ignore[assignment]

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    HAS_RDKIT = True
except ImportError:  # pragma: no cover
    Chem = None  # type: ignore[assignment]
    Descriptors = None  # type: ignore[assignment]
    rdMolDescriptors = None  # type: ignore[assignment]
    rdMolStandardize = None  # type: ignore[assignment]
    HAS_RDKIT = False


ADDUCT_DELTA: Dict[str, float] = {
    "[M+H]+": 1.007276,
    "[M-H]-": -1.007276,
    "[M+Na]+": 22.989218,
    "[M+NH4]+": 18.033823,
    "[M+K]+": 38.963158,
    "[M+CH2O2-H]-": 44.998201,
    "[M+HCOO]-": 44.998201,
    "[M+CHO2]-": 44.998201,
    "[M+Cl]-": 34.969402,
    "[M-H2O+H]+": -17.003289,
    "[M+H-H2O]+": -17.003289,
    "[M-2H2O+H]+": -35.013854,
    "[M+CH3COO]-": 59.013851,
}

SUGAR_ACYL_LOSSES: Dict[str, float] = {
    "hexose": 162.0528,
    "deoxyhexose": 146.0579,
    "pentose": 132.0423,
    "uronic_acid": 176.0321,
    "malonyl": 86.0004,
    "galloyl": 152.0110,
    "caffeoyl": 162.0317,
    "feruloyl": 176.0473,
    "sinapoyl": 206.0579,
}

GLYCOSIDE_UNITS: Tuple[str, ...] = ("hexose", "deoxyhexose", "pentose", "uronic_acid")
POOL_UNITS_EXCLUDED_COLS: frozenset = frozenset({
    "source_row",
    "valid_structure",
    "key",
    "inchikey14",
    "ik14",
    "scorer_key",
    "smiles",
    "smiles_coconut",
})

META_FEATURES_V2: Tuple[str, ...] = (
    "v1_score_z", "v80_score_z", "fpnet_f0_score_z",
    "v1_score_gap", "v80_score_gap", "fpnet_f0_score_gap",
    "v1_score_pct", "v80_score_pct", "fpnet_f0_score_pct",
    "v80_fp_min", "v80_fp_diff", "mass_err_ppm", "abs_ppm",
    "pop", "pop_z", "log1p_pubmed", "log1p_patents", "log1p_mesh", "log1p_mesh_z", "log1p_substances",
    "np_coconut", "np_lotus", "np_npatlas", "has_np",
    "src_natural_product", "src_metabolite_pathway", "src_chemical_vendor",
    "rules_score", "in_v2_pool", "in_superpool",
)

_C2_BAD_SMILES: frozenset = frozenset({"", "C", "CC", "CCC"})
ELEMENTS_ORDER_V3: Tuple[str, ...] = ("C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I")
_ELEM_IDX_V3: Dict[str, int] = {e: i for i, e in enumerate(ELEMENTS_ORDER_V3)}
SMILES_REGEX_V3 = re.compile(
    r"(\[[^\]]+\]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|\>|\*|\$|%[0-9]{2}|[0-9])"
)
_C2_NEURAL_KEYS: Tuple[str, ...] = ("_v10_out", "_v9_out", "_cp_out", "_v11_out")
_C2_LAMS_6: Tuple[float, ...] = (0.25, 0.25, 0.22, 0.10, 0.10, 0.08)
_C2_LAMS_5: Tuple[float, ...] = (0.34, 0.26, 0.14, 0.14, 0.12)

_TAUT_ENUM: Any = None
_RAW_K14_CACHE: Optional["BoundedLRUCache"] = None
_CANON_K14_CACHE: Optional["BoundedLRUCache"] = None
_FORMULA_CACHE: Optional["BoundedLRUCache"] = None
_MASS_CACHE: Optional["BoundedLRUCache"] = None
_META_RANKER_CACHE: Optional[Dict[str, Any]] = None


class BoundedLRUCache:
    """Bounded ordered LRU mapping to avoid unbounded RAM/GC growth on large runs."""

    def __init__(self, max_size: int = 150_000) -> None:
        self.max_size = max(1, int(max_size))
        self._data: OrderedDict = OrderedDict()

    def get(self, key: Any, default: Any = None) -> Any:
        if key not in self._data:
            return default
        self._data.move_to_end(key)
        return self._data[key]

    def set(self, key: Any, value: Any) -> None:
        if key in self._data:
            self._data.move_to_end(key)
        self._data[key] = value
        while len(self._data) > self.max_size:
            self._data.popitem(last=False)

    def __contains__(self, key: Any) -> bool:
        return key in self._data

    def __len__(self) -> int:
        return len(self._data)


def _ensure_rdkit() -> bool:
    """Lazily bind RDKit symbols so importing before bootstrap.py never freezes HAS_RDKIT=False."""
    global Chem, Descriptors, rdMolDescriptors, rdMolStandardize, HAS_RDKIT
    if HAS_RDKIT and Chem is not None and rdMolStandardize is not None:
        return True
    try:
        from rdkit import Chem as _Chem, RDLogger as _RDLogger
        from rdkit.Chem import Descriptors as _Descriptors, rdMolDescriptors as _rdMolDescriptors
        from rdkit.Chem.MolStandardize import rdMolStandardize as _rdMolStandardize
        try:
            _RDLogger.DisableLog("rdApp.*")
        except Exception:
            pass
        Chem = _Chem
        Descriptors = _Descriptors
        rdMolDescriptors = _rdMolDescriptors
        rdMolStandardize = _rdMolStandardize
        HAS_RDKIT = True
        return True
    except ImportError:
        HAS_RDKIT = False
        return False


def _get_taut_enum() -> Any:
    global _TAUT_ENUM
    if _TAUT_ENUM is None and _ensure_rdkit():
        te = rdMolStandardize.TautomerEnumerator()
        if hasattr(te, "SetMaxTautomers"):
            te.SetMaxTautomers(50)
        if hasattr(te, "SetMaxTransforms"):
            te.SetMaxTransforms(100)
        _TAUT_ENUM = te
    return _TAUT_ENUM


def _ensure_caches() -> Tuple[BoundedLRUCache, BoundedLRUCache, BoundedLRUCache, BoundedLRUCache]:
    global _RAW_K14_CACHE, _CANON_K14_CACHE, _FORMULA_CACHE, _MASS_CACHE
    if _RAW_K14_CACHE is None:
        _RAW_K14_CACHE = BoundedLRUCache(200_000)
    if _CANON_K14_CACHE is None:
        _CANON_K14_CACHE = BoundedLRUCache(200_000)
    if _FORMULA_CACHE is None:
        _FORMULA_CACHE = BoundedLRUCache(200_000)
    if _MASS_CACHE is None:
        _MASS_CACHE = BoundedLRUCache(200_000)
    return _RAW_K14_CACHE, _CANON_K14_CACHE, _FORMULA_CACHE, _MASS_CACHE


def raw_k14(smiles: Any) -> Optional[str]:
    """Compute fast non-tautomer InChIKey-14 (LRU-cached)."""
    if not _ensure_rdkit() or not isinstance(smiles, str) or not smiles.strip():
        return None
    raw_cache, _, _, _ = _ensure_caches()
    if smiles in raw_cache:
        return raw_cache.get(smiles)
    key: Optional[str] = None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            ik = Chem.MolToInchiKey(mol)
            if isinstance(ik, str) and len(ik) >= 14:
                key = ik[:14]
    except Exception:
        key = None
    raw_cache.set(smiles, key)
    return key


def canon_k14(smiles: Any) -> Optional[str]:
    """Compute scorer-compatible tautomer-canonical connectivity InChIKey-14."""
    if not _ensure_rdkit() or not isinstance(smiles, str) or not smiles.strip():
        return None
    _, canon_cache, _, _ = _ensure_caches()
    if smiles in canon_cache:
        return canon_cache.get(smiles)
    key: Optional[str] = None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            Chem.RemoveStereochemistry(mol)
            te = _get_taut_enum()
            try:
                can = te.Canonicalize(mol) if te is not None else mol
            except Exception:
                can = mol
            ik = Chem.MolToInchiKey(can if can is not None else mol)
            if isinstance(ik, str) and len(ik) >= 14:
                key = ik[:14]
    except Exception:
        key = None
    canon_cache.set(smiles, key)
    return key


def mol_formula(smiles: Any) -> Optional[str]:
    """Compute cached RDKit molecular formula string."""
    if not _ensure_rdkit() or not isinstance(smiles, str) or not smiles.strip():
        return None
    _, _, f_cache, _ = _ensure_caches()
    if smiles in f_cache:
        return f_cache.get(smiles)
    fm: Optional[str] = None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            fm = rdMolDescriptors.CalcMolFormula(mol)
    except Exception:
        fm = None
    f_cache.set(smiles, fm)
    return fm


def mol_exact_mass(smiles: Any) -> Optional[float]:
    """Compute cached RDKit monoisotopic neutral exact mass."""
    if not _ensure_rdkit() or not isinstance(smiles, str) or not smiles.strip():
        return None
    _, _, _, m_cache = _ensure_caches()
    if smiles in m_cache:
        return m_cache.get(smiles)
    val: Optional[float] = None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            mw = float(Descriptors.ExactMolWt(mol))
            if math.isfinite(mw) and mw > 0:
                val = mw
    except Exception:
        val = None
    m_cache.set(smiles, val)
    return val


def dual_lookup(
    mapping: Dict[str, Any],
    smiles: str,
    precomputed_key: Optional[str] = None,
    alias_map: Optional[Dict[str, str]] = None,
    canon_fn: Callable[[Any], Optional[str]] = canon_k14,
    raw_fn: Callable[[Any], Optional[str]] = raw_k14,
    default: Any = None,
) -> Any:
    """Resolve `mapping` via canonical InChIKey-14, raw InChIKey-14, precomputed key, or alias."""
    keys_to_try: List[str] = []
    if precomputed_key:
        keys_to_try.append(str(precomputed_key)[:14])
    ck = canon_fn(smiles)
    if ck and ck not in keys_to_try:
        keys_to_try.append(ck)
    rk = raw_fn(smiles)
    if rk and rk not in keys_to_try:
        keys_to_try.append(rk)
    for k in keys_to_try:
        if k in mapping:
            return mapping[k]
    if alias_map:
        for k in keys_to_try:
            ak = alias_map.get(k)
            if ak and ak in mapping:
                return mapping[ak]
    return default


def _valid_input_path(path_str: str) -> bool:
    return "sample_submission" not in Path(path_str).parts and "kit_staged" not in path_str


def locate_first(input_root: Any, pattern: str, prefer_sub: Optional[str] = None) -> Optional[Path]:
    """Recursively locate a mounted asset excluding sample_submission/kit_staged."""
    root_p = Path(input_root)
    if not root_p.exists():
        return None
    hits = [
        Path(p) for p in glob.glob(str(root_p / "**" / pattern), recursive=True)
        if _valid_input_path(p)
    ]
    if not hits:
        return None
    hits.sort(
        key=lambda p: (
            0 if (prefer_sub and prefer_sub.lower() in str(p).lower()) else 1,
            len(str(p)),
            str(p),
        )
    )
    return hits[0]


def load_enriched_priors(input_root: Any) -> Dict[str, Any]:
    """Load documentation, spectral, MeSH, PubMed, Patent, NP-DB, and dual-key alias priors."""
    pop_map: Dict[str, float] = {}
    spec_map: Dict[str, float] = {}
    np_map: Dict[str, int] = {}
    mesh_map: Dict[str, float] = {}
    pathway_map: Dict[str, float] = {}
    pubmed_map: Dict[str, float] = {}
    patents_map: Dict[str, float] = {}
    substances_map: Dict[str, float] = {}
    np_coconut_map: Dict[str, int] = {}
    np_lotus_map: Dict[str, int] = {}
    np_npatlas_map: Dict[str, int] = {}
    src_np_map: Dict[str, int] = {}
    src_vendor_map: Dict[str, int] = {}
    alias_map: Dict[str, str] = {}

    pop_path = locate_first(input_root, "pool_popularity.csv")
    if pop_path is not None and pop_path.is_file():
        desired = [
            "inchikey14", "pop", "src_spectral_library",
            "np_coconut", "np_lotus", "np_npatlas",
            "log1p_mesh", "log1p_pubmed", "log1p_patents", "log1p_substances",
            "src_natural_product", "src_metabolite_pathway", "src_chemical_vendor",
        ]
        avail = pd.read_csv(pop_path, nrows=0).columns.tolist()
        usecols = [c for c in desired if c in avail]
        if "inchikey14" in usecols:
            df = pd.read_csv(pop_path, usecols=usecols)
            df = df.dropna(subset=["inchikey14"]).drop_duplicates("inchikey14")
            iks = df["inchikey14"].astype(str).str[:14].tolist()

            def _fdict(col: str) -> Dict[str, float]:
                if col not in df.columns:
                    return {}
                vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(float).tolist()
                return dict(zip(iks, vals))

            def _idict(col: str) -> Dict[str, int]:
                if col not in df.columns:
                    return {}
                vals = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int).tolist()
                return dict(zip(iks, vals))

            pop_map = _fdict("pop")
            spec_map = _fdict("src_spectral_library")
            mesh_map = _fdict("log1p_mesh")
            pathway_map = _fdict("src_metabolite_pathway")
            pubmed_map = _fdict("log1p_pubmed")
            patents_map = _fdict("log1p_patents")
            substances_map = _fdict("log1p_substances")
            np_coconut_map = _idict("np_coconut")
            np_lotus_map = _idict("np_lotus")
            np_npatlas_map = _idict("np_npatlas")
            src_np_map = _idict("src_natural_product")
            src_vendor_map = _idict("src_chemical_vendor")

            np_cols = [c for c in ("np_coconut", "np_lotus", "np_npatlas", "src_natural_product") if c in df.columns]
            if np_cols:
                flag = df[np_cols[0]].fillna(0).astype(bool)
                for c in np_cols[1:]:
                    flag = flag | df[c].fillna(0).astype(bool)
                np_map = dict(zip(iks, flag.astype(int).tolist()))

    np_path = locate_first(input_root, "natural_products.parquet")
    if np_path is not None and np_path.is_file():
        import pyarrow.parquet as pq
        cols = pq.read_schema(np_path).names
        read_cols = [c for c in ("ik14", "scorer_key", "in_lotus", "in_npatlas") if c in cols]
        if read_cols:
            ndf = pd.read_parquet(np_path, columns=read_cols)
            for c in ("ik14", "scorer_key"):
                if c in ndf.columns:
                    for val in ndf[c].dropna().astype(str):
                        if len(val) >= 14:
                            np_map[val[:14]] = 1
            if "in_lotus" in ndf.columns and ("scorer_key" in ndf.columns or "ik14" in ndf.columns):
                kcol = "scorer_key" if "scorer_key" in ndf.columns else "ik14"
                for k, flag in zip(ndf[kcol].fillna("").astype(str), ndf["in_lotus"].fillna(False).astype(bool)):
                    if flag and len(k) >= 14:
                        np_lotus_map[k[:14]] = 1
            if "in_npatlas" in ndf.columns and ("scorer_key" in ndf.columns or "ik14" in ndf.columns):
                kcol = "scorer_key" if "scorer_key" in ndf.columns else "ik14"
                for k, flag in zip(ndf[kcol].fillna("").astype(str), ndf["in_npatlas"].fillna(False).astype(bool)):
                    if flag and len(k) >= 14:
                        np_npatlas_map[k[:14]] = 1
            if "ik14" in ndf.columns and "scorer_key" in ndf.columns:
                sub = ndf.dropna(subset=["ik14", "scorer_key"])
                for k_raw, k_sc in zip(sub["ik14"].astype(str), sub["scorer_key"].astype(str)):
                    k_r, k_s = k_raw[:14], k_sc[:14]
                    if k_r and k_s and k_r != k_s:
                        alias_map[k_s] = k_r
                        alias_map[k_r] = k_s

    lotus_path = locate_first(input_root, "candidates_lotus.parquet")
    if lotus_path is not None and lotus_path.is_file():
        try:
            ldf = pd.read_parquet(lotus_path, columns=["inchikey14"])
            for k in ldf["inchikey14"].dropna().astype(str):
                if len(k) >= 14:
                    np_map[k[:14]] = 1
                    np_lotus_map[k[:14]] = 1
        except Exception:
            pass

    return {
        "pop": pop_map,
        "spec": spec_map,
        "np": np_map,
        "mesh": mesh_map,
        "pathway": pathway_map,
        "pubmed": pubmed_map,
        "patents": patents_map,
        "substances": substances_map,
        "np_coconut": np_coconut_map,
        "np_lotus": np_lotus_map,
        "np_npatlas": np_npatlas_map,
        "src_np": src_np_map,
        "src_vendor": src_vendor_map,
        "alias": alias_map,
    }


def load_formula_isomers_map(input_root: Any) -> Dict[str, int]:
    """Map molecular formula -> pool isomer count from pool_formula_isomers.npy when available."""
    iso_p = locate_first(input_root, "pool_formula_isomers.npy")
    meta_p = locate_first(input_root, "pool_meta.parquet")
    if iso_p is None or meta_p is None:
        return {}
    try:
        arr = np.load(iso_p)
        pm = pd.read_parquet(meta_p, columns=["formula"])
        if len(arr) != len(pm):
            return {}
        df = pd.DataFrame({"formula": pm["formula"].astype(str), "cnt": arr.astype(np.int64)})
        df = df[df["formula"].str.len() > 0].drop_duplicates("formula")
        return dict(zip(df["formula"], df["cnt"].astype(int)))
    except Exception:
        return {}


def score_enriched_prior(
    priors: Dict[str, Any],
    smiles: str,
    lib_hit: bool = False,
    pop_w: float = 0.12,
    spec_w: float = 0.12,
    np_w: float = 0.12,
    mesh_w: float = 0.05,
    pathway_w: float = 0.04,
    precomputed_key: Optional[str] = None,
) -> float:
    """Score a candidate with tautomer-aligned DocPrior + MeSH + pathway signals."""
    alias_map = priors.get("alias")
    p_val = float(dual_lookup(priors.get("pop", {}), smiles, precomputed_key, alias_map, default=0.0))
    s_val = float(dual_lookup(priors.get("spec", {}), smiles, precomputed_key, alias_map, default=0.0))
    np_val = float(dual_lookup(priors.get("np", {}), smiles, precomputed_key, alias_map, default=0.0))
    mesh_val = float(dual_lookup(priors.get("mesh", {}), smiles, precomputed_key, alias_map, default=0.0))
    pw_val = float(dual_lookup(priors.get("pathway", {}), smiles, precomputed_key, alias_map, default=0.0))
    return (
        float(pop_w) * (p_val / 20.0)
        + (float(spec_w) if lib_hit else 0.0) * s_val
        + float(np_w) * np_val
        + float(mesh_w) * min(1.5, mesh_val / 5.0)
        + float(pathway_w) * min(1.0, pw_val)
    )


def preindex_pool_units(
    input_root: Any,
    alias_map: Optional[Dict[str, str]] = None,
) -> Optional[Dict[str, Any]]:
    """Index sugar_and_acyl_units/pool_units.parquet excluding metadata/integer-ID columns."""
    p = locate_first(input_root, "pool_units.parquet")
    if p is None or not p.is_file():
        return None
    df = pd.read_parquet(p)
    key_col = next((c for c in ("key", "scorer_key", "inchikey14", "ik14") if c in df.columns), None)
    if key_col is None:
        return None
    unit_cols = [
        c for c in SUGAR_ACYL_LOSSES
        if c in df.columns and c not in POOL_UNITS_EXCLUDED_COLS and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not unit_cols:
        return None
    keys = df[key_col].dropna().astype(str).str[:14]
    valid_mask = keys.str.len() >= 14
    keys_arr = keys[valid_mask].tolist()
    mat = (df.loc[valid_mask, unit_cols].fillna(0).to_numpy(dtype=np.float32) > 0).astype(np.float32)
    vectors: Dict[str, np.ndarray] = dict(zip(keys_arr, mat))
    if alias_map:
        for k, vec in list(vectors.items()):
            ak = alias_map.get(k)
            if ak and ak not in vectors:
                vectors[ak] = vec
    return {"unit_cols": unit_cols, "vectors": vectors, "alias": alias_map or {}}


def detect_neutral_losses(
    spectra_rows: Any,
    tol_da: float = 0.02,
    min_rel_intensity: float = 0.02,
) -> Tuple[Dict[str, int], int]:
    """Detect sugar/acyl neutral losses within `tol_da` from query MS/MS spectra."""
    if isinstance(spectra_rows, pd.DataFrame):
        rows = spectra_rows
    else:
        rows = pd.DataFrame(spectra_rows)
    unit_hits: Dict[str, int] = {u: 0 for u in SUGAR_ACYL_LOSSES}
    n_usable = 0
    for r in rows.itertuples(index=False):
        prec = getattr(r, "precursor_mz", None)
        mzs = getattr(r, "ms2_mzs", None)
        ints = getattr(r, "ms2_normalized_intensities", None)
        try:
            p_val = float(prec)
        except Exception:
            continue
        if not np.isfinite(p_val) or not isinstance(mzs, (list, tuple, np.ndarray)) or len(mzs) == 0:
            continue
        mz_arr = np.asarray(mzs, dtype=np.float64)
        if isinstance(ints, (list, tuple, np.ndarray)) and len(ints) == len(mz_arr):
            it_arr = np.asarray(ints, dtype=np.float64)
        else:
            it_arr = np.ones_like(mz_arr)
        good = np.isfinite(mz_arr) & np.isfinite(it_arr) & (it_arr > 0) & (mz_arr < p_val - 1.0)
        if not good.any():
            continue
        mz_arr = mz_arr[good]
        it_arr = it_arr[good]
        max_it = float(it_arr.max())
        if max_it <= 0:
            continue
        rel_it = it_arr / max_it
        mz_keep = mz_arr[rel_it >= float(min_rel_intensity)]
        if len(mz_keep) == 0:
            continue
        n_usable += 1
        nls = p_val - mz_keep
        for unit, target_loss in SUGAR_ACYL_LOSSES.items():
            if np.any(np.abs(nls - target_loss) <= float(tol_da)):
                unit_hits[unit] += 1
    return unit_hits, n_usable


def score_pool_units(
    units_index: Optional[Dict[str, Any]],
    nl_counts: Dict[str, int],
    smiles: str,
    match_w: float = 0.15,
    sugar_miss_pen: float = 0.04,
    max_bonus: Optional[float] = None,
    precomputed_key: Optional[str] = None,
) -> float:
    """Score candidate consistency against observed spectrum sugar/acyl neutral losses."""
    if not units_index or not nl_counts or not any(v > 0 for v in nl_counts.values()):
        return 0.0
    vec = dual_lookup(
        units_index["vectors"],
        smiles,
        precomputed_key=precomputed_key,
        alias_map=units_index.get("alias"),
    )
    strong_sugar_nl = any(nl_counts.get(u, 0) >= 2 for u in GLYCOSIDE_UNITS)
    if vec is None:
        return -float(sugar_miss_pen) if strong_sugar_nl else 0.0
    unit_cols: List[str] = units_index["unit_cols"]
    matched = 0
    for idx, col in enumerate(unit_cols):
        if vec[idx] > 0 and nl_counts.get(col, 0) > 0:
            matched += 1
    score = float(match_w) * float(matched)
    if max_bonus is not None:
        score = min(float(max_bonus), score)
    has_sugar_unit = any(
        vec[idx] > 0 for idx, col in enumerate(unit_cols) if col in GLYCOSIDE_UNITS
    )
    if strong_sugar_nl and not has_sugar_unit:
        score -= float(sugar_miss_pen)
    return float(score)


def _extract_peak_arrays(row: Any) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
    prec_raw = getattr(row, "precursor_mz", None)
    try:
        prec = float(prec_raw)
    except Exception:
        return None, None, float("nan")
    mzs = getattr(row, "ms2_mzs", None)
    ints = getattr(row, "ms2_normalized_intensities", None)
    if (
        not np.isfinite(prec)
        or not isinstance(mzs, (list, tuple, np.ndarray))
        or not isinstance(ints, (list, tuple, np.ndarray))
        or len(mzs) == 0
        or len(mzs) != len(ints)
    ):
        return None, None, float("nan")
    mz_arr = np.asarray(mzs, dtype=np.float64)
    it_arr = np.asarray(ints, dtype=np.float64)
    good = np.isfinite(mz_arr) & np.isfinite(it_arr) & (it_arr > 0)
    if not good.any():
        return None, None, float("nan")
    return mz_arr[good], it_arr[good], prec


def discover_fpnet_5fold(input_root: Any) -> Dict[str, Any]:
    """Locate 5-fold fold-safe FPNet checkpoints, bit indices, and casmi code dir."""
    root_p = Path(input_root)
    folds: List[Path] = []
    if root_p.exists():
        cand = [
            Path(p) for p in glob.glob(str(root_p / "**" / "fpnet_fold*.pt"), recursive=True)
            if _valid_input_path(p)
        ]
        by_name: Dict[str, Path] = {}
        cand.sort(key=lambda p: (0 if "fold-safe-fpnet" in str(p).lower() else 1, len(str(p)), str(p)))
        for p in cand:
            by_name.setdefault(p.name, p)
        folds = [by_name[k] for k in sorted(by_name)]
    fp_bits = locate_first(input_root, "fp_bits.npy")
    fpnet_py = locate_first(input_root, "fpnet.py")
    code_dir = fpnet_py.parent.parent if fpnet_py is not None else None
    return {
        "fold_paths": [str(p) for p in folds],
        "fp_bits_path": str(fp_bits) if fp_bits is not None else None,
        "casmi_code_dir": str(code_dir) if code_dir is not None else None,
    }


def _molecule_fpnet_logits(
    bank: Any,
    spectra_rows: pd.DataFrame,
    chem_mod: Any,
    fpnet_mod: Any,
    merge_spectra_fn: Any,
) -> Optional[np.ndarray]:
    """Compute per-molecule FPNet logits matching c32_analog_fpnet pooling."""
    items_s = []
    specs = []
    for r in spectra_rows.itertuples(index=False):
        mzs, ints, prec = _extract_peak_arrays(r)
        if mzs is None or ints is None:
            continue
        ce = getattr(r, "collision_energy_ev", None)
        try:
            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
            ce_arr = ce_arr[np.isfinite(ce_arr)]
        except Exception:
            ce_arr = np.zeros(0)
        mode = 1 if "pos" in str(getattr(r, "ionization_mode", "pos")).lower() else -1
        adduct = str(getattr(r, "adduct", "") or "")
        ce_val = float(ce_arr.mean()) if len(ce_arr) else float("nan")
        ce_n = int(len(ce_arr)) if len(ce_arr) else 1
        specs.append(dict(mz=mzs, it=ints, mode=mode, adduct=adduct, prec=prec, ce=ce_val, ce_n=ce_n))
    specs = specs[:16]
    if not specs:
        return None
    for s in specs:
        pm, pi = fpnet_mod.prep_peaks(s["mz"], s["it"], s["prec"])
        ok = s["ce"] is not None and np.isfinite(s["ce"])
        items_s.append(dict(
            mz=pm, it=pi, prec=float(s["prec"]), adduct_ix=chem_mod.adduct_index(s["adduct"]),
            ce=float(s["ce"]) if ok else 0.0, ce_known=1.0 if ok else 0.0,
            n_merged=min(int(s.get("ce_n", 1)), 8), mode=float(s["mode"]),
        ))
    items_m = []
    for md in (1, -1):
        grp = [s for s in specs if s["mode"] == md]
        if not grp:
            continue
        mm, ii = merge_spectra_fn([(s["mz"], s["it"]) for s in grp])
        prec_m = float(np.median([s["prec"] for s in grp]))
        pm, pi = fpnet_mod.prep_peaks(mm, ii, prec_m)
        ces = [s["ce"] for s in grp if s["ce"] is not None and np.isfinite(s["ce"])]
        adducts = [s["adduct"] for s in grp]
        ad = max(adducts, key=adducts.count)
        items_m.append(dict(
            mz=pm, it=pi, prec=prec_m, adduct_ix=chem_mod.adduct_index(ad),
            ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
            n_merged=min(sum(max(1, int(s.get("ce_n", 1))) for s in grp), 8), mode=float(md),
        ))
    zs, _ = bank.logits_el(items_s)
    zm, _ = bank.logits_el(items_m)
    return (0.5 * (zs.mean(0) + zm.mean(0))).astype(np.float32)


def _parallel_raw_fps(
    unique_smiles: Sequence[str],
    fp_cache: BoundedLRUCache,
    raw_fp_fn: Callable[[str], Optional[np.ndarray]],
    bits: np.ndarray,
    max_workers: int = 4,
) -> None:
    """Populate `fp_cache` with bitpacked uint8 fingerprints using parallel RDKit threads."""
    uncached = [s for s in dict.fromkeys(unique_smiles) if s not in fp_cache]
    if not uncached:
        return

    def _compute(smi: str) -> Tuple[str, Optional[np.ndarray]]:
        try:
            vec = raw_fp_fn(smi)
            if vec is None:
                return smi, None
            sel = np.asarray(vec)[bits]
            return smi, np.packbits((sel > 0).astype(np.uint8), bitorder="little")
        except Exception:
            return smi, None

    if len(uncached) >= 16 and max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for smi, arr in pool.map(_compute, uncached):
                fp_cache.set(smi, arr)
    else:
        for smi in uncached:
            k, arr = _compute(smi)
            fp_cache.set(k, arr)


def unpack_fp_batch(
    smiles_list: Sequence[str],
    fp_cache: BoundedLRUCache,
    nbits: int,
) -> Tuple[List[int], Optional[np.ndarray]]:
    """Unpack bitpacked uint8 (or pass through float32) cached fingerprints into float32 (N, nbits)."""
    valid_pos: List[int] = []
    entries: List[Tuple[str, np.ndarray]] = []
    for idx, smi in enumerate(smiles_list):
        val = fp_cache.get(smi)
        if val is None:
            continue
        if isinstance(val, tuple) and len(val) == 2 and isinstance(val[0], np.ndarray):
            valid_pos.append(idx)
            entries.append(("packed", val[0]))
        elif isinstance(val, np.ndarray):
            if val.dtype == np.uint8 and len(val) != nbits:
                valid_pos.append(idx)
                entries.append(("packed", val))
            elif len(val) >= nbits:
                valid_pos.append(idx)
                entries.append(("raw", val[:nbits].astype(np.float32)))
    if not entries:
        return [], None
    if all(kind == "packed" for kind, _ in entries):
        stacked_u8 = np.stack([arr for _, arr in entries])
        F = np.unpackbits(stacked_u8, axis=1, bitorder="little")[:, :nbits].astype(np.float32)
        return valid_pos, F
    rows: List[np.ndarray] = []
    for kind, arr in entries:
        if kind == "packed":
            rows.append(np.unpackbits(arr[None, :], axis=1, bitorder="little")[0, :nbits].astype(np.float32))
        else:
            rows.append(arr)
    return valid_pos, np.stack(rows)


def within_list_z(values: Sequence[float]) -> np.ndarray:
    """Zero-mean, unit-std normalization over finite entries; non-finite mapped to 0."""
    arr = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(arr)
    if ok.sum() < 2:
        return np.zeros(len(arr), dtype=np.float64)
    sd = float(np.std(arr[ok]))
    if sd < 1e-9:
        return np.zeros(len(arr), dtype=np.float64)
    mu = float(np.mean(arr[ok]))
    out = np.zeros(len(arr), dtype=np.float64)
    out[ok] = (arr[ok] - mu) / sd
    return out


def build_joint_v80_fp_scores(
    base_src: Any,
    outsider_src: Optional[Any] = None,
    weight_v80: float = 0.35,
    weight_fpnet5: float = 0.65,
) -> Dict[str, Dict[str, float]]:
    """Jointly z-normalize raw v80 & FPNet5 scores across combined base + outsider candidates."""
    def _load_df(src: Any) -> Optional[pd.DataFrame]:
        if src is None:
            return None
        if isinstance(src, pd.DataFrame):
            return src
        p = Path(src)
        return pd.read_parquet(p) if p.is_file() else None

    frames = [df for df in (_load_df(base_src), _load_df(outsider_src)) if df is not None and len(df)]
    if not frames:
        return {}

    per_mol: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for df in frames:
        v80_col = "v80_score" if "v80_score" in df.columns else ("neural_score" if "neural_score" in df.columns else None)
        fp_col = "fpnet5_score" if "fpnet5_score" in df.columns else None
        if v80_col is None and fp_col is None:
            continue
        mids = df["molecule_id"].astype(str).tolist()
        smis = df["smiles"].astype(str).tolist()
        v80_vals = pd.to_numeric(df[v80_col], errors="coerce").to_numpy(dtype=np.float64) if v80_col else np.full(len(df), np.nan)
        fp_vals = pd.to_numeric(df[fp_col], errors="coerce").to_numpy(dtype=np.float64) if fp_col else np.full(len(df), np.nan)
        for mid, smi, v_val, f_val in zip(mids, smis, v80_vals, fp_vals):
            d = per_mol.setdefault(mid, {})
            prev_v, prev_f = d.get(smi, (math.nan, math.nan))
            if math.isfinite(v_val) and (not math.isfinite(prev_v) or v_val > prev_v):
                prev_v = float(v_val)
            if math.isfinite(f_val) and (not math.isfinite(prev_f) or f_val > prev_f):
                prev_f = float(f_val)
            d[smi] = (prev_v, prev_f)

    out: Dict[str, Dict[str, float]] = {}
    for mid, cand_map in per_mol.items():
        if not cand_map:
            continue
        smis = list(cand_map.keys())
        v_arr = np.array([cand_map[s][0] for s in smis], dtype=np.float64)
        f_arr = np.array([cand_map[s][1] for s in smis], dtype=np.float64)
        v_ok = np.isfinite(v_arr)
        f_ok = np.isfinite(f_arr)
        n_v = int(v_ok.sum())
        n_f = int(f_ok.sum())
        zv = within_list_z(v_arr)
        zf = within_list_z(f_arr)

        res_mid: Dict[str, float] = {}
        for i, smi in enumerate(smis):
            has_v = bool(v_ok[i])
            has_f = bool(f_ok[i])
            if has_v and has_f and n_v >= 2 and n_f >= 2:
                res_mid[smi] = float(weight_v80) * float(zv[i]) + float(weight_fpnet5) * float(zf[i])
            elif has_v:
                res_mid[smi] = float(zv[i]) if n_v >= 2 else float(v_arr[i])
            elif has_f:
                res_mid[smi] = float(zf[i]) if n_f >= 2 else float(f_arr[i])
        if res_mid:
            out[mid] = res_mid
    return out


def score_parquet_with_fpnet5(
    evidence_parquet: Any,
    queries_parquet: Any,
    output_parquet: Any,
    fold_paths: Sequence[str],
    fp_bits_path: str,
    casmi_code_dir: str,
    weight_v80: float = 0.35,
    weight_fpnet5: float = 0.65,
    device: str = "cuda",
    overwrite_neural_score: bool = False,
) -> Dict[str, Any]:
    """Score candidate parquet rows using 5-fold FPNet ModelBank without clobbering neural_score unless requested."""
    assert torch is not None, "PyTorch required for FPNet scoring"
    if casmi_code_dir not in sys.path:
        sys.path.insert(0, str(casmi_code_dir))
    from casmi import chem, fpnet
    from casmi.spectra import merge_spectra

    dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    bank = fpnet.ModelBank(list(fold_paths), device=dev)
    bits = np.load(fp_bits_path)
    assert bank.nbits == len(bits), f"FPNet nbits {bank.nbits} != {len(bits)}"

    ev = pd.read_parquet(evidence_parquet)
    q_df = pd.read_parquet(queries_parquet)
    q_df["molecule_id"] = q_df["molecule_id"].astype(str)
    q_by_mid = {mid: grp for mid, grp in q_df.groupby("molecule_id", sort=False)}
    fp_cache = BoundedLRUCache(150_000)
    z_cache: Dict[str, Optional[np.ndarray]] = {}

    if "processed" in ev.columns:
        proc_mask = ev["processed"].astype(bool)
    else:
        proc_mask = pd.Series(True, index=ev.index)
    active_smiles = ev.loc[proc_mask, "smiles"].astype(str).tolist()
    _parallel_raw_fps(active_smiles, fp_cache, chem.raw_fingerprint, bits, max_workers=4)

    n_rows = len(ev)
    fp5_raw = np.full(n_rows, np.nan, dtype=np.float64)
    v80_col = "v80_score" if "v80_score" in ev.columns else ("neural_score" if "neural_score" in ev.columns else None)
    v80_raw = (
        pd.to_numeric(ev[v80_col], errors="coerce").to_numpy(dtype=np.float64)
        if v80_col is not None else np.zeros(n_rows, dtype=np.float64)
    )
    blended = v80_raw.copy()
    v80_z_all = np.zeros(n_rows, dtype=np.float64)
    fp5_z_all = np.zeros(n_rows, dtype=np.float64)

    n_scored_mids = 0
    for mid, idx in ev.groupby("molecule_id", sort=False).groups.items():
        mid_s = str(mid)
        pos = np.asarray(list(idx), dtype=np.int64)
        if "processed" in ev.columns and not bool(ev["processed"].iloc[pos[0]]):
            continue
        sub_q = q_by_mid.get(mid_s)
        if sub_q is None:
            continue
        if mid_s not in z_cache:
            try:
                z_cache[mid_s] = _molecule_fpnet_logits(bank, sub_q, chem, fpnet, merge_spectra)
            except Exception:
                z_cache[mid_s] = None
        z_mol = z_cache[mid_s]
        if z_mol is None:
            continue
        smis = ev["smiles"].iloc[pos].astype(str).tolist()
        _parallel_raw_fps(smis, fp_cache, chem.raw_fingerprint, bits, max_workers=4)
        rel_pos, F = unpack_fp_batch(smis, fp_cache, len(bits))
        if F is not None and rel_pos:
            scores = (F @ z_mol).astype(np.float64)
            fp5_raw[pos[rel_pos]] = scores
            n_scored_mids += 1

        z_fp5 = within_list_z(fp5_raw[pos])
        z_v80 = within_list_z(v80_raw[pos])
        v80_z_all[pos] = z_v80
        fp5_z_all[pos] = z_fp5
        if np.isfinite(fp5_raw[pos]).any():
            blended[pos] = float(weight_v80) * z_v80 + float(weight_fpnet5) * z_fp5

    out = ev.copy()
    out["v80_score"] = v80_raw.astype(np.float32)
    out["fpnet5_score"] = fp5_raw.astype(np.float32)
    out["v80_z"] = v80_z_all.astype(np.float32)
    out["fpnet5_z"] = fp5_z_all.astype(np.float32)
    out["v80_fp_blend"] = blended.astype(np.float32)
    if overwrite_neural_score and np.isfinite(fp5_raw).any():
        out["neural_score"] = blended.astype(np.float32)
    out.to_parquet(output_parquet, index=False)
    return {
        "status": "ok",
        "rows": int(n_rows),
        "molecules_scored": int(n_scored_mids),
        "n_folds": len(fold_paths),
        "device": dev,
        "overwrite_neural_score": bool(overwrite_neural_score),
    }


def _make_v80_preranker(
    bundle_dir: str,
    queries_df: pd.DataFrame,
    device: str = "cuda",
) -> Optional[Callable[[str, Sequence[str]], np.ndarray]]:
    """Load OURS_BUNDLE once inside subprocess for fast 2048-bit pre-ranking."""
    if torch is None or not bundle_dir or not Path(bundle_dir).is_dir():
        return None
    import importlib.util
    import types

    pkg = "_casmi_v80_sp"
    p = types.ModuleType(pkg)
    p.__path__ = [str(bundle_dir)]
    sys.modules[pkg] = p
    for nm in ("features", "model"):
        spec = importlib.util.spec_from_file_location(f"{pkg}.{nm}", Path(bundle_dir) / f"{nm}.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    feat = sys.modules[f"{pkg}.features"]
    cls = sys.modules[f"{pkg}.model"].SpectrumCandidateModel
    cfg = json.loads((Path(bundle_dir) / "config.json").read_text())
    dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    model = cls(cfg).to(dev)
    ck = torch.load(Path(bundle_dir) / "final_model.pt", map_location=dev, weights_only=True)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    q = queries_df.copy()
    q["molecule_id"] = q["molecule_id"].astype(str)
    spec_embeds: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    with torch.inference_mode():
        for mid, sub in q.groupby("molecule_id", sort=False):
            recs = []
            for row in sub.itertuples(index=False):
                try:
                    pk, n = feat.peaks(row.ms2_mzs, row.ms2_normalized_intensities, row.precursor_mz, cfg["max_peaks"])
                    if n < cfg["min_peaks"]:
                        continue
                    m, a = feat.metadata(row.precursor_mz, row.adduct, row.ionization_mode, row.collision_energy_ev)
                    recs.append((pk, n, m, a))
                except (ValueError, TypeError):
                    continue
            if not recs:
                continue
            x = torch.tensor(np.stack([v[0] for v in recs]), device=dev)
            lengths = torch.tensor([v[1] for v in recs], device=dev, dtype=torch.long)
            meta = torch.tensor(np.stack([v[2] for v in recs]), device=dev)
            adduct = torch.tensor([v[3] for v in recs], device=dev, dtype=torch.long)
            Z, P = model.encode_spectra(x, lengths, meta, adduct)
            spec_embeds[str(mid)] = (Z, P)

    fp_bits = int(cfg["fp_bits"])
    temp = float(cfg["temperature"])
    fp_w = float(cfg["fp_score_weight"])
    fp_cache = BoundedLRUCache(150_000)

    def _struct_fp(smi: str) -> Tuple[str, Optional[np.ndarray]]:
        try:
            return smi, feat.structure(smi, fp_bits)[-1].astype(np.float32)
        except Exception:
            return smi, None

    def _score(mid: str, cand_smiles: Sequence[str]) -> np.ndarray:
        out = np.full(len(cand_smiles), np.nan, dtype=np.float64)
        ep = spec_embeds.get(str(mid))
        if ep is None or not cand_smiles:
            return out
        uncached = [s for s in dict.fromkeys(cand_smiles) if s not in fp_cache]
        if uncached:
            if len(uncached) >= 16:
                with ThreadPoolExecutor(max_workers=4) as pool:
                    for s, v in pool.map(_struct_fp, uncached):
                        fp_cache.set(s, v)
            else:
                for s in uncached:
                    k, v = _struct_fp(s)
                    fp_cache.set(k, v)
        idx_ok, vecs = [], []
        for i, s in enumerate(cand_smiles):
            v = fp_cache.get(s)
            if v is not None:
                idx_ok.append(i)
                vecs.append(v)
        if not vecs:
            return out
        Z, P = ep
        with torch.inference_mode():
            F = torch.tensor(np.stack(vecs), device=dev, dtype=torch.float32)
            M = model.encode_molecules(F)
            cos = (Z @ M.T).mean(0)
            fps = (P @ F.T / fp_bits).mean(0)
            sc = (cos / temp + fp_w * fps).cpu().numpy()
        out[idx_ok] = sc
        return out

    return _score


def _load_superpool_index(input_root: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load mass-sorted SuperPool from natural_products, coconut_index, and dreams_np."""
    mass_parts, smi_parts, key_parts, src_parts = [], [], [], []

    np_path = locate_first(input_root, "natural_products.parquet")
    if np_path is not None and np_path.is_file():
        import pyarrow.parquet as pq
        cols = pq.read_schema(np_path).names
        m_col = next((c for c in ("mono_mass", "exact_mass", "monoisotopic_mass") if c in cols), None)
        s_col = next((c for c in ("smiles", "normalized_smiles") if c in cols), None)
        k_col = next((c for c in ("scorer_key", "ik14", "inchikey14") if c in cols), None)
        if m_col and s_col:
            use = [c for c in (m_col, s_col, k_col) if c is not None]
            df = pd.read_parquet(np_path, columns=use)
            m = pd.to_numeric(df[m_col], errors="coerce").to_numpy(dtype=np.float64)
            s = df[s_col].astype(str).to_numpy()
            k = df[k_col].astype(str).str[:14].to_numpy() if k_col else np.array([""] * len(df), dtype=object)
            ok = np.isfinite(m) & (m > 0) & (df[s_col].notna().to_numpy())
            mass_parts.append(m[ok]); smi_parts.append(s[ok]); key_parts.append(k[ok])
            src_parts.append(np.full(int(ok.sum()), "superpool_np", dtype=object))

    coco_path = locate_first(input_root, "coconut_index.parquet")
    if coco_path is not None and coco_path.is_file():
        import pyarrow.parquet as pq
        cols = pq.read_schema(coco_path).names
        m_col = next((c for c in ("mono_mass", "exact_mass", "monoisotopic_mass") if c in cols), None)
        s_col = next((c for c in ("smiles_coconut", "smiles", "normalized_smiles") if c in cols), None)
        k_col = next((c for c in ("inchikey14", "ik14", "scorer_key") if c in cols), None)
        if m_col and s_col:
            use = [c for c in (m_col, s_col, k_col) if c is not None]
            df = pd.read_parquet(coco_path, columns=use)
            m = pd.to_numeric(df[m_col], errors="coerce").to_numpy(dtype=np.float64)
            s = df[s_col].astype(str).to_numpy()
            k = df[k_col].astype(str).str[:14].to_numpy() if k_col else np.array([""] * len(df), dtype=object)
            ok = np.isfinite(m) & (m > 0) & (df[s_col].notna().to_numpy())
            mass_parts.append(m[ok]); smi_parts.append(s[ok]); key_parts.append(k[ok])
            src_parts.append(np.full(int(ok.sum()), "superpool_coconut", dtype=object))

    dm_path = locate_first(input_root, "dreams_np_mass.npy")
    ds_path = locate_first(input_root, "dreams_np_smiles.npy")
    if dm_path is not None and ds_path is not None:
        m = np.load(dm_path).astype(np.float64)
        s = np.load(ds_path, allow_pickle=True).astype(object)
        n = min(len(m), len(s))
        m, s = m[:n], s[:n]
        ok = np.isfinite(m) & (m > 0) & pd.notna(s)
        mass_parts.append(m[ok]); smi_parts.append(s[ok].astype(str))
        key_parts.append(np.array([""] * int(ok.sum()), dtype=object))
        src_parts.append(np.full(int(ok.sum()), "superpool_dreams_np", dtype=object))

    if not mass_parts:
        empty_f = np.zeros(0, dtype=np.float64)
        empty_o = np.zeros(0, dtype=object)
        return empty_f, empty_o, empty_o, empty_o

    all_m = np.concatenate(mass_parts)
    all_s = np.concatenate(smi_parts)
    all_k = np.concatenate(key_parts)
    all_src = np.concatenate(src_parts)
    order = np.argsort(all_m, kind="stable")
    return all_m[order], all_s[order], all_k[order], all_src[order]


def collect_superpool_outsiders(
    evidence_df: pd.DataFrame,
    queries_df: pd.DataFrame,
    input_root: Any,
    existing_outsiders_df: Optional[pd.DataFrame] = None,
    scorer_v80_fn: Optional[Callable[[str, Sequence[str]], np.ndarray]] = None,
    scorer_fpnet5_fn: Optional[Callable[[str, Sequence[str]], np.ndarray]] = None,
    topk: int = 25,
    prerank_k: int = 64,
    thin_pool_threshold: int = 30,
    thin_max_window: int = 256,
    ppm: float = 12.0,
    v2_pool_counts: Optional[Dict[str, int]] = None,
    canon_fn: Callable[[Any], Optional[str]] = canon_k14,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Bounded SuperPool outsider expansion using v2_pool thin-molecule detection & fast v80 pre-ranking."""
    cols = ["molecule_id", "smiles", "metric_key", "source", "source_rank", "baseline_rank", "processed"]
    sp_mass, sp_smi, sp_key, sp_src = _load_superpool_index(input_root)
    if len(sp_mass) == 0:
        return pd.DataFrame(columns=cols), {"status": "no_superpool_files", "added": 0}

    q = queries_df.copy()
    q["molecule_id"] = q["molecule_id"].astype(str)
    if "nm" not in q.columns:
        prec = pd.to_numeric(q["precursor_mz"], errors="coerce")
        fallback_delta = pd.Series(
            np.where(q["ionization_mode"].astype(str).str.lower().str.startswith("pos"), 1.007276, -1.007276),
            index=q.index,
            dtype=np.float64,
        )
        delta = q["adduct"].astype(str).map(ADDUCT_DELTA).fillna(fallback_delta)
        q["nm"] = prec - delta
    nm_by_mid = {
        str(k): float(v)
        for k, v in q.loc[np.isfinite(q["nm"]) & (q["nm"] > 50)].groupby("molecule_id")["nm"].median().items()
    }

    if v2_pool_counts is None:
        v2_pool_counts = {}
        pm_path = locate_first(input_root, "pool_meta.parquet")
        if pm_path is not None and pm_path.is_file():
            try:
                pm = pd.read_parquet(pm_path, columns=["mass"])
                pm_mass = np.sort(pd.to_numeric(pm["mass"], errors="coerce").dropna().to_numpy(dtype=np.float64))
                for mid_s, nm_v in nm_by_mid.items():
                    tol = nm_v * ppm * 1e-6
                    lo = int(np.searchsorted(pm_mass, nm_v - tol, "left"))
                    hi = int(np.searchsorted(pm_mass, nm_v + tol, "right"))
                    v2_pool_counts[mid_s] = hi - lo
            except Exception:
                v2_pool_counts = {}

    taken_keys: Dict[str, set] = {}
    max_base_rank: Dict[str, int] = {}
    if "processed" in evidence_df.columns:
        act_ev = evidence_df[evidence_df["processed"].astype(bool)]
    else:
        act_ev = evidence_df
    for mid, grp in act_ev.groupby("molecule_id", sort=False):
        ms = str(mid)
        ks = set()
        if "metric_key" in grp.columns:
            ks.update(str(k)[:14] for k in grp["metric_key"].dropna().astype(str) if len(str(k)) >= 14)
        for s in grp["smiles"].dropna().astype(str):
            ck = canon_fn(s)
            if ck:
                ks.add(ck)
        taken_keys[ms] = ks
        max_base_rank[ms] = int(grp["baseline_rank"].max()) if "baseline_rank" in grp.columns and len(grp) else 25

    if existing_outsiders_df is not None and len(existing_outsiders_df):
        for mid, grp in existing_outsiders_df.groupby("molecule_id", sort=False):
            ms = str(mid)
            ks = taken_keys.setdefault(ms, set())
            if "metric_key" in grp.columns:
                ks.update(str(k)[:14] for k in grp["metric_key"].dropna().astype(str) if len(str(k)) >= 14)
            for s in grp["smiles"].dropna().astype(str):
                ck = canon_fn(s)
                if ck:
                    ks.add(ck)
            if "baseline_rank" in grp.columns and len(grp):
                max_base_rank[ms] = max(max_base_rank.get(ms, 25), int(grp["baseline_rank"].max()))

    shortlists: Dict[str, List[Tuple[str, str, str, float]]] = {}
    thin_mols, preranked_mols = 0, 0
    for mid in list(taken_keys.keys()):
        nm = nm_by_mid.get(mid)
        if not nm or nm <= 50:
            continue
        tol = float(nm) * float(ppm) * 1e-6
        lo = int(np.searchsorted(sp_mass, nm - tol, "left"))
        hi = int(np.searchsorted(sp_mass, nm + tol, "right"))
        if hi <= lo:
            continue
        taken = taken_keys[mid]
        seen_local = set(taken)
        cand_rows: List[Tuple[str, str, str, float]] = []
        sub_m, sub_s, sub_k, sub_src = sp_mass[lo:hi], sp_smi[lo:hi], sp_key[lo:hi], sp_src[lo:hi]
        ppm_ord = np.argsort(np.abs(sub_m - nm) / nm * 1e6, kind="stable")
        for idx_i in ppm_ord:
            smi = str(sub_s[idx_i]).strip()
            if not smi or smi in _C2_BAD_SMILES:
                continue
            pre_k = str(sub_k[idx_i])[:14]
            if pre_k and pre_k in seen_local:
                continue
            ck = canon_fn(smi)
            if not ck or ck in seen_local:
                continue
            seen_local.add(ck)
            if pre_k:
                seen_local.add(pre_k)
            err = abs(float(sub_m[idx_i]) - nm) / nm * 1e6
            cand_rows.append((smi, ck, str(sub_src[idx_i]), err))
        if not cand_rows:
            continue

        pool_cnt = v2_pool_counts.get(mid, 999)
        if pool_cnt < int(thin_pool_threshold):
            thin_mols += 1
            shortlists[mid] = cand_rows[:int(thin_max_window)]
        elif scorer_v80_fn is not None and len(cand_rows) > int(prerank_k):
            preranked_mols += 1
            sc_v80 = np.asarray(scorer_v80_fn(mid, [r[0] for r in cand_rows]), dtype=np.float64)
            sc_v80_sort = np.where(np.isfinite(sc_v80), sc_v80, -1e9)
            keep_ord = np.argsort(-sc_v80_sort, kind="stable")[:int(prerank_k)]
            shortlists[mid] = [cand_rows[j] for j in keep_ord]
        else:
            preranked_mols += 1
            shortlists[mid] = cand_rows[:int(prerank_k)]

    out_rows = []
    for mid, items in shortlists.items():
        smis = [t[0] for t in items]
        if scorer_fpnet5_fn is not None and len(items) > 1:
            sc_fp = np.asarray(scorer_fpnet5_fn(mid, smis), dtype=np.float64)
            if scorer_v80_fn is not None and len(items) <= int(thin_max_window):
                sc_v = np.asarray(scorer_v80_fn(mid, smis), dtype=np.float64)
                z_fp = within_list_z(sc_fp)
                z_v = within_list_z(sc_v)
                valid_both = np.isfinite(sc_fp) & np.isfinite(sc_v)
                valid_fp = np.isfinite(sc_fp)
                valid_v = np.isfinite(sc_v)
                blend = np.where(
                    valid_both,
                    0.65 * z_fp + 0.35 * z_v,
                    np.where(valid_fp, z_fp, np.where(valid_v, z_v, -1e9)),
                )
            else:
                blend = np.where(np.isfinite(sc_fp), sc_fp, -1e9)
            ord_idx = np.argsort(-blend, kind="stable")[:int(topk)]
        elif scorer_v80_fn is not None and len(items) > 1:
            sc_v = np.asarray(scorer_v80_fn(mid, smis), dtype=np.float64)
            ord_idx = np.argsort(-np.where(np.isfinite(sc_v), sc_v, -1e9), kind="stable")[:int(topk)]
        else:
            ord_idx = np.arange(min(len(items), int(topk)))

        start_rank = max_base_rank.get(mid, 25)
        for rank_off, j in enumerate(ord_idx, 1):
            smi, ck, src, _ = items[int(j)]
            out_rows.append((mid, smi, ck, src, rank_off, start_rank + rank_off, True))

    new_df = pd.DataFrame(out_rows, columns=cols)
    diag = {
        "status": "ok",
        "superpool_size": int(len(sp_mass)),
        "molecules_with_window": int(len(shortlists)),
        "thin_full_molecules": int(thin_mols),
        "v80_preranked_molecules": int(preranked_mols),
        "added_candidates": int(len(new_df)),
    }
    return new_df, diag


FPNET5_SUBPROCESS_SCRIPT = '''"""Isolated GPU subprocess: 5-fold FPNet, SuperPool outsiders, optional Spec2FP & DreaMS."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

work_dir = Path(sys.argv[2]).resolve()
for _p in ('/kaggle/working', str(work_dir)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import private_safe_v3 as ps

def main():
    mode = sys.argv[1]
    if mode == 'score_parquet':
        _, work, inp, ev_p, q_p, out_p, w_v80, w_fp5, dev, overwrite_flag = sys.argv[1:11]
        info = ps.discover_fpnet_5fold(inp)
        assert info['fold_paths'] and info['fp_bits_path'] and info['casmi_code_dir'], f"Missing FPNet assets: {info}"
        rep = ps.score_parquet_with_fpnet5(
            ev_p, q_p, out_p,
            fold_paths=info['fold_paths'],
            fp_bits_path=info['fp_bits_path'],
            casmi_code_dir=info['casmi_code_dir'],
            weight_v80=float(w_v80),
            weight_fpnet5=float(w_fp5),
            device=dev,
            overwrite_neural_score=(overwrite_flag == '1'),
        )
        (Path(work) / 'fpnet5_stage_report.json').write_text(json.dumps(rep, indent=2))
        print('FPNET5_PARQUET', json.dumps(rep), flush=True)
    elif mode == 'collect_superpool':
        _, work, inp, ev_p, out_ev_p, q_p, bundle_dir, topk, prerank_k, thin_thr, dev = sys.argv[1:12]
        ev_df = pd.read_parquet(ev_p)
        q_df = pd.read_parquet(q_p)
        ex_out_df = pd.read_parquet(out_ev_p) if Path(out_ev_p).is_file() else None
        v80_fn = ps._make_v80_preranker(bundle_dir, q_df, device=dev) if bundle_dir not in ('', '-') else None

        info = ps.discover_fpnet_5fold(inp)
        fp5_fn = None
        if info['fold_paths'] and info['fp_bits_path'] and info['casmi_code_dir']:
            import torch
            if info['casmi_code_dir'] not in sys.path:
                sys.path.insert(0, info['casmi_code_dir'])
            from casmi import chem, fpnet
            from casmi.spectra import merge_spectra
            d = dev if (dev == 'cuda' and torch.cuda.is_available()) else 'cpu'
            bank = fpnet.ModelBank(info['fold_paths'], device=d)
            bits = np.load(info['fp_bits_path'])
            q_tmp = q_df.copy()
            q_tmp['molecule_id'] = q_tmp['molecule_id'].astype(str)
            q_by_mid = {m: g for m, g in q_tmp.groupby('molecule_id', sort=False)}
            fp_cache = ps.BoundedLRUCache(150_000)
            z_cache = {}

            def _score_fp5(mid, smis):
                out = np.full(len(smis), np.nan, dtype=np.float64)
                if mid not in z_cache:
                    sub_q = q_by_mid.get(str(mid))
                    z_cache[mid] = ps._molecule_fpnet_logits(bank, sub_q, chem, fpnet, merge_spectra) if sub_q is not None else None
                z = z_cache[mid]
                if z is None:
                    return out
                ps._parallel_raw_fps(smis, fp_cache, chem.raw_fingerprint, bits, max_workers=4)
                idx_ok, F = ps.unpack_fp_batch(smis, fp_cache, len(bits))
                if F is not None and idx_ok:
                    out[idx_ok] = (F @ z).astype(np.float64)
                return out

            fp5_fn = _score_fp5

        new_sp, diag = ps.collect_superpool_outsiders(
            ev_df, q_df, inp, existing_outsiders_df=ex_out_df,
            scorer_v80_fn=v80_fn, scorer_fpnet5_fn=fp5_fn,
            topk=int(topk), prerank_k=int(prerank_k), thin_pool_threshold=int(thin_thr),
        )
        if len(new_sp):
            merged = pd.concat([ex_out_df, new_sp], ignore_index=True) if (ex_out_df is not None and len(ex_out_df)) else new_sp
            merged.to_parquet(out_ev_p, index=False)
        (Path(work) / 'superpool_outsiders_report.json').write_text(json.dumps(diag, indent=2))
        print('SUPERPOOL_OUTSIDERS', json.dumps(diag), flush=True)
    elif mode == 'score_spec2fp':
        _, work, inp, cands_p, q_p, out_p, dev = sys.argv[1:8]
        rep = ps._score_spec2fp_worker(inp, cands_p, q_p, out_p, device=dev, work_dir=work)
        (Path(work) / 'spec2fp_stage_report.json').write_text(json.dumps(rep, indent=2))
        print('SPEC2FP_STAGE', json.dumps(rep), flush=True)
    elif mode == 'score_dreams':
        _, work, inp, cands_p, q_p, out_p, dev = sys.argv[1:8]
        rep = ps._score_dreams_worker(inp, cands_p, q_p, out_p, device=dev)
        (Path(work) / 'dreams_stage_report.json').write_text(json.dumps(rep, indent=2))
        print('DREAMS_STAGE', json.dumps(rep), flush=True)
    elif mode == 'score_spec2smiles':
        _, work, inp, cands_p, q_p, lib_p, out_p, dn_p, dev, beam_sz = sys.argv[1:11]
        rep = ps._score_spec2smiles_worker(
            inp, cands_p, q_p, None if lib_p == '-' else lib_p,
            out_p, dn_p, device=dev, beam_size=int(beam_sz), work_dir=work,
        )
        (Path(work) / 'spec2smiles_stage_report.json').write_text(json.dumps(rep, indent=2))
        print('SPEC2SMILES_STAGE', json.dumps(rep), flush=True)

if __name__ == '__main__':
    main()
'''


def _run_subprocess_script(
    script_path: Path,
    args: Sequence[str],
    work_dir: Path,
    timeout_s: float = 900.0,
) -> subprocess.CompletedProcess:
    script_path.write_text(FPNET5_SUBPROCESS_SCRIPT, encoding="utf-8")
    env = {**os.environ, "PYTHONHASHSEED": "0"}
    proc = subprocess.run(
        [sys.executable, "-B", str(script_path), *args],
        cwd=str(work_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=max(60.0, float(timeout_s)),
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"private_safe_v3 subprocess ({args[0]}) failed ({proc.returncode}): "
            f"{proc.stdout[-500:]}\n{proc.stderr[-800:]}"
        )
    return proc


def run_fpnet5_subprocess(
    work_dir: Any,
    input_root: Any,
    evidence_parquet: Any,
    queries_parquet: Any,
    output_parquet: Any,
    weight_v80: float = 0.35,
    weight_fpnet5: float = 0.65,
    device: str = "cuda",
    timeout_s: float = 900.0,
    overwrite_neural_score: bool = False,
) -> Dict[str, Any]:
    """Run 5-fold FPNet scoring in a subprocess so CUDA memory frees immediately on exit."""
    w = Path(work_dir).resolve()
    script_p = w / "_psv3_subproc_runner.py"
    _run_subprocess_script(
        script_p,
        [
            "score_parquet", str(w), str(input_root),
            str(Path(evidence_parquet).resolve()), str(Path(queries_parquet).resolve()),
            str(Path(output_parquet).resolve()), str(weight_v80), str(weight_fpnet5), device,
            "1" if overwrite_neural_score else "0",
        ],
        work_dir=w,
        timeout_s=timeout_s,
    )
    rep_p = w / "fpnet5_stage_report.json"
    return json.loads(rep_p.read_text()) if rep_p.is_file() else {"status": "ok"}


def run_superpool_outsiders_subprocess(
    work_dir: Any,
    input_root: Any,
    evidence_parquet: Any,
    outsider_evidence_parquet: Any,
    queries_parquet: Any,
    bundle_dir: str = "-",
    topk: int = 25,
    prerank_k: int = 64,
    thin_pool_threshold: int = 30,
    device: str = "cuda",
    timeout_s: float = 900.0,
) -> Dict[str, Any]:
    """Expand outsider_evidence.parquet with SuperPool candidates inside an isolated subprocess."""
    w = Path(work_dir).resolve()
    script_p = w / "_psv2_subproc_runner.py"
    _run_subprocess_script(
        script_p,
        [
            "collect_superpool", str(w), str(input_root),
            str(Path(evidence_parquet).resolve()), str(Path(outsider_evidence_parquet).resolve()),
            str(Path(queries_parquet).resolve()), str(bundle_dir or "-"),
            str(int(topk)), str(int(prerank_k)), str(int(thin_pool_threshold)), device,
        ],
        work_dir=w,
        timeout_s=timeout_s,
    )
    rep_p = w / "superpool_outsiders_report.json"
    return json.loads(rep_p.read_text()) if rep_p.is_file() else {"status": "ok"}


def _find_opt_asset_v3(name: str, input_root: Any, work_dir: Optional[Any] = None, extra_dir: Optional[Path] = None) -> Optional[Path]:
    if extra_dir is not None:
        p = Path(extra_dir) / name
        if p.is_file():
            return p
    for root in (input_root, work_dir, Path("/kaggle/working")):
        if root is None:
            continue
        rp = Path(root)
        if not rp.exists():
            continue
        hit = locate_first(rp, name)
        if hit is not None:
            return hit
    return None


def _to_np_1d_v3(arr: Any) -> Optional[np.ndarray]:
    if arr is None:
        return None
    if torch is not None and isinstance(arr, torch.Tensor):
        return arr.detach().float().cpu().numpy().reshape(-1)
    return np.asarray(arr, dtype=np.float32).reshape(-1)


def _neutralize_mol_v3(smi: str) -> Optional[Any]:
    if not smi or not isinstance(smi, str) or not _ensure_rdkit():
        return None
    s = smi.strip()
    if not s:
        return None
    try:
        mol = Chem.MolFromSmiles(s)
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        if "." in s or Chem.GetFormalCharge(mol) != 0 or any(a.GetFormalCharge() != 0 for a in mol.GetAtoms()):
            try:
                parent = rdMolStandardize.FragmentParent(mol)
                if parent is not None and parent.GetNumAtoms() > 0:
                    mol = rdMolStandardize.Uncharger().uncharge(parent)
            except Exception:
                pass
        return mol if (mol is not None and mol.GetNumAtoms() > 0) else None
    except Exception:
        return None


def _deterministic_smiles_variants_v3(smi: str, max_variants: int = 5) -> List[str]:
    """Neutralize parent & emit canonical + deterministic RenumberAtoms/rootedAtAtom variants."""
    mol = _neutralize_mol_v3(smi)
    if mol is None:
        return []
    try:
        can = Chem.MolToSmiles(mol, isomericSmiles=False)
    except Exception:
        return []
    if not can:
        return []
    variants = [can]
    seen = {can}
    n_atoms = mol.GetNumAtoms()
    if n_atoms > 1 and max_variants > 1:
        rng = np.random.default_rng(42)
        for k_try in range(16):
            if len(variants) >= max_variants:
                break
            perm = rng.permutation(n_atoms).tolist()
            try:
                m_perm = Chem.RenumberAtoms(mol, perm)
                v_smi = Chem.MolToSmiles(
                    m_perm,
                    isomericSmiles=False,
                    canonical=False,
                    rootedAtAtom=int(k_try % n_atoms),
                )
            except Exception:
                continue
            if v_smi and v_smi not in seen:
                seen.add(v_smi)
                variants.append(v_smi)
    return variants


def _extract_struct_feats_v3(
    smi: str,
    cache: Dict[str, Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, str]]],
    mgen: Optional[Any] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, str]]:
    if smi in cache:
        return cache[smi]
    if not smi or not _ensure_rdkit():
        cache[smi] = None
        return None
    try:
        from rdkit.Chem import AllChem, MACCSkeys
        mol = Chem.MolFromSmiles(str(smi).strip())
        if mol is None or mol.GetNumAtoms() == 0:
            cache[smi] = None
            return None
        if mgen is not None:
            f_m = np.asarray(mgen.GetFingerprintAsNumPy(mol), dtype=np.float32)
        else:
            from rdkit import DataStructs
            bv = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=4096, useChirality=False)
            f_m = np.zeros((4096,), dtype=np.float32)
            DataStructs.ConvertToNumpyArray(bv, f_m)
        mc_bv = MACCSkeys.GenMACCSKeys(mol)
        f_mc = np.asarray(mc_bv, dtype=np.float32)[:167]
        if len(f_mc) < 167:
            f_mc = np.pad(f_mc, (0, 167 - len(f_mc)))
        mol_h = Chem.AddHs(mol)
        elem_vec = np.zeros((len(ELEMENTS_ORDER_V3),), dtype=np.float32)
        for atom in mol_h.GetAtoms():
            idx = _ELEM_IDX_V3.get(atom.GetSymbol())
            if idx is not None:
                elem_vec[idx] += 1.0
        heavy_atoms = int(mol.GetNumHeavyAtoms())
        n_rings = int(rdMolDescriptors.CalcNumRings(mol))
        fml = str(rdMolDescriptors.CalcMolFormula(mol) or "")
        val = (f_m, f_mc, elem_vec, heavy_atoms, n_rings, fml)
        cache[smi] = val
        return val
    except Exception:
        cache[smi] = None
        return None


def _nb_ll_cos_tan_v3(
    p_fp: np.ndarray,
    fp_logits: np.ndarray,
    fp_log_not_p: float,
    p_fp_norm: float,
    p_fp_sq_sum: float,
    f_m: np.ndarray,
) -> Tuple[float, float, float]:
    nbits = len(p_fp)
    if len(f_m) != nbits or p_fp_norm <= 1e-12:
        return math.nan, math.nan, math.nan
    dot = float(np.dot(p_fp, f_m))
    f_norm = float(np.linalg.norm(f_m))
    f_sq = float(np.dot(f_m, f_m))
    cos_m = dot / (p_fp_norm * f_norm) if f_norm > 1e-12 else math.nan
    denom = p_fp_sq_sum + f_sq - dot
    tan_m = dot / denom if denom > 1e-12 else math.nan
    nb_ll = (float(np.dot(f_m.astype(np.float64), fp_logits)) + fp_log_not_p) / float(nbits)
    return cos_m, tan_m, nb_ll


def _compute_within_formula_z_df_v3(
    df: pd.DataFrame, score_col: str, formula_col: str = "_mol_formula"
) -> np.ndarray:
    n = len(df)
    out = np.full((n,), np.nan, dtype=np.float64)
    if n == 0:
        return out
    scores = pd.to_numeric(df[score_col], errors="coerce").to_numpy(dtype=np.float64)
    fmls = df[formula_col].fillna("").astype(str).tolist()
    mids = df["molecule_id"].astype(str).tolist()
    groups: Dict[Tuple[str, str], List[int]] = {}
    for i in range(n):
        if not math.isfinite(scores[i]):
            continue
        f_s = fmls[i]
        if not f_s:
            out[i] = 0.0
            continue
        groups.setdefault((mids[i], f_s), []).append(i)
    for idxs in groups.values():
        if len(idxs) < 2:
            out[idxs[0]] = 0.0
            continue
        vals = scores[idxs]
        mu = float(np.mean(vals))
        sd = max(float(np.std(vals)), 1e-6)
        out[idxs] = (vals - mu) / sd
    return out


def _align_query_spectra_df_v3(sub: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in sub.itertuples(index=False):
        pol_raw = getattr(r, "polarity", getattr(r, "ionization_mode", getattr(r, "ion_mode", "positive")))
        pol = "negative" if ("neg" in str(pol_raw).lower() or str(pol_raw).strip().startswith("-")) else "positive"
        default_add = "[M+H]+" if pol == "positive" else "[M-H]-"
        add_raw = getattr(r, "adduct", None)
        add = str(add_raw).strip() if (add_raw is not None and str(add_raw).strip() not in ("", "nan", "None")) else default_add
        inst_raw = getattr(r, "instrument", getattr(r, "instrument_type", "None/Unknown"))
        inst = str(inst_raw).strip() if (inst_raw is not None and str(inst_raw).strip() not in ("", "nan", "None")) else "None/Unknown"
        pmz = _safe_float(getattr(r, "precursor_mz", math.nan))
        if not math.isfinite(pmz) or pmz <= 0.0:
            pmz = 200.0
        ce_raw = getattr(r, "ce", getattr(r, "collision_energy_ev", 0.0))
        try:
            ce_v = float(np.nanmean(np.atleast_1d(np.asarray(ce_raw, dtype=float)))) if ce_raw is not None else 0.0
        except Exception:
            ce_v = 0.0
        if not math.isfinite(ce_v):
            ce_v = 0.0
        nm = _safe_float(getattr(r, "neutral_mass", math.nan))
        if not math.isfinite(nm) or nm <= 0.0:
            delta = ADDUCT_DELTA.get(add, 1.007276 if pol == "positive" else -1.007276)
            nm = float(pmz) - float(delta)
        mz_raw = getattr(r, "mz", getattr(r, "ms2_mzs", []))
        int_raw = getattr(r, "inten", getattr(r, "ms2_normalized_intensities", []))
        mzs = np.asarray(mz_raw if mz_raw is not None else [], dtype=np.float32).ravel()
        ints = np.asarray(int_raw if int_raw is not None else [], dtype=np.float32).ravel()
        n = min(len(mzs), len(ints))
        mzs, ints = mzs[:n], ints[:n]
        valid = np.isfinite(mzs) & np.isfinite(ints) & (mzs > 0.0) & (ints > 0.0) & (mzs <= pmz + 5.0)
        mzs, ints = mzs[valid], ints[valid]
        if len(mzs) == 0:
            mzs = np.array([pmz], dtype=np.float32)
            ints = np.array([1.0], dtype=np.float32)
        rows.append({
            "mz": mzs,
            "inten": ints,
            "ce": float(ce_v),
            "instrument": inst,
            "polarity": pol,
            "adduct": add,
            "precursor_mz": float(pmz),
            "neutral_mass": float(nm),
        })
    return pd.DataFrame(rows)


def _score_spec2fp_worker(
    input_root: Any,
    candidates_parquet: Any,
    queries_parquet: Any,
    output_parquet: Any,
    device: str = "cuda",
    work_dir: Optional[Any] = None,
) -> Dict[str, Any]:
    """Upgraded Phase 05/05b Spec2FP scorer: pw_shift, 3x peak TTA [96,128,192], SNR logit pool & structural heads."""
    out_cols = [
        "molecule_id", "smiles", "spec2fp_score", "s2fp_nb_ll",
        "s2fp_elem_scaled_loss", "s2fp_elem_pres_l1",
        "s2fp_heavy_atom_err", "s2fp_ring_count_err", "z_s2fp_nb_within_formula",
    ]
    ckpt_p = _find_opt_asset_v3("spec2fp_model.pt", input_root, work_dir)
    cfg_p = _find_opt_asset_v3("spec2fp_config.json", input_root, work_dir, extra_dir=ckpt_p.parent if ckpt_p else None)
    py_p = _find_opt_asset_v3("spec2fp.py", input_root, work_dir, extra_dir=ckpt_p.parent if ckpt_p else None)
    if ckpt_p is None or cfg_p is None or py_p is None or torch is None or not _ensure_rdkit():
        pd.DataFrame(columns=out_cols).to_parquet(output_parquet, index=False)
        return {"status": "skipped_assets_missing"}

    import importlib.util
    from rdkit.Chem import rdFingerprintGenerator
    spec = importlib.util.spec_from_file_location("_opt_spec2fp", py_p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    model, cfg = mod.load_model(str(cfg_p), str(ckpt_p), device=dev)
    tr_cfg = cfg.get("training", {}) if isinstance(cfg.get("training"), dict) else {}
    md_cfg = cfg.get("model", {}) if isinstance(cfg.get("model"), dict) else {}
    _cfg_top_k = int(tr_cfg.get("TOP_K_PEAKS", cfg.get("TOP_K_PEAKS", cfg.get("top_k_peaks", 128))))
    mz_dim = int(tr_cfg.get("MZ_DIM", cfg.get("MZ_DIM", cfg.get("mz_dim", 64))))
    feat_dim = int(md_cfg.get("feat_dim", tr_cfg.get("FEAT_DIM", cfg.get("FEAT_DIM", 2 * mz_dim + 1))))

    pw_p = _find_opt_asset_v3("spec2fp_pos_weights.npy", input_root, work_dir, extra_dir=ckpt_p.parent)
    pw_shift = None
    if pw_p is not None and pw_p.is_file():
        pw = np.load(pw_p).astype(np.float32)
        pw_shift = torch.from_numpy(0.5 * np.log(np.clip(pw, 1.0, None))).to(dev)

    q_df = pd.read_parquet(queries_parquet)
    q_df["molecule_id"] = q_df["molecule_id"].astype(str)
    tta_budgets = (96, 128, 192)
    pred_by_mid: Dict[str, Dict[str, Any]] = {}

    with torch.inference_mode():
        for mid, sub in q_df.groupby("molecule_id", sort=False):
            gdf = _align_query_spectra_df_v3(sub)
            if len(gdf) == 0:
                continue
            fp_sum = mc_sum = ep_sum = ec_sum = ha_sum = rc_sum = None
            w_total = 0.0

            for tk in tta_budgets:
                items = [
                    mod.tensorize_spectrum(
                        r.mz, r.inten, float(r.precursor_mz),
                        r.adduct, float(r.ce), r.instrument, r.polarity,
                        top_k=tk, mz_dim=mz_dim,
                    )
                    for r in gdf.itertuples(index=False)
                ]
                batch = mod.collate_spectra(items, top_k=tk, feat_dim=feat_dim)
                pad_mask = batch["pad_mask"].to(dev)
                w_spec = (~pad_mask).sum(dim=1).float().sqrt().clamp(min=1.0)
                w_col = w_spec.unsqueeze(-1)
                w_total += float(w_spec.sum().item())

                out = model(
                    batch["peaks"].to(dev), pad_mask,
                    batch["adduct"].to(dev), batch["instrument"].to(dev),
                    batch["polarity"].to(dev), batch["ce"].to(dev), batch["prec_mz"].to(dev),
                )
                od = out if isinstance(out, dict) else {"fp_logits": out}

                fpl = (od["fp_logits"].float() * w_col).sum(dim=0)
                fp_sum = fpl if fp_sum is None else (fp_sum + fpl)
                if od.get("maccs_logits") is not None:
                    mcl = (od["maccs_logits"].float() * w_col).sum(dim=0)
                    mc_sum = mcl if mc_sum is None else (mc_sum + mcl)
                if od.get("elem_presence") is not None:
                    epl = (od["elem_presence"].float() * w_col).sum(dim=0)
                    ep_sum = epl if ep_sum is None else (ep_sum + epl)
                if od.get("elem_count") is not None:
                    ecl = (od["elem_count"].float().clamp(min=0.0) * w_col).sum(dim=0)
                    ec_sum = ecl if ec_sum is None else (ec_sum + ecl)
                if od.get("heavy_atoms") is not None:
                    hal = (od["heavy_atoms"].float().reshape(-1).clamp(min=0.0) * w_spec).sum()
                    ha_sum = hal if ha_sum is None else (ha_sum + hal)
                if od.get("ring_count") is not None:
                    rcl = (od["ring_count"].float().reshape(-1).clamp(min=0.0) * w_spec).sum()
                    rc_sum = rcl if rc_sum is None else (rc_sum + rcl)

            w_den = max(w_total, 1e-6)
            fp_logits_m = fp_sum / w_den
            if pw_shift is not None:
                fp_logits_m = fp_logits_m - pw_shift
            fp_probs = torch.sigmoid(fp_logits_m).cpu().numpy().astype(np.float32).reshape(-1)
            p_fp_clip = np.clip(fp_probs.astype(np.float64), 1e-6, 1.0 - 1e-6)
            fp_logits_nb = np.log(p_fp_clip) - np.log1p(-p_fp_clip)
            fp_log_not_p = float(np.sum(-np.logaddexp(0.0, fp_logits_nb)))

            mc_probs = torch.sigmoid(mc_sum / w_den).cpu().numpy().astype(np.float32).reshape(-1) if mc_sum is not None else None
            ep_probs = torch.sigmoid(ep_sum / w_den).cpu().numpy().astype(np.float32).reshape(-1) if ep_sum is not None else None
            ec_pred = (ec_sum / w_den).cpu().numpy().astype(np.float32).reshape(-1) if ec_sum is not None else None
            ha_pred = float((ha_sum / w_den).item()) if ha_sum is not None else None
            rc_pred = float((rc_sum / w_den).item()) if rc_sum is not None else None

            pred_by_mid[str(mid)] = {
                "fp_probs": fp_probs,
                "fp_logits_nb": fp_logits_nb,
                "fp_log_not_p": fp_log_not_p,
                "fp_norm": float(np.linalg.norm(fp_probs)),
                "fp_sq_sum": float(np.dot(fp_probs, fp_probs)),
                "mc_probs": mc_probs,
                "ep_probs": ep_probs,
                "ec_pred": ec_pred,
                "ha_pred": ha_pred,
                "rc_pred": rc_pred,
            }

    cand_df = pd.read_parquet(candidates_parquet, columns=["molecule_id", "smiles"])
    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    struct_cache: Dict[str, Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, str]]] = {}

    rows = []
    for mid, smi in zip(cand_df["molecule_id"].astype(str), cand_df["smiles"].astype(str)):
        pr = pred_by_mid.get(mid)
        st = _extract_struct_feats_v3(smi, struct_cache, mgen=mgen)
        if pr is None or st is None:
            rows.append((mid, smi, math.nan, math.nan, math.nan, math.nan, math.nan, math.nan, ""))
            continue
        f_m, f_mc, elem_vec, ha, rc, fml = st
        cos_m, _, nb_ll = _nb_ll_cos_tan_v3(
            pr["fp_probs"], pr["fp_logits_nb"], pr["fp_log_not_p"], pr["fp_norm"], pr["fp_sq_sum"], f_m
        )
        mc_p = pr["mc_probs"]
        if mc_p is not None and len(f_mc) == len(mc_p):
            inter = float(np.dot(mc_p, f_mc))
            union = float(mc_p.sum() + f_mc.sum() - inter)
            tan_mc = inter / max(union, 1e-6)
            s2fp_sc = 0.65 * cos_m + 0.35 * tan_mc if math.isfinite(cos_m) else math.nan
        else:
            s2fp_sc = cos_m

        ec_p = pr["ec_pred"]
        elem_scaled = float(np.mean(np.abs(elem_vec - ec_p) / np.sqrt(ec_p + 1.0))) if ec_p is not None else math.nan
        ep_p = pr["ep_probs"]
        elem_pres = float(np.mean(np.abs((elem_vec > 0.0).astype(np.float32) - ep_p))) if ep_p is not None else math.nan
        ha_err = abs(float(pr["ha_pred"]) - float(ha)) if pr["ha_pred"] is not None else math.nan
        rc_err = abs(float(pr["rc_pred"]) - float(rc)) if pr["rc_pred"] is not None else math.nan
        rows.append((mid, smi, s2fp_sc, nb_ll, elem_scaled, elem_pres, ha_err, rc_err, fml))

    out_df = pd.DataFrame(rows, columns=out_cols[:-1] + ["_mol_formula"])
    out_df["z_s2fp_nb_within_formula"] = _compute_within_formula_z_df_v3(out_df, "s2fp_nb_ll", "_mol_formula")
    out_df = out_df[out_cols]
    out_df.to_parquet(output_parquet, index=False)
    return {
        "status": "ok",
        "molecules": len(pred_by_mid),
        "scored_rows": len(out_df),
        "top_k_cfg": _cfg_top_k,
        "pw_shift": bool(pw_shift is not None),
        "device": dev,
    }


def _score_s2s_variants_batch_v3(
    model: Any,
    mem: Any,
    mask: Any,
    smis: Sequence[str],
    stoi: Dict[str, int],
    eff_max_len: int,
    dev: str,
    batch_size: int = 128,
) -> np.ndarray:
    """Run deterministic 5x Multi-SMILES TTA teacher forcing -> LSE length-calibrated lp06 per SMILES."""
    n = len(smis)
    out = np.full((n,), np.nan, dtype=np.float64)
    if n == 0 or torch is None:
        return out
    pad_id = int(stoi.get("<pad>", 0))
    bos_id = int(stoi.get("<bos>", 1))
    eos_id = int(stoi.get("<eos>", 2))
    unk_id = int(stoi.get("<unk>", 3))

    jobs: List[Tuple[int, List[int]]] = []
    for idx, smi in enumerate(smis):
        for v_smi in _deterministic_smiles_variants_v3(str(smi), max_variants=5):
            toks = SMILES_REGEX_V3.findall(v_smi)
            if not toks or "".join(toks) != v_smi or len(toks) + 2 > eff_max_len:
                continue
            ids = [bos_id]
            ok = True
            for t in toks:
                tid = stoi.get(t)
                if tid is None or tid == unk_id:
                    ok = False
                    break
                ids.append(int(tid))
            if ok:
                ids.append(eos_id)
                jobs.append((idx, ids))
    if not jobs:
        return out

    scores_by_cand: Dict[int, List[float]] = {}
    with torch.inference_mode():
        for st in range(0, len(jobs), batch_size):
            chunk = jobs[st:st + batch_size]
            bsz = len(chunk)
            max_t = max(len(x[1]) for x in chunk)
            seq = torch.full((bsz, max_t), pad_id, dtype=torch.long, device=dev)
            for bi, (_, ids) in enumerate(chunk):
                seq[bi, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            inp = seq[:, :-1]
            tgt = seq[:, 1:]
            logits = model.decode(inp, mem.expand(bsz, -1, -1), mask.expand(bsz, -1))
            log_probs = torch.log_softmax(logits.float(), dim=-1)
            tok_lp = log_probs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            valid = tgt.ne(pad_id)
            seq_lp = (tok_lp * valid).sum(dim=1)
            seq_len = valid.sum(dim=1).float().clamp(min=1.0)
            lp06_np = (seq_lp / torch.pow(seq_len, 0.6)).cpu().numpy()
            for bi, (cand_i, _) in enumerate(chunk):
                val = float(lp06_np[bi])
                if math.isfinite(val):
                    scores_by_cand.setdefault(cand_i, []).append(val)

    for cand_i, vals in scores_by_cand.items():
        arr = np.asarray(vals, dtype=np.float64)
        mx = float(np.max(arr))
        out[cand_i] = mx + float(np.log(np.mean(np.exp(arr - mx))))
    return out


def _score_spec2smiles_worker(
    input_root: Any,
    candidates_parquet: Any,
    queries_parquet: Any,
    lib_max_parquet: Optional[Any],
    output_parquet: Any,
    denovo_output_parquet: Any,
    device: str = "cuda",
    beam_size: int = 12,
    work_dir: Optional[Any] = None,
) -> Dict[str, Any]:
    """Isolated Stage 07 Spec2Smiles scorer + 5x deterministic TTA + KV beam de novo injector (lib < 0.70)."""
    score_cols = ["molecule_id", "smiles", "s2s_tta_lse_lp06", "s2s_enc_fp_nb_ll", "z_s2s_tta_within_formula"]
    denovo_cols = ["molecule_id", "smiles", "ik14", "cand_source", "s2s_tta_lse_lp06", "s2s_enc_fp_nb_ll"]

    ckpt_p = _find_opt_asset_v3("spec2smiles_model.pt", input_root, work_dir)
    if ckpt_p is None:
        ckpt_p = _find_opt_asset_v3("*spec2smiles*.pt", input_root, work_dir)
    cfg_p = _find_opt_asset_v3("spec2smiles_config.json", input_root, work_dir, extra_dir=ckpt_p.parent if ckpt_p else None)
    voc_p = _find_opt_asset_v3("smiles_vocab.json", input_root, work_dir, extra_dir=ckpt_p.parent if ckpt_p else None)
    s2s_py = _find_opt_asset_v3("spec2smiles.py", input_root, work_dir, extra_dir=ckpt_p.parent if ckpt_p else None)
    inf_py = _find_opt_asset_v3("spec2smiles_infer.py", input_root, work_dir, extra_dir=ckpt_p.parent if ckpt_p else None)
    s2fp_py = _find_opt_asset_v3("spec2fp.py", input_root, work_dir, extra_dir=ckpt_p.parent if ckpt_p else None)
    if not all([ckpt_p, cfg_p, voc_p, s2s_py, inf_py, s2fp_py]) or torch is None or not _ensure_rdkit():
        pd.DataFrame(columns=score_cols).to_parquet(output_parquet, index=False)
        pd.DataFrame(columns=denovo_cols).to_parquet(denovo_output_parquet, index=False)
        return {"status": "skipped_assets_missing"}

    for p_mod in (s2fp_py, s2s_py, inf_py):
        parent = str(Path(p_mod).resolve().parent)
        if parent not in sys.path:
            sys.path.insert(0, parent)
    ek_py = _find_opt_asset_v3("evalkit.py", input_root, work_dir, extra_dir=Path(s2s_py).parent)
    if ek_py is not None:
        ek_dir = str(Path(ek_py).resolve().parent)
        if ek_dir not in sys.path:
            sys.path.insert(0, ek_dir)
    elif "evalkit" not in sys.modules:
        shim = types.ModuleType("evalkit")
        shim.canon_ik14 = lambda m: canon_k14(Chem.MolToSmiles(m)) if m is not None else ""
        shim.standardize_mol = lambda m: rdMolStandardize.Uncharger().uncharge(rdMolStandardize.FragmentParent(m)) if m is not None else None
        sys.modules["evalkit"] = shim

    import spec2smiles as s2s_mod
    import spec2smiles_infer as s2s_inf_mod

    model_cfg = json.loads(Path(cfg_p).read_text(encoding="utf-8"))
    raw_voc = json.loads(Path(voc_p).read_text(encoding="utf-8"))
    voc_map = raw_voc.get("vocab", raw_voc.get("stoi", raw_voc))
    stoi = {str(k): int(v) for k, v in voc_map.items()} if isinstance(voc_map, dict) else {str(t): i for i, t in enumerate(voc_map)}
    itos = {v: k for k, v in stoi.items()}

    dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    model = s2s_mod.Spec2SmilesModel(model_cfg)
    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    raw_sd = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt
    model.load_state_dict({(k[7:] if isinstance(k, str) and k.startswith("module.") else k): v for k, v in raw_sd.items()}, strict=True)
    model = model.to(dev).eval()

    max_pos = int(model.positions.shape[0]) if hasattr(model, "positions") else 128
    eff_max_len = min(128, max_pos, int(model_cfg.get("max_length", 128)))

    q_df = pd.read_parquet(queries_parquet)
    q_df["molecule_id"] = q_df["molecule_id"].astype(str)
    cand_df = pd.read_parquet(candidates_parquet, columns=["molecule_id", "smiles"])
    cand_df["molecule_id"] = cand_df["molecule_id"].astype(str)
    cand_df["smiles"] = cand_df["smiles"].astype(str)

    lib_max_by_mid: Dict[str, float] = {}
    if lib_max_parquet is not None and str(lib_max_parquet) not in ("", "-") and Path(lib_max_parquet).is_file():
        lm_df = pd.read_parquet(lib_max_parquet)
        for r in lm_df.itertuples(index=False):
            lib_max_by_mid[str(r.molecule_id)] = _safe_float(getattr(r, "library_max", 0.0))

    cands_by_mid: Dict[str, List[str]] = {
        str(m): g["smiles"].tolist() for m, g in cand_df.groupby("molecule_id", sort=False)
    }

    from rdkit.Chem import rdFingerprintGenerator
    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    struct_cache: Dict[str, Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, str]]] = {}

    pad_id = int(stoi.get("<pad>", 0))
    bos_id = int(stoi.get("<bos>", 1))
    eos_id = int(stoi.get("<eos>", 2))

    def _decode_ids(ids: Sequence[int]) -> str:
        toks_out = []
        for raw_i in ids:
            ti = int(raw_i)
            if ti == eos_id:
                break
            if ti in (pad_id, bos_id):
                continue
            tk = itos.get(ti, "")
            if tk:
                toks_out.append(tk)
        return "".join(toks_out)

    score_rows: List[Tuple[str, str, float, float, str]] = []
    denovo_rows: List[Tuple[str, str, str, str, float, float]] = []
    starved_items: List[Tuple[str, Any, Any, Optional[np.ndarray], float]] = []
    n_encoded = 0

    with torch.inference_mode():
        for mid, sub in q_df.groupby("molecule_id", sort=False):
            mid_s = str(mid)
            gdf = _align_query_spectra_df_v3(sub)
            if len(gdf) == 0:
                continue
            enc_out = s2s_inf_mod.encode_group(model, gdf, dev)
            mem, mask = enc_out[0], enc_out[1]
            if mem.dim() == 2:
                mem = mem.unsqueeze(0)
            if mask.dim() == 1:
                mask = mask.unsqueeze(0)
            enc_fp = _to_np_1d_v3(enc_out[2]) if len(enc_out) >= 3 else None
            n_encoded += 1

            fp_ctx = None
            if enc_fp is not None:
                p_fp = np.clip(enc_fp, 0.0, 1.0)
                p_clip = np.clip(p_fp.astype(np.float64), 1e-6, 1.0 - 1e-6)
                fp_logits_nb = np.log(p_clip) - np.log1p(-p_clip)
                fp_ctx = (
                    p_fp, fp_logits_nb, float(np.sum(-np.logaddexp(0.0, fp_logits_nb))),
                    float(np.linalg.norm(p_fp)), float(np.dot(p_fp, p_fp)),
                )

            c_smis = cands_by_mid.get(mid_s, [])
            if c_smis:
                tta_vals = _score_s2s_variants_batch_v3(model, mem, mask, c_smis, stoi, eff_max_len, dev)
                for smi_s, tta_sc in zip(c_smis, tta_vals):
                    st = _extract_struct_feats_v3(smi_s, struct_cache, mgen=mgen)
                    fml = st[5] if st is not None else ""
                    enc_nb = math.nan
                    if fp_ctx is not None and st is not None:
                        _, _, enc_nb = _nb_ll_cos_tan_v3(*fp_ctx, st[0])
                    score_rows.append((mid_s, smi_s, float(tta_sc), float(enc_nb), fml))

            q_nm = float(np.median(gdf["neutral_mass"].to_numpy(dtype=np.float64)))
            lm_v = lib_max_by_mid.get(mid_s, 0.0)
            if not math.isfinite(lm_v):
                lm_v = 0.0
            if int(beam_size) > 0 and lm_v < 0.70:
                starved_items.append((mid_s, mem, mask, enc_fp, q_nm))

        beam_bs = 16
        for st_i in range(0, len(starved_items), beam_bs):
            sub_b = starved_items[st_i:st_i + beam_bs]
            max_s = max(it[1].shape[1] for it in sub_b)
            dim_m = sub_b[0][1].shape[-1]
            mem_b = torch.zeros((len(sub_b), max_s, dim_m), dtype=sub_b[0][1].dtype, device=dev)
            mask_b = torch.ones((len(sub_b), max_s), dtype=sub_b[0][2].dtype, device=dev)
            for bi, (_, m_t, mk_t, _, _) in enumerate(sub_b):
                s_len = m_t.shape[1]
                mem_b[bi, :s_len] = m_t[0]
                mask_b[bi, :s_len] = mk_t[0]
            beam_cfg = {
                "beam": int(beam_size),
                "num_return": int(beam_size),
                "length_penalty": 0.6,
                "max_length": eff_max_len,
                "use_kv": True,
            }
            raw_beams = s2s_inf_mod.decode_beam(model, mem_b, mask_b, beam_cfg)
            for (mid_s, m_t, mk_t, enc_fp, q_nm), b_paths in zip(sub_b, raw_beams):
                existing_keys = {k for s in cands_by_mid.get(mid_s, []) if (k := canon_k14(s))}
                new_smis: List[str] = []
                new_keys: List[str] = []
                for ids, _ in b_paths:
                    raw_s = _decode_ids(ids)
                    if not raw_s or raw_s in _C2_BAD_SMILES:
                        continue
                    mol_n = _neutralize_mol_v3(raw_s)
                    if mol_n is None:
                        continue
                    try:
                        can_s = Chem.MolToSmiles(mol_n, isomericSmiles=False)
                        mw = float(rdMolDescriptors.CalcExactMolWt(mol_n))
                    except Exception:
                        continue
                    if not can_s or can_s in _C2_BAD_SMILES:
                        continue
                    if q_nm > 50.0 and (not math.isfinite(mw) or abs(mw - q_nm) / q_nm * 1e6 > 10.0):
                        continue
                    ck = canon_k14(can_s)
                    if not ck or ck in existing_keys:
                        continue
                    existing_keys.add(ck)
                    new_smis.append(can_s)
                    new_keys.append(ck)

                if not new_smis:
                    continue
                dn_tta = _score_s2s_variants_batch_v3(model, m_t, mk_t, new_smis, stoi, eff_max_len, dev)
                fp_ctx_dn = None
                if enc_fp is not None:
                    p_fp = np.clip(enc_fp, 0.0, 1.0)
                    p_clip = np.clip(p_fp.astype(np.float64), 1e-6, 1.0 - 1e-6)
                    fp_logits_nb = np.log(p_clip) - np.log1p(-p_clip)
                    fp_ctx_dn = (
                        p_fp, fp_logits_nb, float(np.sum(-np.logaddexp(0.0, fp_logits_nb))),
                        float(np.linalg.norm(p_fp)), float(np.dot(p_fp, p_fp)),
                    )
                for smi_d, ck_d, tta_d in zip(new_smis, new_keys, dn_tta):
                    st = _extract_struct_feats_v3(smi_d, struct_cache, mgen=mgen)
                    enc_nb = math.nan
                    if fp_ctx_dn is not None and st is not None:
                        _, _, enc_nb = _nb_ll_cos_tan_v3(*fp_ctx_dn, st[0])
                    denovo_rows.append((mid_s, smi_d, ck_d, "s2s_denovo", float(tta_d), float(enc_nb)))

    out_df = pd.DataFrame(score_rows, columns=score_cols[:-1] + ["_mol_formula"])
    out_df["z_s2s_tta_within_formula"] = _compute_within_formula_z_df_v3(out_df, "s2s_tta_lse_lp06", "_mol_formula")
    out_df[score_cols].to_parquet(output_parquet, index=False)

    dn_df = pd.DataFrame(denovo_rows, columns=denovo_cols)
    dn_df.to_parquet(denovo_output_parquet, index=False)
    return {
        "status": "ok",
        "molecules_encoded": n_encoded,
        "scored_rows": len(out_df),
        "starved_beam_queries": len(starved_items),
        "denovo_candidates": len(dn_df),
        "device": dev,
    }


def _score_dreams_worker(
    input_root: Any,
    candidates_parquet: Any,
    queries_parquet: Any,
    output_parquet: Any,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Optional DreaMS cosine kNN worker pooling ALL replicate spectra per molecule (mean + max)."""
    out_cols = ["molecule_id", "ik14", "dreams_cos", "dreams_cos_mean", "dreams_cos_max"]
    dreams_py = locate_first(input_root, "dreams_minimal_model.py")
    dreams_sd = locate_first(input_root, "embedding_model_state_dict.pt")
    idx_p = locate_first(input_root, "Enveda180_DreaMS_index.parquet")
    emb_p = locate_first(input_root, "Enveda180_DreaMS_embeddings.npy")
    if not all([dreams_py, dreams_sd, idx_p, emb_p]) or torch is None:
        pd.DataFrame(columns=out_cols).to_parquet(output_parquet, index=False)
        return {"status": "skipped_assets_missing"}

    import importlib.util
    spec = importlib.util.spec_from_file_location("_opt_dreams", dreams_py)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not (hasattr(mod, "load_model") and hasattr(mod, "preprocess_batch") and hasattr(mod, "embed_preprocessed")):
        pd.DataFrame(columns=out_cols).to_parquet(output_parquet, index=False)
        return {"status": "skipped_incompatible_api"}

    dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    model = mod.load_model(str(dreams_sd), device=dev)
    q_df = pd.read_parquet(queries_parquet)
    q_df["molecule_id"] = q_df["molecule_id"].astype(str)

    spec_mids: List[str] = []
    batch_specs: List[Tuple[np.ndarray, np.ndarray, float]] = []
    for mid, sub in q_df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        rep_cnt = 0
        for r in sub.itertuples(index=False):
            if rep_cnt >= 16:
                break
            mzs = getattr(r, "ms2_mzs", getattr(r, "mz", None))
            ints = getattr(r, "ms2_normalized_intensities", getattr(r, "inten", None))
            prec = _safe_float(getattr(r, "precursor_mz", math.nan))
            if isinstance(mzs, (list, tuple, np.ndarray)) and len(mzs) > 0 and math.isfinite(prec):
                it_seq = ints if (isinstance(ints, (list, tuple, np.ndarray)) and len(ints) == len(mzs)) else np.ones(len(mzs))
                spec_mids.append(mid_s)
                batch_specs.append((np.asarray(mzs, np.float32), np.asarray(it_seq, np.float32), float(prec)))
                rep_cnt += 1

    if not batch_specs:
        pd.DataFrame(columns=out_cols).to_parquet(output_parquet, index=False)
        return {"status": "no_valid_spectra"}

    q_embs = []
    for st in range(0, len(batch_specs), 64):
        arr = mod.preprocess_batch(batch_specs[st:st + 64])
        emb = np.asarray(mod.embed_preprocessed(model, arr), dtype=np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        q_embs.append(emb / np.maximum(norms, 1e-8))
    Q_all = np.concatenate(q_embs, axis=0)

    q_idxs_by_mid: Dict[str, List[int]] = {}
    for qi, mid_s in enumerate(spec_mids):
        q_idxs_by_mid.setdefault(mid_s, []).append(qi)

    idx_df = pd.read_parquet(idx_p, columns=["inchikey14", "precursor_mz"])
    ref_pmz = pd.to_numeric(idx_df["precursor_mz"], errors="coerce").to_numpy(dtype=np.float64)
    ref_iks = idx_df["inchikey14"].fillna("").astype(str).str[:14].to_numpy()
    E = np.load(emb_p, mmap_mode="r")
    cand_df = pd.read_parquet(candidates_parquet, columns=["molecule_id", "ik14"])
    cand_iks_by_mid = {
        str(m): set(g["ik14"].dropna().astype(str).str[:14])
        for m, g in cand_df.groupby("molecule_id", sort=False)
    }

    q_pmz_map = {
        str(m): float(np.nanmedian(pd.to_numeric(g["precursor_mz"], errors="coerce")))
        for m, g in q_df.groupby("molecule_id", sort=False)
    }
    rows = []
    for mid, q_row_idxs in q_idxs_by_mid.items():
        pmz = q_pmz_map.get(mid, math.nan)
        want_iks = cand_iks_by_mid.get(mid)
        if not math.isfinite(pmz) or not want_iks:
            continue
        tol = max(0.02, pmz * 15e-6)
        hits = np.flatnonzero(np.abs(ref_pmz - pmz) <= tol)
        if len(hits) == 0:
            continue
        Q_mol = Q_all[q_row_idxs]
        R = np.asarray(E[hits], dtype=np.float32)
        R_norm = R / np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-8)
        sims_mat = Q_mol @ R_norm.T
        sim_max_vec = np.max(sims_mat, axis=0)
        sim_mean_vec = np.mean(sims_mat, axis=0)

        best_by_ik: Dict[str, Tuple[float, float, float]] = {}
        for j, r_i in enumerate(hits):
            ik = ref_iks[r_i]
            s_max = float(sim_max_vec[j])
            s_mean = float(sim_mean_vec[j])
            if ik in want_iks and s_max >= 0.70:
                prev = best_by_ik.get(ik)
                if prev is None or s_max > prev[2]:
                    best_by_ik[ik] = (0.5 * s_max + 0.5 * s_mean, s_mean, s_max)
        for ik, (s_comb, s_mean, s_max) in best_by_ik.items():
            rows.append((mid, ik, s_comb, s_mean, s_max))

    out_df = pd.DataFrame(rows, columns=out_cols)
    out_df.to_parquet(output_parquet, index=False)
    return {
        "status": "ok",
        "molecules_embedded": len(q_idxs_by_mid),
        "spectra_embedded": len(spec_mids),
        "gated_hits": len(out_df),
        "device": dev,
    }


def run_optional_enricher_subprocess(
    mode: str,
    work_dir: Any,
    input_root: Any,
    candidates_parquet: Any,
    queries_parquet: Any,
    output_parquet: Any,
    device: str = "cuda",
    timeout_s: float = 600.0,
) -> Dict[str, Any]:
    """Run optional Spec2FP (score_spec2fp) or DreaMS (score_dreams) safely in a subprocess."""
    w = Path(work_dir).resolve()
    script_p = w / "_psv3_subproc_runner.py"
    try:
        _run_subprocess_script(
            script_p,
            [
                mode, str(w), str(input_root),
                str(Path(candidates_parquet).resolve()),
                str(Path(queries_parquet).resolve()),
                str(Path(output_parquet).resolve()),
                device,
            ],
            work_dir=w,
            timeout_s=timeout_s,
        )
        rep_name = "spec2fp_stage_report.json" if mode == "score_spec2fp" else "dreams_stage_report.json"
        rep_p = w / rep_name
        return json.loads(rep_p.read_text()) if rep_p.is_file() else {"status": "ok"}
    except Exception as exc:
        return {"status": f"failed_closed: {repr(exc)[:300]}"}


def run_spec2smiles_subprocess(
    work_dir: Any,
    input_root: Any,
    candidates_parquet: Any,
    queries_parquet: Any,
    lib_max_parquet: Optional[Any],
    output_parquet: Any,
    denovo_output_parquet: Any,
    device: str = "cuda",
    beam_size: int = 12,
    timeout_s: float = 600.0,
) -> Dict[str, Any]:
    """Run Stage 07 Spec2Smiles scoring + de novo beam injection in an isolated CUDA-freeing subprocess."""
    w = Path(work_dir).resolve()
    script_p = w / "_psv3_subproc_runner.py"
    lib_arg = str(Path(lib_max_parquet).resolve()) if lib_max_parquet is not None else "-"
    try:
        _run_subprocess_script(
            script_p,
            [
                "score_spec2smiles", str(w), str(input_root),
                str(Path(candidates_parquet).resolve()),
                str(Path(queries_parquet).resolve()),
                lib_arg,
                str(Path(output_parquet).resolve()),
                str(Path(denovo_output_parquet).resolve()),
                device,
                str(int(beam_size)),
            ],
            work_dir=w,
            timeout_s=timeout_s,
        )
        rep_p = w / "spec2smiles_stage_report.json"
        return json.loads(rep_p.read_text()) if rep_p.is_file() else {"status": "ok"}
    except Exception as exc:
        return {"status": f"failed_closed: {repr(exc)[:300]}"}


score_spec2smiles_subprocess = run_spec2smiles_subprocess


def collect_v3_enrichments(
    work_dir: Any,
    input_root: Any,
    lists_by_mid: Dict[str, Sequence[str]],
    outsider_df: Optional[pd.DataFrame],
    queries_parquet: Any,
    lib_max_by_mid: Optional[Dict[str, float]] = None,
    enable_spec2smiles: bool = True,
    enable_spec2fp: bool = True,
    enable_dreams: bool = True,
    beam_size: int = 12,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Run (or load cached) Spec2Smiles, Spec2FP, and DreaMS workers in order; merges s2s_denovo into Spec2FP/DreaMS."""
    w = Path(work_dir).resolve()
    cand_p = w / "_v3_meta_cands.parquet"
    lib_p = w / "_v3_lib_max.parquet"
    s2s_out_p = w / "_v3_spec2smiles_scores.parquet"
    s2s_dn_p = w / "_v3_s2s_denovo.parquet"
    s2fp_out_p = w / "_v3_spec2fp_scores.parquet"
    drm_out_p = w / "_v3_dreams_scores.parquet"
    done_p = w / "_v3_enrich_cache.done.json"

    q_p = Path(queries_parquet)
    c_rows: List[Tuple[str, str, str]] = []
    for mid_s, lst in lists_by_mid.items():
        for smi in lst[:25]:
            c_rows.append((str(mid_s), str(smi), canon_k14(smi) or raw_k14(smi) or ""))
    if outsider_df is not None and len(outsider_df):
        for m_s, sm_s in zip(outsider_df["molecule_id"].astype(str), outsider_df["smiles"].astype(str)):
            c_rows.append((m_s, sm_s, canon_k14(sm_s) or raw_k14(sm_s) or ""))
    base_cand_df = pd.DataFrame(c_rows, columns=["molecule_id", "smiles", "ik14"]).drop_duplicates(["molecule_id", "smiles"])

    cache_sig = {
        "n_mids": len(lists_by_mid),
        "n_cands": len(base_cand_df),
        "s2s": bool(enable_spec2smiles),
        "s2fp": bool(enable_spec2fp),
        "drm": bool(enable_dreams),
        "beam": int(beam_size),
    }
    use_cached = False
    if done_p.is_file() and q_p.is_file():
        try:
            use_cached = (json.loads(done_p.read_text(encoding="utf-8")) == cache_sig)
        except Exception:
            use_cached = False

    reports: Dict[str, Any] = {}
    if not use_cached and q_p.is_file():
        base_cand_df.to_parquet(cand_p, index=False)
        lm_rows = [(str(k), float(v)) for k, v in (lib_max_by_mid or {}).items()]
        pd.DataFrame(lm_rows, columns=["molecule_id", "library_max"]).to_parquet(lib_p, index=False)

        if enable_spec2smiles:
            rep_s2s = score_spec2smiles_subprocess(
                w, input_root, cand_p, q_p, lib_p, s2s_out_p, s2s_dn_p,
                device=device, beam_size=beam_size, timeout_s=480.0,
            )
            reports["spec2smiles"] = rep_s2s
            if s2s_dn_p.is_file():
                dn_tmp = pd.read_parquet(s2s_dn_p)
                if len(dn_tmp):
                    aug_df = pd.concat(
                        [base_cand_df, dn_tmp[["molecule_id", "smiles", "ik14"]]],
                        ignore_index=True,
                    ).drop_duplicates(["molecule_id", "smiles"])
                    aug_df.to_parquet(cand_p, index=False)

        if enable_spec2fp:
            reports["spec2fp"] = run_optional_enricher_subprocess(
                "score_spec2fp", w, input_root, cand_p, q_p, s2fp_out_p, device=device, timeout_s=360.0
            )
        if enable_dreams:
            reports["dreams"] = run_optional_enricher_subprocess(
                "score_dreams", w, input_root, cand_p, q_p, drm_out_p, device=device, timeout_s=420.0
            )
        done_p.write_text(json.dumps(cache_sig))

    s2fp_map: Dict[Tuple[str, str], float] = {}
    s2fp_features: Dict[Tuple[str, str], Dict[str, float]] = {}
    s2fp_nb_by_mid: Dict[str, Dict[str, float]] = {}
    if s2fp_out_p.is_file():
        sf_df = pd.read_parquet(s2fp_out_p)
        for r in sf_df.itertuples(index=False):
            m_s, sm_s = str(r.molecule_id), str(r.smiles)
            sc_v = _safe_float(getattr(r, "spec2fp_score", math.nan))
            nb_v = _safe_float(getattr(r, "s2fp_nb_ll", math.nan))
            es_v = _safe_float(getattr(r, "s2fp_elem_scaled_loss", math.nan))
            ep_v = _safe_float(getattr(r, "s2fp_elem_pres_l1", math.nan))
            if math.isfinite(sc_v):
                s2fp_map[(m_s, sm_s)] = float(sc_v)
            if math.isfinite(nb_v):
                s2fp_nb_by_mid.setdefault(m_s, {})[sm_s] = float(nb_v)
            s2fp_features[(m_s, sm_s)] = {
                "s2fp_nb_ll": nb_v,
                "s2fp_elem_scaled_loss": es_v,
                "s2fp_elem_pres_l1": ep_v,
                "s2fp_heavy_atom_err": _safe_float(getattr(r, "s2fp_heavy_atom_err", math.nan)),
                "s2fp_ring_count_err": _safe_float(getattr(r, "s2fp_ring_count_err", math.nan)),
                "z_s2fp_nb_within_formula": _safe_float(getattr(r, "z_s2fp_nb_within_formula", math.nan)),
            }

    s2s_features: Dict[Tuple[str, str], Dict[str, float]] = {}
    s2s_tta_by_mid: Dict[str, Dict[str, float]] = {}
    if s2s_out_p.is_file():
        ss_df = pd.read_parquet(s2s_out_p)
        for r in ss_df.itertuples(index=False):
            m_s, sm_s = str(r.molecule_id), str(r.smiles)
            tta_v = _safe_float(getattr(r, "s2s_tta_lse_lp06", math.nan))
            nb_v = _safe_float(getattr(r, "s2s_enc_fp_nb_ll", math.nan))
            z_v = _safe_float(getattr(r, "z_s2s_tta_within_formula", math.nan))
            if math.isfinite(tta_v):
                s2s_tta_by_mid.setdefault(m_s, {})[sm_s] = float(tta_v)
            s2s_features[(m_s, sm_s)] = {
                "s2s_tta_lse_lp06": tta_v,
                "s2s_enc_fp_nb_ll": nb_v,
                "z_s2s_tta_within_formula": z_v,
            }

    denovo_df = pd.read_parquet(s2s_dn_p) if s2s_dn_p.is_file() else pd.DataFrame()
    if len(denovo_df):
        for r in denovo_df.itertuples(index=False):
            m_s, sm_s = str(r.molecule_id), str(r.smiles)
            tta_v = _safe_float(getattr(r, "s2s_tta_lse_lp06", math.nan))
            nb_v = _safe_float(getattr(r, "s2s_enc_fp_nb_ll", math.nan))
            if math.isfinite(tta_v):
                s2s_tta_by_mid.setdefault(m_s, {})[sm_s] = float(tta_v)
            s2s_features[(m_s, sm_s)] = {
                "s2s_tta_lse_lp06": tta_v,
                "s2s_enc_fp_nb_ll": nb_v,
                "z_s2s_tta_within_formula": math.nan,
            }

    drm_map: Dict[Tuple[str, str], float] = {}
    if drm_out_p.is_file():
        dr_df = pd.read_parquet(drm_out_p)
        for m_s, ik_s, sim_v in zip(dr_df["molecule_id"].astype(str), dr_df["ik14"].astype(str), dr_df["dreams_cos"]):
            drm_map[(m_s, ik_s[:14])] = float(sim_v)

    return {
        "cached": use_cached,
        "reports": reports,
        "s2fp_map": s2fp_map,
        "s2fp_features": s2fp_features,
        "s2fp_nb_by_mid": s2fp_nb_by_mid,
        "s2s_features": s2s_features,
        "s2s_tta_by_mid": s2s_tta_by_mid,
        "denovo_df": denovo_df,
        "drm_map": drm_map,
    }


def resolve_mass_column(columns: Iterable[str]) -> Optional[str]:
    """Return neutral/monoisotopic mass column name across ext_mass schema variants."""
    col_set = set(columns)
    for cand in ("exact_mass", "mono_mass", "monoisotopic_mass", "neutral_mass"):
        if cand in col_set:
            return cand
    return None


def parse_extlib_source_b_row(
    row: Any,
    adduct_delta: Optional[Dict[str, float]] = None,
) -> Optional[Tuple[int, float, float, str, np.ndarray, np.ndarray, str, str]]:
    """Parse MassBank harmonized reference row preserving real precursor_mz and adduct."""
    deltas = adduct_delta if adduct_delta is not None else ADDUCT_DELTA

    def _get(name: str, default: Any = None) -> Any:
        if isinstance(row, dict):
            return row.get(name, default)
        return getattr(row, name, default)

    mode = 1 if "pos" in str(_get("ion_mode", "pos")).lower() else -1
    raw_adduct = _get("adduct", None)
    adduct_s = str(raw_adduct).strip() if raw_adduct is not None else ""
    if not adduct_s or adduct_s.lower() in ("nan", "none", "<na>"):
        adduct = "[M+H]+" if mode == 1 else "[M-H]-"
    else:
        adduct = adduct_s

    nm_raw = _get("exact_mass", _get("mono_mass", None))
    try:
        nm = float(nm_raw)
    except Exception:
        nm = float("nan")

    prec_raw = _get("precursor_mz", None)
    try:
        prec = float(prec_raw)
    except Exception:
        prec = float("nan")

    delta = deltas.get(adduct, 1.007276 * mode)
    if not np.isfinite(prec) or prec <= 0:
        if not np.isfinite(nm) or nm <= 0:
            return None
        prec = nm + delta
    if not np.isfinite(nm) or nm <= 0:
        nm = prec - delta
    if not np.isfinite(nm) or nm <= 0:
        return None

    smi_raw = _get("smiles", "")
    smi = str(smi_raw).strip() if smi_raw is not None else ""
    if not smi or smi.lower() in ("nan", "none"):
        return None

    mzs = _get("mzs", None)
    ints = _get("intensities", None)
    if not isinstance(mzs, (list, tuple, np.ndarray)) or not isinstance(ints, (list, tuple, np.ndarray)):
        return None
    if len(mzs) == 0 or len(mzs) != len(ints):
        return None
    mz_p = np.asarray(mzs, dtype=np.float64)
    it_p = np.asarray(ints, dtype=np.float64)
    mask = np.isfinite(mz_p) & np.isfinite(it_p) & (mz_p > 0) & (it_p > 0)
    mz_p, it_p = mz_p[mask], it_p[mask]
    if len(mz_p) < 3:
        return None
    order = np.argsort(mz_p)
    return mode, float(prec), float(nm), adduct, mz_p[order], it_p[order], "", smi


def strat_preserve_ranks_2_25(
    pre_overlay_list: Sequence[str],
    current_list: Sequence[str],
    key_fn: Callable[[Any], Optional[str]] = canon_k14,
    max_len: int = 25,
) -> List[str]:
    """Keep pre_overlay Rank 1 on weak molecules while preserving AN2+6P ordering for Ranks 2-25."""
    pre = [str(s).strip() for s in (pre_overlay_list or ()) if str(s).strip()]
    cur = [str(s).strip() for s in (current_list or ()) if str(s).strip()]
    if not pre:
        return list(dict.fromkeys(cur))[:int(max_len)]
    r1 = pre[0]
    out: List[str] = [r1]
    seen_smis = {r1}
    k1 = key_fn(r1)
    seen_keys = {k1} if k1 else set()

    for cand in list(cur) + list(pre[1:]):
        if len(out) >= int(max_len):
            break
        if cand in seen_smis:
            continue
        ck = key_fn(cand)
        if ck and ck in seen_keys:
            continue
        seen_smis.add(cand)
        if ck:
            seen_keys.add(ck)
        out.append(cand)
    return out


def _safe_float(v: Any) -> float:
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return math.nan
    return fv if math.isfinite(fv) else math.nan


def _score_dict_z(ordered_smiles: Sequence[str], score_map: Optional[Dict[str, float]]) -> Dict[str, float]:
    vals = np.array(
        [_safe_float(score_map.get(s)) if score_map else math.nan for s in ordered_smiles],
        dtype=np.float64,
    )
    ok = np.isfinite(vals)
    if ok.sum() < 2:
        return {s: math.nan for s in ordered_smiles}
    sd = float(np.std(vals[ok]))
    if sd < 1e-9:
        return {s: (0.0 if o else math.nan) for s, o in zip(ordered_smiles, ok)}
    mu = float(np.mean(vals[ok]))
    return {s: ((float(v) - mu) / sd if o else math.nan) for s, v, o in zip(ordered_smiles, vals, ok)}


def calibrated_rank1_swap(
    lists_by_mid: Dict[str, Sequence[str]],
    state: Dict[str, Any],
    lib_max_by_mid: Optional[Dict[str, float]] = None,
    arms: Tuple[str, ...] = ("a",),
    cap: Optional[int] = 15,
    lib_guard: Optional[float] = 0.825,
    min_agreed_a: float = 0.0,
    min_fused_b: float = 0.40,
    min_v80fp_margin_a: float = -0.05,
    min_v80fp_margin_b: float = 0.15,
    enable_arm_b: bool = False,
    cap_b: Optional[int] = 10,
    lib_guard_b: Optional[float] = 0.80,
    v80_by_mid: Optional[Dict[str, Dict[str, float]]] = None,
    fp5_by_mid: Optional[Dict[str, Dict[str, float]]] = None,
    s2fp_nb_by_mid: Optional[Dict[str, Dict[str, float]]] = None,
    s2s_tta_by_mid: Optional[Dict[str, Dict[str, float]]] = None,
    formula_fn: Callable[[Any], Optional[str]] = mol_formula,
    key_fn: Callable[[Any], Optional[str]] = canon_k14,
) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    """Capped multi-arm rank-1 swap with optional unanimous confirmatory arm='b' (default OFF)."""
    lib_max = lib_max_by_mid or {}
    n_dicts = [state.get(k) or {} for k in _C2_NEURAL_KEYS]
    ice_all = state.get("_ice_out") or {}
    gl_all = state.get("_gl_out") or {}
    v80fp_all = state.get("_v80_fp_out") or {}

    eff_arms = tuple(dict.fromkeys(list(arms) + (["b"] if enable_arm_b else [])))
    all_events: List[Dict[str, Any]] = []
    arm_counts: Dict[str, int] = {}
    v80_map_m = v80_by_mid or {}
    fp5_map_m = fp5_by_mid or {}
    s2fp_nb_m = s2fp_nb_by_mid or {}
    s2s_tta_m = s2s_tta_by_mid or {}

    for mid, raw_l in lists_by_mid.items():
        L = list(dict.fromkeys(list(raw_l)[:25]))
        if len(L) < 2 or L[0] in _C2_BAD_SMILES:
            continue

        di = ice_all.get(mid) or {}
        dg = gl_all.get(mid) or {}
        has_i = any(v is not None for v in di.values())
        has_g = any(v is not None for v in dg.values())
        arm = "b" if (has_i or has_g) else "a"
        if arm not in eff_arms:
            continue
        if arm == "b" and not enable_arm_b:
            continue
        eff_guard = lib_guard_b if arm == "b" else lib_guard
        if eff_guard is not None and float(lib_max.get(mid, 0.0)) >= float(eff_guard):
            continue

        n4 = [d.get(mid) or {} for d in n_dicts]
        if not all(n4):
            continue
        v80fp_d = v80fp_all.get(mid) or {}
        lead = L[0]
        kl = key_fn(lead)
        fl = formula_fn(lead)
        if not kl or not fl:
            continue

        same = [
            s for s in L[1:]
            if s not in _C2_BAD_SMILES and formula_fn(s) == fl and key_fn(s) not in (None, kl)
        ]
        if not same:
            continue

        if arm == "a":
            models, lams = n4, (0.48, 0.22, 0.16, 0.14)
        elif has_i and has_g:
            models, lams = [di, dg] + n4, _C2_LAMS_6
        else:
            models, lams = [di if has_i else dg] + n4, _C2_LAMS_5

        z_models = [_score_dict_z(L, d) for d in models]
        z_n4 = z_models[len(models) - 4:]
        z_v80fp = _score_dict_z(L, v80fp_d)
        has_v80fp_lead = math.isfinite(_safe_float(z_v80fp.get(lead)))
        rl = [_safe_float(d.get(lead)) for d in n4]
        if not all(math.isfinite(x) for x in rl):
            continue

        cands = []
        req_v80fp = float(min_v80fp_margin_a if arm == "a" else min_v80fp_margin_b)
        for chal in same:
            zc_v80fp = _safe_float(z_v80fp.get(chal))
            if has_v80fp_lead and math.isfinite(zc_v80fp):
                v80fp_margin = zc_v80fp - float(z_v80fp[lead])
                if v80fp_margin < req_v80fp:
                    continue
            else:
                v80fp_margin = 0.0

            rc = [_safe_float(d.get(chal)) for d in n4]
            if not all(math.isfinite(x) for x in rc):
                continue

            agreed = min(z[chal] - z[lead] for z in z_n4 if math.isfinite(z[chal]) and math.isfinite(z[lead]))
            n_agree = sum(
                1 for z in z_models
                if math.isfinite(z[chal]) and math.isfinite(z[lead]) and z[chal] > z[lead]
            )
            fused = sum(
                lam * (
                    (z[chal] if math.isfinite(z[chal]) else 0.0)
                    - (z[lead] if math.isfinite(z[lead]) else 0.0)
                )
                for lam, z in zip(lams, z_models)
            )
            if not (math.isfinite(agreed) and math.isfinite(fused)):
                continue

            if arm == "a":
                if not all(xc > xl for xc, xl in zip(rc, rl)):
                    continue
                if agreed < float(min_agreed_a):
                    continue
                primary = agreed
            else:
                if n_agree < 4 or sum(xc > xl for xc, xl in zip(rc, rl)) < 3:
                    continue
                if fused < float(min_fused_b):
                    continue
                _d_v80 = v80_map_m.get(mid) or {}
                _d_fp5 = fp5_map_m.get(mid) or {}
                _d_s2fp = s2fp_nb_m.get(mid) or {}
                _d_s2s = s2s_tta_m.get(mid) or {}
                _v80_c, _v80_l = _safe_float(_d_v80.get(chal)), _safe_float(_d_v80.get(lead))
                _fp5_c, _fp5_l = _safe_float(_d_fp5.get(chal)), _safe_float(_d_fp5.get(lead))
                if not (math.isfinite(_v80_c) and math.isfinite(_v80_l) and _v80_c > _v80_l):
                    continue
                if not (math.isfinite(_fp5_c) and math.isfinite(_fp5_l) and _fp5_c > _fp5_l):
                    continue
                if _d_s2fp:
                    _fpc, _fpl = _safe_float(_d_s2fp.get(chal)), _safe_float(_d_s2fp.get(lead))
                    if math.isfinite(_fpc) and math.isfinite(_fpl) and not (_fpc > _fpl):
                        continue
                if _d_s2s:
                    _s2c, _s2l = _safe_float(_d_s2s.get(chal)), _safe_float(_d_s2s.get(lead))
                    if math.isfinite(_s2c) and math.isfinite(_s2l) and not (_s2c > _s2l):
                        continue
                primary = fused

            cands.append((primary, v80fp_margin, L.index(chal), chal, agreed, fused, n_agree))

        if not cands:
            continue
        cands.sort(key=lambda t: (-t[0], -t[1], t[2]))
        primary, v80fp_margin, rank0, chal, agreed, fused, n_agree = cands[0]
        arm_counts[arm] = arm_counts.get(arm, 0) + 1
        all_events.append({
            "mid": mid,
            "arm": arm,
            "lead": lead,
            "chal": chal,
            "rank": rank0 + 1,
            "metric": round(primary, 6),
            "v80fp_margin": round(v80fp_margin, 6),
            "agreed": round(agreed, 6),
            "fused": round(fused, 6),
            "n_agree": int(n_agree),
            "lib": round(float(lib_max.get(mid, 0.0)), 4),
        })

    all_events.sort(key=lambda e: (-e["metric"], -e["v80fp_margin"], e["mid"]))
    events_a = [e for e in all_events if e["arm"] == "a"]
    events_b = [e for e in all_events if e["arm"] == "b"]
    sel_a = events_a[:int(cap)] if cap is not None else events_a
    sel_b = events_b[:int(cap_b)] if cap_b is not None else events_b
    selected = sel_a + sel_b
    picks = {e["mid"]: (e["lead"], e["chal"]) for e in selected}

    updated: Dict[str, List[str]] = {}
    for mid, raw_l in lists_by_mid.items():
        lst = [str(s) for s in raw_l if s]
        if mid in picks:
            lead, chal = picks[mid]
            if lst and lst[0] == lead and chal in lst[1:]:
                pos = lst.index(chal, 1)
                lst = [chal, lead] + lst[1:pos] + lst[pos + 1:]
        updated[mid] = lst

    audit = {
        "eligible_by_arm": arm_counts,
        "total_eligible": len(all_events),
        "swapped": len(selected),
        "cap": cap,
        "arms": list(eff_arms), "cap_b": cap_b,
        "events": selected,
    }
    return updated, audit


def load_meta_ranker_v2() -> Dict[str, Any]:
    """Decode and cache the embedded 5-fold LightGBM + logistic meta-ranker."""
    global _META_RANKER_CACHE
    if _META_RANKER_CACHE is not None:
        return _META_RANKER_CACHE
    raw = json.loads(lzma.decompress(base64.b85decode(_META_RANKER_B85)).decode("utf-8"))
    boosters = []
    if lgb is not None:
        try:
            for model_str in raw.get("lgb_models", []):
                boosters.append(lgb.Booster(model_str=model_str))
        except Exception:
            boosters = []
    _META_RANKER_CACHE = {
        "features": list(raw["features"]),
        "boosters": boosters,
        "lr_mean": np.asarray(raw["lr_mean"], dtype=np.float64),
        "lr_scale": np.maximum(np.asarray(raw["lr_scale"], dtype=np.float64), 1e-8),
        "lr_coef": np.asarray(raw["lr_coef"], dtype=np.float64),
        "lr_intercept": float(raw["lr_intercept"]),
    }
    return _META_RANKER_CACHE


def predict_meta_ranker_scores(X: np.ndarray, ranker: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Predict candidate scores using 5-fold LightGBM ranker (falling back to calibrated LogReg)."""
    meta_rk = ranker if ranker is not None else load_meta_ranker_v2()
    X_arr = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if len(X_arr) == 0:
        return np.zeros(0, dtype=np.float64)
    boosters = meta_rk.get("boosters") or []
    if boosters:
        preds = [np.asarray(b.predict(X_arr), dtype=np.float64) for b in boosters]
        return np.mean(preds, axis=0)
    z = (X_arr.astype(np.float64) - meta_rk["lr_mean"]) / meta_rk["lr_scale"]
    return z @ meta_rk["lr_coef"] + meta_rk["lr_intercept"]


def _within_stats_v2(vals: np.ndarray, default_fill: float = 0.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (z_clipped, gap_to_max, pct_rank) over finite entries of a single molecule."""
    n = len(vals)
    arr = np.asarray(vals, dtype=np.float64)
    ok = np.isfinite(arr)
    z = np.zeros(n, dtype=np.float64)
    gap = np.full(n, 5.0, dtype=np.float64)
    pct = np.full(n, 0.5, dtype=np.float64)
    if ok.sum() == 0:
        return z, gap, pct
    fill_arr = np.where(ok, arr, np.nanmean(arr) if math.isfinite(default_fill) else 0.0)
    mu = float(np.mean(arr[ok]))
    sd = max(float(np.std(arr[ok])), 1e-6)
    mx = float(np.max(arr[ok]))
    z_ok = np.clip((arr[ok] - mu) / sd, -5.0, 5.0)
    z[ok] = z_ok
    gap[ok] = np.clip((mx - arr[ok]) / sd, 0.0, 10.0)
    # Average tie-aware percentile rank
    order = np.argsort(fill_arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = (np.arange(n, dtype=np.float64) + 1.0) / float(n)
    pct = ranks
    return z, gap, pct


def rerank_post_c2_keep1(
    lists_by_mid: Dict[str, Sequence[str]],
    base_features_df: Optional[pd.DataFrame],
    outsider_features_df: Optional[pd.DataFrame] = None,
    queries_df: Optional[pd.DataFrame] = None,
    priors: Optional[Dict[str, Any]] = None,
    units_index: Optional[Dict[str, Any]] = None,
    formula_isomers: Optional[Dict[str, int]] = None,
    spec2fp_scores: Optional[Dict[Tuple[str, str], float]] = None,
    dreams_cos_map: Optional[Dict[Tuple[str, str], float]] = None,
    e160_state: Optional[Dict[str, Any]] = None,
    s2fp_features: Optional[Dict[Tuple[str, str], Dict[str, float]]] = None,
    s2s_features: Optional[Dict[Tuple[str, str], Dict[str, float]]] = None,
    pos_alpha: float = 0.55,
    gbdt_w: float = 0.85,
    spec2fp_w: float = 0.25,
    s2fp_nb_w: float = 0.25,
    s2s_w: float = 0.25,
    dreams_w: float = 0.20,
    isomer_pen_w: float = 0.05,
    tail_rescue_slots: int = 2,
    tail_min_z_gbdt: float = 0.75,
    guard_ranks_2_4: bool = True,
    e160_strong_z: float = 0.50,
    upper_rescue_cap: int = 3,
    max_outsider_ppm: float = 8.0,
    max_elem_scaled_loss: float = 0.35,
    ranker: Optional[Dict[str, Any]] = None,
    canon_fn: Callable[[Any], Optional[str]] = canon_k14,
    raw_fn: Callable[[Any], Optional[str]] = raw_k14,
) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    """Strictly Rank-1-preserving v3 post-C2 reranker with e160 Rank 2-4 guard & upper-rank outsider/denovo rescue."""
    meta_rk = ranker if ranker is not None else load_meta_ranker_v2()
    pri = priors or {}
    alias_map = pri.get("alias") or {}
    s2fp_map = spec2fp_scores or {}
    s2fp_fmap = s2fp_features or {}
    s2s_fmap = s2s_features or {}
    drm_map = dreams_cos_map or {}
    iso_map = formula_isomers or {}
    e160 = e160_state or {}
    ice_all = e160.get("_ice_out") or {}
    gl_all = e160.get("_gl_out") or {}
    v10_all = e160.get("_v10_out") or {}

    mol_scores: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for is_base, df in ((1.0, base_features_df), (0.0, outsider_features_df)):
        if df is None or len(df) == 0:
            continue
        has_v1 = "v1_score" in df.columns
        has_v80 = "v80_score" in df.columns or "neural_score" in df.columns
        v80_col = "v80_score" if "v80_score" in df.columns else "neural_score"
        has_fp5 = "fpnet5_score" in df.columns
        mids_c = df["molecule_id"].astype(str).tolist()
        smis_c = df["smiles"].astype(str).tolist()
        v1_arr = pd.to_numeric(df["v1_score"], errors="coerce").to_numpy(np.float64) if has_v1 else np.full(len(df), np.nan)
        v80_arr = pd.to_numeric(df[v80_col], errors="coerce").to_numpy(np.float64) if has_v80 else np.full(len(df), np.nan)
        fp5_arr = pd.to_numeric(df["fpnet5_score"], errors="coerce").to_numpy(np.float64) if has_fp5 else np.full(len(df), np.nan)
        if "source" in df.columns:
            srcs_c = df["source"].astype(str).tolist()
        elif "cand_source" in df.columns:
            srcs_c = df["cand_source"].astype(str).tolist()
        else:
            srcs_c = ["base"] * len(df)
        for mid_s, smi_s, v1v, v80v, fp5v, src_s in zip(mids_c, smis_c, v1_arr, v80_arr, fp5_arr, srcs_c):
            d = mol_scores.setdefault(mid_s, {}).setdefault(smi_s, {
                "v1": math.nan, "v80": math.nan, "fp5": math.nan,
                "in_v2_pool": 0.0, "in_superpool": 0.0, "source": src_s,
            })
            if math.isfinite(v1v):
                d["v1"] = float(v1v)
            if math.isfinite(v80v):
                d["v80"] = float(v80v)
            if math.isfinite(fp5v):
                d["fp5"] = float(fp5v)
            if is_base > 0.5:
                d["in_v2_pool"] = 1.0
                d["in_superpool"] = 1.0
            if "superpool" in src_s.lower():
                d["in_superpool"] = 1.0
            if src_s and src_s != "base":
                d["source"] = src_s

    nm_by_mid: Dict[str, float] = {}
    nl_by_mid: Dict[str, Dict[str, int]] = {}
    if queries_df is not None and len(queries_df):
        q = queries_df.copy()
        q["molecule_id"] = q["molecule_id"].astype(str)
        prec = pd.to_numeric(q["precursor_mz"], errors="coerce")
        pol_col = q["ionization_mode"] if "ionization_mode" in q.columns else q.get("polarity", pd.Series("positive", index=q.index))
        fallback_delta = pd.Series(
            np.where(pol_col.astype(str).str.lower().str.startswith("pos"), 1.007276, -1.007276),
            index=q.index,
            dtype=np.float64,
        )
        delta = q["adduct"].astype(str).map(ADDUCT_DELTA).fillna(fallback_delta)
        q["_nm"] = prec - delta
        for mid_s, grp in q.groupby("molecule_id", sort=False):
            nms = grp["_nm"].to_numpy(np.float64)
            nms = nms[np.isfinite(nms) & (nms > 50)]
            if len(nms):
                nm_by_mid[str(mid_s)] = float(np.median(nms))
            if units_index is not None:
                nl_by_mid[str(mid_s)] = detect_neutral_losses(grp)[0]

    updated: Dict[str, List[str]] = {}
    stats = {
        "molecules": len(lists_by_mid),
        "reranked_rows": 0,
        "dedup_slots_reclaimed": 0,
        "outsider_backfills": 0,
        "dummy_tokens_dropped": 0,
        "tail_rescued": 0,
        "upper_rescued": 0,
        "ranks_2_4_protected": 0,
        "rank1_preserved": 0,
    }

    for mid, raw_l in lists_by_mid.items():
        mid_s = str(mid)
        orig_raw = [str(s).strip() for s in raw_l if str(s).strip()]
        if not orig_raw:
            updated[mid_s] = []
            continue

        sc_dict = mol_scores.get(mid_s, {})
        orig_non_dummy = [s for s in orig_raw if s not in _C2_BAD_SMILES]
        extra_smis = [s for s in sc_dict.keys() if s not in set(orig_raw) and s not in _C2_BAD_SMILES]
        all_smis = list(dict.fromkeys(orig_raw + extra_smis))
        if len(all_smis) <= 1:
            updated[mid_s] = orig_raw[:25]
            stats["rank1_preserved"] += 1
            continue

        n = len(all_smis)
        v1_a = np.array([sc_dict.get(s, {}).get("v1", math.nan) for s in all_smis], dtype=np.float64)
        v80_a = np.array([sc_dict.get(s, {}).get("v80", math.nan) for s in all_smis], dtype=np.float64)
        fp5_a = np.array([sc_dict.get(s, {}).get("fp5", math.nan) for s in all_smis], dtype=np.float64)

        v1_z, v1_gap, v1_pct = _within_stats_v2(v1_a)
        v80_z, v80_gap, v80_pct = _within_stats_v2(v80_a)
        fp5_z, fp5_gap, fp5_pct = _within_stats_v2(fp5_a)
        v80_fp_min = np.minimum(v80_z, fp5_z)
        v80_fp_diff = np.clip(fp5_z - v80_z, -5.0, 5.0)

        nm_q = nm_by_mid.get(mid_s)
        nl_q = nl_by_mid.get(mid_s, {})
        ppm_a = np.zeros(n, dtype=np.float64)
        absppm_a = np.full(n, 10.0, dtype=np.float64)
        pop_a = np.zeros(n, dtype=np.float64)
        pub_a = np.zeros(n, dtype=np.float64)
        pat_a = np.zeros(n, dtype=np.float64)
        mesh_a = np.zeros(n, dtype=np.float64)
        sub_a = np.zeros(n, dtype=np.float64)
        coco_a = np.zeros(n, dtype=np.float64)
        lot_a = np.zeros(n, dtype=np.float64)
        npa_a = np.zeros(n, dtype=np.float64)
        hasnp_a = np.zeros(n, dtype=np.float64)
        srcnp_a = np.zeros(n, dtype=np.float64)
        pw_a = np.zeros(n, dtype=np.float64)
        vnd_a = np.zeros(n, dtype=np.float64)
        rules_a = np.zeros(n, dtype=np.float64)
        inv2_a = np.zeros(n, dtype=np.float64)
        insp_a = np.zeros(n, dtype=np.float64)
        iso_pen_a = np.zeros(n, dtype=np.float64)
        s2fp_a = np.full(n, math.nan, dtype=np.float64)
        s2fp_nb_a = np.full(n, math.nan, dtype=np.float64)
        s2fp_esc_a = np.full(n, math.nan, dtype=np.float64)
        s2s_tta_a = np.full(n, math.nan, dtype=np.float64)
        drm_a = np.zeros(n, dtype=np.float64)
        ck_list: List[Optional[str]] = [None] * n

        for i, smi in enumerate(all_smis):
            if smi in _C2_BAD_SMILES:
                continue
            ck = canon_fn(smi)
            rk = raw_fn(smi)
            ck_list[i] = ck or rk
            if nm_q and nm_q > 50:
                mw = mol_exact_mass(smi)
                if mw is not None:
                    err = max(-50.0, min(50.0, (mw - nm_q) / nm_q * 1e6))
                    ppm_a[i] = err
                    absppm_a[i] = abs(err)
            if pri:
                pop_a[i] = float(dual_lookup(pri.get("pop", {}), smi, ck, alias_map, canon_fn, raw_fn, 0.0))
                pub_a[i] = float(dual_lookup(pri.get("pubmed", {}), smi, ck, alias_map, canon_fn, raw_fn, 0.0))
                pat_a[i] = float(dual_lookup(pri.get("patents", {}), smi, ck, alias_map, canon_fn, raw_fn, 0.0))
                mesh_a[i] = float(dual_lookup(pri.get("mesh", {}), smi, ck, alias_map, canon_fn, raw_fn, 0.0))
                sub_a[i] = float(dual_lookup(pri.get("substances", {}), smi, ck, alias_map, canon_fn, raw_fn, 0.0))
                coco_a[i] = float(dual_lookup(pri.get("np_coconut", {}), smi, ck, alias_map, canon_fn, raw_fn, 0.0))
                lot_a[i] = float(dual_lookup(pri.get("np_lotus", {}), smi, ck, alias_map, canon_fn, raw_fn, 0.0))
                npa_a[i] = float(dual_lookup(pri.get("np_npatlas", {}), smi, ck, alias_map, canon_fn, raw_fn, 0.0))
                np_any = float(dual_lookup(pri.get("np", {}), smi, ck, alias_map, canon_fn, raw_fn, 0.0))
                hasnp_a[i] = 1.0 if (coco_a[i] > 0 or lot_a[i] > 0 or npa_a[i] > 0 or np_any > 0) else 0.0
                srcnp_a[i] = float(dual_lookup(pri.get("src_np", {}), smi, ck, alias_map, canon_fn, raw_fn, 0.0))
                pw_a[i] = float(dual_lookup(pri.get("pathway", {}), smi, ck, alias_map, canon_fn, raw_fn, 0.0))
                vnd_a[i] = float(dual_lookup(pri.get("src_vendor", {}), smi, ck, alias_map, canon_fn, raw_fn, 0.0))
            if units_index is not None and nl_q:
                rules_a[i] = score_pool_units(units_index, nl_q, smi, precomputed_key=ck)
            meta_s = sc_dict.get(smi) or {}
            inv2_a[i] = float(meta_s.get("in_v2_pool", 1.0 if smi in orig_raw else 0.0))
            insp_a[i] = max(float(meta_s.get("in_superpool", 0.0)), inv2_a[i])
            if iso_map:
                fm = mol_formula(smi)
                if fm and fm in iso_map:
                    iso_pen_a[i] = math.log1p(max(0, iso_map[fm])) / 5.0
            if (mid_s, smi) in s2fp_map:
                s2fp_a[i] = float(s2fp_map[(mid_s, smi)])
            if (mid_s, smi) in s2fp_fmap:
                sf_d = s2fp_fmap[(mid_s, smi)]
                if "s2fp_nb_ll" in sf_d and math.isfinite(_safe_float(sf_d["s2fp_nb_ll"])):
                    s2fp_nb_a[i] = float(sf_d["s2fp_nb_ll"])
                if "s2fp_elem_scaled_loss" in sf_d and math.isfinite(_safe_float(sf_d["s2fp_elem_scaled_loss"])):
                    s2fp_esc_a[i] = float(sf_d["s2fp_elem_scaled_loss"])
            if (mid_s, smi) in s2s_fmap:
                ss_d = s2s_fmap[(mid_s, smi)]
                if "s2s_tta_lse_lp06" in ss_d and math.isfinite(_safe_float(ss_d["s2s_tta_lse_lp06"])):
                    s2s_tta_a[i] = float(ss_d["s2s_tta_lse_lp06"])
            if ck and (mid_s, ck) in drm_map:
                drm_a[i] = float(drm_map[(mid_s, ck)])

        pop_z, _, _ = _within_stats_v2(pop_a)
        mesh_z, _, _ = _within_stats_v2(mesh_a)
        X = np.column_stack([
            v1_z, v80_z, fp5_z,
            v1_gap, v80_gap, fp5_gap,
            v1_pct, v80_pct, fp5_pct,
            v80_fp_min, v80_fp_diff, ppm_a, absppm_a,
            pop_a, pop_z, pub_a, pat_a, mesh_a, mesh_z, sub_a,
            coco_a, lot_a, npa_a, hasnp_a,
            srcnp_a, pw_a, vnd_a,
            rules_a, inv2_a, insp_a,
        ]).astype(np.float32)

        gbdt_raw = predict_meta_ranker_scores(X, ranker=meta_rk)
        gbdt_z, _, _ = _within_stats_v2(gbdt_raw)
        s2fp_z, _, _ = _within_stats_v2(s2fp_a)
        s2fp_nb_z, _, _ = _within_stats_v2(s2fp_nb_a)
        s2s_tta_z, _, _ = _within_stats_v2(s2s_tta_a)

        has_v80_m = bool(np.isfinite(v80_a).sum() >= 2)
        has_fp5_m = bool(np.isfinite(fp5_a).sum() >= 2)
        has_s2fp_nb_m = bool(np.isfinite(s2fp_nb_a).sum() >= 2)
        has_s2s_tta_m = bool(np.isfinite(s2s_tta_a).sum() >= 2)

        z_ice = _score_dict_z(orig_raw[:25], ice_all.get(mid_s) or {}) if ice_all.get(mid_s) else {}
        z_gl = _score_dict_z(orig_raw[:25], gl_all.get(mid_s) or {}) if gl_all.get(mid_s) else {}
        z_v10 = _score_dict_z(orig_raw[:25], v10_all.get(mid_s) or {}) if v10_all.get(mid_s) else {}

        orig_pos = {s: idx for idx, s in enumerate(orig_raw)}
        non_dummy_extra = [i for i, s in enumerate(all_smis) if s not in orig_pos and s not in _C2_BAD_SMILES]

        if orig_raw[0] in _C2_BAD_SMILES and (len(orig_non_dummy) > 0 or len(non_dummy_extra) > 0):
            if orig_non_dummy:
                leader_idx = next((i for i, s in enumerate(all_smis) if s not in _C2_BAD_SMILES), 0)
            else:
                leader_idx = max(non_dummy_extra, key=lambda i: (float(gbdt_z[i]), -i))
            stats["dummy_tokens_dropped"] += 1
        else:
            leader_idx = 0

        lead_smi = all_smis[leader_idx]
        lead_key = ck_list[leader_idx]
        seen_smis = {lead_smi}
        seen_keys = {lead_key} if lead_key else set()

        base_scored: List[Tuple[float, int, str]] = []
        extra_scored: List[Tuple[float, float, int, str]] = []
        idx_by_smi: Dict[str, int] = {s: i for i, s in enumerate(all_smis)}

        for i, smi in enumerate(all_smis):
            if i == leader_idx or smi in _C2_BAD_SMILES:
                continue
            r0 = orig_pos.get(smi)
            comb_meta = (
                float(gbdt_w) * float(gbdt_z[i])
                + (float(spec2fp_w) * float(s2fp_z[i]) if math.isfinite(s2fp_a[i]) else 0.0)
                + (float(s2fp_nb_w) * float(s2fp_nb_z[i]) if math.isfinite(s2fp_nb_a[i]) else 0.0)
                + (float(s2s_w) * float(s2s_tta_z[i]) if math.isfinite(s2s_tta_a[i]) else 0.0)
                + float(dreams_w) * float(drm_a[i])
                - float(isomer_pen_w) * float(iso_pen_a[i])
            )
            if r0 is not None:
                tot = -float(pos_alpha) * math.log1p(float(r0)) + comb_meta
                base_scored.append((tot, i, smi))
            else:
                extra_scored.append((float(gbdt_z[i]), comb_meta, i, smi))

        base_scored.sort(key=lambda t: (-t[0], t[1]))
        extra_scored.sort(key=lambda t: (-t[0], -t[1], t[2]))

        ranked_tail: List[str] = []
        for _, i, smi in base_scored:
            ck = ck_list[i]
            if smi in seen_smis or (ck and ck in seen_keys):
                stats["dedup_slots_reclaimed"] += 1
                continue
            seen_smis.add(smi)
            if ck:
                seen_keys.add(ck)
            ranked_tail.append(smi)
            if len(ranked_tail) >= 24:
                break

        if guard_ranks_2_4 and (z_ice or z_gl or z_v10):
            for r0_slot in (1, 2, 3):
                if r0_slot >= len(orig_raw):
                    continue
                p_smi = orig_raw[r0_slot]
                if p_smi not in ranked_tail or p_smi == lead_smi:
                    continue
                max_e160_z = max(
                    _safe_float(z_ice.get(p_smi, -999.0)) if math.isfinite(_safe_float(z_ice.get(p_smi))) else -999.0,
                    _safe_float(z_gl.get(p_smi, -999.0)) if math.isfinite(_safe_float(z_gl.get(p_smi))) else -999.0,
                    _safe_float(z_v10.get(p_smi, -999.0)) if math.isfinite(_safe_float(z_v10.get(p_smi))) else -999.0,
                )
                if max_e160_z < float(e160_strong_z):
                    continue
                pi = idx_by_smi.get(p_smi)
                if pi is None:
                    continue
                cur_pos = ranked_tail.index(p_smi)
                if cur_pos <= 2:
                    continue
                active_dissent = True
                for disp_smi in ranked_tail[:min(3, len(ranked_tail))]:
                    di_idx = idx_by_smi.get(disp_smi)
                    if di_idx is None:
                        continue
                    conds = []
                    if has_v80_m and math.isfinite(v80_a[di_idx]) and math.isfinite(v80_a[pi]):
                        conds.append(v80_z[di_idx] > v80_z[pi])
                    if has_fp5_m and math.isfinite(fp5_a[di_idx]) and math.isfinite(fp5_a[pi]):
                        conds.append(fp5_z[di_idx] > fp5_z[pi])
                    if has_s2fp_nb_m and math.isfinite(s2fp_nb_a[di_idx]) and math.isfinite(s2fp_nb_a[pi]):
                        conds.append(s2fp_nb_z[di_idx] > s2fp_nb_z[pi])
                    if has_s2s_tta_m and math.isfinite(s2s_tta_a[di_idx]) and math.isfinite(s2s_tta_a[pi]):
                        conds.append(s2s_tta_z[di_idx] > s2s_tta_z[pi])
                    if not (conds and all(conds)):
                        active_dissent = False
                        break
                if not active_dissent:
                    ranked_tail.pop(cur_pos)
                    ranked_tail.insert(min(r0_slot - 1, 2, len(ranked_tail)), p_smi)
                    stats["ranks_2_4_protected"] += 1

        if int(upper_rescue_cap) > 0 and extra_scored and len(ranked_tail) >= 1:
            n_upper_added = 0
            for _, _, o_i, o_smi in sorted(extra_scored, key=lambda t: (-t[1], -t[0], t[2])):
                if n_upper_added >= int(upper_rescue_cap):
                    break
                ck = ck_list[o_i]
                if o_smi in seen_smis or (ck and ck in seen_keys):
                    continue
                if nm_q and nm_q > 50 and absppm_a[o_i] > float(max_outsider_ppm):
                    continue
                if not (has_v80_m and has_fp5_m and math.isfinite(v80_a[o_i]) and math.isfinite(fp5_a[o_i])):
                    continue
                insert_pos = None
                for k_pos in range(min(9, len(ranked_tail))):
                    inc_smi = ranked_tail[k_pos]
                    inc_i = idx_by_smi.get(inc_smi)
                    if inc_i is None:
                        continue
                    if math.isfinite(s2fp_esc_a[o_i]):
                        fml_ok = (s2fp_esc_a[o_i] <= float(max_elem_scaled_loss)) or (
                            math.isfinite(s2fp_esc_a[inc_i]) and s2fp_esc_a[o_i] <= s2fp_esc_a[inc_i]
                        )
                        if not fml_ok:
                            continue
                    if not (math.isfinite(v80_a[inc_i]) and v80_z[o_i] > v80_z[inc_i]):
                        continue
                    if not (math.isfinite(fp5_a[inc_i]) and fp5_z[o_i] > fp5_z[inc_i]):
                        continue
                    if has_s2fp_nb_m and math.isfinite(s2fp_nb_a[o_i]) and math.isfinite(s2fp_nb_a[inc_i]):
                        if not (s2fp_nb_z[o_i] > s2fp_nb_z[inc_i]):
                            continue
                    if has_s2s_tta_m and math.isfinite(s2s_tta_a[o_i]) and math.isfinite(s2s_tta_a[inc_i]):
                        if not (s2s_tta_z[o_i] > s2s_tta_z[inc_i]):
                            continue
                    insert_pos = k_pos
                    break
                if insert_pos is not None:
                    ranked_tail.insert(insert_pos, o_smi)
                    seen_smis.add(o_smi)
                    if ck:
                        seen_keys.add(ck)
                    ranked_tail = ranked_tail[:24]
                    n_upper_added += 1
                    stats["upper_rescued"] += 1

        if int(tail_rescue_slots) > 0 and len(ranked_tail) == 24 and extra_scored:
            strong_extras = [t for t in extra_scored if t[0] >= float(tail_min_z_gbdt) and t[3] not in seen_smis]
            if strong_extras:
                replaced = 0
                keep_prefix = ranked_tail[:-min(int(tail_rescue_slots), len(strong_extras))]
                kept_set = {lead_smi} | set(keep_prefix)
                kept_keys = {k for k in ([lead_key] + [ck_list[idx_by_smi[x]] for x in keep_prefix if x in idx_by_smi]) if k}
                new_tail = list(keep_prefix)
                for z_g, _, i, smi in strong_extras:
                    if len(new_tail) >= 24:
                        break
                    ck = ck_list[i]
                    if smi in kept_set or (ck and ck in kept_keys):
                        continue
                    kept_set.add(smi)
                    if ck:
                        kept_keys.add(ck)
                    new_tail.append(smi)
                    replaced += 1
                for smi in ranked_tail:
                    if len(new_tail) >= 24:
                        break
                    ck = canon_fn(smi) or raw_fn(smi)
                    if smi in kept_set or (ck and ck in kept_keys):
                        continue
                    kept_set.add(smi)
                    if ck:
                        kept_keys.add(ck)
                    new_tail.append(smi)
                ranked_tail = new_tail
                seen_smis = kept_set
                seen_keys = kept_keys
                stats["tail_rescued"] += replaced

        if len(ranked_tail) < 24:
            for _, _, i, smi in extra_scored:
                if len(ranked_tail) >= 24:
                    break
                ck = ck_list[i]
                if smi in seen_smis or (ck and ck in seen_keys):
                    continue
                seen_smis.add(smi)
                if ck:
                    seen_keys.add(ck)
                ranked_tail.append(smi)
                stats["outsider_backfills"] += 1

        final_list = [lead_smi] + ranked_tail[:24]
        if final_list[0] == orig_raw[0]:
            stats["rank1_preserved"] += 1
        if final_list != orig_raw[:len(final_list)]:
            stats["reranked_rows"] += 1
        updated[mid_s] = final_list

    return updated, stats


_META_RANKER_B85: str = (
    '{Wp48S^xk9=GL@E0stWa761SMbT8$j;=M!f{#^h)h=|6MwuZ@!W!~de`jeYd{n45TF93lU*QCzWVxseC4SeuDc-~p4AgX!w-8A9QlZNp*Wd9aoyFAD+xO=3`'
    '=Ngh285*uR5abpF4kvRO<z&8k?zjm^Lr)X1c`-9;wq{uL2;)UO{3%r2k(}AluGsv2(^Ll{{OSc7eV7k8!(B%$vRwVb{_p~`d%5+BDB-%OrBlish0*xv?s&TC'
    'kTRBqf7~0VI(86k2&h7xj$O1ZZJ55irl;@TUbbPhFd<Lc3{JYLn<+6V&k`03j~8%?s-}=rN;8+zS4Q#c?2{Xi{xF_goqD#pE($GqaW?AJ1HwwV6DPO9<2d-K'
    '4OTd5ijuM0!$b;O2f0VBhvh3fZ>kY94*D?q`$%t>7BSgQO28W~nddQ`OYsd5@0qH1Dx&nFpE1bO9eSio6tn2M0(dvC^5Er_HTa<MGibAlvs9vSmMxV3A*&`B'
    'sFaz>uN%});{$mMKZOPFs3P#SR4jD$mXVqT`3V8+?#AXlh;_SncogP<B4Rg#Db2pg8cD{hjn|<YzTm1F0RZp%pNLpF7jzFx-`u6y^_ABan^nu$0}0psJJ9BL'
    '4Px;ZQ5pZM=Df3@OeVs>4ZcHF8+&`{_Nbf*1Oqx1X)WW?UPmtE7ZR`ZlCqyT&Yz~MHA6)H1>exUBqH%aI&v#n*xYkuZvsi;w_9ve3&+?SC^#9tmXQ%7{ms>l'
    '9eWXCBBpK!s9RtLz8A<l^-cwfLPW`hY`{)tMNvpJidV9v;LR}3ssuHuP$i62__rThu`XbJFG{U$1@n-;jg0oLQYq;m5i!#AqCLV-l=`!~aKOLvZ5@N)s9+e_'
    '&L)Sbgi#u9d6{fmQf+&|WFMJF;z2N_S*6(`FwyU|CIOr*7O+lk(>Ge}Cb7a;j3(bAu)Eaqpuh;bHMGb)UUe~TB)I4uf+#06B%Nm50C!b5GThezx(30>XbP%g'
    'GPmQmx(^FJw0>w9mv6v|ON{{sGl10m{?ERHdW7pq)uKh|j3n;qIp(~K@n!T1o4BmORWpn;|0i!uD4>i#1<Lf2LfD(o1?*A_-E6wOTW*F2SYt2camGehk=glr'
    'ghI7zy8ZB&3ZcN@4NYEJ<f45{{D0DUy4T6B+08PT%#RQnPPmt=X#6twr^~Pz4V_T-Hndh6Y`<Qv@)a22?9D}KBt?Ae7wtAgl~xFtpO99pwQ7?c(B2XouO5IU'
    ';masV2I)GeqsJ7=H;{Yu#gKm(%d(IQCW+c?JgyGH0CN#2_&!JIyZ9qNGd+$(U%_-l+F}J<mks>q*<ig3jyOBwk!62(VWTCI2~BcX`;y9gf8jVs&~xHNHQhNV'
    'Cgmw>UMQ<sQJRG48Wg#Mk8z)ac@Q*tAoa%h1<c0ODrCdBSN>!qO8fZIj`ZnTTi)ENkB6xc&63G{JEi5{*+*A;uOk3+x`sY{zACGgO;g9CYMi1z9!Y_E(-^xW'
    'V=AAsiwE>n(za|}Iz77xd){I~`UW*S0)780o|gRfrV71hNO1mzw<!k<Y|!)VQbV|r>RPgOGc!&##nzk2Ua^P*qY)$_NQ(Hk#^F4o_kE5agu;^}lFS<Tksm8e'
    '%@^pvTMICQpLGY!do}v<Rfl!vlv~!Xn`wf+DCXlk{s<+=7xVtkfU_Cm3z#VTgdPjgIB>A2zHC1HBUX*l@4&skY<>bO4^sFC4i>nxj#qrfYyGY9*Ti-c<Y-K2'
    '^Y<okuj0xUY&rP4*CX+D(#A0~Fx@S%n{A6lGa4$IGhP_-(~WmRD(a3*2c=-aIa3tK(^H{^D$!TXS?X_Ul(bgGc8r&xO1r2j%x)|sg_o@jCZ6j6dd6a&<*b%2'
    '_J_><UgPo78J7@)8X#@Fb1}GtIG&<wNAZS9pav}`?@|;7<getun_4oEH=u4;r*~j#z~m5fvIH_2E}ZG5wR2+24e|+$=x(HjIg>j+tK`q-Ih%W&`BBp$BkET)'
    'UWa}^ej<VZsIu6&)H%M)gLFnWWN8am=-Hsl_^0NKV`uDZE)<sJ^54IzO1(vs-+PWw7mJex3H17hiRP0<uJ2K3MfcYk(7Q%MpbgvXpsIUtPcD<EgH%|?=N<hg'
    '!dXx`atjMbWDvAM%p=wI=C0fpSv$Bg*@iGGMef}wN^nMc#~dX3_&l{uC{=~OSQ2ZV*svWSdIX-Pd63pLg`gA$d(|pY<i7a322TvoBIe(d8!xv$p@>~PH!&=*'
    'L@fwvX=WS!`ti|<XnEe#TvYC+Bfcmj;9LPWKuMa7bYwT>!St)*c?JF`acBq*VeeHy`v7Bkdpk&EJ`irXesI#1xB!Z_s*=GS-pO#snc{%nT&3Wl5(PJ|d2bS<'
    'N?u6p)q*QODM~dC<rbmgi8^b_AlUkMmp{qGx5~z_n3J76gEQSNwT88B6Cz^42v^6g0bgI8kE@2GfQ|}PH@D{MU_g<AQ_)(Sy@?38G3s3`uYbs5uR=S5i?HkQ'
    'VZlR~nhy8IkI^<qc+~FvDJ8_9G3=R5rcHr|M2JNoGVw_(BpOpq3~(c+Y3%L8m~-)t4g`)w%J``fS9WE-XHrBS7e5ob^q|{!^IRqd);kInNTeKkn0}16vx23z'
    'ywl*K`_Z54@P>g{3XySe2R&wJ5(&(_QT2X7DN`2t1HuG>_%r)}1GEpB(Mxs5ntjV~9SMZM=Z#~mK@0LaOC&mxDGg*V{lN?yi%5Vb=0zMJ7O|X5)b&sc8_~nZ'
    'C^}Ov{Wg`M<2+XeQg6SI&}|YM9B{H*_}dtl;V;_80NcZ{;Q>(=C?aARt+3z^;Zi_Gv+;b(l%Af+vu}^YV`UD%@I6u{-0~u6>dT=^KSkfdscvzF4ob}p;m39+'
    'rK@-!;6sU>3arszb*OUERk?`1tS=s|{Pbwb353r*S*bYl|BG#U{v>egdTm(L$&XdZo|NXO5Z<cIkd|h8^r7^w*VviC<Y~CL#>l@#2qFZ6OGpf}ZjLwS6~1=u'
    'ZT^@P=QWEz7saWWMGT`?KyQuJcs)72H9~%ha@YDt)l^39ObO@xJ3tCmDTFW71L?kgQs{auWoYX<#x#eW68?PxV^ux)b6h<vL;x#twS@qOK`G4@TZuI#pzAJj'
    '0~6|xnW&L{^R?1R06b52676jE2%3t0bhpN@urg4@b;9dOzzQz<yO?r`)oJ%_Hfl`fbz{23@<Q8=nY5r}5=x{QdlgVcPt#Q_CCSeRx8xzcH47q;Q`T@|ksqv_'
    'qfLZZ)%(?OqRJR9wT~7`<_*2dzQp4KAy>|V>Fn;QCZ{BTythqX-=^h<d_XGaJcgV<0slCykW?lx#la(7uUU|cWTh;G*X);Tx#}@ZF~)(apLst1>NxTyLNWV<'
    'b+)a}zY8<4)cSs@?W)Kdia$5uGH#9Yo<CKaT4+r#Z8F6FDi;&u2w{IAeuANvB&ZED^oD3=E37l&OXOJAshqdQlVNM08QwMGtV^$*9};VG1S?5>h6z;gdel_8'
    'kt&nhmP~oLMOTC|)*+jk)g(M<i_caKpj)PZB$9q*8Hy>t2&HpFKBJOwMarwyP0*eJL{9@beZ?ueh4mi$F<$#8KdEDb5iE<gqC(i8AvPm($N_BB2_nLU-HWw6'
    '$2c<VR?sfwcCF3@M?b<tU;hL16`Spf{f9PA*H*+p2c7H2D~|Uc9eOY6Jq|jX^$ckdr1h~&qiDV}d@jGK_5DQ`EH>~SnsspV2$op1Fo7zmTF1zH;Q1T5vHleA'
    'nQbh*hyvcn!&DYM&h38kiR|O@e2_Ekxz`(BfjJF2GK!?fboBKl76D-3z{(ScW5x&R5rk%o*{0|W^GpW*P^++oCa|8njztV6xz|KI<O7SXL6(lq%7D@OtC99n'
    'V2|59%cJ+*5rt>PHx0FWz>8AS5&Ccq<>yj{Rx3l0c~9R+G4vUmlrviH#1YCL+os6O-d&Ta@Cu_BdDp}4jJhZOq}HzX$wq0UHhDRK5@m1CdUMJYWT)L31Na5M'
    '0Crx;cT5s}Z8ctL!9547=hx-=liY?yfo(eXKyT(616=Olnz!cg41@9&9rpG8msezhs>Are8idT;L(5OF&K6B@fH>?(8UTp+@I*NihEp5Pt)o|&K7vkI%VGP~'
    'Tb(3rt%NMm1afC$r@{U}bJEiAea-)Fw^$?2(errEc;sTcJY0ckh8s4_Jf>{1dP+|jGt9&Llw+GQNO7QB7*!Lr2dMn&Kf(Y$dm|K7#RuT1n$HzBjOrI%e00vC'
    'zHK?=Og5t91#Ft@Ogc|d={L-?u_z8W-85O<{SS~_(s{9tE<4r6$`EBx*mmii^`-?av@_2EgVvgFTW;NE(cXciRe8Y7n&d>6nFJfpXDCaWDZiOtYx+Wgn#%oW'
    '^K*6v`wf*YM~`+C31lyiY9-t_RPmYKT!eFAqj*H#%<u7nMzC0-yW_z(NydrZJ^%g99Ch*}B&q^Pro+K3DP^3h7?3%heq3q^Xgp&|u9h;0U+4<&@Yeu5=}c)G'
    'G$9*3l5bI0N1x7<=im)Wf|$=04VfJ_9e%ms)ytH9<u_w3--leFzM)=h5#^`@lSpfZD6up~*Kg6`z()srTb`mgM9%=3b~hJ#(3#Za-T2Pp1Z}7<2`&ugOUH6I'
    '5TU|}3Tx9Z0{HCs!j9k21@(Eev)dX7{P?P(APha}GUV*3ACV(H?Z5{CfCpWmI@X3+q@g#vzv?<wg^{Two^cgbP&Qx5Bi4@(a19FLz_A7L{B!kg_(Tv};Sich'
    '-e$Un9O1*bsegR)v3GI;?6TqMe3d`Wp|w@mA3tb6+=xHI6(gLkjAh~C(y98lb3n3Sx6@y*(GVUBgeegbDj>5zNSOcQDhs{J6#mnh16=POe8~V~04-U`6SxBL'
    '`OHZ}-8X++fRFD?pH}!mIYuyF@A$qVDZ%n9G(Y7hF|Ji_;2*8^pM~zvX}j<k(gDG7;TPQ7b1=_qzRl`#&S<yBfgO3#MJ#Psdf^HTaAq~&4o(J>zd`q=nF;ib'
    '7XsO5dr??GQ3f)S&pZS}4v{`(4N#C+D5z6(5C)=`Mw-gCx~8%F(;!L36y}@gT|%yRIKxwFqh>~Lahh?Aj;5EjlQ2%_K#+5m1X~xdh3Z_?P|@7^WrH@XNzKD5'
    '^qX*`?l!ZCo1W0`I!g~#cts~-1-!#86r4ZBb84r=jBz343n8HpB1j*No$zmXGgxqEhG*khx*#suzrnqIbmSfNo3X!iPj87<B1&RvN}Ds$k}x=ZJ3H^a!QCA4'
    'fu5N)mz2pAgU^9;VHJm)oP2Pw3?vlceE@D1J*SmHqx@qCbrdRk?Ws9@JK>#vWzOYIkCc?vNOn~Z^<9}FN$qI&B}|o=#@~UDf3LX|cYnR@Esa8vO%@b~9^%oi'
    'NEIY$`Q0VLdS(_@b%_I~OHLahmC3=aP0HyLr#F1Km^ff9B8kAs!H)=n+3xReRQ|RM?~LH$Ozg|MaMok%FCcFd3YmnQY><Jj(yj$74Gr1$`kQ(gQGVbf&J**~'
    'r~dXLb$xksZ+a`FJ5ejI%EpnS|EUIzzcn&zT%*2BFb-7O>??JK-H;qYorp*nxFeZEJrQ5nanIJ*tM4_c6hVHQ-1JJRL9>_Jt?~`cD)0+7%Lf*Jo(?6=K9c8_'
    'd}8Z%wj3`+?RbHI5INsZ_?`Biz*M5%BMuPVz&bz<9nK_pi0eB6bEp(ry_RB_&RF|%=5iPf4ZD(Z)spyUm&vM{aHR8<11QAx8qsC5@MGak2~}^mV)5|hZ-wB('
    'msAywmkLQhS$$18(l5zQz=J9a-l2Dy6$V21fq~e6HqW!@jNv{--CHC!dA5VRJ`nS$$ItupWebutoKRBAc-<IlxED5;x8)5?=F_saoES0=@M!6diH?*N%LM9m'
    'e$8062jLNUJukwA^6g%>mxRM78amg~sWp4!u1)$y^N&VR%Dl`CfLYpDoeka#K*Ja#C}*`}jiKE?yyGZxNC;0kniB-AvBx6>S|6P?Jb*eUuCE!NQP|$$L$zNw'
    'eFEgExaq1=Be{I2l}SQ`fY-@#^^g+%0!gtt_I@0Dc%pE9C)b8?@V>Qyt-GA98fQp-jwFGZ^`7U?*-~!teC1wCql35%Bm-A>HSuqmycQN*s^AL)wejq9!yjYK'
    'dbP#$X$(Q#ZY}vuvu)5+#|5)9te17%V|bWD+2rFC>tsRmlu@Tu2FANVBnlIrk^icIqH8=5Nyu^BGqo)j&=NUg>k*aXhmx22lzL^$>8ES@1lfFp$*YWIuAst!'
    'W~065@<kKbV8$r+CK|pHx-ejlKa2h-t5$^32XDTH>q_Fbp@Xo5CmBpr{esA7Ll|2i6mOH)_cI?s8gCp*0?avOs1n@9tliY`*YsDQbWzuiSeQ6P;&#XfsF`>8'
    '4|CJJP@v2+O8^^$AzWwi7#s5~a|!%I^66)dshD!5bqJJDZKTT9p<HSnnwo=BZvR=9hziEPYVoMlCK_9Y;^QFN9A2RZj6MjJ-9QQb^-<zc(|<Vg$}d!NB4vEM'
    'j>SbRTxKfEFJPWhzYJoz0L?lz#<KAlx^sG0%vc%!2zD0PM@+IB=E~KNPEc{0LVZ8J;)P~-SHwEBm)(<pf+C+E2d$(KvO+_RaCes{yGJS#bCQKSkwfgqp*khi'
    'dvT`_xkesc$&;Fre254&H58;{DU^-l6I5Eq$UD|j{y4*#U{*h95gPg!f|-(~)K{zyG+++{O*bF8Su`p5rkewnzTvX2Mef~#00aC<J`EZlMlQ2m5WHn(TVL#x'
    'JOTxQ7RNg5(Qm*YutsBg!Bywud+t_UWE+#mox7A?o!M!^#D5qpRg;iJZ+2&y!_v45S~KS)jnftbdk?Itu13`x0Q9l~8(ezA4TTF2*JN1a+Vb>0cu!CNG;#Z0'
    '9T<7|sMK4#SR++wt76;lO!!1fRd4Fv(Mg~5tZM)ILaDNpOm8R!jV6vgm#HNJ%f-Nf!(2}|Z?5a$wCjc&R;=^rThaia;jBj*%U5b{L~Zns;+1Mja>F^`{O#yV'
    '8*JtD&~0cTcCSU@>C9s0R6c)&`4ERq$|PLaD4<fe^uy-8au8XZ2i!s-H1JoAd9QVy316%Q)v%lqG3`U0F{YGyXJ?7zz%iB-$}O9qW_Oj_8AQb1b0@m#6EfM7'
    'FO>K*UTogUIS<Dapc^RawAUVZ=?ijC2x!-86F?xwUT;IG*}6`uFiDA{7SK&KX`wo{kV+I1bZjMF!5QCDI2=uv7*{a4BAs7V6FN?$%X0^7yg?yHzq-irRY+wF'
    '*lYzo$=-u9s>+@4OcWk{JGC?Xb021BCrbhdP1zK#7JT!I<bPPy!QD`Q>(?|})0K~0HPSL$rXz$mk76Ghirf2-x4X_r$!uLX)B#kNd6e+8oSEDfoYH}P<;1rF'
    'vPyM+FsSo24B>(NZS9w(oXPatvBog=DF%{qWDw%Q6o__JQADu`^yFE{t|5EHB0M(Tajy)pAalSzw`&59xM&lyf^F*2jbgx`#cToc*vrc_$S?&b22MYtWUm|S'
    'tEG;b1-WAphH1Qy(Fy0^bVCjUDs8LFMY-)_@AaKgNrtG}2)!|y2y;P10>-OMpTWx4SW*dItvYa3(rT0#FwtL&kuyMHC=GvYy#joS@|;cme0>J_NyU~S)=mZD'
    '$@AwMwJiS+L(6?W{-`7!Bg`v3Gg9##-$|*pv}|QPWD}VXQ{{)LcP69LiP(3|y`8$e<yZg<+fCjic~uiCnfW1xLhX_x`*b-EUAB^9ySs#n)ZloDO%_eHFAcDF'
    'F&xr#_W6DryWxL<aWGL5%;|ys^rz>3{jZ1O-4a=I`q;?`uMvG{+d{1+^&Eu}-REwDtSr*)8&f=c-ajFX3))2W&ta8#wyB)$j>!~v+^N(dNg<$rb!3LFH@mvR'
    '4^TaH9c6*RlyoE^*cxG@iS2kMrz;8HhlBmhOXR~~dGhU!GPH#i6pS-Swl%k^?Yns?Zz{RGq`N=hYARWhi2(FfS#tjLG%NpU4>?&r!DU+dha>w{^@=%Fz?GIa'
    'puThN{bvvd07h(8hlRzGLMB2ZZyrNVu!+MnWlq166oSE~orq~a!<VNO3I-c)UPapBV{P*C_Bu9}cX7jInBG3eR4OzECcV;Z?9o<Jd7DHT{=8ex;b(z}_8^$H'
    '3BhKa@EY>nxc9ik7N`t1#U4jMB*TXhU1~|Ds~|dbQtIsq8mm(JU?NV&%6Wjh#5Y&Vc=5UYtM8ZvA&9}ePSH;ypjxML3r?M+n>E4&D$2|~&Ug9NZ)q?|9l2u4'
    'jx`{I50`<m-;d9W5?Mc%W_ek1N<p(|&Loq{@~x~`X0}#OuMsdthXk9ey6C~(`EfUP{&+}>8l+0i3)5GX0SWz&9{ay@8(`JipO4qsV8p@Y9hPBse6a5pVu)r2'
    '3Xc5C;j<ql47?BzMO06*6g2~dz)izhsa5hvbrPL=X@ShRaB-U`$=%Zop!ow+;uC9a1q)Lis#WJ27M#kcaKn#^jio;U@-^RpTX2l-9#XP9hbvC?u!WHR5|9uV'
    's~ycTaDb}=ajB%MHIY%*sHUjHd_1{K3rtpi8j$dZRD1#_HXwatcO|MrusI5ZPVQghH;=XN&5dNIJO;S6n=_qUYco(!=e^_H*CO~p{nj53Cvku4BcDgs-w$is'
    '0mfYsi8ZIfy&ST3e<6Mv`SjkojdW>a_KN6-m1>R|_8sCCa6i^yE7GB%P5IaXrz|bI9m1e$R+2sSCeZRZ-29FbV60XNjGbf4;GaHz;EnQb*`J8&omXq%|0^3_'
    'yXhC-*)hQ_=Zr4ukS9ecdfj-u#_vk%x=RPo2U?NMBx-*1f%hLQHo1XD-jHrjsD2jyp<82LB$q2<joG2e+UKL~fmPQxaELqoQ8kIrQUI$5M5n|GFzhsG;8{lO'
    'Q?(>PlBKCH8)2wH&B?PT2Soe&pP`m9%x~r(&B`zHN_XD;D1w`sWA45q>sb*dNhmD&?T$Mj29QTE0r|Qj1OSRs$F2#MbG3cR`xom~&8q+cIW|-P=9LZ-VT|%K'
    'g*9@fJ`s<IsDWMIv|@2SLRpV2{@ygPES@mJ0hjHG3XFTZT^wMDEm&J8i;l6Qd4$+^+d7wklIFqnUW#PKpS+GfMqRuR_Zwpon_8NA2${g3o+JM{X%UI#rV_3h'
    'Yy-F_`RdqWXDiFQkz<P+Ohv-y-SQq0C6cSa2M#xfT~0;(V|_r#O7#XPp<uzKk7i9B(sa|B)c_vyXLbj_rXt^gFg3+MHP!&pl@iN7AtoES*T~7Asg}fwh+7d-'
    'A*(ob-u;<;GVSd~qHKj>86O!>H^=Q;Ti_DXY!f$K)qcjELcmd-!Wl>3Tg}$ZVFnB7pPate&>Ldx<Z=`isfW53^u!0L?{($mr7iN)79S!CgPL`7px3k<3mH(f'
    'zLs@Pxzq-|-E}mZxLr(PR99Bq>q76_E;|QRy9k8TLaAshC=mm)k>DKp)-;t3ww450L7Xy=oU)wn;hs|$>FGiAJE|P=P*IdK*Lb)Wm2>IbAMww^ixYamvqtfP'
    'RN+-IYMCd~hVnz-t$Wd^+<!ozHi-YoqwL^nVxoXC6R=n(8t;I}3ki{(#R;Rdo1ZdVykZ}!dCmvmC<BRRuE#T?9eC)ObvH2k)QNyfg`CRp`Lk6kSZ~F=xSTFG'
    'A#j(n{@e&Sn2zyTFzMFx^kR#<SDUZl*g1d0V1+7LtnM0O4I$j-ld}iAd#Thh*H;XY6B4R%=GO=|@ViK-+});WHlMU<9#7Kc;haKn{%bza2<5-;E^Nd^tdGV_'
    '%~~(Fdtk_teYqHg#{Ul)xlT~;ZR3G1@5t&1CQr3+oWjeK)EwZgyaQ{u105n#681cJhWWiI2=2ZsZ3PV-$RvB+xD#L*F2&c+6j|+P37nd+BI>P=;V*jw8Yzyr'
    'f6gwSIP~)D#u`O`$WqEeDhj>WXCO4{bC(d>#67|Wj;<-n*nMEX_ce^663uNX87Gk<+T<Z&&y4o@jd=Ed(JCzQci3Huu$~h)@eKt*uSt|kw@om5_BcqPNEY?X'
    '3K7esF<tvicuMfRL;4W}*>Q{oGT5WoXo>DPzCz<mG6Z5L%LIyug$YCQcIX~07e7j&;#Kv;y5gbsYjp}o0DX13GnlAuJW0^d8!`4kqv%!6Mv0zf;qHmD*1IxU'
    'k&CQ#=z(d_{Jwz9)h*F@2r9v~V&l7?iJOMNJYn>{QmBS`+1~ySJaA(gorr9QJT7s)Fh21BLaK<mq$h4JFT>$*?x)fhM_<s*e^%+N{JR^uu!}rt;A~THz%?vm'
    'qr#&4qI&4K%_#1Th>9+9Bgi3#o$T*9p{N(a%$61$aTs?Kmz5A@&k5je^lKV{kYIp)kU4F5J0u+CwOsuLTkek{hkwdK_UWW1@pz>h#zkyeR$O5mumIi0IThX~'
    'sBA$)@pk+Gp1e;Vng9#rL=5ABz}*B^Xx;|hwJ4$UIZyc<0~}>-Af{rMILa<Pd>~gP{U*u4HKm`Oh>xu77O3_kTxEuSaW<g>q^77u$&>bb1a^?xD#&4JUdY7N'
    '{jM9?(r~j<e1<8!t4h$xrA@7Y6<HT!1-v_m>=%5pSmv{Ahfs0)4FDWMv_usC+Q|EFtqf$MMc+L=_i3;m61CiH3WR`%j>)KEp0ibK6Dmu7=KptBHZ$j0456+z'
    'TK))jb6*BiB&`Jnav3xHsg5AWyRWS6_8{9SAXALMjMQbc&ppChw^qNG2_hC1yTVIzyiM7i%NGZtjJ%V}bLWZX4Vr?|;g>nnUsskG2FyyQkQ7z8$7q1Y7VfDo'
    '20&fwb?_OfoVyd$a6!1=yj=8uACYwe8AnLd?s(!i-32{~zT8w6Bsv20{DxDWkr^og`sfI>2pew!TY61$MsdUmn=2+S8iK-_P&Q8eD>+ameuD{APOIbqDZbwZ'
    'Z{v=F`1PWTH>uE)>nS)w`+@uPdX@#jeUTY~Z1_l4tmNguV2X{UymY~c!CZFK)T;FkPM0q9&~V;;b?T@LgZ6wWno^qjC%YB|kPUDgL|b3iZyD#xaXrfC+)5!N'
    '+sE1Uz?T!yNf=V{VXbEFn-^L~1kF3Z>R1gy2+47Sxv0vQ|G*9|l{P}xB#wNo@=p*AZYEy&<R#NT5f13J$6w&(`P3YxXdR<%cPVmxs*Zrd4*L}#O{``f+@EGh'
    'LALPdTKt*LQS7KNgW4on$A(6YxrS6rve2{h%?GD(87+&2Y>I%B&NnQX=qZ@|ET1&b18_+@H+2ve`$1R$=2C8KiP=sB^|fmAea)iLy-jk^T@=<Y99?>e|AaIN'
    'f%<+Yx5h*KF^`lG3x){yI3_+HCpf6pnAt=yW$h(rEqnvd{5t@?tD2>J#Y!OyFzSQ3mxY7UX?(q*hA9KXKi110@c!J0K&8vRQ7?7G7&H}tHn9;L#S3P1JPqa|'
    'faJU%1!!y?n#fd}++DxL)%o>d1IHl_Kiq0Zgl5JE25WT2A73a}kKb6)ovruormWmlE3umeKHjbx?rU~f+Q=0I^5Rj1h_X2drq<^LPuXPxXH%)g61L#G?zy36'
    'jHR^%9EdPOX0$X)Ku<E~nmq-aXe+*r@%^fMqDyu}sJly8n4=E_ThoKi9Ypeg=~2uMy)L+|wyjjI^8#VEQ-<^G)OEe%F`NF@nkX9)tVjI}#Asakc8=Vyj3);{'
    'gHUDu=wDeM@u=Q8z$jy#W$U-W=gUg<ITkqKGI$NkPl_HNzJ4Srpb~#V5Ed{jY23?w5@IHfI;9yLu-G)$ebqVG8oJn@ve;$3^A0d#Zv&k<mz!<aGsVPIGzL!E'
    '!y;j%8~H~;na1{X$PzOySDnWKq~;0c@Jf>^L!}fbhaI;TdE10;I%{w&@>~&nGUByX)Gg#fJ@dhQ@$^kUGG2!XgGbL48a9HGKlARWmDYD^i<BgF=%jH{T|ZRX'
    'Ot~b?MSPgaPsx6CpW{PN-L8ky2eLR%yXTY6;G73eP#!Ua((jxem4QU4OOZ4HtVc4c$#^7LWv3;<Hhk0Eq<@Tib8E?J9EoCH0iS{h;8aOeADrn7fp3TpGJQ#U'
    'l`5o18j=uq!ZC=jh?ipvbr*E>r!gK!S&u#!Y)*?LMgFNAc$sQf$)D8_;oq6_*CZIH(doe74y@36eBT9<H4reR@4I4vmNGrDa~M7Th)xLJ>-P|in`&G98&!m^'
    '*~k}GM4&oz2HD4hV-<HBP^mv|WNg`Bg^FL)lMM)?e<|RvK9JxlKPI5nkxu5?mL#ip-^M);`bE2Iu_b)^sr++exs6UPm%C2;70W&0>`XCDFJJn8m4Ih6Ts{Ve'
    'h8Qt=(^BIZ`rP<Fq3R|n4SMBGamuwn$ZL0o3`z>u+tIo^h<gVzD&BAe)tct+4>*>usZm18F8|X_IQ_2jjw@N5t#I`76P^QboT;le21mVc`%6{AI2uCmsrjmn'
    '?D4lv#{nW0cvM*r1vRQEeCxl?v;l9{#RX->Jjo*iG>yd34%v#=Ro<IF9&S(-P0C7hV490|5iad593Lt?Xx;z}m}F7ysx;wWiINQu`zx0zUqcDN;P>P#j!_W-'
    'Pd=_he6hszr&`nn_%hfIBhJ&3vr;I3L+Tz*67NE_rd>~op99OJSf;y3dxO$!_Ce&eK|(@1>tJtEP@*FAF)_S%hbYfaLBy9y54zm%Si7;~{aI3cv2hE>k>>i}'
    '!Hqvjdzqd}Mga=B1*0nM_<nJbD;INzP#KzlX65a9bp%03{)P>&5_92VS4~aKB3Y%s%Os?Hu(GLMruGflzGV7R?NaHvQy1Zij<Fa&m*#}O4H2GdCRF1O4mlQR'
    '7ex$1HoNX?VE2G1y^XFpZm2QtPU>QS@w`5lNQ_AZR7vtbIxwwcu-tQ~u60V_|3X&|=>e-6Bf;9VJ{u=P7jHyA3Jw?0B9O_j7UVxP*JLC2p>~dFKAE^@@75Db'
    'h%*`>{}7?%5gPms$zDZPxO6W?br6;W#$Qdo*4^ks9Q(U0M~Q+lM&HrSush9xhPd&gBun8Ch8x(#B4H;foeQ*^7CThffEFxRY|(3u%S@uQj@HqReHmq#?xU1#'
    'FngEkLD^7i^%TVM1k!Q@hBW7nb?v0~)1S3~_}h@qgWl`Cpk8$VtH=RGx_KBqa;PI&;?TBHn5|dB>Ywk(7N%zKS&R{2MqhEh!pcU9gM^-gT=k?SY{S6a*}BXD'
    'v4$gG2aQ+&?8ea^a9gPUURDPfOTGPtPs}SN7NseWL%_sK?T^Je*}A0`26oT_3sUmXZ=UfCE9$I7s)>l<dJe$|0L7})vh=_*`Ll!YS7d64m`$Gl3k&lJTz2W2'
    '^I|~iCT;<4ezl*e+EQ$;TZ&E|oZOUo)LjU&Vy4}Pr^VlUkAMT#kkX7kN3@!hvD@_}_JUub)TeeWRn6}KhTQg#r=x(2MZ~s~!UChlm)6opI6K)&<j6_P_7n_L'
    '_?n6W?TLA!^v_7DHO(YgsRZk~&H4ndu}<_UvvH1&cDMz_$(H9qsGTxl{{?R8IS%3~m49|^(!p{mt3EF4-57)IZp?R)gv;@40s?`7o4N1Y^P(bP613SAxOLfN'
    'HWt_ID~#(|{9g*bgxv;yE&As~O7*r9X>hhj?|?jhBLv}?niC*C{#Rp#x1V~{?pAjL@Tw)h7bA}$0eL3io=NhBDDuda+@RNhWy7p^YtO#%ag#>nQZgHSbRC!%'
    '_s+_3i0;n}h;eJY(%5WEjYv~Y-$W^s^>C^5`nP%E7qTUhiI;0O;jyxaT5uwjGPV0=dpv#r%@T$dXnTD42uEwjWx%skNwb#n0lm|1`e(et^&q?f*_<6AtWQ@y'
    'Fm2&j3v-NB1X?qf0weGJa-su5K^`}^{Wk~gwK7}_+*#l~)?Wd+T>51go|9<4{>{w09b$d+wgyHhFVnu2vB{kfd?{#}z<3GJMfs(KbwgL+QO8dAB2rM3I?P!!'
    'heSRv9zz6mWN1ROQJ~Y_CfFf`JW{7dYs0EpEVQM9COtiL-1t}EzJ*;(@d&5Qf{cna;#B;zkaH;s5dpCt7~e-3vAe_RnU2SxgS`D15#cXivDK0`Z-wB0oX`4F'
    'gyTAzskSZE8rI$~@JN=fEdSc~*~2tT>K>uw2J8%)5pZJvFMPzSF~4jqzE(6jk{at;E7f+vRi}!kzpUfYNZvH(or|FRo;?03YkUgB+(|^B1~VSasNE_Yrt2S?'
    '!qiOpCZ>9_(_<GF3s^-Ba4j{B%D(TDDj9fN2$;|k%9$YA4@uP#gGB)1ZKDQP(Tpr4A^6{U&obwi?5zcWG`=OWLX_XLPX?c~vL3+3A;2b8XZC*xnPBHxX=zCk'
    'vPeq<U(Rt+E)ld92nCk|t;j-SF~G^hTP97AZdjo?E@eA@49*Ig++k3>oRIzPss)=Y&bIePXW5Aaa@RO3)m)3MMT}o4B3M22S@_rO-pq+NR=nkZ$j(VXs7ytU'
    '{_WzE*<;AHZ|9;FjPVc>p_Y~hT8Ys&TBsGP8fR#(Oh@|tF(a)Z)dza)K7Qg1?(u+U37Qr5LU7e{=8u^Fj>9|jiv_I2VcnXmBO6HY$613RjLMPe&m<RAo*<IW'
    '8hTy{eC?2X4Y_nXmQ%zIwRPC_W_<NEF2n8+&idIp_d7UZ{VgTXX-sOh$bm!a5BNgEU9z2Zw8bk9BZtfuk5KBnx?W6!61nZaGTSt+cF(y0HnCU@WtGxKd*-*I'
    'kNrt9+D@02_T;87S!eMJsy)cITVHw7fyQtYNO}S4AOZ68Y88LB#w!tGx<nh%qyhkS8|wfhIm8$rZ>0|I?a>3pi-)B0RM^*6vp90Sah*ONxv>s}&c1}!TE-{h'
    '_2E}X^{PkkNZ1PAp&iSK2P*M}Y_lK!Ua^ur*(<cxkkvvE`3wC`K@(1LXC4lZb{xWpM|@DlFA5F6*JkqG-%i$85zA7G2jFt~NJD`URGVr3skC!ElJXvokE|Z^'
    'T3}7$pZXx-XoxzS7_Gl4uryYn;lmb|;=!TqQ4?L^0KyHruscP<0rvAB5W+rxLR4@*${U~@a*ChFHQOT8)2PC26%?{*I483ovg&hl>NLlkL6kIHN0{$6>x4ML'
    'k_6iCKe52`v799Hr4;tN4e5GrSd#xBK)n4}iQkdf_M=-sGIx((ksv#)nKO8@Ljjq@KmR==e{^w}ACOyDQ!Kl1#h92UWgYS>>r!Z|Ut`hE<G~&DWp+sV_Rem@'
    '963M9+oErVK=KVczYsai+B$1SgIM2KNM?5j6Vy=vJs*_FV3+#b)3-PVV-L<B4vPZ^Me?ubZ0NyCjtR!fZ?#O%<e`C&97aYIr`!5Z;j^L$2LD#nSkj0mJNcgq'
    'qZjthxK{-kX%wa69Bw%rPEuEKEI_MG4ch{0l^}^{^Q@vAg$Ix`xg!kcaB8dx!N;<MErjSsGXtJ1-@1<9gL)ly<tCHZnlH>wJES2Cp@_d(GJ6sh^8m?1ob-ks'
    '_T^&q<Y2)95^y2YwM>E6-J;W{jVCSGOzcFFZD_;FT1rd`yoL<=^nx@Snn$Y6$JKs7A~OJseo=^2XLpYHa;5ZRKj602+z<oM!}N^~hfiK79|NdLlVwCvLbA|E'
    'k2c1?f^OkgR|fR1k@U{r2Vu~%a6em4^<s|`%rq%;)bv?`ji8-p1x}&Frj206_%=PnMb)?$5o6`^$L-o*SXAc2jUg*5q*-!w)vTAGSA`FE0jelb?ils}f$#@I'
    '>H%RD;e-h6HRKN9Es&#3Bb5Jld>efg0X*%tB0CcBe8LknEsDoj5lRw%G2Q$~n`%*MF!I14U0&NdK3sD8R(ff+A9=?GRa<;et_85w9+l}e=X@QI2|TtUv-9!R'
    'qRZAt6ou1_tOy7RGU1JZZl!#jioSV0(k=ZS$rB)2L!=!Rrpcsw5FU0<Y^aBBs8!xiQ_=&BtZ6wPA#JH-SFe4?7JzxBj_fe?F@3l)j`%WUxEJvIUJLJvUGdor'
    'p3RJ92}+jCV32Sb(w04BSg7A4N0tshnqMU1<}tVzbi-jjAvvinKw8XAOmZ4zupMr$vVgI23;{~+UJ^@pkzvxvZte;yC-5&hReWOKjzobncJZ(2j@S_CkD-&q'
    '7i;7*?ZH7a)Ga$VL=yu{$FXJ~33JV>GeK~K_h_52hC5!8-cj9MeKH+%TTS)sWoCGdmz-_--EX<#9Y*$&N)=AG5rosRQ{Ri6%*~t9O`MYWgoxC<<|noUOE$L?'
    'Rf4ND8fwv9XC<L-LCANetlKjaVPZ}kW6?(a5GQW6Izbga*1$6#H^{I7txfqkK$x+6zi)c9uZZk!4ZH9Nvg)1>`S~n+1P>kf_8aHWEf5+YIhy7)+w94HbQ8B`'
    ';bTCb!DlP$92Y<A_xCDB7W38f*Nz(B9EOd4B-sD!<b>4T@<Z7<Wd<gzS!lyyb4a`PX6~%hZr1&<o^DvRV)Vl&%*4hrh}U)X30DF<5`igN`@kjv-r~cbFrAvl'
    '843wpQS#mR+uT>MI!WoE=YAwri2u;<Ye3MGGoIprGm6arhtucmu>4%r^M1hEkGA5H_GuC?01;i^PHk;@`F)dVJRn8+*)K#hncV_z&pC~tp*w*xYp@&om&iKk'
    'Kbt+)+J^Q@!q~q6^>Z@22T^;%-QfAwg9TaA$En7DoXwvD0w)0jTkRv@zmEZNY*<FcaAG@~kdN31pud1r1xQE>nrZXCOW0bwjXk38@?!h`PdP1nY_=kRXwZ&<'
    'G`K|Rr9xmrhlDew!#9CC%oKjXoJF0FXhr8uE=1`iTNQapgk5nu?dSAML-EM#uZVK=r&a$2+qu~S4mni+d>G>@Qj)Wbh*P#nV5+ISikOILX@Kx1q;Fl!zW?EF'
    'hoE?=xAk%KZk-cW!gFkC$Zsl~L_qvlF^9mg-I95z*Z^TbgKh^tpXNNd`Y(9vs2b8h?G6%*8(MShFUKs8CkOk|bn2^I;l*+m)2{FqlZLn0ZEyz=Hgv`%7R1T_'
    '4VhSe4r%{9vQVBfod-CEcw;Bi?;Ot`%>3G9e~ZcqI*03GM<E>yk<CoM;()pOR%QFZdh#YW0HcTF-kY`izFHv;7afhF8GdB$YYQ)To1rc+=ZwnA*(^8ym<tp#'
    'O&ZhE_DK?IWD18!)vGhpwKk!Ex-$TbJDH!zoOWv3&vS}Bo1DqU0OZ8p?lGT^Q;t#a)ogL!VWB{MBgt*MQ{P&rU~5c9!UP$j%VZZFZIAG8htPrIKjug`y(IUV'
    'Jk060VxeJn70K7B`}4&^Yh`?)JY1+ntk1({H3xm>o-TYxj4Y-jZi<lxfG5&hv~Cbpp0ne#jX1no+NCi|`SId7I*As~8ezt=n;m#v(jj^$iiqkk8eZ`IU+h@6'
    '$<y{?VRu&o=zh%|f4}-SCXD!3vlFufV@MhQM}|dzr7BFpCbR=~;LFD3hka^Ma8m#DjxTpS+4seEz(G28**R7C(CzLnl*-tZ0otA-q>KB?L=&qkzO9&>p{)GO'
    'tANCKR01Bn1|p#@TbN;gUl{&F|EOp>4KPIq{Fa8W&!i<|4TjZ@q8x&O1-CY$TQ)GQMU>JRK5|Ow!KE;0Gvm*2RgFT%$M#eB-g=^cU!0fX#7;$*<KKfyhOe|<'
    '!e(V&M7%AcdQ=~W9J06MKISnLyaHas`%{pUU}THD^ZoFCb!^rk2w%km$yc<AIm5kcekFP_RWyZeLRA02^D}U!$C0iwTkG-IB@2|%?YkZ_fLrWci|Vx$sDBmi'
    'gR7Ew)VPGLhSiE4dS71u8*#}C-k8j}fED?S%3I)W9h9B85nl!k+H(_DGZ39f9WQEj`fW4*Ag*I#krlJe@U805Rynoj<pv{?2#fZ=p}_0jFV#vv<whNhp6-L9'
    '+Xu4{lZQ6u%4`W0Geh{=5z5a1I2-N?za9)|$uM=5mc!}qR#&{~Uj(urS(K$EX$u<ix)P0Ls-!Pg07U;RiWkqMP{fT-EU^Ne?BrM2A>%g!*FobK`bZ8*Au5Gm'
    'jVwv%Ph9cs?=j9Ue%g^!$@tQURx<~MNLJ$pVz~y&Ujjx#){&T_>_~XhB}M(Pc-&B|3#qCC3f?S+X^!cSbAuLo_Sbo;6_*S?9jjgI4vUs}-EoEIYcwLQTiFfp'
    'H=GZKRW7_gnrAEy)YqpS8)#-*S<3r4RFVF5E>@%ZbG)7W0Pj}SYz#X(v<?9-Mmz9L#4kIGoWo%Z?Jox19@Fi{{?}+B33E`8)Fo$rK94$C1l1q3a{*$#y<6T@'
    '9_po7bqK6pL0@#3(~(<AVFgZ7Mf!ytq@Tv35}-ZT_b|}ZK>RX6Uvo1{h3~76E4~@uFAcWbktWLGvsu43m^$s~cyjh=Gc8(NY!x8#YINkC6$B2y=zjgbc}(C_'
    'EY6{M4L!j(ewumuFdH_g2yzQpV$3kLp<axc*npUYhkF&Wpr!c5D*adJn)s6bG}+{U7${W8(e}#9uzf`NBMGUI|M{h7m66&_f8OuR(VMfg5b`31mQ^F#pKUxO'
    '6Bn!T?ln;>T@&G!(uF=*$@hm0o}W(>F&GTD>JoY=bsvH*mRp#x1p*VwN`&%ruX+Fxx+?M)6rvMeGT^?vqextNPY97E@ce*I1A{8%)CbczJ7xG0JJ6zPe!#mO'
    '`2I{M=j)XiK&S)5FcwppRv(=x+f%tQ3VQP}Mb#koK2_Kf(N}U`)8|lE@<A~w%d=^0I10X*Zo6R)Q<`9kTS~&Q@epL!4q~N4Cds|9OMV5_K~_8ddONueCZQDm'
    '?vaUluCGzM^j|B#cYft=O)j7xl(PjFct#WOxEMB0J0jg>$Q|V&Eji{p@$tD^RB1k&8}UyR?6h7=X|{wJJcB$~5Zwa;E!}QGv$Pve=OdUM#NS!sGVLrKmvuIM'
    'p&qi;-75jVdDPazLbTt*jsO%U|Bu>Cq|=(dv<nCBV3qudQ}{t7mBP{kHkZVo=0kb!sz|F0fRrm02k0HfL=W{)T#0j}7j8O)1TY{!<m-V<@t#mhH5W#gP;7Yp'
    '^eVUYWC*xMIrw52bf(Y#rnE4eWF!*dWtQkDw)tGzo^V8FCGOXXgxdNLNz4of&M#&&FAi7~FhHl76BF$)xIpZ#`)ceRASd<4Uc(9Tc=}<FT$qz952@eZ8?$Hf'
    ';EB}sFIUe&1HFr<q-mwZa}2s)`7KWKS98;h8IN}nnjJY3nsZMhtJ>kGfvUS~dr(5<1MW>pFC&|GSwf4+`@IUv0#DQPaxTWF$s7-h``ln?wTip}q_ku7gC*64'
    'AGV~x&Dfjk62S&Ib;KuSpRDk^>n81|K&%{k>Zx|DRyVi*I##)Uayh@s4W=SSC!nH>Bv(13j!@yM2ZLg;DCQjRf8El@U|b7#&L(yM6g}+YL=&7s-jK@HPrE|C'
    '7mZu3@DIbLnp|EU0<3(kYan->EV7APG{^*GKa99S!LEp4!h?5R!7UyMk!HJ0us}kbR+0vRU8fObWRLXctAignQka%<%iD5AdsOV-$3DaVDk+3iVEn%oPGew?'
    '&jrFLj@3pUCS7lg9emwag%d8rD0+UZftpp)|4?xiqvUUwnSrs-eATY}KkQC)$~Ym7fg#8mPUi#ZG&x3~iy5fqtiHk$q=n9!5j$kL=d_ZS0gK@QX-ZI&&K%YK'
    'GIu<&28srY(!<O5!ro-1W*@ioJa#BDzFpw{{J*PT`bw?`GkPWN1d*w{%+Pe{CBbB7oh7asIf@PxX%2Q?L;qJ!Z(-;v7i=I$4j?^%yF3btZ=nGg@s}t7ZIBg)'
    'crdSqK5to6nqOhf)Q<wc;kv&i2CCHR+*M&^4XWvJey)f{`{drVJ)u^)eiiSlbZ$P!T(l^&l4TW~+(^hs0-q0Jw>et|JvsEff>A=-$a~XRlSx4&Mq430lQLPk'
    'x#M(z=ulhkEZ#&pg>oX-X|G&0g>V<7xm6@)xkR7DeOONarjaV~@YR~oSQj%8!mVV|AU{Pgjh^$q+zS<E6MX_tJ_Q~{62c0PHJyhLpsJ-M0Dq?2p#`JziK@Q^'
    '!f*qZScSmt7ViFdnRRjx>vuQowK?SRWKYvwJ=&C;N2X?mWIdUzaELHcUn>Yd)&91bB!wJN0w6js*&$M9LnLYr?A^~X3p_snG<O|NUj{p0j3QRI2eG3wVNiG`'
    '2na@{4cK(XeJO#)ttm}8)MuAHBK$J9__?kmt4Iw{bg{I`mH#f+SoVF>nz29ZUdKoLibS!TBb`gzr?EOVx{8B!(`rW|n1fmH(TFa3urDF<?Ph}+GfTZM`r18x'
    'YIn>-kAtKlJ={ZIae<VVW+ZeG5iMiEZ`H;q6A1j8%c=yYiFZdtTWhAi=|X^Y`a=05Sds-9vBd6XGPqGDcwZg4gQ#0-+_TfJ;<J8dPTdv9<Yq}qg@IgVYN<-;'
    'mCi++j-~{|Br-sbw(v{8pW@^vYQ_oY6tac}{_BpYfL~FB=X5QPaAkE9tPGG(QRd3E<$^m7Hb1N8e;fDGn2qm*0Ua3e6mch{tuJsW-|J9RTYq49x1>O-b~iy('
    '!Q#blsp${)ibB#G2mdOotC0|{eQT|x0Q=aO4mt=VgSen)J?fe&%xv51{01zwP8>G>Q1{V#M9GB*_s)yq@XS*Sw&Ax-u{N-j;8`c8KKXrD&EJ~T$1Wjb8syjc'
    'J{kW}ipn_07z?SGLocq{i56BGFQknl79ECJYv*C%pj-hf9(60rplzivEeM-TJ-6_#{NHMZPR;z#6&ZltipMblHXo)|4o57l$FPZOH8D!gJ?x3Gr+Td2p)WlV'
    'E;fiy$pW*r9`#1%v$wz%JA3d(i|0HO{2_1yq`@B*8ptqkCi3FZf5PjB3)9cFq&XVTU1YK}&JQo0u1h?yHZI!j4)6BTF$kSc#r98d4@(3HGeF;)1O>8EvU9jq'
    'wS%COyh7Ug&I>woc*R3i80hV@S59k#RfD2Q9!QJKvyuotXg5+)EPrt2psMj!Mfn1gFJoh%ZxdX#RMy~GEW&h&N{YU9gBLL7#bglfLf=p1Z&Dy^Y(8#Frcf5A'
    'HvlRW(iH>AD(c9TaY$FY<B5>5U=H!|O&iOW1bdrvC7gGezd0><kUk4Y82umnJZW*J$Wx}#{bXVu(C3+91ooQN-&&=i+BN8{XGwikBlUUeC9avB*A`p==<Fkm'
    ')e=IFdvjZ(5(J#HTu@zy6eTXJsp8SAm1SGO8^VV6T-U>RpAfXQ|NdodZY;o$?TZ;;)ua`0U!c;O?D{Ul$Ra;Q8yW-QM%Y04zzDVwPz$}4rl>(zUmAPi*Y2`#'
    'ZT#U{X*>=+9x*%Y5F`aHPaT&;-=fdZAV)1Pj@zj+NR;Gefvy5!572-;R|YnrLbhXyr&<`TND!~aN9QE4y<P7!=_{_*Vu8I;G0n>)79(5#9391!-;+|ay_>x_'
    ')n6XWRir*swq(i2;m6mFz4<cW@SUfO(Z*2CpeH$8XPtG`o|V?`<PJgIE#(V<D>PL<&v)E2uyM||S>pCWzhk>$`Npg4{S=b+>;dW98UNU`vpkM!UyMX3nlMY7'
    '^Un-!whvgVH$sbL&5^0R0Vd1LlEZYSh)C1#?NPuoFo2HF1RxrU!l<@2#)I1|SN<1K$i;sKKxG2O=*NUx(MT`{T}N$@P2e_bpg~wzxJ3^UuV?w|{I|x4buSj&'
    'O75$9npkCgiSa{~bWG<4nu2~3rp^OXZI(|jCv(L2A9wJWQG;WR^XHu8z3)!e0&c(pi;d@j<N_9yXzR<7Ik!QyNj)w!_}^gPx8X#zWI4P((Muxur^Dj~F(lAh'
    'QhUO`lTv4Xx&!hI=kZDXR`p~Lob>XuGu^D~#rilm$t-S8lv%RCnf}06?O3-dicOuA1d1;D5WRhtwxRbcM*A(HlHCKc2M`(pwl8CLsoRl{0)JbajxIapzqHU1'
    'b$l=lZ1fm<{nDQ+QlIh)zhTcqaaV$xt^$|0QZ20k3|(KpX^0vAt2GNL&+xJ>MP9}6CTpU$K*gB8z^yhxqs%vWoVm{fWk`T`1NfSKAHRzAT?^4#4wcR3E+Gl$'
    '1|tjL?nDUnL+scU*2tKry)6?pK`lqBoS~nIDl@1222;{x{y%W&yoOGPHi5?>Qiov_-7lX5^u0AWxsi4$f(}!81^bd@!<oRU9X*&3B$<ZJD-B3vn-<9nKVU;1'
    '?TswVj<6h5@ZSnf<6yk^p`)8bTt2&2i@Cms1Z`A!=`tZDY@|VaYWgc~k5bu6<Ru<C{&(@u$_`hfvVUTH`1f%PoIjXR124;GY>3Y?TnS=f{q9-Q@XwN`Dr^Xs'
    'Uij|FTmX<mT7h#fWn<9<UICoSw1A9^MINefWKPNrnv6zYY~dV5NTY?6I2Pg!=)Lr-Nl+BUo}V{YZG`K~R88Xbl2y0G5yZ@2Ap#fxQ`QYtgg31;;WK499*l^m'
    'sCGFTT}*8qX~1CIR({eq;ml~yNFDw(f;v2vC5m8<Rx#>679-WLeb|?a`9O&Ix&{1Y-=v*zzOF}crWybnAH`rjZ)cd7b==S|)#v^9dJJ`YER>=O7I^$*n!d}Q'
    'B{aP<6!tBdhsjTXBNPGZzPs0<aKpA5SM8EB!w*+woH)P5u^id;D-JqO(Ji?*teRJC`QLHRmBAWBykX+YuI9M_aYn?AE1UruktU2`l7eojfG8UX*W&~8K%vE}'
    '3BIcf0a1Cjaeck6EUSoKek}0IaMNhfcT)I6@_1_<bt0%@m6oQeMT&|g8vgjMu~JnQ(WE-d%)N#sMM8AMNKg)b6vEx2lNgyJHr3yJn6V|yJpY6mjuLSRabV^F'
    'k?Bf4Dem0Rl09X!r=rkzTxJ{<4Nl5c+L`v1EAg6pva-J}kGQlpFa<zTky07SM1mV%=^umkwe(XY>=5&B<y(zB`MP7+t=pC2`rd?BEue<Db}fK|{G3+Rop4`c'
    'vmSxF2>rN3^K3MT)DnMp5{oc7hlT8xeY;<!<Np%a32iZ=Dqkegs87Gl!H|;lQDYehl%}!B%D}Bh7>jGBIA=EDg7fG2<gksh%f(lQX{JyJx=24_(9z{fYajTl'
    'U+H8gKW3f8u-kKXm?S^b!16-Ci`dc(7b#>^ax4%_YVU@Y7FvXj#Q&xW@pj&nil>7X93Dx&7p;(``f))X(uZ5{z<ccH(w~_sH0j1$w2kV>i0um=Vu@S-IslrR'
    ')&8zly8aySDDl?asR`nU<Gt2!+9?-LCApIcGR75u-DxanBdP{8+G!_ayF)CCmz1NQU!fX_o^5{ocC1>;@83}OM<z5G$SK;MjlxdXfoJqu4|;JVt@k8KG$@0W'
    't{Zeck;Oxza%FkR!#;`(hI7vowyRgrnOrB28?JIfTp)%9jcIGXl{w6M4ratXrO$R8<=%Dm*ZXpZ_O>VNT27@8D)2)O{}*ebYWF}#Rfsg8dP49}kAu|p!;YyL'
    '+n>`>RWH9t=-RK9=EIa~Fd{33v4PVmRuvp&c^bKTHFsDcjPAzD4M^VN2l)LO(8zg|m45v^Fv3$wt2QJxktviGZ`kib{d&9J5kpYRlR@`fb5sstMsw^U*rQwF'
    '$M&BSSMM|<dZeNS(2y98>V8J2!eaGDG(Q4?x{#Wu5`(8|4<Kh8&1aLXc#t<Y48l*BU>KB^1({m&4h76iyGszdaXwG%x$avN=vniBi-SWFD!7DSt{DN!1#?}O'
    '28K6WkW~&6N!U(?OCV@{Sx((iCGCyU9>R@k<0sK7HLs#<NMSwxlDS|qg!vBEUeZ~#AMx_RYJF0@mo6o;&hAi!9pplmaqh;IzX592aPm&eeNeO)_yYs0+6w>N'
    '&9R!<nXyu9pLKk$`ZA)5+@9=4iiTxO(?BaOjjiIo;a)3@o3|<H`O6#T`|I)yhynAl0YCVx1BQ4ou|OSS#CN|~-|0Yq5uV`{w|+n6N9wJ1T`)O67W@_JFq_!R'
    'dxf7g^#Gvj?jbrA72zZ^O#stuh%`Qm0M7<O7*6Ew7|0u|cx9jl=J~il6dY7JJG~+p-Tz2@PW5dZB*}UtYBP8CI9j-Ki9t{pZw8|Jwji$Z78G4&)X@E>ZD5+='
    'qWT!+Aiv9J=F}huq)4-_FE#{>X_P=bzoI=+7(=df<isfH5B6bWN6_~T5L@^L0ZYCVB+>#-0!n1-f^MiTObBXe!LOAN>RU!s9e~M-IuY?4-};3+*!V&p<=dJO'
    'EWUvwZ1Bz39%hEKM6pPW4bzv1_EU<nXb6chH<?L0hI9ns6TT!v(R~qlZ0kkRAoeD~;Ve-~C#v;N>H+B_Y^`Zw+mfro@_FZBs-l~#lM*n50em#wGXlT(5=|`6'
    'C(4o`@*)2#YOQaH#?=6RqE8xQenXCVf(WCXeczLdK-FDSfL-iW;W21!NdqsZt1^wXW*g9|3?T9Tvk>LHOE)=s#NSX*51^$a=aUiEy?UeL0&`sd@=BISFzP@7'
    '`wymwx|<4aLOR==q(>1;6uT@R4XbV@J{1$+ho1-&W}6vRIJ>}1hs8Cv8@}1nvX1KoxXY{jPur_#(o$pE9!Bdz8hYrwf@LnYO4s~$1cN=cv|mVXV}#va3Kw?e'
    'u4@hHWj;`emd!=64-7h}=!cfc_{v2r5|j^w8Y)+~ZvM*^;)mceDm5cBVN(=3u(88mK*}^w`pCxzB$mwoEpL?-Tu9Zk-c;r*aS1rd{t||zfC#CFJ5S9PT&|tM'
    'B<Sr~*Ve>CacxGx`qLet6MXu72Bj41Wg(9X{@E|)eLHi3#FA&wp`XWbjB;Ym{8zKc^e+y1CL$C*d9{(b?l=9j+u9B4sHDy}u#h?X^REsqt!FBQhRLtTW(kYa'
    'C3NQnQB6W=04GWORjA`%^EiQ-aOnmI#1L2GsHX`LHW!;N54`QFmc=7t4-s~c&tv^G|M~b#-5{LV!$Gaz?U&q{lMcZI5`k!AaUeZOds;N9W5I(}>y2;Hl^|E#'
    'A)1KY0R^6`v{|hV&ogblSkD!A5s^F81p5Y6!FY8o;yxWz$){2uj_cB9fghAny3)UwVSHnGtE7sLqYMOwrN52&WfS6eQ)e3Dtv~oUn}QEied%!Y7=8}2DGSJT'
    't}s*E!Gq5bP*^$C@c5BF*QRo)P54qDz2RaD@hs>a+AMwG69J!lHJ#k<LL(O4Uo~G+_GFn2X5%bin8&4|QN~Q`bpjaNKYdYz{OJdyQup@~BI=5dyQ&eln&iR4'
    '<qGO+h^;}<AXTSqd^O?o;4z|u?t-?b_N~oRp1MRV!niX=2Cwl4z&ZKgoFTqo)FsO#Cq%iy`EPsRNVwP)s8JN?1Km4OJ8JU(v1RGRnM9vl=(pk!vADOMK7d|H'
    'XV%%alzUf^06;{h(X6xR_TVgSWxT3`Qztsth|v9nK+s+uv2q2FB>x6o2e}g?GO}?!jzK|nszyhFrg+gu2?KvoNz|~oWEZ$eG+?>N5hv}z0o$p&GtgFm-4(z!'
    'rMz07sbPp5{Clfs2dt}GFrCf#F}hiczmxoar}}B9T9xv7n+6g}Cq~`Sx)Ip6mguN;0t=jf>buK3*XqBvq)dK{USPB`|HLKo(DZL2`pcq46}`wI1^Q`jOJyv>'
    'M}Z!sDB?^qrxEU8tpN12q^=4mnh*{Ug^_1(<5BW?J55Hq5hP#!F-Hv&;(OT~Zs7M-qgyMs%rWA=N^<9lhn;yz=V(ZX?_A~j2ok4x5M;QC9QpAt#PiB6>j4(#'
    'c(5!k^cu_OviyyelK#o1%h=+xKaTi$-yqOrfn3KEG5&wdVd9PjRg~`@gg&l7*fNoAAcmh!CD~WJ-VEJJ)CGFhdzU`w+30{c?~mW}DMd0(pr^f`J5y$1DUBC+'
    '`De{i&hs$qo0`uva>pW?B$KGSHsL$!=78(~u*9ywV|+w{9VB)8DMwLtr_V`~VT=Hdplzx=DgdXI+*>$FN_oc+p~=rkd6ztuk_ZyKKrOgQ7vkc=P?oMp8xYYO'
    '#t1q@fsIuup2cp56ZwnjSLO+XXE)&__RUJ5AECb$SJSJ+j_!i6kxk+cWfZMsZZ=Xf2;y#MC#qvjio2oExslqmrty9KCYgA17|wGx!^P&cR!wJT>4Ie~l%_d<'
    '15_@C{#_H|c8m4YmoYown~yD9IAV?(X_iwGg*9<Ynbl71Ha38nQw)G-&>%a}KT0Xp?wp0OXh?8pm!?Lg9NU1BMn33Ucuy6>nJa)ifYWK(lco<vebBp{t}^a~'
    '%NRkR%6VK;^RFYyN}%FIzK0KgpEONXM>5+fBkk4KtjUEgS2U~42-9k>F%5=Eeu~fk?Z)q~xbg4|Cg>LIGDp8#$b$dmzp=N;BnZP8L(<M~>gRq+V+Wf$CMOC>'
    '?GNu(cl#^nhno%b%rOT&v5ec==nB2%${7oA&DzWEXc6Nh^QSxr*lMN%(zi2y$>nk}GPA#B@9%+sWM5Jhr6V2<-Kk`_Z#>M@)=+S**kYM8^*+AyfnDD|>|5@p'
    'liK&^p#n8_$k=DB0|zw3ADjR2xTMf!Y3>%t@mrJ#hgu=qlg@I5lUoB?wubNc0V~OuI+L2BhoUfNc`<-+OxmK2+XB7q&3O9MWCyW9jvjTYx+uS^;FXjocDxkZ'
    'vGABB8?P#9i~w;#m2>>VH@FMjqB!ae_Rp+3km*H8@`W;D)2F!|BU~aP;$zg0H9W8PWh4@;mD>j_)#HsCoGsUNu;2I?BJz>vvj%sSKu5=k7MR|BZ8h~KIVni$'
    'n4@I}$-(GJCivr|5`n?<Xh7d~C6mG5-feca?4RKIK&^%OYQ<)ggU+*BNYJ+sZ2B<QL)GxPG@omULY8c4EwUDZd;=h*;jyy`{t_2N!qd>t6hK*_6u5M>9*b`G'
    '5p88~3P!@hlCxqD%!l7-D2TMO$kfl5(U2+%aWz{*+AGybvv_%s$^H0BET5jx6jZWq_0i@b2t!Ml281ZYAZPZqaGv>mX@%3=@LWGiOmuqIM~^jN$NA{82%=2T'
    'E*^&akOzje2mX<p1Q*bDT5NbyCBVa5OJ19r4_6?l&@c=@;g!TJYXbdzGjC^8+JW*~XvLV$+NnAu%kkVUUU~wpja0;NnoP)V6++Dp*ja4!&KN?6^EmjiMTc(b'
    '{UzfM8g1q(dYnag`7RXi&$xWaCpCv&{<f0`4~gma%t=^&HIF-UHG-E-m_6ohiH6sb@Pn!WmH4jeOl4|NHPV)!fS+u&S^~sPBZ`?jeCfe1W|+ltu-Hk|=HFyv'
    'JgTk%Fw+p+$|8L=6O%0sT{m^8sX`t0M6s5OEyHS&j=(w3YyI<W?NO+&oKHVxur5ozQFUh;38ExJoQk1lRSWDX#R-_{&B|Uj0rgQK0b<NYl9G(&fuf8~iO}s0'
    'T=0%Pz(lH=uW`<On1ad8*KP-L5myh}Pg7h|>C8iyUtJUr$i4mS4Rassm^vcAz}kylT<fDaE>C1QLA#e)V);VAU7x<v`>(H>1@D4zaB!kPeLec9MQ0dxl^cS5'
    'H9CyQV3%G|6#<Zi^e$!T4QJuPiJUzqeU=76mgxQe!N{pUQe@-6#9_U>bNcMnt!J3FdR8kV$VwGCc|<N&t8K0rp49~NU~&l)ALKwT7nT>F5Q_+ajsd;*hv!4t'
    'NDa0MVv5o3zCGihoj2Ba@Z!vH5(;j0e2ycO@BSv5U=G_!6p>eCWIS3cIx*@Zt`gNS#Tit%#N?guiXR3R5`xb?!$Mm5Ssyy%%i3vxt`+M3!-X9Bw5&1@#jxL_'
    'AQ0-)mKrL~4Y>IcDc+*)K2xuBH^kEq1v2Ww?^I&42=;=5`c=bhdc10sY0BI>LC)n1#lzz1=nq;{(%T6Ndc5!6LB(;no`$Y*d59ZoDQWltww|xeGO&1aO#67>'
    '_G2R7fN_z)5)_C>J3^gNdxF`^gmO=U;*z0>r3it+)e)m?$>o1yrszeT)J)0DnTg7mLjM0G)1>CT>M{RknJSANLa7w59NH8e?f9*PPBO9ZEm-Dkq_!0fXXqrc'
    'Rs^m!i2LqpYSqmXB-R(RE?`9iV_VYuC#dNyaY#y`HkQyQKzu9$D{39XXm2xgf+03fdb%+r2t>%v+_HAC$>(j+<fGq>XLu&Jd}#8+-Sh0<S!vai*fQjL=i#R*'
    '=dqxUlGqH&-c6R9?i#iUcT-r`39YWuEqjVe9-s_bW_*aM$b&;R%eIvV7fYFZ^%xdwL;@9g_FO?%fMMdg5wgxVE>$p9>!7~>ycrkI&N3b*?k%RV0T@|dSMt~{'
    'V*gb}s?QW0gz51w-OQEv6I+x+&Y_Z<c139udr{6Wx9wf%S)x_toHtc@>_=Q--|*NE-MU(dE=#2VjB!|Zp*|@&y%i%1jxM-ki_GE`cGMYg^{#>?t5k@hxU<x4'
    'I2;gh8|L+77{d?D`AMMObyFcP3z{JEyn1=m3k{zs4|aN*)X~<9O|Ii#uCxuSc-_Fg5mjG_>?7RCtg+1iVzqK#5$Ajm%sZSKAU#5ptVH#0C#iub0uuC8$cq9G'
    'gl@oe2Y*I@%~UKRW<`Pia!&*T<xQ4z*Wv0KH};JIiA$7%5{>W%4zn(917~ZwmjfK}_K5MLP-c|YM_WQUnhHN3M#{7g_>GR;`;bsZr;5K5UHd|-L+9kHa&Rn@'
    'fUZA!>pCp+X(2JjH+v9@YbB!9PZslRBh58YSgENZj7eFC+<`0i@^P8J?IqYLD;?XB2TyLrMSIwgfmm}t%=)G2RZR$Yzl<fO*-1cu3RWUY>!_VdMwTCy;??*('
    'Mv@f2fS0&)mm=;I5uR-RRu5XS6;DlZqZmqI)#c`|f*2j1G`S~d3<hN{7V~aj9`vFG_#>*Qcb@R~1?;)Rt_05m&MlTJ^Z1{dK_1FV?7#ten-ldS=9+3Im{Q^&'
    '9sPj48AcV^y^TPsiI~oj85ib}g_r@$@9$~JDD=V})73D9#1b4u+p=@yopTHexL|g6HY1q+WEERrK(s&E18$6D-M+=3tmkfh@CcfhV#x7ySX6c+cM2^$jpd?j'
    'NznHdSJ;AQAAStSIFtmT?8VQP_(K<}ueC9kx4mqbNnZh(yGnSYOJY^Q#6j$!)gx7v!xulqQe^LJ+ryB$R482(-fe?5kenlo)IXl|;Y!UQ8jWq49RDiHsq_8`'
    'nd2VG`b(4-b7>mC$0$cc2tQJsUBG+v{siF;TyC9N<^EwFq-~Cc%WL-u`(%#txtneu8Hc%Cje{d2>j0jz%b0nQ##guCu9I~3gA5yDqSve$jEyTCu+Sr92By7U'
    'sc`b^8H`Yr2q?zGQgMN0vWeIK!cWXC0mU!S^dQ#I3Cv92RHHF^;3v|7AXsp9KzD(=ZT;w$+BKemQIZc1Q=QC(eXMy6xuTv{(Aht#r@e}{7>*uq*W#_Q+S=>x'
    'wl#5s)!_JccAh7>MJTD6_e)^cLdEH0eAZey6eJ<+G*WU>)i&|dF8!#L+`|A&%?T1@*tJXWE0PN>HFP?5(l(h>8GsA9kv`=QIMI*#RjQrOj#%D6pcY@XWJag0'
    '+do4}C4UHc6k+WjY!D{19tRyEUNdq_3X<pOa(`GifCEX4V|CXk4Zc>E=}5rm-plB!gwM5XSLh~k$i#*l`kE2|EG|H~V`Ib6{(bbJw#Ai}{Rp<(Lki;t=%GJl'
    'nT`XG*)2D-0W+!(*E@~+trPOJOwDXy>O<^E$2nCc-8p^v96<H&{Tl7qsP)6%X6|0Pl@Zh?u`G=de3_?6TLPg09|(ckNbeS%$Guf|61=yCFwG2fvtffQR-HQ?'
    'N|NZo6q6b^S0Thu&h7FB$`-wW@VJ0SG0uD)FfMN;TdXOEv`JXFYa$+Qc>SAH{fP2a5(4uG=(ksqJ!C4trRyC+obowyil3`Tq@UF#Q`=nphsy7JjRf0=bE%sT'
    'J|Nk+8`^D_9^Z-Wtj#*$?8dt$_NF~KJ~elXENf<kx7p?u*---l&_72)_k;rjUb9sR@A{DczMMugHnUC~AjySzmAi=oDri6CL2^&1`)hmu*iNnW$8=q)=_nIW'
    'tAKw!7M<p!F5zi%`+(RgzHlSN->gFGH@U3x>+gCMI#WuXiR+r8Fa!L*HfL)6c#~-1!{829Y$|iAg4LpMM_Q*=^~=K(H>X2463HT<4OugYhBY%}nW{2cxDB&p'
    '=yJq6KThnour=G!CFh|(OcRIhe%@j=euV)aF!(KUOzq0^B!^bxW-X5FK_}LzI^PHzKoi!I)`0kw8DeIVh)Mi)@%|K>Q3|xj&svEXL*gh|D)0_Tp^x`VD3rB_'
    't~x4U;iI-HDI^k=joz$Kqlgz>u5DUG>(aT+QB>cO46A-fdMns5Egre&1LsiRstR$aVZxE%^ayao?*<3;2y-KMrf7XLioXP2XHgr0WQG;@-(sWi#u=#J&hjLx'
    'Qf6@Jh*#C@Z-*F2uGK%xOWXoa(H~=ykn*bk1@|-)qQ-kfzW_#>tL!VmeGLhFs@Oviy$M9l29);zp_LNi3vk}V&40{_0#q8C4B`AcXCdpoiPzI~l3KV$cSt}*'
    'sE&XUkTwb;^q`ZME8TR2$_BOWhmhj@heAxSf2~@`Sj7_~Ei1JWlup<eY^HDYaIX$iY|kf|k&Nzma~E`gMj+iOCqZJH8c6&{$7Iao1mJ45=q+7g)tm;KxReXF'
    'la{9-tW3=X+8@kvOkQ>I`tTu|^8Iuwh=_voZK}8FL_>|+7Wo>s2S9;a1%<y)h)~@4T?K9_K=7x?Xo+@>z|}6AVXkXCiG?5JP}Ysi1vXEVYUEQkEm#G8DX7dI'
    ')lfFbhT4GkX9?>1jB*mntoa!d35FjlkF#FCN;CvXtU*iR(A6a{4c=(|sBxbvDtjaN!qLj2<gRS7f-sKT9g@Ai?ye@_W&ZO><x0bj8uZqnZ}qtHPJU>X<9S);'
    'tmw{Pl6LAj1Ryr<VB|)oa&xu#hWGVCOiVRAIi+T_%zKfkx^1+N`$Irl0M4tfYi{GnXh9pGN)5uMjZfjFWR*9?%*Toc5B4iEc5?QN-+T|psU4xQG7O9gNlKid'
    'LAB9t@rx&^oHlbSKWtB7N5zYeSLN-?AI&E&fG?3YwE#CE6&^=LELj^1OZG$MU3h!G8zzadvmhqB6Z-+tp<RRcn)-h4BqH&8!wHzAt>j^yJl=kB=;y=)vyY&X'
    '=;Y&FWx!`?-bK`T#T<(AeEYuN(e1C&5$9G4v1N%nm+_^lCH=6HKNm!p12qg4R?Kcwg;3if)Yz7ZNtKPX;NTnLFG%Tt48F$NbSvuLFkxFx`9bX0&uun3?@g7o'
    ')O}afSevm72;UA^<GkiEj<FEZ%CqQH=GLwO$8-SdW2zUg>S1u{o40Bg+dh?V-hX|eON7T%kfl4i7GaeLqw4w4T*OSQRO=Us(u>wDTLQ9{VPGLT3q1VsH|Sxf'
    'A-*n5G>TvaT2H_uT&_CQSxw2jXCWDuB#K#m!`fk0B0_^M?&~Q(ei4_{m<cXHO;T%b0es*syQ9hDhqKt8t>ShZIMC*97^G6mKi8TAM6B{x8+8@}s1VgzXpl<Y'
    'Wd1Qa7xOY+YpvD4xwhXQZY@3G9(2D|<f>YJ$k|9)eb)%E83KoDUZf04>|A=!PrV)Jq4HZap1?U2AZRn`M33s_2QaCla?DKP-fow<p2ao^32lUfckfj>b6j27'
    'T1Q}UjH09l<Xv225>p+Ot|B>EOMf<j@c8tki;9g|M3FOrL@g^wO%}z0Iii6;WBS!^-~Y@ZXx%*`OO<x3!kY<qRjl;-VkD~BS>!tDa{dl%yt~{L!BEgS0D-#|'
    '>I(4UIRX!6Wc#ky!n8LXFDFhJ{e#J#r;R7py`S{TOCjhwB!@x?8tj1pC~L#LPLeRR?WWaA<GHevTUIn^yn(l)*wq>*vePlQj14=;g-S#IL~gvWz!ob4JQ2e{'
    'D{tX;DX5;u-c-7y;bITF9Jp(-(KQIz6=iMyr~(uuatzyE{WBXRvbQQt0O<o1GLqaXv681>%IqcNV3B{EDxO2AvcTF6;&^rpmu{ldlN3=If1v6EL3|7+6{>a}'
    '9c@NhLrl!kXSSr5mrDRa+6O1<CjM7WlLYi-dK5k;ZezQe@i^~`!GK0T*r&*uDbR$&bcv3`e5ZY8cMz#hU^@d(MhlF=MWfr^9CVVr@M#u#8)UlZL*A=b0S^Be'
    'SQ$wiQATjZA|u$CQF-=fFq&n?xIBPaCiNqaR%Y)$<Ip*RO^8>^15-+-niV1V1#GpJ7^@`0t!~oU&@JqStr^mCj5!=Vb1aB?(6`w;WQuh3#ET+5)EejfpVe)!'
    'wvT!ek9Bxz9b!{ws(U-;$k#z?EGCQ2yC3KOhzx=Ol3QWcUkqLdR-);P`+wR?cj~+(qtv1=?q)9zDN#<%kjad>RI0HVb<c}+%QbS%Ms5};(1KMWQ@^$)OHaZV'
    '-mm0fUNj4!<mrG<;9?YV8ic~!>;(PfNTdnejL$ZG%0vN@=4sppU*!ncmcbd(Eiqp5>`0OJB+GIGJcT+3V@{Z(p3%VPm+$7UKQ}-KrG)ju{nVT?d0nQcjuF@?'
    '-v$|3a*AR#%ZF9=n3$<qJ-X<*Ua!_<%tjGnT@5zC??8moA8#x2>PY*7{4Zxr74pl7+$kdNi_xyVWm*Y7-<W+E7r#Jzz*pYGY9)~Gy&Nv9jc0hKHFkmYgtH1='
    '!!tB@0ll9qpb*L<bWI$}!hBr*`+rS@r27!y>=b|N5Dlj-3<3fPke>hX*Z%`?DFZeIz-#dK{NZ?~m0i~=uL0Dtn=cvBCh=CfN1j`X3RZI?P-?-3{mp)BUIxo<'
    '!~8shSXD{JpoBWV**k3x^P@Ggm`*wX1@7W2A2(@dG!}Q1W2qK-%?xKaR<<Q2z7D*XzGr(14kJQ5ugtctycxRl-geGMcd;mgWKL;?+2T!I_1KxO#mOm3TV)lD'
    'u55ahm2&%MJN}}8t1Xi4rLR`(Hw{Wlq!JmtO8zT-$%Usmuf0UeOP4!iYwxej5v~6Bg~S|THzf~A7;|o`K8Fqht%mYxyc+G6+_jR;-I~GQ;54}sileUK8c;zG'
    'QHf#HUgB_L_b%P8Iryt@=22`Ja_#bFFza=z+#VsN%}w8`ccWZ-w1~Ep#s5%vCeehssP%~qMYa8B#DQ5UFjO%Os)d5Cmro9O?hEtRU!;ji;LspO%rRd<E(*ob'
    'egv#uP26*<AzJ36q|cOZ5+aG82zA^z-=`C6*n=TDn&ZuP*Ah%GgWE5!)3!!hxTTqA6e12T1wB;hkV%J$NRo=YlpSy<K@v0+=ctGK9MNRpygk++jZvu1owHs+'
    'eFBK|k7?RrE$;L30_^<$NBSpLcRWtYGOAjVXaoHJ2m_;y^P>%2@)~(jElY$jX=r43-e!ev`u>!8{kWX3IIhG|at6+*=T>5Q3o1V4e7nq8HX9hfFP#KY+SykK'
    '0NX@qsBXG6^=mc}KD`-07XH{h9zkndc4R(ePzO=wH~a((G?l!Mpj)=~nWFQRiH?}CojPe2Ed}j06l;w4->Qra>_Z87zFgfQG6Nov_(x~2Of$UJy^LEmsF&5&'
    'VLwe9hZ|1k&e0NSo*@<>IY3(mahBM4Ate@^Nz-thS__R!nDydo&P%9AdlRM;Cm6T`9^=q>5t^*%5M8jizo&;j<y-F(c@7C9S80Li@>W?V`Zrqraa7T3*EXSH'
    '4)}zFGM6<^iqEuR4Wrqs;jDrS#6fy+U4r9l+NPCE$SI|(@c}0#A_^WOfNbNW*n>ee(9bu=`NJ6AA`mePgxIiS6G9m*oY(J?mPk4XSe42~;sdqHLn8gxhWQ#}'
    'TSaT_kJlp#pHBu61&GQIMnG&%0TTyrEuF06_HTX*^yNxLV4BRj=q-)~6BFl2^Abbx@6U@4_n!lVf;er0GZ@>!JGZ>k6i%;dh<Cs5qzft8ye^fvO>c7&?|nuC'
    'A0=b9&|)66do9?E%5EWga64QN$0D-NyZhwSm!u7CxHC(88=bjH4Y6ynKM4E&$wHmmZbpS~8~nzUuMwh{@n=XHV2Y2lA)vlinWwwbnRDG=QvOSkR8YADH8n&@'
    '^PcdrylJIKMZUTydHz`Nuu=W0$&`4>wbo{>e(~$hVIZ%!bt1>T==Ldx77ztsxo4KZ>gl{cRMV_t<H5dR3eDJtEr5SpS~OeU(;f~!O`Y*>l}rk?p@VH461Q#h'
    'xNK2IiNbY@D2T-?G<-2zK%Dg*gDj{8N`cX``cq5v!vp`)C|ko6Jd&!B!>&XUZwZd|xKg0P2p?8CTcn&RR&&ybgS?7vodqW?hlUhgeG~crV|$h2oDyOYltrsc'
    '+A3&Yq;9+_l;uSs#|Ucm*QWz{&$AiZll6u^LA2%m7~wv0i)-CGSrqg<FVQPM80I2A6#zR!4*YIOtGhN)EA|P$@>igV2=ebY$Mo&7j1mKh5ZJ&6r`h_D3X$qP'
    ')fXNJV&%bIe%kL|NpOZbopWnc#RF^7Rf=zgnw?Z{IkOJA8fyb>6$6}2zr*mCwf4?l){u04vBh72?%q98^q*d%<zHoiC1MASG4hX1bY~^yndHXaf<{QrExIr7'
    'Y&~}fBm=y3A0!Bc@dn`bbEb)iAK%+%gIQl9Cyd?OB~W1`3Iw7JnWTZo!r>i$u)C><CIbM_(eVK3tjIs`4$4$Oyik_KFbv;4Ysno2OyRjo3$AyQsg^8N&Ad|<'
    'OHmrWrcCSBB%tE*B1_u?N}S(cy+oUZT>(BpOM={1JoeE0GDsG;kmL}+0Uo$ceDnF|XvxbKO2D=~N*<)&WH<)T&VWqEde?tpMRfR@T@I^33X;v|BiyyszaqH;'
    '>_xBh2Cz4|_yBAfGU_S|dA43IL~%T4UkZ?c_uhQEKg%%${8tDCCqk6lR=<a8>k&OqQcVn32eMFu^uFs(Cs-zN5YH>=_^^PHJIJ!gnERP$1jEr`B;EbBJziy0'
    'Y?UGM5OV2y%SvXko5|FY>LO^;(|mWhB12^L?Pch8AmvMCd<kr6-XsM^x9RjzH4oa@YuvJxA=y5liP_wWXA^I$L~C>=gnA{hAasRC2Mth^H?FF`D~;94En)uD'
    'Rtx=VzD{4B+G{W(BP3O8p0LU)7yI?CZ(?>0qy}A=J?0o5ngI(87Xh_d$5tBLxC0|B44hd@dd7m7*;B_1N0-TPeRvoRD;AV6U||y2wxvGNG+?|#xQlu24v7#b'
    'v69&W9A6$p5a1Wet`EU9*`FbIJjI?3a%z{IN8G^BTgIu6wwRwVx4QFsm!EqlyR@Q-c;Rur{y-`yzr{F^#|b4R99l0gDeSv=k|b)U0!gt*^_HQu`|s3fUb(oX'
    'L0*BQq-RK6aoB-n6$_!cNik9d%H#&3P3E?i#zQFQ?Qv@8zFNmVo@!1mWB8>4`Khwmg=uHtIGpO2AMN{wMmzu!NF8fi_Prn+m<|Ao2MzFL&lQv5nryOOEhQRN'
    'M$hZeL|Lfj(H4LV{(l~kCMB$0XLU<nsidY$yKzeFQ)bo=@jr(&XgFO52~mX~??zM{31uSj7^WK6M0bp}1sgus>)K?oTk`H}r$lN&W&SK1DOP&$DWw=HSYGO?'
    'zT9PV!Oy-&2;oqAsp+UE@LXj0{(`K2oK~u3|2gp%^BV=hbtqgm#M+^&5D65ZEr6CgZHc_&aEyJj|MOV(bFVJfp!$QxWKmp5+gDrMEu1}f*81)!g|=dCjC|NO'
    ')c9c2|J9obuV-Rr$_twJWy&U8(AP_1!&1bj$F|f~FuAtE{B=g#x3VuvXkvrPc<-QO9X$&X{IgwnOJ-dcSL2$juCrh<yVuzR1;%~V?mAa<bySPdj7*0RWbgLe'
    'UyLxS)l#nP4<}9>nM^_x(BeDa=?7CS+z{nWfMC$&g>4x}vxt`7=vP=|$Si~RXX02PdHJENv}56w@!!yBbPT@;(F)~DP?~i)+_Iqk={4i^KP{O;E$#+v$<77s'
    '_YZZVKVt{z^-N8fnmhsh`nDPx?yJ+*cGGvG_sW@HVk9h?G&930lezH%4tZ}WV}FZU{<CN@0V;o4ZCl;VEa`bQTBL(3jR6K1m6T#5OImcjPP;_9Ey&oOej88_'
    '^=G`c_OS<13K~VKHD%G=IPK)w-DX$2)QCG56b#LAU<H0`d8!r)uLaSd=f`UkG_?D7TzfJhTBWLpet^guwUhKR^2F3NFK&2}W@#88om{pI<R<0kx*Q^lUJm9~'
    '&k-ZM*0A_7T!)%YiVR4N1;R9S4ZK~-5x0L4vrgDU-H|!cgifMq6)0bKo>P&0qBJdy>2#)7*kuYyJ_Xe%+Qo`<;A`M^g`^_X8n-u)u}l2qqU5;rTi19o-J^b%'
    '$0RDftHC)TA!Jx@+Q5A0xc=9s`HvLj-j@8FCRXoap6X|t(Z++2Nt!nyBF~ZL3S+Ui;Z)w^n`3WrH6~ETiQ5!5!{3!KYa~Ee4vbQs`F05}AJy_S@Z~kRx_O5m'
    '6)#<J!E`}^6G1&63+}BcUK-Ias4_GM{jO8~ILpeVPhm_ge$oR1(%F)8DqkNzq{nZL%LGG%Z`Jmo>(%uO($2ZXG^Hu!P}=G-UaDSL6Bm^XS7oYe*IZZ;EyFIu'
    '994H$g*6nDMXd0Jry{VBcw?VmO4{>|Gm;lqDp>y7s}gULA~^&`ynh0*vxFYgOzyi1<sq@<+KNxq6wkksxEWCVtX0szac7O3qbwcP3~A<~FOHItoab|-<!^J~'
    'Ev1@RYdK_|bpt-Yo~9%9cvvDpa5MPwhC4z&drp<rgCr2n1rgdJlkq4WR|Gn*A!hRe>&|lX$pV0>LYs_0aZ6tLLS3IiU!^V^fD}ufb3cGhk4Xh3MzsYqXV^9W'
    '<7B@F=R9A_{H6CK9pbQB&_jajvbo5+5aL6AwR$2#N8bA3SstOmLpb7nPlvoHzi^I<J*LBASTIrc321$iU&C5(!0kmI4{~#`xS^NJHMU<(2+hm)apS^oYL=QC'
    'TmkoTsl$fJRCVD@5y3E9Z~j?CHAJDCj*YK`0pL8vLZb`cTMO$yML|_p!z<OFENmA)hehi9k|ADmMmY@^IC@tHjx01O*~-|0bn?Mz@lc&cB-Q6ID$;2VDo`!a'
    '*E^(0N7A&P0|?kAYYWaOvBERWfz8M8X3|DApS?nix+HX6PXl4JTs@Q+xf?0UAE4pMAQ^{qdUJZiL;nO$MH*E2uZip{NH<UH1y2%gjyCm!r~g<TM`HGV3ugQ*'
    'Qn;7crV?pJXXd=>7Hi@w)~iM*T$AS?kJFoXZlm%@-c(M*qQq*qu;B2f$g|Z(xUcN`9w^LyI7eJe2W74ImNAAfA?3=zEDcC_c4-%ED{Jp|@av(up<E&R^Zp?h'
    'Z1R18<-mA(8_qA#%-#1WgV0vI`QH29H8%Q7m)U>+Br*bNJMFj{ZF-08mX?5}7yVA81Z&-MFK;rxuuoM#c<D4Fe4vC%y@)5&33q@W1ZIU&GNkC$i{x`-(rvF?'
    '_vH=vQsSQ`e=L?BLkh-5Kml;)+$XaZ7kzf7+HyDF@H`iT+{)}QDi5Z8utAefuWb$c{eqdu^D!vl+|Qu0WX6u&&DC%QYciX<BgMaR8cd)fh_^9*NMK-!jt09}'
    'KC-E*c7cNF;Xn)z2szb(U!dEN_O$%ffbu$5*~-B2RT96LDORw+e}|FIy%F7}^Ha3gd02_D9H}}t8OG=e`XI(Ldi1<L4^#B-+?o4XoQ=a);bO7jL`$e1Wm1Fk'
    'c4HxJgC%qAd*Tq<3y;XmQS}(GXENj$0F4xQW5b%58#I=<3P&u}+^nsS|NSHIrU$E%O=#%~l=D8e?zjJ!X1r|t8QJ$BRdp-Z@0v(o2&?z79=j>r90q0$z4-ce'
    'ZGl^OX>^~&R+?;mz(}m)FHxUO8ksR3s_77im`7r@y#o(iiZ}ejs6meK0TXDGbPQnAR-}*bz}l$Eh^@2{He}IDV;$qcvxv1^%AmEjsRX{K5D4<Gd))~AN;4Nv'
    '6TmN~T23VUfWiUmhJC{L0u`Qt-+;(zb$3sS4^Gc#OCgMDF%W7m6sjF9T>V&)Tb`BWpPMY!isYAoPM}4o-2PSn($w^*3KdIDDu7ARZp5wIp7bAfcEOQP`ACoS'
    'fQ)FNYOMf&1o}_DBZN_8ftkm;)HZ^L2?-Fkn|vh@pN9d-XA8XUX>V-3V=mJ<vB2S3<iB$$dHeG=+-<Y-eNs-(-M$^3iOr>4#0`Lx&X;`073@&*jCP0N<>n-d'
    '0_tlBJyp1ity>uNR^=8~HU7OaRS|2Ehco{<P?@e$*<pP?+_dc1rzw@RsqdY=Eju&VIi7sY!wl={T#qJ`R5$9!23V?KA&eQhO}3b6e%&vc&s{H%Ih%1bHh<~='
    'M-HoQq8)y%JYSi%GL6o2j9XoG9a=n20^(R?;_l+X5uQ5+JvSWFbmYhf78XZw9^NiwUY}dBr}R?nr<etVV@M*>`1R{SgVoE?ru1bZ6bE$5DpGUIO`z8F%_kGu'
    'h|lb#pJKF!n?-4y{{V=?05b7!H+o2>P(c~E0Mex(&iL_|y1^vr?KB#rYFW$RbqQYMXyJi|$}VT^dgDjs=_IZ?158|Y<+&AAb0Trs*u9Ya&!ig>>rIbAxycht'
    '_Vr0o(MQ_>n|?4F%ETf9C6%zyyIxE<+FYK?asA^@X%%S<AHFni+r}(_+;DbYCWG+b?4pPsstDbA>f}yq>;jgVuHjDZ7xabCGKZm^FprLMG8raE1E6?~3u6Sv'
    '5J~}UT990m`QS}Hz5MAbRU()!9j~T&vt)6WE<HCNfBM(4QQbg``D;i6iG1aJWa%(Ml-<VdmZ9$`!}AI-77wcL?Yd&?Q_4Gi^zM?4Ph!ZrzteQQ)>8NMs-I20'
    'H9sb>kYuABnO|Xg^t5JPL|>B4tRwX>S~bf>DAcYG=;S#Rquv5k*0UKpt`g@Sik@CtR&QnoY*ODrtwlKd?HKj{tKw=TM+j%2R7O@F_d)cwpnblo62L~1=wYH+'
    'ji|kYHWPdjgHD1ePcPpHcZv{dLpX&3PIwIcSB~82!P;P=%pf-!ynQoA6*u+*mg&^;z4%JtfTxCS09SdZZPFl0P#5;v)|mEpGO%(;XoQn9wUFG)-y%PskN5Li'
    'u2<yu#v=x#S9n7d{Qb|`x<>CEHe2C*B!EZmXPjmNNq`VSLf!CMPkd}Ic^u1o<?j{pw%sJv6#)21!!+*_(G4Pdqs*hHhfRlJu41QvtZ?mp$&kLwD6Bo@IadV?'
    'DQF3OF%xx~$TnG@_$U?0!_T(YU<AYSqP(OT?OSMutyj65D443c&*6sm{JWH-wpEgXQLyr0>+<IoW^v7?cwHhmwu>=Ed}#1jXzED+{2Z)T@y@RIpxBTXR^~#Q'
    'K&(b7Ulq&_oy5tkce!(t>~+q}NN?84f6dp3iWO(wnnM@sJE({jxY{+L4n>@Lodyq=*g-vl*F`~AogPr$%d5OM*pJH3e6A5o;n5O!+J_Kxg*@GPd|=aaX_jW@'
    '9}k2Y&1;5Juj^qUw9RZxQ&&%2w1b#AP-V;s03fq^#CvqD{UuXQ@d8_|n@8nRFLq@mZBDaubXq-g%o96IVKQ^uDT!+gQlh6K6oFxR__L|ooF|aZ(W|u&>(q>e'
    ')ZJN7Hx_f}{^N?k3K$7++|BN3su$K0%6wl=S~|x5SXE%d7R1l5m?qAERQBHT!Bb5^^#zwK=GBhjL5*c~>R5Ev0mzL#F=;aQl1JO5^^<XrukQD9PpluARDQcS'
    '&SX&>1#bne(bO?AI4c76$#DS+_+3hht*uuaVz(4rNea$+V;2elI+6SDg96^^c8^bwTE-=+lJi;r0!~cJyov?)u#KH5hQFQxvqxpPMIOz}V#VKO4r%|WG0ntH'
    'k<XzN^=Y47JmealE5z%R3BhFQ_neRSvzP@^s<*XS5zc8rO)dK3hBk^%qf(k|4xo9E+6K=3{q$9`NJVLoov83@fPzX_SUGYDFE<wyUtBg>mb$#*@WFBKuE>S<'
    'LRd2m8Ax%RR#Bx?j|mc2ukqa>f&*iiDDl4UB{Rd5&bOd(aRcGV4@ekPs3+r5^yts>XYQFb>s*UK>zYU2FalPzU|M`o;aL{u{DhrVxoo9sUFNL3l%jV}!vsTF'
    '4drzMH{8J^5o5#Y1nd&J%W%+(J<^-fy-Wp`KNrO=ad4!9bc{7w4NPNnU&HduNEr#E^4<<*i9<*W9y#PTSbqLqbZ3rVeLF%DMV8K)ye8m!K|+rKR}|tFFr9I_'
    '#)@S=@rQ}0>aU19zSzja($>p7`e5CB(pGsq{$Jtc{SjP%%_E{+1j!NlblDW>eDcOfsX`nCqB`Sj>BO;azo}XsRp)`m997kR(l4r?myk2Af~U=>5zNK&o^6Kc'
    'Gy}DF`G?(Dz0wbX={%?*c|4|kgWx+@cGEPk-{!NMTY5_VcAI=KM2j4*o}!aThjj0gl88c-{mnG~TGpZqXJi>A2dI;#WBKOH2Wx^EG1f+e(l?Yy!dTJ`G0`+#'
    'Inwe*;AX95->IQppyu(nD$-@>O0T#vIm9`fij>(MIgQp#yd-QiW3lT{%yKos*<1^l&O=taiyW~f%H~vp_8_y&!CQ9VNAz4RlOuKe^@QT46F>>cM1^aW7DI?F'
    '?`;amUU`wo#xTb-tMpdv_+UQu7|bVLHAa&<Bi^dtJxEjTi0b~4#JbWJTOR3}72|v3*wIInKd0#%z$lm~n-eBSVMi?Hgm;>o+io4AN`ftHmq2l3$C?FHrAp9~'
    'R@B#<j<hp^L(KsHo#`wD(Rx<$xr_94YtGN`OrFMnM%mmx+WUKFtYf=q5qvX`FVgAY748Sb@|Xni-dFyL1n`iD+iSUgXyi=*;AmJN2sJ~w56ttC6Kvj?H$|j4'
    '*9nFQu|v4^^}<;`|BowjoU-Yh6Ph?7`fJN2$II>UO)61%j8<Tj$qEDEjd}T@yDn$tF>0Qtmscq|{(*Ayftq_!1kP$hK%!?z3DVC}hd_*8;NiOwF*U~++?Hx-'
    'viHDpt`<KR<XTxau2Hk5W7Tj3Y(6}ripY%M^JC;CWNC^QVq8(Y>q*7#%-y9>oidp0;zu>1kjksk0<yfUfxaxXQX%ev%CMA6wm=2n-O$Nqn{04%xc(d5X%hPR'
    'd1Seg@LrR{WN7-D4;0(y78+h7XI~0J8SZTrquHC&DUzu)Q}hpPF75w$TgA7tY_fiP5gw8nBZ6C|i<>FtyR361h^g!Rl-&pp_Pq8@J1-Vm06!1*4Su1Hey>$Y'
    '1<4(tzlMwtxk~n)VST6z1ejcPwIbNu&eKC{R__@f5R#4>xdwZBNv3?YtMa-zPiX3d+UwN|Yt2b7D1^PQh)iQSQKR*!29`#aY7L#%AWJ{a2lIa3Gb1$_0p!J3'
    'I!F93Q{%hN3ksG~7f>V<Un4EA1N7tfo7635ic}p#{m1RagnJr7TbvS*mve?aG}AiPF$V;+>Y8+fHZ1Kz74#+ZIU={qEcjTPkA7KUhS2<N&j%cMo=nhdS{F^P'
    '#>a1FjRnBbOYBJu^)wh-|FNahzk?9-*#Txf$U4BfrDGyJJ3c^VRg!sgH;~d~$(kC!LIi=E<%=xLP4Q?1?DCoJ`h%W}10a16BI8_bH7*4l6Dt}e?{!w_DbSs!'
    '(k*$t?Eq9bVE~5${Zy;`_V(qh?7%J30T8zM58mXjU>cS0wEQZL#Uw62jm$Qz^Xjb75)>H^nI2nFO(I)aZCnl}wR{>tDCsO*pH!hDD6bD>Y~3uW`t41Hlz2^U'
    'msav71Hc`e^5He;HSm$5CN<Z=455)d1vHY!R(pl{;G^?6^uQsx42v)zyItsNa5UBd(7tDIM-ILRV9mYhOqJ#jrgwUc!W$t39jtCMeWEX#JfjAXxwgCvwQu#H'
    '2_%feTj!BK!U9bnjpY<3ih#cP{enO|bjzExf~f7gti2an$GH?7NRuSUMu=ty(PBC!G_=aj9X$SbV2?4hMkUKISW#Gct-ro^i&(rerx&+Z=|>ZO4;Hkl6<N4F'
    '@&$jk4e<<rdIH!_!JdTiJcwxH*oaXSf>v6%*RbLo^|0%hTZ!Mvil~2>*DMCy%gR<Xe_FO?n>CN+H`WgQeN6e;3_>sf^qjgE>jmLA9O@)24trym+XPUV!D`qf'
    'a4~q>*#-twUz?pZm|8FxipT(45kyH3GP0O(FY#%SD;>8$Y~oW#bET40rH;i^>YjFE*dpTpP{@T}2&j;CO0*7i1R%H>)N_ou#16LK(R-j>{`!2k6|tO2YhzuK'
    '-uA|u;R|Kf3a$eM+VYx>$vF^E$woMONTGOqIo_k>6R#u~<9XPJnyKPnf5&xhN>~i0d2bU<ze@kWlku+(wzdmk4<twny#<tLVh73$eqDW7`FaIqW|97M0^r|7'
    'SIF2=N2j|v%E+@L#|w_bG;)plk4z^ff8=~Vw5Q|0)8N2kyxmL?wIqxUuA|PyboHI@jfJW~N?E3!uk9DMa664PyK`ixNvlR^%e1wMmHxP<BK4pOHZvEr7i_C='
    'q*&K)Z8y?T@258|uKnoR$gSo3>4HbMO5e%lP~T_p2z3(0)OJWAmyQ@C&*g00GIgh#&+bsA-v`#`ox@t#RW!(@6su&1M?+Wv*Rl&V(_(%u)sQhqMfOVHI1+P0'
    'w7;0YGXzal0f{Fcuh+iqj#<|bZlS+ru);XsjoyjGOq>>luW_Y%-z46S7r3KG%A^U@=_7k;UD8z>d2FL8<es*fEDYf83lX;)sEmDQ$A&+Y6@><4Tm?c{om)wQ'
    '^LJI2T?U4^=5W|dZIjv_eJF_Cdy32N=^|yRD&f9UwJO-nfJdxrd3a>!5;@8uA)*;O^}abVdMT!5t{?mOUgFZfi3y#-f}{0OHQNm%{>mf$<K9EUkS<h-B-QKQ'
    'Pi*#_#Rya+jqkJwDt4CNhRiFZyyH%VaYSEun|jNYXQL*q&HDo0kjM<$QZu!KXLERKZZ=0ja8)t(uS}$mbkEO3Ub3&Z-KQVc&2h|oZc~XF!4i`NT?OAGZkH}a'
    '^gO)b`7Z}Mo<JD613Q1fN`CyuxH-34lA^ss071K@B;d+AK}L>6P8B_$+$?5cn32VYKdDLto;;*gfe8Zn`OXHi^Y`Kq==kl=PNm&o_zC3Seq-r>b!v^1;hEb='
    'HJcn@Xg~$+&Z)}|)OYOJFrei{T9irYERakyHp*m0$;o^*{jmZp2TzRN2fHE+)i24K&$JQn1?aBauwzDxXnRbAt<t2UQ6?XFv<EZ^bi%G~b{<kGHzx_N2Toy;'
    'FtaD~+T?t6y6FMNvSLKfUoICqDynkyt_P01`F>|A%~wslitdhFBfD{IyrE3)DMqR(=1upBd&s=WG+PxUGJSU`bu3^oKiLf!;mIL(hW|$>2m)#CZ%k|RwX8&Y'
    'OW^<neP34oQ|mq_R=AtGF0YIl4gBr*c+`;h`4whZD^kt8{Q@pqG*h-{OetYT@jGe42BvZ}b;J!{r*E-u(iX-mqS44;Aa*7pBk)2+oWI>C%uj?j6__X0yZx=f'
    '1&FfanbrAXM*6i1!s4i%k0dXjS6xkaVZQ8QMG=twWCM=AUz$JcR9+RwMSdoR9)Vtr5x}}7x~Ag#)$Q$bbi<RAdj!2%r@7uwb!NgFds!Si+aN%tD}kAnp(I7I'
    'K!ykvCniL?<O@c4`OKSS#oelG_LJZ!P{n7v8rK3cSHr{vCSep65r-!;@rc1Fw|+az(JJh1iW*2@fHD%Ust#UdI>*}G_`c<}Q#7!H-+gG4e7c-jH!fQW4NGz!'
    '4KA^pdUO;SrXPlUEMH6)7&o@>5XV2MoPJ>KO{eOn_6-clV~RSd&?hZ&dc5`LEac&Vf!Z{JCQ!9=YPMRaKQbh(NV!?fl+0Koo4zRcdOC?QEW$|@#;E0z_&<s8'
    'IxS+&ca`WiHZtfSst*m|peJUMQC%oYDgJTPKvf1xOIzsOlhUp&k<8MIiw0{esHzI^c6*t#19a$<$6N{RexLk$MJ*ZcsI>a(5>Qw)hlM#Wj_FtMvd7>evK4aI'
    ')<M>D?Btf{7hCi1z|7fW>zwt@Goh8#x4+gy%5H04>>-x>y3+mbcC`(KfM!(5+jCceP^GKz#Xd*yN=vu>3^bb25}DEK{|a`gmpM8BM!(-q@j_HCjL&$#Jt;s#'
    '3ySx9g@0^RXzjRS&U@RJgOenaK!O}Lbp7|Bi7(xs1?RdhGkR@^7?D@pp*IU;a#8dK%qc%ONr9oELp<+1X?*C7K5VJkT8*wAqpvWS-=?nZ9~#myNIl9Jrj|Vq'
    'AIhC%h%jeha=CAn&{1Z2m8@}*qA<Yy2v2{?J%SpgT^fs@aoM`<TF(M~{_&K;eF}Y7-QzfJDVZP_um|4&p9;oM*`NDH7V)s;;S;}<+s=@nUnC#rU3hfY;sT#p'
    '+M{|rYy0#*u2ORQo4A27%tSlJ#<gt8`Abe_Lx>vp+%f-E63WhpG7j0|Dkhx;QOs^Hw#>?O#I2C6#ke-y5a8iV#w%u3xp%7Ze->-p%G(<e@`eHc&kw{%az+`X'
    '1?bS8&r2MBUM5T6hjNh}ls?#=eTKboZ%$T<v8xEMqrhOY@^A4!z0JlC)n^hksOwDLOah9z?(z@gCuJgu(}j@DwqjtsAp9gk^uRE{i}5sUDzELRk2K=s2fi#6'
    '$F<crZSTsEzso@d)w~+ry<4ex#SHAF_-Vu;Y|=YLUyH_le)u4Oj(KOio0YR)(r@#lZvj&8-Doi+G-!pUWZ9_*zt(o<QIHzheW`>KkMM_l>&|KKBcVXIhAnn@'
    'q;=O5rasiE7!@>BB-IE3^gk?>#zeM6Mm-h11}2l4ehb3d0c*ZomHyiM2P`l&o;m_>;h`Qwyn=1p^LtXwE2Arz+F_BWZEX;r6T*m;dT&Snrv<@er~l(Ijec35'
    '8Lel0h*v2cewE>Rp>^SWyUprZ_J?(NY-Yvi^cv&=AV|j^tRnsHDTyaA6T5rljeEF8EC6ahWXJ&?7p(!ydss_VB@zH80~@O=&x;h!?VeNK+XO!woOJ)S7dohb'
    'RF^*$0DL~xZBkHV?8euPs1-F63W1qMX_m1kwjdii8JGCuqtqVRK2TCdG@kGwDa!oP3G_SoEf&ILE%a6g7U;y<;$+>NMj!Vpcr0nFDPn=asxvJ3ev`mM|3uB+'
    '(C_gJ@(erT26>2cqvL}&X*)!xQ@H!;aohM~EocE73!RX#uL#B#VNp9HNvIx|d1y?@Y-_qfQ=SCHd6bWLsT<Eac+K3N$-_osz$c<!a<Y&SEUnHO74_!(X{OFf'
    'f~Tn_0P8HP!lxMM)lAs+yil(8_hZgRBzu>fM_!puvJIJF(d$_yEHmtlK<%PO<EH(nTACS{<8-mGBUJo+TsQK#{`0~Y75>Grvo;IYM#+}G&j#FcGzSZzJ>Qew'
    'A&L=8>iB_Fl{bibXv`k|b{T|7X7^J=j(m}uf7XrUZ>dnXU3z<c@gSKHkf1m9XnB)m$<JCRJmu4b#eN?pSHCYsVOQw8X8mMExR4%|qJddYyir~&T|>tZfLFM+'
    '$Y1xk*s+2dh=3LzFKOQo+Aiq8nv9^-Jznr6UiJ;`g_=ifh?cGYaK4}+sG{cFZ)Yt*h+XXJ`ZK2cHM66`t&j5EzCAVuIgD_74(KU`E%n~p!uyk^HV#$Ro6{Np'
    'p5jUafBRBm))|Oaxhn6VZ7R&Rtf8pbOlg2#o`j5kBzrfwrTtPdlDBlQXUwaHhCuMf@D>s_$;L`dzW45oR8G#W&Zs0qwB@@F{^s@-owjzPD{|QH4~2LzHTdpV'
    'h9V)+m{l4yP*_NL(b*}wa?Y2gZ5p#2e<GIgX|G`))y#3N8=B0uol^F4YXl^tb&c?@n|09ymcHRKFOMPF(SkI|3#IiizJ&&>C-$w1{UF?KVlk&5j?BcsOzeM`'
    '-AxpW(n1>zp}+MFD~SkAWQo9)YTN>^=uKqrj;^0fT-?RMW!ulfDnQeD#Uzl~eb?oKVF3Srm^m+$vju}zhAm@NO1|HRCFRXua_-tA2`ThVjzKycF!C!l^;<9W'
    'S<<pQp%*9rY{f+E{8!HgFAe>m2=(bb>}Vupr}kF{5HsR*vj1=~l?u_3WVcU6ogN|T_=WTYwES%9t7LDMg)JcPn~n8;BdwArXPDdarK?z^B_38a0SqwG$xLNa'
    '(BTRwNJ`T|hBk66c5M59ViGVY)#UKmTIM&IKE37DyI+85ea@MpcEhI<%<fGsWs(7;EZTUbHZ>r*xMAvMpEaeT)$HogD-hR5a)G*qmKKhSq7w;0vrEh;c|H$Z'
    'a3tVFxfvpS2=0Y2+ZO;c@eD8rsO8`=P5d4mf_j8l|G7Vtbr;4ZF*V33N_GWEe;&nYbkukt?@{A*9ZQ~-P+Or=`j{87gP~f|@^wGdojpsGLB#qsD?!)umef2C'
    '^Ieq(N@g+?9`=o?%^73xO%xAc8Hm_va=*{^+lX9f?T2yjpB#eUwV0?_h*Hg3_dh?beLM1%D(^djq{cn)XY?fH-zV}1Lx5`WB4L_*gL^RlQzBGSGC0~&X}VAn'
    'wPI%0l4-t`(Z=ksNw3ti3M+}b+;C@W`iVr{FTs}hz#$EjqjDQ82m}^yo|vm=@kLw6o4af4bU1#k+<Ks-VW8yWfUO|v(7)JyJHp<T6?V*_2YB~&*c`=2Bjm0C'
    'Xzs#c@<PW=h+NY^JU*g*H5%5p5k!;MRUt&iK@+Kl9avrYjd(b6EWzzUp1i}O<L)gv2UHvX_qD^KrVg?jUymQ`1WlEs;$lmE?;fDU^Q12Z8Fk~bUN&f57EO-T'
    'J_*eF{!TH+Fkd*=PU-NCj99o>3{3s_@PrE9pxK+R+Gz#eK@_h;x;d**n}zi&wQ8RM&}4DieX)4W6p<|Mw?#V0opt$pU(cW6hvJ@+G6CTbNK<}rtgz*8ybhV7'
    'Kp$q`-rZAKWj;`NC#6um8D3SOb4W`pL{gPwHsNTW0}*1SIaj#`6>j_br9ph|S?qVR6+w2>XUCc=la7BvS*vP?Ts^{QFBSm4O9j;9e{~(Y2`N>*l(bR(e+$5*'
    'R*N%+@A~LJ?ZVg(O(B2h<HQ=OPqb|yQ@IhBc{r*=|CWQ;C&k9o?c~LI7)Qzmrr4&TAjC@}HBgg}jkWSSYk)BOV)pmc-UYmG)}Ip8*UKB%noBqHH|c+wlanwt'
    'DigZIlr<ENCFPpU-?iiUr(ta!Cr6sdF^XSfLHNr&Y^4u{rY)y{E3cc+aifc%QrOzOMF`wmOnmsd#W2Y(s(`^$MdLvp1p1oMe^q7i%&XMIjc&fPmyMHs-M*AX'
    '@IZonL1r11Vo><<$3_ej6Dn)jP0<EL-I=-0J?ngmWcs&{)Ue&dO@t0L2+S@yst?FBJ<7pYbTk!ECZFP~O8OZa10c@`>_R8vU|<1R*`x?3XWeSj7_HB4NOL5&'
    '=eRG`O~W>84xH=aVV}p^`H@<imh-B2Ed0);v39RRxV|Nc<vn$CZW#pHqp0nTZi;fMCxz*89R!UC2Ye3!RtFhwEj|~^sJbnbRIJ%>7^3$;8TuParm?T7wt<Cu'
    'ls4Bk{40-YgBK@uL96^P5js8A85_?|#AbeimDdd_jX!&mqo8yun4ph{oRCsabHiUp=I`PJHfrEvVLWAybM^e4Zs9)AdPN6E<!Md7yY|$GdAT{>5t!+&u1Bib'
    '%>gtBqpPR(^CMagSO?Iq3_KYNJ`4BU1Ckr0c3CJ+cCQmK4E(%nIPrGVW5q;BOTMMJ^8nJrhxYFOR0igVmloLEIs>1~jsvz0+xHl_-7o7YpIODd-Z;P|afHV{'
    'XPlh=`IGo<A^*~DD398&F<&-O*)L5iq^~9R;xe2e@j0EbkcD4qvfA*Am_-(Fw3N{xpl&;vl|V>h^qv*G_0VI$g&kF!6+Ky<_TeQL6TNHcBFUO_JP)(P!wTs1'
    'xca`>Fr5}gHIBOn*jy;PNm74FY@m8GhBhbmWOjqiv2C6y!AP-`ht-1OuI<Uf#C^FJJr&(G(h9+UBW23rJ}ev3_My0z3$CRkVqGm!z8>8yl^^&l4I(C17Gudv'
    'sId(12ZjGPS1Y_I;u0Vi#Iq2WeOjS{nbg@H9G)b>5$LT$qI)cnh4b2Yl)t708)(q_y1|SH)cDI7f%GM**&)W^B?H^xJxH1Hnlq_Jw}Kh69>n#8U*oaTe!5z('
    'ylCkEPjEN>_B~OTYy}GS_3nVin~LAzQXK&3c0DuL>Mu%3YqMfMr=J0Le2MOq3RFG`(xIeBIsfS(he*zWwwHByCzT2spg+ne0RTsfTrPWP`0@MJ<Wt^_f=ECb'
    'zRVnC$?46pB4DsjEJu%quX}Y7(T=x>GG@QTIVpJ%oyQnw5j;EkaRXvyR8pvelPq;Nx=q{Tj>oL$dy)+0R1Fa&5i6a0m$n+Ja4}L|&(N1sPP&&M@dtPQ7imG~'
    'J9fhh)F?UY{7Pys`8IN917>Wn1LG_RE5e3Y{5uylKftRM;I<rRRK;!7=m~r9;_)f>&@oP=GW1^y%aO;TvEAdLQHNz91vJzB9m-{UgE87JtCQaj1jm9^6kM&r'
    'EID58ndwR3zr98Z+7=4eZ-lF%tVbBi^)-k;=sL|R+ga7JeBQrzDwbFlm{HCs9luQGhViCmUJjbbRkYBdv`dT3Mcjy{MWgJ5R);z$4J;%P;c0+Y{<Yw;*QA%h'
    'I8G0EX0^S{h*{REI_3mBhN>L@-1W2SFPU!%Sqv8G*xa0_5e1JS7EW2M_CB)mzC4;|S|QACWQuLglilSW^O9d5d2*~V4walLin$#)ceV(BnA)tN8O63+3lw`N'
    'ne140_I()`0j7h#Hl<t9GViz<A@s@(L!mcP0F~G79)ww`U6Zfv7&;u~-?RMPI6i?T8*LkFKUF|jvkQ0uwx<HYnHYjo&VK$kJ(=xfSXb8~qskrBuLufz1H}wL'
    '<9A=wHF`^jnSS0E(o`4OJ3wZjA+Zkknyrrfq20EAdt0WfkNo#RfFXe$OB&L7Yk+m!1xPEAKB6e%WBPH%Nuzr|=|p)JjJ$259DjuBgDuXs=CAYGQj-gvikM~*'
    'cx4PjW$C+=KQ!9j>m~A|U&yzHyR1Q4EAUi+0kjUjbnext4l&=}+ay`*n`%~DBuZ&9+LH$~C<C16o0OJ({OOq-fA2sG+10ecfMWPb@E{P<0DIr|DV_eJh%)e9'
    'M$s=FzvV~0rY7O~&)hoIrjgQw_(`F7QR2oqYoC@8g4xpnIYoV6obW|Q5FniZUNNC+JrA_F!~1Akk9ZF>55Q~#sRO)3f_vHy)?hf(g1)y@|2C9)(Z6cPRDn{z'
    'rXT*a3{bSZhMP^1aiu93LMI>&)CfSZgeCIQR-z_B;9V1HEKr?@?Jb|-gFU-b+AmTk2M^)y7mXV|Hcj-XF;tiVpxP(Y_9_>&f2r3}(sl&3et<{fS?ZUAMKC~Q'
    'jyLVFXssVUYjcj_+g3-L2;wK;KH=Q_{5^gB5*0q!ZeEQAw!RuvJOq{Il-<6RRI38DNz<LN7^eiIM%l?j$vn2nqV!{yiPuU5tgvUF(MUZKqD5MC)WV89V)SlD'
    'g#^=SQ;#H2dYeL#VPf&Ky>|O@==`!mpe`e~zp3kZ;aB%`<f`2UHA*mj|DQ^E)_Yt(?g+Vt?x{wJOeBB523sFpHc*y{J`&<ZM{6<E`@7naVwKYn#1O7UIj<Mj'
    '227-PT&45#nu#Q}Z9Q76Ee#BV%}qLYRk=M4RFh^VdSitO#%Q;<SV3*J@A(4&!iU@Ffa|jy>*EUgds4i0MR*ZV{gwZh{9#G3Z)I@&S2rwQeSHKiKO!x996=+g'
    'bfEeFBa~#MsLC(j)!UKSK(DfIjw%EUmBgn4A#cqA(@wyvDm`;w&{Sz{c9=S{=l*qudDwg!0hNM)Rkxe#@Q}A-O_+D2DzzNlD9w%$U#!F(jGPdUZNO(Q7#2CM'
    'qzLrYF%Q1V1gP9R98iNP8Hh>C{mEeO-{UvEKGCpPGLY=!a=nFwNCGoE;#go(`rA-d=>(#-Ya52BjZgt4-H+tU&+kxzUGHlR2lX#ufF>&kAa5mT9mQUqXqFxe'
    '$R$iApV6T-M$r<9Gb?@4;Xh~@uKvE^Oqmb2SKjVhk$N-PDnK&QrLdN|l&_zpa)X(de^1`9(!8{aQFQ_r;U8^N{16dovNFNekT;VLH^Wc5G^(QB;?=RgX1IF}'
    '@SMozejhswMi`h4Me8aYeWW>s%j*^{h=R|en53Hj>9xl1zYn=5XU`(dRR}Vcr;=7>>N`y~_$CzXumcJFlV82U=}n|Ee<?F+&Xl(9M$-9Q8#Sd3bA+3yn)1vq'
    '6mo30J8VHzp(n2cvwrnEp)+$X_oW4HjNNLYet<hQOOVf;n&l6rfYw|~lJ5&r{N*~gXSLL1y%j9!#e)IJJMuO$q;a;mxM(J#Bjei8dx*95H<)_5(Mj0FQ3Y<&'
    '`QBlHpPbXc6DE>7!acP+ko|-_(6^P547-^*G}A<C&%F<yP5IfA;yCAP-?AQwEX)QmweTJB+A3ME;B9P@1~MNBr<*I_&C!#D&Qb|H&NWr<p*L$ZaP0g^(?ERN'
    'jo1W6Go;FVB9b-oHy^4VDN2dgyXCQX(Lptt&Qs$o=2v^?^kz&G=d$*<Tvp9fg%lzxk2{#%OkRe*Fo10R1aL7f?&<3vwb<dsJ`LdfZYd@kR^=Jg0ph>ckFP(N'
    '{p#Zg`Xs1Ay}l1?yAVDrnmw?GCDpZqdP{A>zt6cSR^qP;R_fwRo!Y@bRr2|{jjxqxGtwZu_|^1x(8TQ4+hc8fce59dQhiq6Q=uceGQkOdHPDRfftA6=A%`nh'
    '9kP*+?|dV29-Rvuv@DXHoin6ZA6`$T7_?(DtjQQUa{EX^`z{%4{e~TX9m8bUnSt~VB~&1Iy|isaJbF(V7zwFVF0<Gq8$V?eFRBAY79NV3axQQKN=vA48Irhi'
    'RmFJHzH1kH(Zx>S*bE}&;yRZpRTd9de(q$rrp5;4q(%G(yn8o8M8@(3bmQm*!SiQ*$a@XyQsuG86u;7T_*Q+T-{S&ETaq3>Ch{+SH>S&2Aov#CiJ<%2L(2;D'
    '%XTzcHxiUhH)MlbJo=`*TLW@%ox<1DphwLO?5G}66GF>V5EjlwLj{8}o2b|D(fqg>HEli!QO?7fVj}bI#_>?BD_G~+!B6)JAU!;Fz%i4NN4QPe_S93ebtq2~'
    'f*2ZN2vD9KB$YFbV)_IW^xgk6x*7AGgaku&j_Gwu4X`u5(D@tCWb2;n7L!rFpb=BNDH$S!BHSpo48n})Qm^b2a;+)Wzey?PBiaJZqLW9ngiLaq8Wf*mJIycs'
    'M@#-Fz{p3e_l`y0R#VAGQnOeAVsHVn1fQxGG(xSqI*mJIrFhb%gsK%CO60o@1n*&n(|n|TOZ!lyXJ#)q@>EWqv>G0lLWhJ!=a*m5NtJ^!Qwx!vdH6m~=X<Bh'
    'gLhgazs>g-@j#4TNIx-eQQE`R9Fh<Y)o<+ZJmzYY_krZo|M#dPzXzpL*k+K7u$dooEZH7w7B;8iv}y2$rW9iQwdwO>IAx>f?vG|?HJu+5;>(FkT>oVBlgUl9'
    'x&(vyrd&Nke$prGRXpNiHUfaglb@nM>t${!<>`F@Uyy8ROgaccmu<oK<`pfxl559RbBM2OMTAH7P;(6k@U+Q~o*2|O?>&gT^qi8%6p}*jplT(6_Hn9zs-bVm'
    'nC;;6cb+v$E^S4OjsO|1kzsN!1d9jqF_0n~bbx)X(BRD5`qA`Bx1S{?jEo;Ui6sOjyUOwT2k(&OCref{*&3FaOp;xU$~T@e^6!LN{fPQpbGcu-%JI~T)?6bw'
    'E0&%LCHZN|RkpN{o}j+L9HyzcKvDq4ZyUA9Sort51D>qA^3&6`hk1yji9WBQ(&^8?Q22@XAA636i#N-ywDik6v|GsT0z*eh*N4IEU)hVUP#Es9+f3e)KU*SH'
    'qk@M30@)jnV7>EAK@;R;xS}tGq?a3pTMGt9-emu~a6v++(`c1SyQ2hMWTa6xSd^?t%otZfl^pci57=ULqmgN3TivD{u}U-7R5O$ogE9LaH#itx3;KPbtNDR#'
    'd#urOG;FpZqD)(Af%K9kH!D?Wb(ngy?P1VuM+JT?$`}rbBrJDsihv5f5tulu(A_7+sb<eh$Pt3k0!J|yDAWL=PcebVi#7k?*xJK|N&hM>Rv22QW~}`HOgpN*'
    '%Q)UG5*ph4{HeMVF@6*ZCL2WLTj7Ne4Dc^I`8lv&z}oNk9vHSOd|WM!7jl&3h|-4Y`0!X=*gceUuzlktqV-viB3w}sT@|JRCe_qz71!s-<+NozD+bRZDEL1s'
    ';n<GT-pBtF;T+De8acpLp%6X<-rlPr*VOAFUrSBQ?On(I%Zn;<2Q@1Jm7I2c97H8-wW&(nI#c2~FMQ47Ctt42Ayl4@h2Q>(Y$kN>q7u(@cuILIGyfEh#1rco'
    'R0Wa(iCM`TzSeRT;}_BX6tfPiS3Sop&}5C6K<~Yi$niZA*$?^kmn&1%PVOAb;zq>u*D4oC38E6SCxLs0yAIhhxJCgxcneWW4(6@6=&yIm{6)`EkOPDyR*?!h'
    'g16-uT)M15s|y<%Y;5rd3tItvCnk4HulZ|*4Y1?=d`oh$9Y1XLx!x)DLq#m8zj6g2!(&st!`VY82PrW2V1^!rNmez0+_6itOLJ1GBhxZ25NQYlr*6Uk`oH;~'
    'uY9c$S*`(t{APni9*<J^=EP<!gPo@%InSBjW-U4~5Nu5IwM`Dh-;=jldgy5gG8Ebz!4XffY-J2pTw(=Mbn!nAFz!t)Z?bB>O*mT@6=dh>btGdMcF!xhg*J|6'
    'u{PKzq4^eUE!CL~wpjTM%CG&zS9CxoYC<U>uJbSNwg(zk6L6%s2Z{N=*L6mL;z8+?PMwcb*?KP#*A|@kz@6`09gRxnaDy(GU9k6t6$EJ<5CwNq>RO=F!T?S{'
    'c4_RZPa@|c3Q{EPW_W|m_~+MG*&CxX%%b;T)P^Mbuc3JU{}z$i4}ZyI)=W<v{UbHkrgWVG!{&BCWJI(wN^LGWkQq=|GaE@}9*NLpSCP=srC*my@(3%WLQR63'
    'si)T!Cs}bDJIireh*&z!Se@Xf3!+*`)jlVBCz;<b4XSIwgl7BjVUHvgL_pUQF+iS0A%j;uOE{tN4nO3;6HjJ}%Jx6GbmZIEQ&f}binW$Gyv)%N22<W*SUc2s'
    '7HR7+MydME7C_=XUS&*01_4|B5}f;dyiCxj&^Y@88jUD<`*0fTLvfN7#qh30tE*H1T39$dEYYUWp8-8xbvT`TfpL9lLotpBkXILYs01url<!4sFM#q=Jd>TH'
    'HY{G<#5PBzN1CClIZ!pIwD)uHenNAHd@bFNPNtycqwRE%W`3!&#EmK1<4aD_WP3VQMJ5bKH3{mdhENVpB)l3WcS1aIYQbeW$Uj`%Rw`!>SrVNcJYjP3Q;x6?'
    '4lWnpt_2#iU1c;2n2CDS;58{4#p(Oz-!)g=-4?A9?EcLa4T&cK&IKjq0$w0kd2aT|pw&24iu9u(xZvm>9#|^FT=iYmrK&2;umk4hEjAeHyg}c+QSXt~iuMf~'
    'N@Nn6fIDYdc~VcByZBey7q>$D9f1eHlGpNc&XQQn?IiS|Z=qV!&Iq$XPw~GMNjgc7gXJV(Aoh3sJ=zH!S@v$C-9`pEPc7O}>=~^F5P-({;BUqnE&<A?^JmH&'
    '2Cam2BJJ<=UMG`lo!JubI|bJH2o1p4Dn4(T5wzX|8aPw=gzbmgTn>!jMCV`X_vxbW4W$}EX3_-TgHPceBpfV4uwwWSW1}tyu~BP<xkV-PcCtrd9s4lo^iV41'
    'YM^tLjpJNehvqmYjm3bP*dz5q5n}Mf9Vk|XkxxVx2)nx7?t`Lnh+rD`<}+%GcqEYpw55dbaHzk>$7X%txcfYTmy}0m`<uM>wZCsD#Ubo>EOAPnBXFdnY1;1Z'
    'h?65D7>{?I>;#!s`lgv)LxK6Q^E!(NfXm)+=>F6kc%Q&BC})oN&%n4kdDGx_Ut}wp=gpG-6sZ@uod&LrNg~zjyhz{nm5&Nt4Xmvl@=7sSO+|;-$?ZWe@YkRi'
    '**?QEt=T=Js@>gn;fQLPyXAH)Gw?p<Ht$$|{LuwIWCumW1rVK8Z$r=#gnU=yMzzSQ(oE^Q(4IqX<M6WZX{~f%BPW_{G#E}mri3)25ju4`w=lZ{iysATdbfuY'
    ')l;22%dzF?f5lg%w<ZSQ(BL`K;AxyQ4iKo86nFbH(MW^-LUHPD$7toV?`q>VY&v7@bM-li)Ar6to##?Hz-KEhYw+9u4&xJ3K<(x-)fxEf2tsS6GiLGl;m+cK'
    'Tg|MjGsCB)vZNg@Q_Ol4T++^wK9U3G-&}Ji4-pbK-Mb2|c8a0cLIib#e@U5eZyVGE;n8e$i>L~*YzA&uvv<9VQG-T6zPt%E8p~-38XG0#G7~}2l;Yj0-Mw!g'
    '@BTX#!P`x3{&0|ohCn`D610|LXxuh?dR2e*&xFy>fhfQ6OALmgaua2FbZyBLs0=9-yV)6Be^X1jCCy2_Ye;Wpl-_+0yLwTWq1bt-u%)*3thFHv3>%&BRZTg#'
    'gyLoai~L`43RnM~vK<nHD?U=O!CsEi;fF0WR!Z-oN;(lqDpED8B1c6b!wD(Ciw-$n{vs`0?Y4=UAZ_lrBe>gtueJS<Z(H4cEFdB6I_hzKMb7nND+~2dlnbF|'
    '`ssZ<%)-+RD%z2zP3g2F=BH!e3e&KrS}W`{`CvsFGlR-E7AXXkjp=V(*;TWrck@Z?`K<>!XF?bix8B&uUcDG6zG{U~Gh0Lm0xseW!yPDyM-23CG4s?L@XBmu'
    'b|*bz<@7a$HScF!tdrq5KdOEHfLC{n-sAFL6)eA1AFyyPjMj(|<;0faA9<muFdP6&%a;yr`=Jvw+L0AqR`u>GX_Qbil_Z^#=v0xTioz7aUkcN%fFTu1pQDhT'
    '8L-+US0f)g*31;T!=g}oV{O*2&-_G)pbEo+_s)n0_(!ZnPQ$T*dMWbw{L>g}De28ZxL@dY`7*fUzc$KYbOjyHse#3q9w)WiSk@DT9A>NK;20&IZh>1FvKM&P'
    '*p*qwgp(2Kt=nkTfbMbFce>IYCeP3<?+6JI0c0o8VH78CbdgyM598f4TToO;B!AO|=*2JEn@E&10Fnxu2A{{OLk=M0wh-HKwo3(<DgYv!jvfRP^syjM5z<f*'
    'FoTe^P5%L!)XCa`2D^)~aGNPSoqC#Szf<X%P{Vllr?&lK!IL%c+Ymy>`%vC|A7)+FmZ)wuiK$Qa8jNnAD-DmwVozRwZ~1(r%3|%^DxA^<bHy)_m>;nCo88EZ'
    'V)_T}z8hgjH^171tBcWdpXDr=WX&`9l@6WvVccnTrmSTq2P{j7m)IkzPZuF%p;mr$bGdl{*F=dqK}<cuQX)un#fD5#E9TZePvH@#i4rRn>i^YE+L;z$mCHk5'
    '?+TaO$qJig&r=tQA_4K_@&`J?W^6Z=JD8M?^z<+&KiS>lM7(UO6qnxtKa15oQZlA6n#Cj6<1O?<m-V-QX1y#HviI4Evs7UFw$e;!*i9_d%?cTQuL>$G{?5GL'
    'g6~pRM?p;~vU!Tcw?E51z`iHX(;-x5fMrd=jO08Xb9^WZPJ+K5)B11veur(DqhiXuno#nkv1RAPJBq}wLE~#JAYJt8MxLP6F&;E3&d?*r=>}$^I>V9?hS8Gk'
    '9i0vv_}?~KG;$`S%0X(3=tQ16*`{Y!B&_p4AoeO+mtSp`aoI-Q$|vRdfnUXF^zfA%l}I*Q`2I;XOnIP!=$`|uwzN<r<|}7r7<SJis|N%WnT0t6*z)O|*f48h'
    'Ei8{$65M^;`>-jl{cfh482^ba;F*wTgA_<&j86`4n#e%$=s!UPdSG<R8Nh&_64C{20%jtsneUi<DhB^XL8AS4V77BlcT<)^qN?q<lH}m$ziqT`n6@e2s-DPw'
    '4vxr}I6mkzA{+#Hx`w8D975{l%gWAii`?Tse#5+=Wo!maU9?R6e*0f^i97{yxR(=XqWAPv$YfAEI&%@O2|ESl?Ix9=Q&#ds#^6@vcNN&NR5Yq-glx)1pVSq?'
    '^onA=h?F`-oll<PZk*J<O8J-?K*RC;O0Z{;8N>1w6dIu=Y6WGU)3wWy!zSzph(zn{Wf{l&|1s_Phvt1H5QOx=lI$`UXMAos7&2cN*Bjc03fyBa>->uJXtMu9'
    'JW(sTyU*rjD$11TUT`m6iWzt@jWT5ajQYg)7(RBz9w41g@$fJXyELZm(FD-IsJOTK1R&)nQY53RUdk_7CE&~h5{2U1CY+9_{cNQS8OY>7tl0fO8LAw+2|n{i'
    'STZNIF4fl;&e~>_oAU<AsXVN=1LJB51t>+FCgRep{{jAlw4ZZF0D}XlU9EPya<h5AyW=8=VGf+ajUxf*J;e{-jE97GL;x82v0qWD56QILS6b>-Q2s(@vz`>5'
    'Z%Z+@=-a6=1*rmGl)iolbK_V&F`iOcyJ*Q)U$h)}wUS2?Gujn8uaRKfYr;kU2ONXGX?08NPh!ieUgPaSY3>3)LX1eXg}D{f8x5C%u9$AdmLEnzzW22|?5^Ov'
    'm+jIHWED~^{HC;!s=!;<sIunG^J`T~mST0cL)le|)#Od=?IbZ8;m~JjsDKgPVKC_>^0twa-2S4A=2FT<GMI{$-fs(WC&5M0dm3EOeP6&{S}&H6pcC%@WsI`2'
    ')^jRhpOM7~GmA{MzI3FNZ*S+jsujlu02lRGT>d%ia+_3$2%&WLduIbmY938v3%ppmSF#FaA1QVYMQX8VY|lPFD3c>H&fEK!s4^<2?dc6&ZeZm7AQgZFpCfj#'
    'N(95N6K9iQ@L*_thmYp#`amlRb0m?mc{D~UAJH<{RzXK|y&)}(N7Rzt$G*5XrC&yb+9c*1^~{ZZEBRaoX`&q$ta7o>D=*>1reHU3&FN}BQ;I!oU~Apf9X0Nj'
    '=1Za6V4+oOZBum^&B8tmu;exZ`_5YavLZg6d2vCDp*z!93_Z`9^KGR=udYPyNbQqiwN4b8Dg#~uSz4dv*svEVCoOqa-d7P_f8d+Eq@VQ%RlZY9S>e}PG|ip7'
    'r=k2Cu?rqBWc!L8H)o=uHhmCUX6>ZI`CUd@8LLJsNBcc8GqARyNfrJ+cBomCdbR_2|5?!?I6n3;bmA<qQ$^lvdxwr~??-Pi7X3f*x!FmG&DwSz>srikvP}QN'
    '^e&<k_q{0=-A@fkjRsX%gVb9q$Eoqor<p<LnZxq4$1efPf_&M@HhkBOJE+M5CmxrR8WkyQ_o(%V)mx!N?dYx{#S_k*6~$TAEtAm(lsfTI2MbOQn$(6!ERx?T'
    'Kc;g8o$e-1p<FhV5&qtygo1VVt=Z{#Ww%`TcGMQSD}dwG7EKvMXQ1|DJD5K=Enx^G2WS7Hdc4A6<zql|J_q$7;LYTWKdB|W=9S(p1c;tSMSyeud!~Q>X<K;$'
    '#$#YnrqJ<b58e(O)R5YKWjk)7)e`lfAs*T7TT*gF=r`M;rUe|(L9e2;X31WV<gzoi_^;^V7w%g{nCpN-VgA~nCe6i_f|yNV&*6R5L0&5YTPwsysDqQ!BPEMj'
    '``SpX2TzNt#iyVi28^}+Wdw;~Ni2ImW@KqS00;CpUJwYzPy~eR3szL<$H)WNB7B;n_}bK%Ab$V|@nN3wT89U*3FoKsysV~jLEydozJyrlB+sW*UP<x9ga@v0'
    'YcE6>Em4YmamsnGhH}K_yR3&R9A_~JG@}aiMi-B(#>TJ8H<p0mAZXT4+oKmf5=gCm|GB72#wy-~A+fI5d>AZACdNrI=1g}h;v|sMle;V}|81#MB%nrpHsp`-'
    'Z3b8E6Vyv}_xc=G`|#S_39)-;vVpRWrfILM0kU$>=1?<&0=Fz4%cQ+6y?zyn)TbF9?l|y?3`41J7+m4Nm-ya-x&*sMxnCF+)RZi>zXL{~yT`yQTlGH1Gv2oD'
    'JO2-^aF8k0of-u~++Rb*zW_vTFruCtmo3CD?O||jKIN=DgMBDl`ZlZtbN=rh>1wJ>>e?_Oi4jsa72A|{63tv`D0&ss`Fkd^2>9(gr|_Re@yFpF1XH~c;<K%4'
    '&Oy~5`V!eL#EeQxtAgvk^X~_1yt}E@aOxLhebVrAF{Dtr+ydaUGx2G2UmJj??K#GJ@XL~r)8x5SlZ$QnA2#D26NI-fD;c(tLX@tcpkVcZ0J(6m?kAbCDvxI}'
    '{}*%vzWi=P8Bpp_0!ET!1CdX}U&w88voGAqlQzG&K^@N{7u7-JM}Os)_M*sv3o$bQL)zrWYH$O?!%k_R36-0sO)t6jL_mok!mcVd*m44Rh_8J1tISHQ!v5}R'
    'MsKE}dZ_N}5^-!n@m2170p0nsn`@Rx^V2e0BZ?x(6(>LDF(|wD@Tj48Q^mdg6^fbDw<g;CRmcROwxIlhIrZYYqbrfafS;Ov#B3POrzNk6uj|`7c|OjK_8VY%'
    'qKvzMV-XM~O%(<4hf(%B5+D&N;yTCH2k?5-63|H#?`@V>vuYhD(VUoB!_~sbQM$bVrrAcvz-@~PFXND+@SQBbRb(1iPCPYktgOk-{6gU7=%~a(qmP28Nx_8L'
    '#%kjOf;j3++~M#k<M)rjlW9mjkU3L5nc=$0ZI9s)OF>6+b9oDLemCojWfV+-nVOi>oFeR<XC|`dI|n!kplX;}<Iee<)=B%|@SMA{O)|TNQ6;ELy-JdPBmueA'
    'Rda>HUFrqJuF^=)I<>4|0!>8q5QekA=dlrveqie{xz-5wE5njjPjal33|j?Y9Wr`J$_oa6eM4iBw{j$SBBr2*pmyfT@IIZpJXMQHYg3A_R4#q#aa3BAgGG{5'
    'x<aUtFTn}R`g%E_7(FLK3)@`)aaQhWt%h~`?iwhWNDUlGyno!p3^xa8so2U)iGI`Jq{$g&RjtQ@>ek)`H5<(0@@XqC+ut~&A<>j-J0ze!^!#C(_FAQW!^+v6'
    '52Es_RG6d$SfAqSL5>^>zyru_%9cb;CY51mZ<dVnA>V0`vW;ZrRESedweRFw8~!T^CZgg1nOarKbdYCZ;Ith$!rrsI80U%T{RB4^s5v2v6Q$gNC?3L-Am`ii'
    'B#^1enLu!JhJ*<o9jORknHoD|o@rD^j&^r;`_@q^<F!qaycz04+JQ9)s~I^W?eMtPA*aOqw#!s<_?&&~>{7tQW3cFZpLnd4fSIg~9qz|2+ytbJ0+0AlI}|H0'
    '_U(S5?p~@*@((^h-!+)D|Lu|TcQz4U3kKx^9yM*}ISrdmRbejrj;PMGin~IlMb$KkTw?+deuu5FQCcc9c;(I?cnl|bM6R>~t$12bvf8^Fe&VgINueX4LFTpq'
    '5Uh_xY1p+bs;qjKii!yBitrbJHLx|((RgsUbRTvvFXE%0kDUR1xdZM-Q@BXCGN!uiuJ63_7Oh4wA9K>{*V?8J(hCxebl5c@Da`-EY5NhUo+R!jB<4cEov%j!'
    'DHR;@E2OzQ7qBN{f<#E!GA+_iFkCd*Vj|?zi?Yl{r9V{&-Te!#^sj`pTPkD<xq7&1ZJ{Y|XrJJ(ZLcpeZz*WP$&9Y8VpW%ZQ;h(JJ`aIxW*A0`_O|(F&=~fg'
    'c51kJ>$s;u7JN{t23|ROVPnyGLLux0tXqPu`icRc&0!BD;~{@gOx7?{8`7)>9pMK);$pXhIr4=R1cj&67K!DpA*2G+aBV5h6{6e>0mp;w?II0OKyz0XpotH)'
    '^gU=#GZ)U`Ku=o7cHnUZN4S~{`-uB$X|>MvT}5qP4%jQ8*4!%Bea^LUDP85Q>5nS;>tFli+4*|4+#>RXHtkAQ2{bBI9TEY7B`w^@`w9W%I-$d+NxGw(=?Te<'
    '7c&5Am&Fbh(rs}f$5q2@u-QeW9V!AUK-FymxcmPxS{aSm)L)Pa#~uZXa_M5wpAvZO9xVZ2a+(yOFJZ>G!$h{K8)32#_Ek;$Z1WY+M7m*nj~WcqW5IgotR!RV'
    '2Xl*rNV0sQhn0XwX1yg-C5A$;Udo8iVCIbyl>;shjFy+mOxmV`hq;S`A?}CV#Sw#Cv<6WG=WcU=psWmZ=~)Kvc~X)iRSmF!x2rEg_c)FtBka0>+Q#a-c%~CP'
    'rIQ|6W%yH=8KquAGprR<LL1dmn7vDoKH~g>CQrHvSU!L2*M+iBrBBfKdngeQP_zZQBXR5Ury&T7#G<S*E${dJ18mdSZ)TS<+6xrVs5jdAfP5gwkF^d0=%q1-'
    'b00GfPf+osK6LrHDZnAc-q_k5?f0y3bq3f)+*Nmy!i46OVw>#41Y6DkaxW#&K>h(dLK?Y8)iHNvCn+UA!LaS_lKk@{64YC^JspcXAc`M}>Ge{Q<f!962hIKW'
    'DM|sJ1fWLKzMK)+BI_+$l{;u-oGEE{CgvUpkRqQhaD>&%)#EdVKI9YW%J}Wn_V+ja;=J~5FJ7qeOe#-9xf#e$sv)9I2y`9&@|jT?t)WUsXae$s3Zi>e>_@z|'
    '+O%+Tdgqv8qxoB^6!5+j-o6<UbstkWFIg1u@1%CAe@q8DAv6vm$||_CS^s5KtI_^tEs0X!Hf#r2*wov*iPD<&CdyEER~6>EC~Ysz23b^${B}?ABR&ypMVGAP'
    '3zoRn!zt9d?chNRzU_fIj8(XEzi&mU1@CVx)S&xXbX+G&x{n;!UdN|&;@9z{Nnln0eQilxu*jOi)rQb%0T1W^jQpph$TJh3KSorx+uI(U{y*uiz^j~|O+B}i'
    '_FCW}D0mc)0yOt>b*O%g$uxPlTL%)#0##)9@oUCc3F%Aq=L0?EtLb@m4A-tV0yBwxRb2(i%^2T>NHv4_>@++JVj&vhP9HN}y0DMxDu@HokJDGYxhPibs%UJ`'
    'Yl(y$?cX=bmTd8k0F;sjdGEc*NJ<_Ox1vD4p4J8q2WJ&*QvzA8;o>m+Vmb}MdD6{z`CeVo`+KH~NY4PPIqjrJ>%eUET71cdcv|jb@?QoKX3tOs|B00kbFg1v'
    '?`jb$sB&&(GrARg3fuHH+SzI9MS0(2$BqB=-H^(l^`sPst-5f-?o};CYnpl-U!OT&o9u1LdnLuk*JAM#5q`M_$kCSqL$U2qmA!FFn}Kd}2EqQ<#$SyH#8(~r'
    'xP{R@9{DS%BAFzA#&h(K2mB`h&=07GMFyg~OR!1IqA8RIpeCY&(QyOUv-U5<VC_23Vi*SF!Q+!*$At^@%k#Xx&_i6s4l)-xT6TRoi6~G)G*BCFA?hGboPzvf'
    'g__aYNguW7;2kSrC6z2(Wd)fc>zz#dhYsbxdD^YvaK!zUuN7CLtbBrbDLxaVAu}nYts`^qehmxT277|q?$X1uU*qC3UeR6OfbRVc!qsCaIOP!Y(Fx|Tf-3i_'
    'N?HzA7OhdAzGa6QncA13JE{~t1U3xDGHM~TIRps&F4)NK0KcHbda>|sr?8CVF>rr|m7Y_4@ZKNY<VZlkiK1!lxQz&82)2Wq{xEDd2I#%0Yx?jw0hnTb0mT;%'
    'O^i>PP(ShTECbBp#M*XcZ+~Ds^w8u?yl>7=jGSaAWW*Xrc``cqUx>k)^orhbvE0?%*4!Xm$hSTUToy?;-l%6~+O8coYf6IdbE`;>a6pEnsIpNudh)V$Q8|E5'
    '&kmkMbdq++|J`Qj^WrQsUEWsY#_H`n=uIHb=DduGXS2xGciynI4H=IT59{%Hp0MVx7M^0CU%e<M6|=iF1mg>mc$tm}CDkf3yZwc^4**azmG#;Pu))b7R0K;U'
    'o*XTV{-^61;1jPh%vk0LU670d3uS|rAsQ1zSieJ7WN<vPWYO^bpv7^PKbevQpJK=S1{xEn-~0l1sO7>f+%k+%J4S#(P8#_vqThcrWs(#aJZ|EOnjf+O839lx'
    's5?PyX{OPRKs%)|Q8mO?kU$J!{Hc^!D$J8;j=HbCgzA{#{GGvX(HRBGcOw<o+twd%qS2~b(IpQLf#OQc=w;-&C^w9duppF#u0=-A3|Vw}+m)NV5zFPik4*_9'
    'iDf@rXu%{MRu!P*3;8Ny0{y00Q-xTi;Rf9ms(}cCd)5s_B9J0dRDoRFh0zTHDUgkoLb=^XimjcQSPyPtG7$$^ue&+Y=oj?s=)o-p=KRmtDax37#q`E`d1SE?'
    'wDvxNQw#zIkET;!YdoaiK2fBzzX(s|D=aTVjgppl`!4k4(u3@!<tA8n)~XM<Lko)DCjWn#)^oLWY?KHeyED8mI~c&OB2!x$wx!~)Jayn?x-2?SXRW5jS3#n>'
    'G^Tfrc4!q}#GEJtJ2yr>WWANyRd9_`jX-={581Q!sz5Nd`a3#i+w*ekL$yzSg@NMRk!c_{OS$kd?R>T)Blp<E@d@FbFro64A=^PuSQR|$gIxg$AY1ru*2R3n'
    'Y0YbY6cwzBz4$su|JAmkB+SqAh-5h0BhG39QaIj3o>Z2(mL{CeJu1z#F(FW^58y3`5b~DZCtHn5H_AykIh$BKZe)bMwnzqj^GRr0F^Mh5B##a#f9=c$Hx)}i'
    'vC+HsGU-(0Fhik4I>?3O%<WxMj0I;(>b4xS(joxaUfayL?9bylu&BOCbSh9?cJdPJbiZ6mCT%$?gt6Zi9kZJ!&4?#a`Uyga<;2?{*Ceska|eBpdm<tFJi1P-'
    'z%)nT>d?iQKg<z^g*#0c*c6p!QTPs9QbsQ}>!WH<boMF(YIii;r=_9b2^lr3_j75v(jioGQv(}_XQ9o@hR)P0*f>nzE*U$D78|Eb<rM5tYp3KJfAU2^=c3Um'
    'iOoZH9vNl?$j%ATtWK4Jx~t9Coqy)VjlwAhW4i5DUPD78fUKf)rW!fa7tqYZASk}@$1P3{(;P8XntTIrUZ>{TRv<6Gz$z#aIsfYrG)e!seJn_=ip{K2sbR>y'
    '19bZTQyNoMS7hnL&!Bv`eI36GBICfxX2D7{yTSwLS{JW!Yman)8uX}jO_m5#mAG5_B?OGv=_hG8mCtItl00CTZbxtlJ_3rOU;ZWEa^+dTfTt|Zgg#wChc-NF'
    '`RhN&Uc@Mj0YLWk-WIG~X$I@y0{8eI<%-#P{d!SpFn>kma@;63C6CH&uO*D18R>2e+y5WZ*yVTcM!j%=#xy-`2^hU1Iw}I$+bP)c6gQ^<NK+BG%hzB($1Ges'
    'Ore@|nw%coH6;iIcLJ>4Fq&3w`E9}(qqj*twd8Q8=M|1*I^U-N;CuMF6cWX*SIL&z`Wkut9NvOIq>#5ae&0(eiCEk_y$CKY_8uA3%dq?F@)Z?0Y_rhpuXks{'
    '2g7Pk>kMz|9w#!d%F>C+cW`*UW|XgaMbZZa?)j!NNZuXFHyL5heSJ{wOCdf)W*R}3pDmevixb%B{}_a)l>QY)+f5LY(QPEHv=nPa3ya)DT%0WIC7)Y7-nAK7'
    '>2ALfO2#PTnXrdZ-jTjaL+KLz(M$$G#YPEL;}&NF<O-kyj3c?^TY;@m!1b|rc$Ye&GXcWg<BFVu*>JSVfQU_f^nAT@VpT>}6^7xE(#?YkA#F)mmdYy~`6to='
    '?xENoCKQtw^Fwa&vK80_`g~5i?>yZI@wHZzJWo23gXfPhB&<aQf=zM-P!X?MRIrq!nIcyEEvZ*?8!wY;W{vj%owu@EOB13p0N7aP$*X`4VqHS27h~MFjtt~L'
    '%S-eQ(Q!UKY>s>X0)9v=JjW?xrvU<(OmF*LJ58?Pr^g+Ej*&<RA`Sk;YmpO+O#Mv9A|!(@)XZo39@AU}Z<<+`f8f$Q%{T<_9qjL8uxN|?wADozYMzOuJocK1'
    'sz2TURNy2Tp9aNcnv7&H-<02J>2)wtCs?0&=Dv|yid;W)you;J3}_dJ9Eiv!4PgcWFQ@d;9f*<s|LiQo#ojE4VIfE)w<w#f>{Fj6T|lq2qK!tGF&uuCy`*)6'
    '7~8KKDyIB~o=A<oWa+NVzewPW8QRZH29*?|+HXwB2v)SE#{$O6EaQ`Mif4p-^6<7w_>s<ihv+slD7JteXnv*&v%9+7D~ODrv|XZ+<=&1sLJ|dWT#OaByA~n$'
    '`SkWE{W+_R$d-Od<@#J*9F}V=HAMHm9oY`v|7tx?WM4i#$pO;Zrl9DnN;&LRs4avGO4d;09$LDR<*~A=Q?gIpev4j<{!+UFSLmI$h&FD8Y;J2LXzLjaZ@{a6'
    '91y0{sC?lADgmRGmB)e5nq+D^Wcks~&*Km7v3&fv!<;7no77~8X-U>{A9TZHb~>R+vkvSkKsq$$o!-U_`qG}2i&Bc}P){IOp1hDhuGWvQ+f2$N&D*DHl8Hxn'
    'Z9ziK^3Rct{?G_ISuEO;K-`inXb^>BrE=l||K^yiG0c>D=aiG0?;c9+-!LP4czSVPp`OeEl!14|p|Ona@331!YQxMk3Qm15;3G)EX46(11<hu0%nM4jnC?D&'
    'svdoB8AqXaQs;J*(i+?+elB@;*ax{5#8Od~EVsL)-`<39z56c+xyq_HCE;Ho>8+pZeL>j7sl{SoCCmtGlw*xC4jqiXvzB7eY@0d%TMr$Y;^abBL0G-?cIf6*'
    'E7Rp|${$K0#Em2At4#&Q!k7gkfHb3?TY`_Qbk{qKtukLJB75=dg3V9`nVw+<z71%c-VlrF8(<^+ZgVCh&*Cp4G3P=i;SO_L7wDa9$PnJ%EllipP?Th|?B)`2'
    '>JMpffvm1ss^E}v+s4bx?0dzNDd^6_#b{t}@XE)jKiI3-_smy$<@pgesw|mS8~;OR!D?&BOpuet3cI3>C<k$DG(4L=3rFU#g?MC!hXq8hn^99?eCXW<SbXDI'
    'dus~$ugib*7f*W-xy^3qjqq*pKI;AAjnhgSi3!WAR7X~35_q^xmjT%WK{u65O`ESptk{8{9?D{wfOnIHU16-0s(i;ws+cEAtdcW{)+S0|R9gXY6AE4F-EWS&'
    'ZbQr$H4sp?U$=J%m1&j|xlp=S#5~A87I^h5BRh+z0o&RKwkLZ)hP6k@A78aKCPuq=(VSbC8a25~>-&(qPs5RYrjHM&C{!X^WRRcg6!eH3h2ROM%gmn_aBa;u'
    'B`bpTOM;TTgW-j%Mhng*xxu9d7?S9LF8+2D@L<>@$29jwb^&`Cmem8P7yz9#zmP50n*tA75a6@Kc?xEF#};a-Sb@NQ67eZc0YG9wF)(gA`cHx$u-OQmW%VE_'
    '`lqdA;1}FkTJhdWQLzpOQ<XSE!0!a110jj;F&K(aztv|xk|Ii421~}=I<@D)#!m&sV;;l561>JL_Pl&CS@mQSS@`R&7QyD)(3p35@Bf*BIi@a939aqZzyh0J'
    's5pPK0x-m(%BFxhy$rR(plZ%D*pByXRe|2Ju8H9B;cD}!d(2^T&_ynYH$+)yV^CBuI7yy!JB%YsFb=+;Z#ySAgX8xCto5!5kX}+s6?PKF|LSpxheg^pcnYz-'
    'Gp+OPB#usi1>=~2P_Ewgv%2+^(T|5Og3tg-YijPF#KxGs>kcx@I3aLB7dGd!TYc3tjGCY0>!+Sq=akLqcF(i#y|MBg`3bI;6DzF0HTb2IW)ihI4Hl_U;8IY2'
    '%2>K<)x7+jEO^XzM@g^!vOgI&=)UiVXJf}lb!jQc0MuSscJ=3UV+@3=i#zKUpdyiZLnE60CrQ!kd_en*ETBz7Ta9A(+jOK)CUQSWB)6Q|8WJ97-+M4lwmd5%'
    'e*@beJ|hyFt>0FK>hO^D4qLX3bpY5A%Y9iC?61M&Nh*gRc5@JW68tS{$l07Vl+}v`jd#{xv_h0EqNeqB6-WRTJsNfw&^LlOiD%n=Q98<(sjGO;4xMKqZ8WRN'
    'eL6^$wOB*i6l50-nThY$wJGqx=;bcLY3F>KmS1w-Ov;oS`ib-dpyCO68A(vf3_@H&#)SneENA27vxG%Wnai~{zZ`F`l0Mi=%bI!QwIFLdrrYr_Qig>>7{YO+'
    '$YG5UdC{F?H+Ef2l28-y{+~XjOU&}?-5O>z4|3U))&E{=r%EY5al}xTO?aV^-$=g#h-(T(zG*A4!LTnjCIzqEWP)R|=XLyyC^-0D%fQ0yotXh&9#~XkKw5Fo'
    'V1gytZ#j)09oSH=WO{(9?&Vz2I{b!SLRWMOYbz!~N&-9vvzw<O8FE3+UKCq(uH4SQv7ocnEd!9oC%3dVT0w5>wJ3g>&jgjVgfu1wLqFvF6Ssk7s|Cw=&eS7)'
    '<kU(RT)WudiAvXsuPDXoI2IU4RjJYoYIBu$_4hlex5FoiHbMwkGKcc~R#OIGa&iR~XODdK`P;l@Lq)x^t5-};;5*g#(@L_t^QPrb)&sE%Fw2LRfi~?7$?|Un'
    'e>M|GiW|675N>AV5vzJ)QZAmV^ViwT5ndlo4N3Kh9dBZ(l=yBCd-bD<AmFA}drZ=4B!a`s{LUy>(Xm#LOL+yH>jpCj7^v1u=*m9%J+u_EE5fW9*Y3$Ngl@s!'
    '>}J3~3*l=fFZO$|zFI(gc^Ii9Mp!v3(6q5hY4!ID!GQ=8#R0yX`NXU8AB90fC*`C&sTt4R>epDmV3hWZ_X9$8SRLRzHVYx6o7g8Ba6w{aTCeP@uG9vYVJOCc'
    'B%8A)&zy3OxO8u@UU2IuO0KVh4Jah467dG%2|l=A<Tyv(?UDRQe&p*|d(8-yE-(Nn^l9ejWUc9w4e#m0RL0y|l5W{PXbEyC<3pPlr@DFzI(%q}ZQc**e4hp_'
    'j6}(t%hMN|l+(WJ4R*(oQb#JnUwzz8-<5zUEK^Tz?JJVqJjFg38lW+^3v$ozl^TcP%i+M`a~W2&l(P!?<s)3n=5&$vxA&U+?n?e0+`D;3*@yv5k8xO`lM~~r'
    'U6?InFVO$UtU&s$*d<W8rFF~D4DV*}p&uxfW~;OGFtT4k^LQccIF~-<=z+BE7-1H=R8zppvYl4;gf$-&e8-<n5GJ^D-}$IrA(8{I`?q|9jMMKO2P|~=E3OE)'
    'E~f5)6Z!=3e{O!4KF-gfOqSC7{Up+%$d{C|f9L3&o@AD8b0g;A=XbqD$@M4=%0*qZMVM>JUJvp_sc$W+j(nBFd2ek|4Gz22)5oEbht&CBT-mAwB3Is+(4D<B'
    '0(P~DPGQggb-s-Zcf@*FUajU*LlfK)R7KWpTAh^qnRt2E=szuf;9((H*YAV_NYmIRkgjIi?DwR!%SDkFkm2mnC8MsFys?}yH09YH`6NhPB57eADu>FgLZvby'
    '524N&lFk;gR<{tS!Gp@mD9}vS$mv^;GxH+uG<%iiT-;uOt<{ziGmxXXMp~<F9Ke?~>B(riAT3M#8`ctcZ&Nicmx$hVO(Q_!;Ukm2qS$lRPRvv(&b*`%E=YD_'
    '_Te?2QQS$dkavo10RjqwmxOP(fHlYOU@HZa^u3C-0aR0gj05v~y6Z)SnkCm|rvK<gE0%P!Ye^R0v^$K>>pb_eZ$gPIs!_w{HKNCFFw<-%00#iXkLF4bVUYhy'
    'F3T+C33Ozy(k*?=tWL?1832OSPxFOZ!vM;AzKmwQtVLWucs2{v#8OZ>f=OGc1q6LNZvGvNQEMn8Wv1f)pA%Bz4v1;YGL>IEpSb!A8OOJuoH>_02>oY?upquW'
    'eg^!oPu5$(aldfYXgIr6joL;fQDcZ`O{)Kn`Mazt7y<0F7ta<G09*0>T^m2*GKx3Hw^(fM42r6MEDZ@cG{k^JN`FN~19*<uLw6JFf;vK>Wq9A);{)~EuYFN^'
    '+UCNvth+xsWsl02#qYZTf4H1pMLIDD{}8f>ARR#&X@KLUFTNV6BBO<0<F`r1D$sR0_%Mr>n;<zhy$`}G7P4`et#1_Si9}hcE=yNYS(|;O&*=_LrC@<XJnCM@'
    'Lqp(xWMsy~HsIX6S`Uif%n66{7q>AuHL)F_iX=48$@C!@`|HNXBUm$3WOuv?zvA;G!YKgZcTy1R6rLC?>%c4ElQk4(Z`@78GCsF@=1Q)qWqUcGFq1$!^oV-2'
    'SxtI9+5OC0&@z?>127VS^SJB&ug7jZE=vc~(gkBwefKIJ{=xvA(~U$B0j57%Y3r!O%RBajNzb4TFbSWx=OO$n68ysl=J&4JJMXFe0rc$<yMveGONzjC3#fY!'
    'Em2|+Nei&(g}WiK^nsO7QkDv8R=~|01{(6O^@r3m0`bp$Z$+LV9b$j**-C|#LjHrlBuzibWCW~Bc%$E?7@NucgSip>y)VBM!b9~A1S>{J0p+LXv+f4N9vd_7'
    'NF13KaDy-CV9u7tLKb`>(7gABsZ7Jes|&vh1-69fx+~?C2NbX&vz`%sQA$S=f?S)U5sYyB9cTYTuSsoRy3J68D-+PPoB+1oN6<?G5{~g5x0l~4j<NE()puM|'
    '9?o5L<ik;uGx7{yW-jacmy;g31XlaiyEfGkv?km3fENfTI@BFPFt2^}p~zuC#d%o^#^WP=ER<WlA}Wtblk)8F&z>7Uo@Zt);I1!?I3d(Lh|&nTY(IptP2W_5'
    '94zNH_xMs=t>KYi!r7Xiqm=rvRSgI1nOTZvBvhB?R;XiR-uJ)TV8;;W7kj@I>{&vE<<mltN#m%*)?SnnWo4XAx89+%>%|Da76%LD3Y~QoHR~UXsMQ8f1tU#t'
    'PNf~oMxJ}Oit7uqeuXseeC_cxv0GT}^{wcOM7yF(PNlydQ#=<be(}0t4K)&1K}0gm2?xt2j<2IrTcnYmy65l(p|1ylOBG+^PZ5;@wX7}ydxqVmK#S3y%=mNk'
    '3bVV@T<#YEFxaV4y}x;hFY{~trP<fj>B_IRPm<pJ0lF)Mvr#IGf;x^H_O?(B(<AHFaLEEP3*;D4byy;v!B63EP1qfTQFoOnKqpu|0)?6Ake6xc*Rd}a&m13v'
    'sbB+&`!~ga)Z@Zr=p4;J?LYkwLFc2&TR;@ms#M}MmD+XrZWbpX&lg)l+vtm$f4Tir0{s)QCHgr3|C%jCrn=Ffc)>*4Ax$K@lAuU{hNvi&+z<TyS<71peZr4$'
    'Y=8J^qS^f|J-!sTChKb`<&-!oAf@t)5<t^ib(W)(-ph1WM!z<D7Mqc^haa_4Kf{CLau8I~Jd0ghv+vN&C#@cj4?WiBKl`M=pct2pra#^egq{b&^J^?Vua2`m'
    'xOIVYQq|)`UkjKuT|PgaWLhoN%9BFqwlT(M315>5vy(gQ^&f*kY|U}X3QhJ+{;xyR4Rc}sjc)y$*yfo_1o|^2q!Z9S925AQ(Qo=W&Eej>&x>0LUE}WMH>8aX'
    'v>4Q_t5M^XP5h8$xcZAv$tn9zoN*<7w8K*==ZC__E`ohSR##QSrVrz7>*Dde^gXQPR{H<zItPQf_|Qpfj!d6S6_*X+5^;*YNvf~&Wm`MPJpPx{o*g-!ttL)H'
    'jiC78{3JZ~>f6o!A#l#f+}IVc*&Ko%cyW|r)^E^1N6AB_(k*TMeynoWK+<b};*s(~r-dK{ROcl&>(KC3jd=Pun1IEoLnfdfnc(C~tT#Cc@I1sp1T2)Cghd;X'
    'Nglxo0ba>7IOvIRDR_>5PY}M~3pRwr+kJ2b<43Os9K1G!e}86@(+s*dM_3-IY)DIthB~JWYILjuY23mngv#)RaZ4qDLPtmpPy9K1aK5wqU@9aLc1CNGO|Z4-'
    '2Tj=T9|@Qz-}fJWNelcf;PIC(mw;|!$+3Y{CM$u;dB9tYG`2F_Gq_mgnMw7b)+KUv_!mImy7h63-cF{;+(QKETb>Q$(LiX9YbG$ARC&$zU1)#XB{!;0ovFR_'
    'L@22@UKD|u9y~z}`1qa1qg21n*?P1O#_*+n^E*;gIASf2P#?evYB!fBr%2=Ko5Q6C9Vl%&S5wHXXarqyUqEgAia}OGE;U*GaS?<^3I-r4$6E{x$y<MlOj3f_'
    'SE(#TkIb%rG(cN<@{ZRxHwA-HL<R48v)c&6L)hv1zodjKr=w4C5LTs?2AYXilLl+@e9~c^mRW^9@owtOauyUE(QQ*Li$%7DRyF^Q5@6kl$=^JWUDzgLqv>dW'
    'YGkgv&HFeJFcPQ<{hYtoecMvlj-!Z)ZtT&&%kT=_LF+ECHn)|=$%?Jf!_l1QoXCx!=SSy@_6Pkdj5df|#hepl6;mx&8Nli6!U=gQ>GiB%4oMVei5}LXx&lk&'
    'OLbe(YKvnMkBTs>dEq*!fK%B5;hCI@!5TExQX3LAB!S%XRgfiV9qQ{($7=SxGzv!<D&fg%mRj*--YMIS1yDcn(sqtfh+vX{zzrM;9Qa_|-9Oapu|zA*Nym(-'
    'Lq^G%obxjIzpJE%O*{B;3~dnQWV6JwgHt8Jq@>y5p`e??51g>3l!w-Wwj^TQL+2ATkcGC!O7&=|xgi1Qp9@j~(LcuEe^mki&0Ta?Ue8^snL%8+ftD4nxHU4`'
    'cozRE%E_ImkXK<fPDX*4b8Ry;*InO~t$u+FlP@gMG?v%239>f@FCzmlM?z~QTM8A28dEB=X17BijDdNZcNfbK`V_W-U@-fLMZI;r&1>Z{m!iE)wol_o+UZm^'
    'w&pXAd8EsTqO>=dm*e@r<xl9<G9Ti7^59)qL*SBV|EXgzU%xA`5?s7gHD1=K7})!{5N5`irg@hzmbm)gIB<v|$t>MT{|>OYRJph}+6Uv<K^<n5hKkJP>bI2I'
    '_MgbR<W@lPCzc?Rp%Z%PC@GPxzH9AJ!cABIj9a|ZCA0-->D2yC;_u1!@d7TN7oxi7xu56ME67S4qD#{mDo)lrtSK&Hd{{WG9lIAO-xn#S;3<a-v?Z){kh!9>'
    'RXbnS8UjX=G(W5b%Ns?v5Y9({T(-(79zBvGe@9og$Pktn+5;4EoL6FM)+0oIA*v$gvrxj@-*t`nBL$B=^M4KK7IlhIn-7F$)~hWvk~z;6?_4w%G0U{&1%a@H'
    'G@Wr0IvPveKG7C~I^F0k(EnLWvQZ|evx6(h#%qRqxSM8gw$X^xHNxvZQU?b@0G<ZRl8#KQ-*7KM*n$Y|(KjgJ(<syGzvoMpdlR&n707xC3{zoM)mLsf=lB#b'
    '671=G%*&acO@6}>=(gQsEhOz+Az?8SnNWE<Lt4OR!&erY<Oy{8^cw@bkpy?(<(EeoDKKWkTrRSzmkc|OJ{zM=e)>p&UbzvPBk6Rt)X6{EB-}fIM`aPbUAG&5'
    'D3fyA(d9o0$yHUJdSW@s(oJ4n<6;BbnBfEwBQIk$WX>tAAMJmWMi3+~GU2d{m405XV3f+JOz*a}{WYinLo3id&yG7a2t2M6&obw_Cq%56T<yf610xOY<hD@~'
    '%WrON6t&%<tcGvMeJE%LohZ?`s%l#vtCF;}P1)PcWL>1;$a#rV)G607C3os1HVlHLk{b`eK>M#|8sY%5{jYgm-0|O2_)>{yIHghVmtRu<<&=r}7El#k0{-|j'
    'lPoxPSr66}VtoZi9rmi5hub(qPp=YIW<6mjA(llccye^$#CT+j$r?zx)^yvChr_0T@<}4117g$PID>6H-*>lb#i<#g3|;wIQp<dler5TOq{!2J!<@ZRibP{}'
    '<rX_Cxu?4=P1)_np_fwOar_8&Lx1G*hsM}1Knq-vn19(Q3`+<lpQ2I2m@NB6Y*S*}s&6)i-w+}!JS%V$A-dlX?8t}-fCp$Tly+QT&GP%TG3PUz!Ql%zY>X~q'
    'xiJ%hc&tBxy|0H0qw~32jtArrbICV5_ERF~YfIN`0|D=Mel#}gLaHzNu+aiFhE`aVG{db;BiV3cpJlY=AN>@RcR-ak9RumR1p1qJ7rQ0}k69iX;R&f_y;G|J'
    'D&zDD-Fw%8_s*BC1yANyNPD46HNucWIitv*9|Z@b`nvX-V!iB{c3(nG^VNk!Rm1)W5Aam!-O}%@jfwiP7RWYX?Kj_pQe`}wIEuC^re3iWa2JIhM92%XkZ)7n'
    'l@9KQnaxl?)!n({G#(mp*qd_%G1o$P;StM4z}<sg{R3)?2vzeI7DH|l1r06f(XnV9EL#hW&gn~RSzy~Liy0mp%aF~ddm8P_Q;Zg06>SX)E(qlR7iU178l)EI'
    '4+B0(R!`%V1A$XZ54~4FiX<o+W+a4+y^QM(@m={gK&hwM=Oc&KB$><eu@qr^!iMoL2m@YQis9r9)WRW=S?J2FWEA-Rf7$4-b`<gXw|JIA*D27P4lE(%mnu7o'
    '>e<ahaS1Rj1^!1}sp%a8!V$#>Uz(tgOj5<kF8)%wi<~CSJXKw{kcT1s#rf4_I~37iK*%i=Y>98}O(*Tefb4xizS&HN^}D=Q5~Wu2YN4Er-po5&R;%C=eMEl('
    '_We=DF>Dfbm{Jxush$-jRZ8^2+5=FNRiWaIreoG6%jRuUc4CYL(_#svMFQ3`h|B23tTajA%8nibG3A3D7ucjTVs^iMOwI-KqeeT*cPs>n)Ht+$I4+u+4a`z8'
    'e9o7uuy9cOccvm3tG6Fp(nSHu>YG8EgHQiY<yTT!kK+JjEIwIQ=-|XEoboOIYz^vZ@u(Q<Jo7eg7R5wy74(sbS7LGAL-BjQ#qy$#J&q^4u^%CSw?~mm!~~-q'
    '_>qt#)S`@RttFfU=LHis8=LscCQ0Vyi`|(bfgPM%JZBX9i{5}Io^da)PNyi39q3V{MLiX5G-)5wz%RY!9nNG_6#pBqZyipsGFC<x>Ql%L=1d@~AWKM^IG5fc'
    'UjzhB?8&24vKO6L?dMOL@l>KDLS;P}$|438;e+Cm`5rG*{q410XiRm2kO>M1K(8;P)t>>5Aeq5nfZ@rZJYhkC2jb)McT5(O6>@?l))naC34}pH;41aB?*JNj'
    'TZxCsLk#slKAjqyKQ6(-=>viR5Y$P0%!-IK59&W<h+^Qs(KCK#@X%snOSNbcRN6~sKpI7iMKv3Qf&CK4P2-8UTxU`YUT?K*-M;MVBz4Dh_$^tZ8=91L)4hlM'
    'VBGsfLNsD|@Sq`oQ-u!C^|T{qF6;1|lXUBA)CIpGsb@G+wIc;9%!s<S&KzbHr<Bbks{$9&+6~clFBfn8T5Ai79hJ5=wcd|(V^G4BIr!(TIpA1XsA4+Y)rXr@'
    'uxr?yZpJH-Gp>IV=^Hz*rS66z=84)Bj-pNsF$4xI8fwPF@*7`emqw=A%o;c}XBiU+64=vhLxqdUF;YGY%kKUBwQMrW857!cS5n#L9t?@77FCwzx=u&ECxcIK'
    'dFMj$ryc@CJW4lHj}R2+%7>5s<-l_~Lbia9s8%TnRxq7;Z%pvARiLg&d=4v#bxUmDw;&-=(C!~mqbcx6rN9~j>&w{oHrT`5=6k8B$kVc_1H3n~+mtx1n5=|-'
    '?U`>%Nx)VpGrK`X<b;kpAD=*gMLbpd=^{Vh{$l@o@N88Hl(|~cHo3xlI;Br+dDwQ=Z=fjYrES5x3(TON47ANB<&h#8yvP0y(DY{QLLON=t-X)YGsg|}P7><~'
    '-vfF_H|avigv`1X_H8**6wQ}K8X<VFU$gVhx_z&+a->!DJNOo4o68|%{fp^!tL0Q5bKn-Ey%}wn9bSB#w>uVcz!z1z^muR}2p&Kp&lfS4yGz%F0;(7l+-4HV'
    'hnSwfL>h7au{Oa=J#%5wjp*d(>BZ+ewj0KP3%%eN^8a+FJ!#dq<#Ua^-8I1Mfo?qZ(ZRzLe?C$pGY7lyLS+s6Vyl<@j<UJ8jHoqwPNv9}Nd~-$htgKvm(uF~'
    '8O~0ZNx#Z1qdpyMkK>qBOx(RmNmBWVjF`reV(DvB=Kn1Fh}%Qics<OqFpYdqZN-pNEWWzA!j#8m-Kq+lcB1omMzCz+MnNjY^K`hCG4LwPlZ9*j>EC+E8_nYA'
    'Vjooz&`QGx-V~f01*1t6FDkQABUZA&rU6Dh6+2NtO94z1_~m#Medck4&Cirin}54UK5MN$T5XqnKlq2OfEFg%_N6qq+D*V7)hxdhB(Qx5*i@&=x|kt3X74P8'
    'KRw5~@#G$|Ev?^1cj(%ZWc4-sSQ;;uSQ66nZjO|w16)PhY2)hN^VI4$qa=d68~>9ite9TM-l-f(vD&%{kr^1&Z3KI`$UREgm*n1nJ-r3Qv%T8#o{+lqIafN3'
    '5+)dX^QV9*L^Bs(XM~We1XtY20Od+l;4Aa$(XBOd_q2)AsHGQ@Xz|Vc!jN15HafQ{1oq%q0AS~WSQBY(-)s=sxJsa5(pCH*{HCjrk#iY6c?q}ryF)pJ>d9z('
    'jrx2wj+n;%vRF2^U~?{fKiZ+A*E&U_>*&iZh{uH2E)i@fukaaZ>~lwxM)X2SI^pkUK(V<~HGW%M5fUgZbG5d2mJAb~YZ<7Nrfk%#=+lMLup!jF1TRSZP&6b0'
    ')f|#}IMvK`+VoI<S(5{%dW|Dz^k(J*H`h$VcMWXV7M^DyVK5(#d}Z}H2rk>9C3&R(U}KUl6b{!c=|f5VJV9h!Ir*l8$#`Y~i}fER8f^dl-e)?tP}`QbT=RYP'
    'caSBiW-$p_yw#kYu#cqV5OB`_vFkvnmSEiO8D65H7qRt&Q>>wLsvFgN)uI#kIt+tSMsBmJKO&jCAF&l-to6X_clg0`Ecq-wRutv085%Q=Kxv)=aw!4Y2~@#b'
    'Zyl?jtg)OW5vV7aniF2d#Hl_QtSVyi0&Pd^w-=Up<H5l2zvfSwSs5D%(9)m-Tu3QQU1W58NJ#B*>ofqlBf@PgPvtdJw9=d#IivwNR6>C&Ps^NYhXPtOhV9cZ'
    'uY1gXrJCq>g0zJxv&ofyB@RhI^`hNjWgCU{g?L#6pQSFw(^_k92KY{>tyoAEjnpKii&4^$)bJkUcGueZ@prbd19U*Lq*JhTVR_tzi9GdRBQlb{`P(AO_MYhq'
    '0ObesAvT#$Zn(Sd*L#|tY00#dJoHZfJhW({MNXC}NXe|jGjqaLeFD_f+o%A!5FfIiMFpmS4i@vR#;6kokirm;e!Q-*4Ek_FGSuHu1~<x$!%Z0wvDFQ==@@vv'
    '(0Qf?Z}?UaiPb4Ok}$)vX2JAA>cX4omO#iYKo<hS)F8mG-Y@6XxsvZGr-~G_dK9AES}xS=%{a_iKLH_uIaE4XNE^tQ+Ykg5;iY`r*(lfUSB@uT^=z69-e|wz'
    'C4}|F%?tS;mDbIA^e#cdKlQx$=X!cbgz(<RrypL@eybI=Pd=#h1<+5*pC~l}bTE#}PkS=EYqcSIRA<g3FCx8-?<nHhC-+gX6h`8di1W(Be^+{#=#ondv9H7o'
    'Sg6j2M}_@U4bjcby96Am)5GuO|8l0^8!4J}#BG}kTZ{o;4?`B7N*?L`r|*E^lmg1?$SYU$X6FGuR$nt9Yxy^yU||!7{%$yZ3nsdtrC9~YYz|7);=ozu*1wg}'
    'VBkG}MVaqIu<@Yr*QAQM*Ufija!&Y?Ovr@qiiSJX+r^%5l;exhY@ISdrDHfb;;S^C_H+)?T4`&G2LOUvhJRnXDtWY}@MUvf)ip3X78ZxX3zWkkCD3!~iI{Sd'
    'G!iR1hU8+Gr}S54#|zY%8JTTHlYwhL49zk~IlFz~7|OUeqwGK0SjC5~4v_92MY8I4^IeoVhL^0-Lm)RGG_<ICu2n6KRW6CjZmwW&)hnf(DXjEr$0tCUYFc3N'
    'MB`1wz6c`&Metrlg%TTVU+j@zZmaAK)oZTtb<+9$GNI?qf<UZcu*!coP#KgZaEzuhfaA@sOsIWEnc#6^7c##l^QFNDS@LHS{3tqgB3cL!f7ep^pc=nX4VuHa'
    'UFV+wKx@Q4W>lPz6%lAZAJliIb3k9|wMSYkapAN+cUutP8e9WGX^*u1kypqRimV62Um+qHI2m3NnslF!$H9&moPmYEmNqr}FQLCP0BoU#GA>;l)bq1Z+Jkt2'
    'T0w16HdYfn5$93K6|q)oC*uPx2C68$`H7&5N}$JKG)n>hX!X+RLA)CFuD(wcn#WZG$c^pV;Baf3{@y!>YBx^r2Aggwk+(01bB`1?kaaUq>4!q4mV}k0y!G0+'
    'U{?(Jb75=*zZ(s`!rKZC$m?^=X%3S9a<Pcw5K|B5oGNmf+ZSSMY$fLZtJBycX+Z(@Rq)5GE<BEm+H$dMAq4HUv1l5=;)($|bmcLS3ay~%I=Ha2g`&txd+%Pe'
    'Uv>w_$xx1KG)W`!zj&3u{dw3siCJ;`Bt`7FRLBz-=l|azx*cCH2m^&j3L7)v0lDVt9ZJc$z6vI()ckO{8(eSZQCfx>k1zbR_ssE=%w;8qRQ_?{cSH@l^07Y+'
    'S>O^0LNeGdKh0(l0@ns4*7UsB$BXTYZ$x~98m%9yJ-Cv$F!opv2?A-Wup4nw92hSRR^GB4r+*CEcaQwzfD%mUTH9km{E$R;NrQUtZO5EbOz_>BJXYq$hN?GW'
    '=VZS6Hje1vk#$=u8Ri4ktb1k)ixnt-y44^T#?ubqrN`pi|00OB$O8rb*0?o4tl&%26A9u#5q#R7I&b8koM~-D{Z)II7^fF1&_W595bIst<mlaA>GXz<FF3zk'
    'jA`S!5H_8=^NGR|_f!CWR5*~#6QaFw0VVOZ-HXmq&2TM}%*l!c%=Oc5C4?uz2G1l<E8-!*O6we|P|v{s?LORdF3nmlkcL4E78WYbPoPi5BuE}_kaFBOKnhdo'
    'f+))#eE|(I0Au4tz0+4r-C&$=tM5xm={8ES+$qn8U9c2dKEH%PI;_wn9&=WE(r|~<%FI5)F*&7w*<mc^&8RjtX0sLctnU_r9qbb<kBqR0Owc&+Wzj%THoT38'
    'N9-&R5?Pwa^-EVklOa+On#LdP0puOrTR|4!_Vy`I<7=nJcfxCuO(ZAG7(!A`<K;r?_N>3x{jWyA#}lKCsrjqmPfy$!$c5FQy&VD^&6zkwFoK87ELF%pg*b-a'
    'YV)Lm2dDsr@);#ZH*xe(=Op)wB}R%(&bLSnA3y-bs<V&~z8YH?6BU{NY)chi3DWX_apQn4pi=d}c0+dF^X_fkHU93N8KHd|7EMv28p|;qrcl7G{4cV5qLd$s'
    'pI!&+(e}`?#jlvtZ{4kKZJ68H6&|q$q}yF-$F~R|4ELjQ^qIA1Ak;&k89Ho&A8f%AZ#<A4>m|^3Tm9GI_?t48O3VrX7E^1S@H_l+AUxatY#-wCQHSJWYj$-%'
    'aB5A>*bzD7A{b&^i$L2IF`34-d2){pKiCrE-y-G>kbhG_M_Mz{#bF}`;-6U_g+N*RUU7||AEEq*i(@l<N6$YMO6$54A_)bZPlF#@ZI>9-g*0{h&a-OX5`^~H'
    'ks$^jjer#-`6-3v98(XHgk<_=F}{`H`wdzIw+y)xOs+$*S_WXaGlRhkcoU>blzZIi;VGYt{0tDkc1^DfUS>x7^|a=u8LV%(2^lluRLppaWB0pFExn0I!K0f8'
    '0s5JvtH(mR$)Jid^<GMwA|oLfO~C&}pPYva(U=23E{zE`c3p$8rwTRITiM^^PB!l&;2y)UtVR^@wfrCkv~?tWT=Np=nWwY73XESlT}r!w<wbc?<D<4CBi5%a'
    '*@APja|~!%HCHoEVhrawO2J^Xcy<ht3OqYTqx_-Z(XaEkS8WpXCFPEP_+gAZHv8{&=9z#XdG#l5^+>2=gAO>11>)On$TitJ>e9HRHvaspnIkX(>$tUjizN=!'
    'hbF^0b&0EAp+Rw|2U8hl5d=&Br(vjMxGbYrTw8jgIQN0P9ZuB1xJ+LG@Lmfw|3+AaY+<B#Nr?veFwTrD#aLnu)v>r*!e*EEq-hi_OauW)U~)gnNvBzWn#?&_'
    'RG+S7#}GdxcD%%{h)<6!kT45cD0vOs7mo<vvCf%6^yDWwl~3g9dDbGSNV_kTYJG!WwY%Th%!Btli`^&*HS&Nt%Li7s+GSI+2Bd?pi_in%5Ol%hSbgY?Q1N(W'
    'NW*@7ie2<2ORtA<-H9^LWBAS^{1|*eQC*U>T|MpEkw|It--5hmmxHRZW?||)A{^kp0jdpa`T-Rk-W!amK1VKi>!^`!(_VFjhFO0Ls(&tpqaiGh4Bg+`VJTH_'
    'sGJM7W7vg)VN($Cdh`+AWnM*w3S3|Q0xx8$!Kai__w-i&NVCg`-b?_^l$jsSCk)i8*iTswL@us<08;z^P>G+_=K=LPgT$lJAv<dM7C%WU910t#_3Blo4_al1'
    'E+%qX!}<IK;Or;;s5-$anx&9d-$uJ19>QMXmui%e>=aRjCZbqk&(S`@>dYAI0%rSkV;K;^vfe49r&GYCfXpdoB^b7Vu*Sk#;mNLW_b{v~tK&A^BCc|Ud{r4m'
    'M)b!L>5cR@R$^J%uuGhRi2<a5!5fS!1JMyjPvBZPy%Y{Mjth5$7;W8u>g1EyDC_C$Nd6ZFztvlxSMhOhs{;h(FRr9I>v~*7cZ!t8Xm^TQhEHC@m}YwMlJzXc'
    ';J11WRA!W>dppJSElA^=Bm`2|&Auuh8s`I19I4Ms&uLckFHv?%qkSoU6yj~!Aqqp`A=G{&Sio`xURP?-&49n>Kz14k?Up!h#dZ+_pdXfw&0fOOEix81<ub<C'
    'aADeP`%8$y@N8r%UU@<BK@f8-t*{+qSlAqmK?!ZGSJ9o{uPfM?^)dYK&|NJ2$-MiptvWg)ABP9&2&5TbZg6!bXd&L?H^(|(Pum^&A`wz8DbH@UpF`e#?qb-X'
    '<)rhwJoWY+BxQB2p7INJlHsp&7VF<zC_f62wV(0mkk~Wq&g1?AuF8()^nguWSM{VsK=N|&1pc|uVL~s9$_DU;pWHqu4s31&&*o9qIY-(*z-&$hOFuM*2I~@p'
    'Jo&wq)(IC<$uSO~T^pSQ5CnO6et3FJbaf?_;_;<fqd!<E!;>H%q)Uea6PpyZVoIbJvT)r?q3o&uq|{~fRI5`eAt-ICaxv&M=xZ~XW2v-)eLkR1^bj{2dI&s*'
    'ufL~~$h=(u@xqB_@ldqp_~(@pa&Xc$=4t}(#j|UmwIzImNH#~DPke$<YJkW_w|~*L*_(m{z=@f6y|7NED5pg8u?|)jt;jXP?X4vyyEp}^HgX5J`<z&!V?#fU'
    '>S?AI8)?I#^T~t_i3NH9HU)1TJx|^|R53VQ(hzzJWd)TP7$e)o0kLhUzu@n1+Kx?-WWmx%|HBH%`kHve6r5-Ow%@q+2z4>fNhiq#oDO*kO5p_YvEFaIo%~&m'
    'H1f_blksN5!YAt%Zzc-p<I4riQ>w#gr=a1~TyR4R!1>jjCiT36TJS>hv_Z1fy1q%v{UzNK;auMY?Mr)z3n*nMn=9}dsZ^H4>35&J+an}0LM^_xuMrR@KY-6c'
    '30SQ!eTldkdTH<)BxV`XtwrRh5QtvO|0SWamqJ-2C9q=YU+V&0v(#HL(t#}?S4D`|Pgq5zB*+(P%QW2B3qBn@mN#O+kn^mWuj{?8)Ye#Rvk~S;cW^=2y9c~f'
    'c7t-Guq9N+p^S75U<Xq(!4$j^)|7KLZDi`dY*nl~>vbj4p9hG8-RYHr2Lz0AAyQ7LFZ~zK8udEZjS})H0;a)S#tVS=@?h{PU2agMWF3l>5SZp1um5u>A<FZ|'
    '1gh8Xw9imOM`93mxlL|@9Q}5$^7ybry8-S<hp?tE!&fQD+9)=yNWWrg%_xL@7h1A^KfypLjkEh1W|Zxeskg-*SH6fMeXrW_D;ls1iR#<ozZQM36{Q;}%>Y)M'
    'm1{KJU+#_T1MKKX&qm4SmtZm)T-WB$8uNq=tr|aX2|ip>fh$n!)Mig$00<{}y6{ZNC87e{l<PfVjlu@vpYzt}Hc4`yODtKk01fPwn3VzS0U|)2ov9nRR2-R-'
    'p3O=GiChm{87^$wA({T#{~e96x%r?o;gO=Df^%KXvXM$QnbqgqjrfjVX`vBo8~C)(%XMyE<%_ZbMcugsw0>;=Yq55W>#F;&BzEH!T~ob-gDRHaZ|KuFRsAZ$'
    'XyG6G@8F8am)J(QYuJ)q-?uV44hQ&PrXi?ueHK$wW@z4JbiaAksGs1aZ`Pet=Wlh6Br>j5Ag(|vwrR)xMIeHj`r;sG<x<n-G$u4<W>pP5QiGtPS-n@}Z174f'
    '4?~T;uih)Sy8djOY&Z-O`d@3YbS<o?L>7WV6bw;byCrNwe358c!-mkG;5?N5EgkEAv0~`;Y7Y|H#On~iH%B+Uh`_vHx;Ga#B0J)2CfJi8X`3%M)m|tcSwJKv'
    'C2Y-nLMnndy)Kg|muQ`l-Qo%*;adSD_F~X`Mh9WnK;Zi=D;}L3egpU<CP>~DsSjxZ&^9uwyA#_K;{M*1^*dU_{nmWiD=#%ky{*rTj?7}4`hpO#Hpy1dbC$;C'
    'mteE}@3nCT!Tsq9zq6aDW+R;Jy|G`Ewqzi+cA|XMb$`<;qZN9vmyh0*$v^zW<~C93CxD;aA3x%xfGylc@sCSfNR$QmIB*7ppERsxs0eIwVt%w0kx(<@xO=Tb'
    '{tOi1)3Z7sS?~(GSvCh?@*uFV2hT`tNe@nL9=og&i4#pU?UBHU4$Jk8<9O#|7lu38T-u{IJoL?aBm$Zp{&YU3ZlA5b=@jwzPD%Lh!VIC+F-TXni!D=xbg<|>'
    'tB(PTDDgDXy14m%gUbu^gd)TZb21pTUBL$;a0M*3_E1t-(HK<wpXZ=YofV});?-tUcYsMRsZE=D`SkX&r|+s#B&d5CX}wY9$Sj}z4`?Q7B#Fd*^*A_Bw<;=w'
    't~L;@yws3?#NfcH|43fNj^(xFlSx6*SroWd^)y$x5##`3Bp{NuqIm2t&LeYtc6ox4juhQILRc}Kdb9WawbEXf4l`}%%<r}Hz1@G0;fBh(Bnkf3w1cXX_JtyF'
    'hryI3*h2%c@vEpzi{nrEiT%xm&wh}R)>P%H0D{L+@Bsj8ZKTn2uE$@C3$MH{jOTg*PfQP9PZdlrXtz{iN$4$dRllOw@#v+zS~G=W;9j2fN`05gT$^&<NXl9}'
    'J*cP$TWPFYcw|lih6eF=gtI%h$3sY$Nwice)1(X{sc|2|uFa2RGP>3_VQrG~beM@P(1x*PJm0jeT5&$*sGc155aY<DuPJZ+_Bqu8ea2wWFqUUUZIibZU*GMB'
    'Vg&DBzq4@GSgL2o*WX|vzVQWRt5S=Se>0qiMPZcd7nzg*6Sm1_$r=|z1&4Q=pG#9fD{F_q?4lBwTt~ruh^hyH#%bPdZl20)g~IGJ`N$(%4T_|Qa$2r&YBD^3'
    'q^a*v8`dEXmn<YJ4lxywDQ_*4(+C%Y7l04b*y9JP0ogit7t4p;ad6S_Zy!Ss6%$rYZtuMZGl#fP{`bn=VPY_Z9c;}LGkNJ;{2BJ$E(z;D<fKBu;zQg;9b|nO'
    'Kypt%-Y0IUkgLT00<RUz42B>I^ISQR_zuYfnhuz0U2aUaL65-VOS4R>EDE@Bz4b}iw^l71A+_>{tuSK0PW79tYddVD4TiY%)!Yn<^$N8bAVU>8F=DL@4|F~2'
    's$zhHo9yP0rh?G<wWfCZ%}#AS@fOQ&mdZcG^T=J&3(*OJrrv<STu!T!qhu6qX%Xd4GwR;=Q!M+M)#s{kJ?n}C^yks)CkF}@3~IiHU&32%&z&+#fHVb@s!Ilf'
    'nfACyvjim`jxDxcrhvX@#pcSzvcTcW9)8t|Hd%C@OQY`^iYM-~PIRX?F<$)1A<yRJcmb*%+3EW0I<l4Hh&|h)qt%2P-RycE{K4@svZ|9G;VA3P0SsVXyqM-3'
    'Rmm>Q!Bm4*oZy`vkqk{IX_#EBzuA`_&A(l?<59Ae+oi@7TfU;xW6kr7i177<fNQ{yP@u0s^G|9z@k`H@2rK@O!LZmJ;RplpXr7+$f@3f%RRD->tvTuzJV@H^'
    'P?+=&MfW~&gYqzTg{!NZ_*bjTKKG|qNx7#@GR?vivo^Vg*a4qzwVHqGD;lWG8`f2I3<DbaR2LbqGZnpWE#fQ=&x*nNA|k2pVYut!X*Lb9WN9^j%dP+*D*%xH'
    'ufA06m9$BO?(H@h7*biFTn^Z8DQmh<p`tel%Be>A8cLqlA&d{B6(2ZaN}ivk6H4*XK-P&z+q!+|al2t_fmm&7Bc|g5U%Axp&Mn_$xB=puDy5H^y8`$k57F<h'
    'A*e_mZQ~ud$(qlsDuhsQEnb@p;flx$%Et@m2b<!YBAyY>PP-0{31TJof0>_vSI_?61SEK{d$UJLV>gZbEFPhESmh-cZsZf$5?mLXfrcg_CJM5hXEUkE$6s2_'
    'Yj6&;zT4&3u#=)<^H&`2bC5VMdbdf27#PXL5h>AH#~a|ef#Tn(OLIE;B`p?E{cx#i&?LoqU{@aQ@=3VPel56$5*+DyaDcswfgd)^A8xS{t{i((XtSC721wLq'
    '5uyu!%ZXlFT%eO!6lay`;`E2eqoxFE9Ez6k`;R5PyaWNwM|bK22U$9w+E|!%uv*I0o11m(<kx4}g4lI3i_Danl!2cU(I_n_6z}!*y`BM6NCV)`P)-Kx82l>('
    'e`2zH&F?bJ*+m~+C2qc%mF5ydUHARH8o=X5+B9*{JC@q0d7hOoyAbnquie7!GC2oZfZ|GO4|@YIm;s9YA4Fi@nxy!XKH-?u@%xsrcjL6b{i=DHS>-AD=pe2f'
    '-WoQBI$Pf}Ol<`>9>yG{WWod;;~g4aa}_OdRO~g@!ef{!bLE1=pQkd0&zB=Ur~|W&G+8(n4mFqp<xOi$y)+YKTlkj6b5dhDO4`9x+XGB)A>5m<d{-65;%4vH'
    ';qM*i74Cg}$W-p74SaaO-j~mP_1z0{!#){$g=f#ssW3gw=yYNR?BRrqLCu=t9QwgmvW+;9g@#D{+p#Fi2JPP_Fed@bpH4=^%ONsB0B|6l{%a=Wg3?d1EBID5'
    'rO-jY7V<V7T)*8d$mnXfgsAnAI-Q~YhE>=rq%{`y1F6A#EQ~FaMHe2Cfw7K|LPcDy;=Sd)jY!GJp|V@&CwC~3Ym+YT#d^7akRl$<!6OxFXR{Wun_~WNot`od'
    'K)i^Z30mvbzQU;@zdGg-dzFa`VPgR6P*kgB4<+fe0G1@w4Qo;D(wpnckS}*Mmj)(<zoUR7KLV#b7DrU~8o84Bao>4klMrJn{tju?#3P|IH8}sxV5x17_R1Hb'
    ')QasWznh6hU8cTo30^En9<5}EO;`N`G<u8w)<Dg#UGIT7^v*2^xf@6LSE{Z)zTmS10AF;~`AVv^>b!|J^<4#j43t5MG;~XQRGuFoP?H0Qq#uD|9aMX99KYAD'
    'E<ud#+Z9s!KL}rd{W}aI+$U_szQ4yYhVtwoTr$((HZ4+Lw8d%t6n|r<`6K_FoTAgm9(yd-Vd?X1l>Ipda9#xVJv?EQUYn10UQm*^xqO4lV}7A&{s2dz_Fr^-'
    '!HJ{W;6`UmF@!EzNL($jC;Tt`5qZf}L=wfEbTbe<X;$EM9b**!%ia<18%3uiW|Rg%i2^7I3yP3C!woiJS*q^6d)3*<FZqRgeUw7hptkax=Yl?C`#_=fOHS#Q'
    'BF(_R2eSW9x|XutDojzc`zEP{xXL>{+>H27pHWoK%1`#Ut2^27yr+2z`@O^k1D-~v5Ovy_#p%5-cEV?Z_hoJIQkvbeI$?<kW9n<J7`tj>z_gesEdJ-3*0T_U'
    'a{{Y;F||#c97zLsGrZ|V&@7J5zM?!CqhoBTYb=45do2cVKN(=oZ}qjBz{-Vqhu?#U`sa{xYfPg!^KvtAMX2HwVGJx((Ca8)p&Yngw<@!=JpcRDeH_@Cp5jxZ'
    'P36(^Q%UX7F$BfjzecObrXBct$v=d}0P);In^b=m=VSh>eh#YZq<$^<i-Qd?B8#Ylii&`(duEWKgmXN%3+%jxf)RnraJDnL)BpjT76&YsM<=8w0?ai+0VqMX'
    'msV2aLQ@TeW3iZADTqONV~RdYQ7TY_>pJ+s$i8jS%&?`-0lKJfm6hB6NF{`vBR6{@5wSCIOXG+?`mU}EW$54{S!S0|blPTdXYdp@G_=mYr#t^qBBB7go7d$t'
    'bVZr42QWdvp14p3@U&PVP`n?;UJCYx5OkH2B{QCF;wzkvAWQAHej)maJ?fo)_*jsgW`K}!UOu%_c%*8IfEy)ix$WR<c`rqY>B=Lu6C(x8!TG>qde%T(YYset'
    'VV+eP*wj;#PWy^1`;pVY@%LWjw`%=Ig(w&mHo*af0JrYrv7$Kp%bp!Ev4-V0F(ntM6&?PLMn&usU>5B=XmP8WgGZrzY|c10-u@Rpi}W*fucw<lcbwrZS)q_`'
    '-F)AC%MR~}#ER8bM)#3mZD1eAyN4wy6Ypg<b>Qy=aj8bCjYu#tSK9<Gt51Rrajs^VgP4C|Yp8gJ#^VWmi_w|&z4UT0)W4#1&y8U9ts0Gr<r#N8_FQ3K*P}d|'
    'svY?K@+C!T(fCa9JX4v@^h_YqGK>}btwO=LQ<8#M-#Qv4dw19*WwW|B`MO9Y=M<BE?68fJDv&dAsBN2$n2vDQDwoNn=N{+L3cs({gA<Ih8#im4vike9u4UWt'
    '*chO;{nt`$4C@n9AAWRT)3~s^=Y5)1Wha1^SLUiw97do!2D8GdqK1e6^<d@Uy2_bii1SQVi3zsRvFfM87tGb;Lx%6lDM`ylsZ{HAD3i|%62BpYy%c5mEChj_'
    'AG!o+O1Zt<=}-^SypT@Y(=pT#Nht<2^%0a-t;!AeL@A?0Ziq_)86-pS@R^`8AzOzh<zbQqe9?$@#Ubvm*w4%mVC4s-&IC48uPrF@{dPrfr6K4S=&&`3hrSlR'
    'IxB5yjd1LcLl{f&$m~1JnhAVw(sW+rxn8UgG&@WO1?|U?|3>HUm-BcQL7`{Iw89S0Lv&^{P?JbDf?)n$f#ZDzLM%GW{BFR$&@>tzg)fX$FDF_P{5pvywNHO5'
    'hn)w>zR&U}E=)8_qCE_LCM&(&zmX=-&JX5}llN(T_3&c~oNbnie@If2&sRB&4Z~!g)1FX#{u6FZUJ-V^`QLVXG*=7}e6G66d9kIz1Rt?%izx|RX7GxEzn@~<'
    'pw$-(aBHR(yN`{Gm*1+ytT;$@TLo}|$_ES-J5=lDQ%d;wLMf&j!R1<jMR}O|jM}O%A1G~}Y!|pL`Sly7eu%>L7FR4D+D>3JL_bN0J;g^{+?j^QW%9qf*RV3a'
    'Fyu1^^u1j5&GNoio|5a*saJH{^D_S`J2Y%Dv2LE(A7AznrPtX7sM$c!51^PF-o^$#9DJ&w+cN1`ljn#><jBX#HVTTjY583U8LkrbuchZ|%^L(@!K%UMTvd4g'
    'I^?ZsqgklHy^~dd>_E_MjRa8mTSSlW7BqsOtIQ-uQgrjj2Wfg>3bpt2r;J_8CrQf6A^U04Bv+JG@Ceg|4EsrX3QPp^z1<a~IUBIy?&YUSD#Ij#;29Ji24rs('
    '=o(7uz<!>x<AW$xACTU6YSY%c9;VMmn#khEW8zQcJ#6c;rK#hf2q(lxH4Eh6sJOg_o2EkT_fc|bx%<||-qV;sLMlK+atFO5*EUtTdDaHT;JoAPSpud2&Xjch'
    'NQVE&8gXB&%cd_Zv&DAdpi6x(PgfZm#)9oD$_Y}0&+Q7~e;x>aNzt<TakGljf+}c`y4^vN&<|@Fp!WW#l+2_7{dHOhXl>bMzm2rLJpDwCJcLtL?Pf{ay_V0O'
    'H|?}{Fg8yl^dneR7~rkYf{=l8n)yuj!2PkxlOp-QJq{T3hKJemc&09$m0Y+vx$0SGYX7&ZF6vDvxYvB}#xN6{U;Dbi2&?1ez>^B@SA<k4kR*Vj{q(;w-*GWU'
    '{S#;U*jtKOOq_c$k>yLc1B5@bchQev9&adi2*WG;5}#NizxV;4uATo_=V$rsbTH2%h8t-xC7W!{!^Xw!Z{5raF5Ew<wvr+FUL;_Mgy+hZuYx&hP;f~pk`2Q5'
    'mFU6m#yV02#Wj%HhlSDg87XRNLM>+1A%OGmXPl{!)n6kb#Ns@4^xseWdGF5{+Pd`E68{pGFwv1m!VF$f6r*aMJ+$eVl`X>bH%Ys+{sLTLN7)z%{5Br$$!9qL'
    'ovZf(v~`-Jg(186Qj&$vz}P1r5<HX%=`^J<S(8&J;*ZCQ;0SUWC>|jn4X0`QA&BLrp`~*7{26z9rbKgvz=?nL-aqJONOy)1pAMmw@k4r;Nd*Ehj+P60oiSR-'
    '7Hwa_v6AkPq4ND^(*{i^y{734GiLd)w_BS|o92@HZlf$4!e45*Ib=aRIUZXISb~l_C<fjKJJwsu44bDo9wr=}v|>~Qo+jcoemE;SbuNRluUX*pxv1_oNi^Ub'
    'XLF(Es}7MiSElF2kMueh&h&m?8BQmsm?b%6RQMq?;wfsYlE5Kf&s*RZablWH%u|tg3tp&P*IRYrJ7w4I0!=hxw;tb;{NA4+k7(A~%3zbIeIWeTr|m0{8;^ON'
    'eQrtfkp;B_c=Kb4<PB)wEZ9I}@s2xD_+9r<Y}M(bGEa0~5jZkTMWe~61Fmw%o&32j`f-#Nj#(VMV!L|6wq`{w(B2w{;W>ZAavN7O$h2gV*Q5)f24!dj&$6DY'
    '2a)?a_laW}5<Oq!V1!1>c%S*TJpC4}ZA+Hn1DI-{#bXN#1{BzHJ5gAG?rblAm0kyB@efnvPcK=p!)tQhGF&|IkI`(1`e0a6M&4+b7r}<o@&Wr$)CMQN718RC'
    '`V4DtT9|b)o^H?$;nX-sLsIh#<VyPtI5te^Cuu=GRqQ4sfvZf{f9`57VPUGrh04N-cX<RXp4(qXl3{7)`mGbU*X@6s0S$9oHpc2lO5&T93M?yUU}mope%1ye'
    '+p@2Gd7;zzuH1KW>u;8yt&F3m@o}HNz|P|Y<aCO%x{A?;bBPICuVpJ@+m@pu6hu@-oh|-6_{rJjRFo)iTOvKXW_&0pKukqIppcK7+v0+NiUmv|6-yTC@F?Q;'
    'tVMFwO(W{-I>(b!Xd%z46V;g3%F~<GHY=2v>4J{AO$}uvOv^<Q#T1iYM<)T>W53zufs^y0=-=<Isz#EeR|2L+w?amS)r{i+8jNvyI@YW@kqCQAweTutyzf+Q'
    'U-Embe(Om#G}3+2<2<J~LrS!Kg|t@~-^DW4W)^ap=jLtluU~1i5&{!;g+Xw@46Ve<?_3euo%OU%U(#O0KyZ6kEhHfHPRD#yMFse?>p1c%<&GYy)-#AL*#dtc'
    'A#?JSKP&5|$UJxMn~=0%HIk0>S_(HTq6Cd60YWPB*8|%~hUF+y{`7(d0YVA{N&=|XS*Ou-{+1YeLyZo=^$F1Y1Mdu5J_P<B-E^Dz#ivsn5@OXOj%}Rgar0+<'
    '+FIDi>+v{Wq0hFKgL1CEnA^`_DCHxyjH?Z&q>CMkJf5>AuhF~YB{hj<_0|H`?>@LqN8Y6Y%b=`-ZYhV%U@abVg;-Wd3@`!xiYRCK|7TDecJ)f>hg$^jWa5x>'
    'wS5xXWlpZ-Kq)TANKK#D>nqvmRipY>xs+TNkP4y0xji~fgpXJK9`u_H`juNj&36mHL|*ws`hwmBH&$=(LcI>PvIJ6+05NLX0FtOLbC5PcaG@**cY)O@hH3TC'
    'FfdAGeA%3r8L)^qtPWOffg7+Uk^UU6T06WRk3hW1nDBIZYXh#72<@-I)0yL(9qB&iNKpTW2`+_BffhvXa>(Bo)%S9x4>{#BFr3n<9<f1ZZC7~j{{2boLGZtj'
    'g_adEH#D@Gw0DPqY_h*F@UyQ+K!g~_Z)Q3~{7uWci+QZ<AW>{@#2;|QqpC3@gD(|OsR=A*v94^o-J8`%e^&-{`LzGJ$X3G(O?Z3^>otBgu4vH!OI}1>hhH%3'
    'YM4lp){uVLN_bpsst6P%tX$XvyUc3Cr9T3JC`qDaNIS+wUB+|-0Mh4tW2o_6`jy4&iQ5?#G27?HW_cg@VR`_Ad>ETlu$=`N@?$PbIM*iQ!Fyf@?X1vu2xo!<'
    ';}?gPh|X)UUu3Dame+}e3k$2@Gj<I>joLzvq=|4ORZJ9{(;XEVpvdf@bRI`*x;G=;HFgA%s5zi?h;}GZRi=o|YmKgex(dtm=btBORsRTLBmw`Cz7(JhFK?ed'
    'cDzoCkQl<Z4%m3wTvPYHhIui<)DLOwWA*bWqSNIm;MdS>cYHpReNH?qMMAUEe)Rri_bk&>2LZL7_FRb#*9ty{!z&rmGWcFJFH;Y_v@eZgHum4fe25W()!RPg'
    'u|)}VsD#=_{<T;S_;x-Et8zL*OhpJ^$QI6rO*Y!=04<TZ$h`<gB}5=M3;S3RyShAzKNcVhPHh#li!Cd0pI1P!1UScL@&!gK^g^pTa}*>1#{TE8CYl^t*YowU'
    'EvAN&h4Cq_)UyXbv(}kUR*`|1&K@Me_#V1ESr9v<6?v_l4aOhJ1l?@EKEAkCX?zSL*7CzapYK=_OTla0mP%^!U=@+mbIA89;dV#Mt-RR4FF49Z1j7?a@zr8p'
    'Q+?l_<{KX4jRkn=jt8V!vfZRIKNxXlGhITk!)J;fg0;lwMgBBi%IwUirhg=@<4T2)&4`e<+J>hF9E)L|S}cqsa{^Gi+?ALey#SbJTwyhZRBV#;{Fy???-;mG'
    'Nf?l=rh;s`2?3u%)tpwgf+0f8NV}o4b@x4{oL-@&mq`YegkClO%h?ZxT}V#*q977ya=&Q+i1EsO7-!lQ!5%B3c)_OOLS7T<%L};$#~zK~laMfSQ2<o<xHL{2'
    '?z%5FQRGwhE998U5e#n7nXz@ug*u)1_|Eq@;oA-fggtF*T^?r8*v^^zrB9t4MA(%ns5<Dz<-A$-Ul9Ze1*eK<J%BB+d#fP=fr<QN&;=94roO~@X=0R1cMQj_'
    '%xh!V3&r@9@cGcmiL5u$mY&1Xo-=y&7p!NKe7cv#TP^$qU*_vNfsGi8DgsrF2|ve+nq4u?Nn((-i7mYhRKaqTp9gzw1$>E~(RL~~*sLJjZD_z5T&VS`2`+DX'
    'gLGJNnA-@CzL{3%C%1_~Q(L&7G3}-MlQYcj6DtJVC_XQz5x2s=>L_NM*SXm<l??9GNabLyr{Q`0Vj$dH{m3V~_6ahr0?X(9rk`pS$AVFLj|@(h-G+QkQ<3E~'
    '&#x0ABtMbGV}QPW?<Vj*_<;hjlrOnv^E^95Thd^@G3x?IeRfK#GMIBw@X;P0Z4PZj87qk9qA+tfmoQ+~y{U}^St<kJ7zPIzDK!15Xd-@-*7fTB0bg^!KG58*'
    'kH1jW4HH)`Izpv!`vDbrmahA%V2{ZzK{0QB+j&f?T);2R95Id4h7nPwu1gjVG12kVT93e@H|e9yE2=qL<o2QQ6vb4&Wb6bOaFw#7oGc(soTp-)F79Y0?)R6m'
    'cuRYWA-j;UC1W_t-RZW9f;D2-7_)$#Nv6CS7Zs)jeD^CJM(=nzaBnp}n1{A)<uw*gw7qxI)~yxNFSYN>m9wIsq+$_+qcVY1mrrgglpTKwDtn0XC}8Pp;9s2('
    'kHIKEiLKKu5=oA2hVV<C3*oUN3|0ZeF-`5CPcDm_QI-gCeCgX);AF*>6Jo2AGN-qr2p0+&?F9pXZ^R}T=!|qnAu}C7pM_MP<+4Cb5nC;`&oL`NyCK(-3tKG;'
    '?7QatqkRg!5Ir*A8li(9fI0GDoYD`6x)S*{leqk|3+VKuU#2VNeepenqKuh8#Fin-r_+ZR5iV*z%ZA0ruhWfC^A-~6jM`##LUtaL1G-COIAnv&*>TIch9=ii'
    '-XNl1BKS6>DRt?mQl%(QKs0A!w4D^<=Xmc*-1E@s;K>In-CN=fuAibs&WLE<r9HKGJqX8#r-AC@Sa0krpy#Bb1U;*_0FcvDDZp(VK&gkTyNiN|@gF}5Zv|N9'
    'x#UMJN@XML51lDadso6^DQ?I=Qk&GRrYdqETq6`##3BLwr-^h0KiZBZ;zwH(H;D*33ZLmT!#@cqGOI4{O7@{utv;JF;~fvnWD%qvben%EgegbBy>2u~RXcNX'
    'kad2a2=UUoMoz)9Ow-ZB$Wz$9M)|P>vAWra9dnM-l|BfPFs68B(ls@R%^Px>?-3$`lVD_EBxI8bCt7)$EIb#-`p;>XZX?h*RiQxXG4Q{}77sb%-w+8f$ni@&'
    '+J$(P#$}Zaww;{3IHW#Utw(8%gUOL`Ks0bMzBLH3f;xxDlzOtcTd4b(64#tgU_5SS1r|s7IKK%1bXwExN_!Z~i!7)z>@+@nA$m(#zCC=2f<V7ZVVek;z2-h-'
    '>36O!y~fFwW+3IjbNq9;YdhyFhw+#}3BDZG7AagT{rXzR!+fZ#PYR@?39)}Ao}B`UbtHwN?!L@@{Ku`&y%;QD<RbQG0gf4Nh1_b|fM;PVKWb8iS$WLS-nNRq'
    '&>Y-zFhTk(kg!9A8c$icE1|Em6xYvMQhenGH=jK>Vn+EBQ}dpQ^F$0t!>xKO;WSIh&xf+#@apQ>UQLh7X>6iZ4D%R#UwH^ey&Yl;g2>g4-l273ThGt)sb2t{'
    'ATt$TZK!yt<h*z^{wqbNsRs^JDpQs{#hVZIp+Q$s%N;B%A{gpoXjF7iD%-9Btc}`qPfw>)XVgZ<0V6=ZcW})`f0WD*S=HWgKmGoj<p?J@H>jK=tIwgjf!ye%'
    '_Sj54WTh_NpK`HG%?olNF2Ks>(@lk;m{pyN(54bDo?H$wa@IFbmZza-p!JHxTbmOOcK6CWzP&*4{f($<;JWXOOwe{&YQ%<pJs612s&0zXwKK&Q{NNnXDD98&'
    '2W0%zp4-#a2VT|8$4${=)^m;mTQ`v_!Jj2V_EVK^bYfJB;CyJpeYuRdqJ=h0g(9R_U@T^Kp*DfCj2f?DK*0}-h_u4s&RwsoVMMhMZzYteRiiQWcOT3Gt<@2j'
    'a)zlh<MfZ}R}&t-_5n0&-G6NIr1}{MDZ(|NSzagOOOnsfsQnK^IF60Z%}%y<4xn<(O@Hqr*UU*e$8N+Ro*l8dbddf>(sJCnDXVwxc(|EVS{I5jJ3AO5H&GCZ'
    'wkNH#x5^jMnTwu6+u%hXo#Kmb?Q^>wn*6!`{mfD)Y**<cG8qO1ZgJu7mlH;ZyQpX({p;0F1Wgn83+k0pI~2Za2pm9b^fnv$<w}l2pQsZaKXhya8M0iRi}N7m'
    'N(~5tdG4RkBoEi)wsnD${6ujg!Id|ZLC&rO%WgN^HBYq#uzVi!k}E(p9a3p_fZmd3QnAAb3cZ6*&ibINT8U;0j;_z!6n^a_oDe3Z?UGd6@-q%KPq(qF-9Z+T'
    'B=$D0Jko-yPSR8_&B0X5ouffqf=7M!G{=SJNr(YK^PF4`1#7{*!AP;WVd9lu?#KlM!61OS&kgl6P03XYojl=Pbc;v*oHX0<H19O^aI#8t&^1zg9+ZDPI2Zxl'
    'C|X?r8qwHO+zwiI{lSI+b~LI>X9SYGNt~C~BY6-o6Yr3Q?=K@jtbaIF9q%hV!)J^YyN`hiBc$MAtsrRNAZChnd1(Lz&IAZLw<m$L5{p{olj~dT=+TjRIDCr{'
    'r{lay)evnUlyR9sRNT8-@WkYaF9|+895dk~c+%!IJbUKeZau6u>I-Ke^Fkb5w=`?L6=V{<8ac6a5BBXP%o#7Bcd?pWkuAP!(ZIbB%&qGKB@k67@fH9lAtzfN'
    '*#T?ygtKt;MZ*-zxucQe$-Q4*!PG1E``_2n2Ps4DmUJp^|Mo9#K#^H9l2nEnkAyWTz(vurJ<o5iOu(lUk*Etvuw|jngKrs!dhmf@fM)PqGfN7-R=U}%Xr_z{'
    'cisJiJ$sw&6F1l<Vxmm2Z~xTpF8w+1<tZuMxk|0j(Q*Qc%Diue|AS^yw&7;pd%f#l&e(TO=P)vL7+#)O$>*CQY?8z`kQLV$huIRhiTc*udFj_5?Kgmf%n?3p'
    'HviiUqmUss5PYU2*qQS7a+S}uZoIjfpbBtB5yhFx{tYVy%>EnvSqeIuRH#|2KbBSSEo-e;(5=G@@kYE>a$p^)|1_AY!7QZ6<h}AlBQTjj{)b;?aa&w;^t*M@'
    'equE@p@O<p8BK^BwTQ`M8HD`o!vqFYbVrZp|HY}@S~kcqPGJI$!~5Xqa){z^Q=c!}No)a5ExJfnKJWiB4Hn2_!Z*T3=>=0<joaz+GMJz!(1>B*7UF{f_$HKi'
    '!20Uw2cFX>M;~}P>Y$XWycT@MX0z-lYv7{V9-oF)pMa(x)Z2O*bg2yxilm2q8bnJ^ZuK<T?v+?!KM9HT*9~L0QPNHV3HD$pC?zk4r?tESR)qXwVwO*R*Kg9D'
    'e<)Kzz}<K^8?Y;hv)yz*w>F-xY-{--YNSF5!H~b`aB2h`9{C$m<+-1q=cXo1XIqy-U`5=XZU>fFLjFy`+$QCCdx$0j@QQ0@k#`3@kmEm|6dc9xCY<>5>!l3D'
    '66?EH7JV^K-U!nqhQp=+;o_uT++jZi5N))ohi>lTktnQgCg6}dC!%zS$ndXyX=Pemp10{qgm|LrWL!n&(x!s>#reT8Wm8QxixEo?jVfw^@RK+TN^wk3`u;(f'
    '{q_3ZC~ttZrQo>%cbdCV_=od2K@+u1UQxE(-oT47)j%o_ErmeiR<Y0>YR=1!a>@zlEOZvk8RjI2&WGWC`hQ`n-Bt3Of)3DsWMjy>)u~MafZm$h*2Wj`)BC{*'
    '(#0L$%JIGXz~*1TpPxp_6YVh&{{U6Eo2gA)(%W}P`FQ4i@O}%H3^Hl#*!$Ci{%>gks0Az$k=AJhgw<UWSe>Ys;!V5YO`SdSzdug%TqznQOHj$dlE>fKhzcHl'
    'QN3Zb-g#xwPAXij5BodRsqUwHBmjm=cOh{7sEPTA4+h4742JIPsvMn`n%@1Zb>NSZ-yx3#^7su$5REcsQW{1B;~&LQZFtdFYEOG0Bjr5iuEwhPt^U|_jCv8+'
    '-QS-YkuBTVJkiQ0voF_bs3xsp^**|~5Jeoquif1JgXpZ!MsI=kuc4Uq@feFAX~Zcb;>cT<iRRcY=?v)eS*;a|p}dfhZ!wzP5=)U653WaZ!Q1r4EF?L)Ai`X_'
    'b?pLc%x%a5Kk$hk`haZd80GRXHhr0K|D}R)t{|3TK8FqOVBX5zwC*Ve^M9XT@Mg;r1*eizzrhmRq(?**rIQwQ(d_kG0FNPY_%F1Kcv)@4`JOP6J?<o2{dXgE'
    'PJhyj&`lXv!HT10yd$h%ClAY<twme5<gBI?`P@<dfxtW#Jw$(Cayjt7gO(wTS+hvPRhWKi1IZJ!NO&aSB(AHksU8^DiusfNBOT^!yqbTKSw6_h{aE12<T&cu'
    'eADWJmW@m+(=zA1mIvunqEeEBWa4cL2WbWNKQlYD`iuE*Xm?)qzpWhlSbN(1yxq<z3dM%c%)H9c9KM;E&ob?1#>yLE=!igfKg-1TK{YgQPP{(Y(=Q%VZ1YAt'
    'PR)$Dm`}*nv=OrTScD?sF6ZL@b=1ar1?M8_+q%0i70XOnS&W)V1EDZ)s5S9HKpq#o|M)QZfeRu=A0<){LAJ~Fm$g<b$zWi-mr41R+#eDrFg_S(3E+|0>rGU<'
    'SwHyCD@6>ghlrJ|!_8saa^AL!ud4q>WT>)QDgC~7I&Wxzt5iWn#5{j}Tu9pO0zUPiKi?P^X?`QGrcBVl9~bcXsP-TAA8$zVp#C(FN}4SON8C|c7<2#nv0xd&'
    'YBc0HFE9qOueB^Iuwy91{e7u1RS(c56`h-(mxfh~&%fk4Y9!iRVM(pwCLmYxE5ZRB@vfTmDn*%Mz!l=ltPSblo4R}#HrgTTVS9scSG(YZu<8-yx})u%k%^-y'
    'o<TwvoM*K`r`2m>fa&Y%E9csiV*eN8UXmdzo!UX&D^s|wZH$Jj1Bz96O|CY_gOTL@V;s)Tl?;bU-F<*Df|I03yE@JFjUWdjvxCCzahs=IKylRq3QGp}&fXM_'
    'NEvj9Xl^>wQ+Sl>Rj;it(rNg9{Y13z7)=p5IX2u7>^^?)(Yy%HJ3fX`TyI*13;34@da5?E{j&UHVCqRy+POzoW>5!8fJv08w8p;$kJjPe9{1DoU(Do9qfI~N'
    'RWD6kh97r5CPv3Xih=p^dcz1}P$J)J<BEk&@P(-@{dgX%9nB{ih~4315tlK3vmIxD0eD8mMjF@%WsPGvixYFrYcJebIp}M4nw2AU)!Mp?-KX6LG0g6twM@A)'
    'K!CxdkDZvZ@ulY?>iuh;k-2)p&zAfO4w=IR^^B1#N5`&HSSU6G6a26-7S_UT<z4&Aax>I*!otHb?!EIkVqPlpua|XTp63b-pf#dYoZ)r!&@)wSM|JXZ*bx(#'
    '?*r?X8SfHH(x*8+(a-Lsn8OY=?d}B7lEKI-mnPYS8(A{7srFDAvAat^NeaJQ2X0hiB0M8bAL=C!P<w0=zUTzF2yb>3Ai4|UHPbfGvJ~3NK?0NzHJ?l^b+$q+'
    'X?S{U8A;o@DX*YP9J$HX88!piF<;cF(mi{P%t{V3Iu@8We7H>}lT)@CdME#*O*KFGU+1lqQzvMA6Bad?43&%*n7-b>zCO)ttan>kA}ni#J_Mx)Fr72R)+=9A'
    'J7%WG|9i$?Ub-ChRD|l5#KlWFBQ{m<{2qqBIJ0K!BT`xbz+=T<(@<;1r_1vDu@e7CTF#f?4h87QDSIgz5Tfw_Wh^8Z_=zZ!{n^4B)0!fP7WzHVd9Xd?#vMt-'
    '6RFPhy0P?a4$IR!1@uREWBNT9=A5n1m>&hhj35R%=t-zvZ}2=FFGaKnsFu`Y&(`)5z<M?9Uc4u)-wxG`DuQc3uRzH{%^MpS%YGUVqf`90Nl!za0Ya)@lN6O<'
    '9)?7=Tbs2IY<OmDak09olLzZqMRJ1?@rm&?ucS&x8xX>BO@@Dn>edop+L@Jfoko<4R~oJ5Wnq>VTpZ`iDX>pVWL?M>pyG8GC}rX@wO!dr*AzNM*mH4Wo;%xX'
    '!0QU6pFCJh$nDNF?!%4w1tOO0pAK+b?*bvNw5`IKHtl<{akYSaXzz>Ou>#_^)$zAGg7{m!2>Xe9t6eh4m#XF?x3N}!JGL?9K#O#4Db?}S+#Lx$)(b5npjoCV'
    '9MaZn<_lU4eO(whm8%!1XKySZX0ZN?L<bqTb?fo`evzW|&1Km^?jh>p7W4SM2@Cz;)e5-|-P9s|QCJH~Vi?;SjEK2Pcvw9<GE`kSU&}TEbad~iXOnEBtVQJ|'
    'atS2;5h^p#*|JTuEyw4zz_wsE_e&#%9tjQF^nN%=%U!#R=MR7x6})s}r+BkCj1WYaFCsw^(1NPA5GV&yb><+rH%kYn)5k>G|DmNb4eK}R4gbe@GF7J5yj!L#'
    '>YrGB98#`{hxrKK<j79z7Nxpo!I2GAvqnVLBhl`1i#CEy8GA~d4Zhq|skH3R`}!YfLN5S&Ho&D4Ps&4H#pWMc*2~oTHqAtasR4UXk-r#3PruznUMS3_pnDpR'
    '?ew-&j@q{cegwv@l>({m`Waxm9*OdD;R;;#=&lQqdF^*Cz{nPDEmVZIA^9~~Wf}W%_!YM{-^Ka7BdEconHC&Qa1P5DYzMC_E2xIu*^{BAylEK(=uT+<rX-!>'
    '+-x>)k2GJQy#a_x4BY9KlB9?gA%thk3_u`HHpctD(VnfVpBJHstN4OvjW`F!UVvK|K)7Bi1IrZ(Q0u2_p*YB(IKf_m#4s<`nz@|f@ZYcOSM+*P$!$%;FcPe@'
    'u0ae`iUzWhZRSAsMC+m;(@0cSECUqjgr}@g3Ol|1+o)@GOQ9;G6ck7r##^Hv%zs3ieWZdsdU36Houd^Lf2xCp7g5Hs+huVVTEnF-+ynZtX)KzOlmMX?F{R!Y'
    'L+iA6UAMl!=!Y)A=QH+FT%Kg`Sf9`xETJSTZw5{J5!}RJh>PM=%Ep5-m4nhIQ?U`B3SJPw_lNHA)wD>Vc|&7IH-=KXcOzWEPbk04<D&TY-2zd+H30rO0qa6$'
    'K)$K+A{D3HEglRwwdj|wT;Ryd954E+t8t^ioe!8Opy)1+Fh*9`i<qX^XC?wI)IH|}(j@5Uy8g`o^bQW?k&^+eaU!tr2McxLAN=aIyLS&(PUp<Vi?+{>`^g$k'
    '$*=^0Beb%WTpQMyBr<+ha*8QC4=h`?ta({#8HICmKxD9!m&;EGK3JvG+NQ~Y#3q<I0C3(h9=~C(fO=$CM>c)czQ(ZDc`h=|qMEY7TbRZm7_bb|wrmT7Z2a8E'
    'MoEnmR`y)E%y7}}nuhZx5m%-ojyuq?xO!y!gPxAkU)`&%)xtol<v~1e=FojyrQT21%6(LtRS_x-MNNLAhqzjFhc$wxj*I@O5g5gHO(|DYVeo<%V=ub)an2F`'
    'csw?*^39Ht!U>$7j6iNl!2<!e)kKJfyJDzG?SgBe+)*(<MD79cjjF(|_J}9ki6&_K2t(QLh1aE26ZX|RjoyX8dA~x^SKJ7aaMqO~W?YziEm2K<gWOO?v-ovS'
    '>l~GPtsibVfKBd8ha%q$RVJaKuN$TLzf)nVX;b;jHtZNHeohyNm(PH0F*=Qn>iTmD8Re1+5F)1Dg+sSfGCCKC)>LUxa7in81e|KYg3#u&EzBo#jQNgVi3S&5'
    'RXQQF(FsbX<Ksh9)8h&)#HEDEmV;$`HvM7GLZwR*NeR0$=#9E~UJ7X_Ql)39$UD+9m8fR3HpR%2gVvSFWv8wFKJB92J?lyVkrDJeT~$4Ytz8#>-X>9*OfMyi'
    'mAK+hs+#@!MC+%d{bpnQTH<Yh4>nBR4`?mN+U5F<6YVFuJIJ&!Pqmf9$1u83VN*?9rsyWaYMCv^5KSAa9?yj=w@L$BJPC>DJOZ%kgyg^I!UUJkfc;eK*79Ry'
    'A=>8^*HOPK&y8Nevyq#`2z2|qh75aTvAV2k<=cdjdg1il4vwQIfsc<<?F2GN3n#E%cRRfWA{qoENJ#$=()SFnRq>s^Lo``nXr{|qC{rJ0(}N(ygSFJz&Goaa'
    '-C9<6bNNmn<Qi!451@v?V?bHWzlD!2xv@+aft*oS-PZsoQ$6>eEcglahWg#L$2+C@J~4<jYwgv)dEV=Bifl9)D(Mc0abVvueLC>Z|M54J{~DKlp)?bA4m+~4'
    '*lY=#Jk2*8hlbcIv(~*cNc3SXt>6sL^N8;{GheTNoT>BJZ1jnbcqqK(W&tZCxd`H|n87rmpX{pYp;PHt6(&jZ0sLK48ju8nHtAKfx>V^8Z?`ER%?&U1+?RSG'
    'SSDu%?2VGpK&4a;1A3x$*=UFb0_RwX#;e==@E@OILXE@sgM)fX1gT5Kp+yh#NT_uf&b*V!wqT~_%=Z+N%tPxC2&QDU>nd+Iv>l9$g9{KBcqts4R4BM=t9zGn'
    'q(}48vGpxQI?+yZ1ggXVCoE0uu6*t)rw7;MIetC(++bd2mNoOdc4UQj#PVl7Zuw%IxGPN}s`a=4zr0d-q!#p3!Y!8q?TPgUg(6sueM^cISd<17<vFk8*dbI!'
    'nQ#|K@*H&vWYzf=K4s|#yU!_;g)8te;;GAwdV^bC)=T~Ms7^%56o`Hzrr8T{zqT_Eqa0=lfg!Yh=_F_s3f0_PG>tPcex=%a4$ZJG4Vklce&s76$A$kBy=INZ'
    '`bR~A3`HIIccB}GAi4|>bY>h5Z(a-SIyd1l==_G<=|McRdF$VsgGuA#Wf&MGw~lBs(_!S0cB-GaD47qIknsScQ2y!6Af2=p_gvN(u_E-*%~GvyRf>D#w13UR'
    'nrF9XU}!?eRud9M)=pvDEN23|i~AR4xGEAUfqR(!<3DlFP#jZ@Zuw#1tiYAHvJHG&72%Ekuc!f1iet<O<#AlHS=SqyMSJ06y%YfMbS=}XyrPlTeccpF9*Hl;'
    ')3hy+yM{{t%HgRZ)9P7S{zQ>I?yTMQD7Zqzg4<Ph5m$bv%SC=kVgR=nB%X4C`mkl|L9<Rx<$(NMcm=l0zf<5%c|C0|5e+8LP)1N3C<O}b9Kw`;x&mm!(yO@i'
    '*4k?!A~=jS0-b)iKxU4DK(X5cF<+x-M#|Oer?(#BS;x~f;BZccL(qILmBs7|w4%H!Av6^&r8_AO#079saA{gVb@8LV7lA5JL13cs(=xz|9}1@y6pJ8dAm|eA'
    'D8G}e>RZ%=O(eKH`Ufepu~ox0NHAj{e0j#VY4|%Lw8-?Qr?%f_E4Bb>q|0B(UA6RNxZ>B8IM3wVX;<$I>8W}@h6#GZvCbdAki6|UZ|1A4aj#2y`xT3!8D;bw'
    '|C-RUAQ1;C#VVfI3lW{x!<{!BQWX{f6cV-i^*zh{RX+Bk8(35xCHcOlerW!$T{z$XTidfYlBv?U8-PgN6;k3#bW60-qXX(P!dC7eT6CE8!MYKE85b3k-Mat4'
    'u%F$;aLp59wDSkq-?Q{-8tK&H7fu{mrIbJk&y`i!Qd8Ix_Eg2HJU?!E=NLXh_WXuMV&Z7TT0*^dvh?wbv%VqCU-q|Y&mU*NfR<QnxD|e*sXZSqa<dRQgfgh@'
    'D-Dwk9CxNEQYh7qesX|`PvM2Wg1dOkBcYjKw~rfg+?P*Eg33!cd@c^LetzN^M=s6bOCmhw*O5#ez*I0;qNNDT5?8<b#n#c~T(=E+1KTs}<62Qe-=G|t_6B1$'
    'ZT4OkB%Po6r-|kQqU=4Taih2A%a@aeK11eC$<_@dL6hA#V9Cs3Bq@-I)*wSj$Kk$0cy=cvkV<ns&R7%Q=d&L<^yBx9)-r43!TXt_hJTIL;@pK>vf{zcLmIGR'
    '_EL=PhlH`aE-9ELJfv#i8Jekensk=(OV|#%1q(3gf)+^v;ErbICkEh{@}~ihO->JRbhQi{24}L&ed;l*sBvT7z@Eg)8?&1C6DTF3L<J&G>M%T7AHF7d+Is#^'
    'DnKo!J<1BKeJS0@!&1&*WUMvRIZo-XQ3bQ2zP(E1A_YY8>o8f%^t8YIyzAM?*?ouUjT+rJU~D?LK`DKWfBiO2c!ll{-(Ws_N6Zt(jCC^GGXN=;;wB=?5-7#`'
    'QUK}n^WNiHx-0JMi6KkJz<4vB#feY~W1c`EUX{QM@2yK7!^be}q-t0FYkA{~EcgVrR}e&0^<cO=@ep?p=m4-qqJXH(J&gw-M5b;RmNW_A_v2E32=az#dicTg'
    'j9>~S%gxQ0skn=?(Z++63rdZjKyA<T+|a83A)Hz2wak}x_ZtR{l|Sx&3RBA~y*~edGG~ynp+e;BbD|L$>L7Vv`@;_OByAq!U?XTq#Re+g8eBM4wdZf}>F&F?'
    '0!@tPI+D>TbV#PKR|e-KhvPVHF_$Wv-6NEy>>Z^-eHzhV+6jXt_u@Fr>dnR|WY`&edwQ{z#iKbbc*1~y=4f=89_$z4PJYSv&A)_7cYpR6M2mAKU~q=#Kk26;'
    'mfn6&0yazd!%f57?9}yPHW0w)i1L42KQ*rS?s<4-pBt7|duw;rz=So+I#x3h{4Rup2WhobZU^rbG|sFM;;qD<+&IQNoGmdu6IuiMDz|2lx*5Hcjguq(<Lz7-'
    ';KgpLrHKJAQFq_Y=c8R#gC=|Av}UTxvZ30b0aAdr|8Z>#^Bxr1ItO!sda3=?<e@oP-U9MK)*m0#Iz4F=F`L1k?22_lo#wYo-?6Kmf%*gJlNgDbGPd`lW{jXq'
    '_?R~b17kCQmRrXJ51{IpjH;+V<KubnJ!M*i8p0dBx74|QbWaa1`Tz=joYbnXtJ9{?tekZ$@?aA%tUrol-`!kuoLy|!-TdOZZyL=jTRodl5K~2s?(Oc@Qe2OH'
    '2SEZAk5mYN+^piIlv3o?$pB!X@uVQTVR%BQV=6kOau6}INgKhZjX;XLLYX8)9(pWSEE(jwu~S&^Do|x^M;-Om9d+%a7qNEMP-cgPqtIghQsz8U0Z%M7D1^w8'
    'HS~FEfkglW1mWt~u+Ic-Nj-{Wx75HUOSaz2u^-yKN>2lQV{l`hQX3X0-C$6xrS4MZezUKmNCoCCXFzj)<5`5RO3nOIV>9x5L}-R0dOt?!&+yVuGPIujasCS9'
    '<`j!*#DpcE$kJnb<lqcK11p4y26xvS0i;9@xyr9RyU)M(sRKnz8_3S^?l}i33r>93U-&K?#{f*W%9s*1zFD~bBr`VRJ?*9~S%FG5`uxW+uPn#oDKVw_2_vUr'
    '97+BA&dspA*#DsbS^{vLUR@_yMgKfx1vBZ}O-ujgJB|SsdSa--@o@&HTBUZ}45YRWaXoefQ{d>DtK6(-o~7S`9o!Jp!WfKX!)*Pw#lvngL3qGpl%<%-<7Z%q'
    'U=l-^Xnu7}M>vnkid~?%>&oYq6h$HN#U69tmSn#lFl=Qhtf!PgHbILKWnLn{y~PF5(U9>K0LRB9AcB9x{x(Iqrlk(CFL%FjMUEV~dBq9m^@G?6z-Z(z1*cm5'
    ';==W%26-EyG|=h+r~$l9ML8N1+WacimcGCXQkX4alO~B)Y2YL(IYKK<O2fci!eT-3`;!g5G$}geE;3+rnT7;JG6{}(9^nk7&R$_{RA5?cGjPvnJI*{kHxrx^'
    '*!s!ZSuRy`oaJA0ugf<5G`z)a4o92bmLg7tN8+TKvrqmR<^is^0R%XjB3#jt1jHBfx|3aEF@kSb3O%Nqym&-$f{@oc?`>Ef+P+HR{<UW=e_8<1khK4Njk!mJ'
    'VZ%wWGs7iZF&+egs%)7hhWb+u&!{#My&8)KItyE8%lcU#hrmn(SnMlGOjDGLOTA?y@@6^2z1%RS%*mBCVO)S9&ssNZ5XL|7q2yneWv|8+VyK^ex(8U3p@g;8'
    '6UUZ_{R>;cpomORr}*Wh;b0paWBttwJ*(z1xFC!mfh#<4pi`s2$Tmta^g`7m&1wZpoR?UtUb6+qW|1lmD|hguuY%y${`x=ED{-el@gH!St0MkhsQIjTvBPtT'
    'UVG5(!#K+0M?$qcINma-En5>tC}{<68s2{hTKo)DI*3LMe5fN<QY#oywhE4L0n4tBk!y=cw^ue(m=dZTYB$rdTs};L!m5$b5DCIWeuFKK(i$zm64qG@e>xUo'
    'VQfodMxsO`vMY%y$I6>{s;z{X_vxiiY7#rKU>{BM+4%c$94<nlo|b6~X%jv}%p*$Ecq^^G<jqcN$G|+TpSct>WVlY);jNJIYBlZZJlS9577r#OC|4X53xT~j'
    '9bT-hhLeUgDI!q|m~E!4M#BZhLwThlrBYOP#j(XCS>F++M`<_-rFTi%wZLw-s28Ih|NZgIIz>DZ!sqv-3M5r&h#Oi^%|8gW)QRPU6w4y*Cr~}&DE9~}z|2iO'
    '-_5A8CNCTyV!tAn;jBK>obgtlllzG%(v0&sX1u6kf{PP}@%M=L0?gL)Od~IQ<b|gQBNR(2w%C!>*fhlSP7tN&NP4g!P<*e^-V^e2b=D^BFqJb1C`&6S$a3Qu'
    'h(>G+3TbYrRpywwXT=3EZUisWaFC#~cQ)0z46P7YO^vg_9)}{)GTQ7$f&_Hqw#h4F=@oBz4(-xrvTp6*y-XqXFkuRtj%c9y;?bn%y##m#Rx~$Tb2cV_D@mH)'
    'blMniv_mCJEuBXqq<qXM8lVdTz)V>zwgdU2lfwBzH_?oM!O^qT@*E*ZiG!(U2Wo&U@}puMBX}(?{+TDcSc$5)vVOGhQDT*PMrg&Cx`|f~A{UTWAho>A!zd3e'
    'G^&107A5FI52&A4#7>s-uzr`U7gFfJZIGV8m^AXj$<9oeposvT#^UlUAVK`Q*w>+J;OnVruWIzf_IhSn_JZQb9#p+FGRG&O-N#N3K5d|JMk)B+#8fPQNzB2P'
    '#?1|g$sbyu_HOyI;3oW*E}zGaAL^3z7-VB2O0}pH&|)SuwHr91(9e;<8ghj*wfyD~3POAz3cVhJIMHyIl7C0#cYcpam8m+yI5JbP1fOa(4Kx1+at3kL^wCRo'
    'bvl>GPRu>8{+AMRD&2{1WM|O%a$4klmsPyTAGB~rO4(t!lS;OA`)P7{`VL3jAa#iS2x^TRZPZ|o`!tvo?;9UNU?qg#KNhGpFU%Q-5;hBRq#3u=*p2NrcSK01'
    'JS+BIZ39k>5htq0S2R8{Up^B6+5ym?a~GuU7wuzHg+#SCK`w!_gMHI1gBXRp(wDy_w%0u(b7z@iXlCK~3|^t7#QU+EVb0gPoMVE3U5|82pjV<M05`}Q*b{k^'
    'g;eMHe~_rT3o}?YBXa5Olmn2tIYWEtvr23icTO1!?Qhk2rRZX(?CpksXy~P{crXKnrbH{@gTP6oovcJY5xMlOE*_|!`Vij~922P{0F$ZLp$(VHDqC`6x=NB+'
    '9J4}iAeaJob0w2Wqn52qB4FtAK@D%=yjE@Fi6Sb%3&`CCbafXj+xTEEzDpa+#>}d)`rI-g45pEZ(9h5)HapaE8n#HC_2lM!{7-YfXx<xO_Kyn~?JQ){7t?BA'
    '>zJsvo#3ngZg~)6!K<H29ou5kkkP&kWcr;nx{qXlEsCA}b^w}BB0_-5J>qhl$6Tku({fGF{)hWm%W?r<?fl{+zSF0gvBcC@pba`pa=8SOIJo(-9bF&~P*D)L'
    '?~$C@iwf8x9lLRw-4CdVBU<n_?<DYPeZjY79Xls$k||%RrOU_8+$ot1`2cyDH%iS+?<!h$O$>NS0U$Jid<~}x3=bk9QW)24k|Y+*;J^a}jBE+Eqid!<swk<u'
    'OyC&3ri9X_C7>4Bs!Q(WJ#Iw;!7x7dpOUrlS@lj();ThXF%oSRX3qc4-fxMNH;2N~sOOVod^|FQ4xSvwbKs2jgxT?V<>`!5k{cM%2;l%c;T_8_wrAnFx8x%Z'
    '++%5deB`G#2f=1Dc*r3vTS#uHs6E<I7qUot_Q<Dln=DOSK)UU`%a3QaJGC0|?i3Zzfr!|H(q8Lt*VIL(Qkfg-fmH!`0L8x7^iSB}c#NYf+1`<(8w!y+>p3EN'
    'Q<gN8A~l6x-@;!V7ijGwa0Y%z4(VK(4SN9dy-;0V3<BQlDG|cz*8Wkp7!?>UC`MVsw2HC+I8TUTvJm`6PhCTZ+O2iPSF>|5Yz$EFgfezRo(Mhhr2)_c5W7ID'
    '@!d?HtL`dgc{q35eJ3}qV@7(@zM3)s)U-T**_*>olt`qXJ+NBk5L0f>R$PmV;>tzN|GgquZt4(J##4N$e$Do`hO*?lB=3Yu>S5-Di)7)8VU?WtWnz^ToK4ZW'
    'NXR24Y+;u$9s6JP8{7Bx3_u%n<85~;CYGdr(K~1*A;I;o?QxqY{RF-j3cvefQ47w+UYLYrRCg)UAH;0b`g=vaAw}neg2K!^#4O_&NN_own#i~Od{rh#pWCSi'
    'K(vf9*J6fGzA`8IBKG`2{sheA(REe=ts5c_EE9D1-y}ZYFT8y0td-rg0<P6vCG?bO5lV86vsMnk#!So<z0IcMyVRw((+N?JZ+H;mdB*e>Q702S_|%}OlcEsM'
    'rJ)`Y74)eBiB@T)HvXz46-#iW>AgdT0$tT%(FV^q(p2Jzi!-S_McZE0;^MG|FUdNu^_z5>3A++T;v6j^E_J-(ZcsC7_4DAouyV0{)U!jSBl?#R9H~_@)F-}t'
    'BT2;tiG|>dH)XD(-C8=mf)RzOj(V3u_u<U!B7|>PMf_j0!r^G)TvwW<dnK=0ikv1r4vU)6CpM|lQpO#3Bip7>yK>V@81m7D2L|}RgXZq1@u*TEuEl^j8NY>l'
    'qyKH%OpG*Qf$zM+QHL7R(=j{YkEB6iOEP@a;6W*L1k=K<l`*Jo*y?!qGkTX$E2zD&1Z;%<`Q_e{?No)Wf56F{l8%vt3xqWMy*ne5d~>J^g(kko4yeKl0+SqR'
    'Zi(7svqtv9R{>2cAH_I+%2O71Va6hz$>7lPh^ju~Cf{P8NLgJg;d+~`p;2k3Hk%f-B`2S~^WntSc6Qp&@G^w}bpzlos@DvI;I#@Ba#Uki`7l(kfR}5rqo#2`'
    '|KL8DHp9{s*&Z~l2hK*iow<AJx-c3E$jA*)nO+5}&T&D1TGKLR&qswp0_+HFZN%OW2{J#*T5r<<=Ky>6L25?EPtG6%t2ne7_hc*3H|<nh{RWe|&t^VK2GJ&1'
    'S<t9hw<a2KuNZXOXNR3sQK6;BGUQcd-9KV$J6ymBr*oCE=%$4%Y#?I<ozwDIrRn46;PA(TQn&F$5l$cTmI=fciZ=n^o`}Au1wub^=JP{_oKYRv`cLlmW7yK9'
    '7IA3u1y?uEF&}a4vSpW^iBi)dliAAKLTiB$RH%jbe#m*=Xt|pS1`}$q{H-|l`@3hGE<2Xe*amI5Ap8AbX;^qaVo$D6F2=T%p}>S{4XGB-`xHah`_1D>#-a-('
    'mDhJ;lT<Q`e#dhu_EzrAwfbXt8&fS{5Ocp8aTUSivy8nhsU{bZQ9?SDfdxbv5K;@=5%`5Rc(>HcYOxq*eNRDpA3|z_G0OiVi2uq7m4arM68_#vngvUq{HPS0'
    'w`o(YV&Lg}$<jo*<9;PS1}M<1%p~R(TR}-HOW{nSyn`sqmQHNVeH20>`cZ47IIuR!3Q)sEC;0XXtnQApnoVF;=Nw+lJybEl=E709tv?_%=E`hdvd2p$b0cO{'
    'o{urjXiXGz=_fHJl9Ms0>5`Jt6id1Z;u9T5D4-6rGj$1jDh&AudGa!=A<sz>zsnNy&JZTIYZeeJQ7E}-OCD$vVW+Sph1gOpAm-?NT+Cts=<WhNh11gu;o73m'
    'xR$W7(C0Qda=Ae*nK^}k^9P=a5)_(#x*dx1zPb}{XiF<-KJ8rbdc2e{7MW=xhH2b3O7p2NvR5CfQZ`+bdv}R?VfXy~W3y%Rh*BnFBdldz8~g?)4tHFwAv$-O'
    'BD@BhU{A#=xHS4aJEolM@nmw8^;P<LLfS46e4-ENW2Q=Vj0k_s6`dHSqYokoSeQ<1Shig;45L25GzDgYEU43-cF294!?)+bslv`=;gQTD@$Oa*U0a_mo;OBZ'
    'fMynPS>a^*5#OeT{iz$yEYA+eskvdL`HKVcoD9srA(Q%WD^Q!VsQ!T3v8p%*K^B!cAzp25M0~7qfSxypfe6ZheKq>)c%@o4?#z#Rgq5GGk8<}|Ue#bBbVKu0'
    '##Oh)=fHru({q8PD68*5g%FsjbOZZ9p4WTyu{e3RHuni-?H}<}VzA4%8o$zqFfb2qCD9JYS3CB5BX-0fiBa_xQ6RL)7FWd>TAPcDh$SkzSM2oGQDbQ}wKo^_'
    'GBCg%Dyn!D;sQ+;sn!6-AZ*Z*8J2Ko!9!9-Z3Jy4V~F=cYV6;|HIww;`MY1ECP8TzXwM)l=Nv2y>H<yBToZ1t^du4R1_<Nz9?3VnYj!g)*X5X-+_+v7_5S1T'
    'jwK#oF#M@bc@o$LY!y6Oj$73y`+qO-ywEc<)>@sX25`+<kw||%de!2_r6OLyEF|D<`r;8UQe=u|An&^%(g_<N*+{4o$Dk*Hn)4uTubpV)u<>n<p=*snYO&-T'
    '-p$yH9*x90{~?Ex9yhiVLd)RX`U@oTNshhrLzC^|($d8naE80IBa6|4E=+Hfql%b{b`EX(&#r%~D2J>bMBsL>rx~*NAIUKhR%^HnOmTvKTDn!s69+65(}Wz!'
    '`YXXrL4-mCCjdJR`F5f(Szl&65-&TEiT|LE5hKLj>;NS~HB9p)B=9hl8XQiuz!xteOI>mXEZq<hI|J)hRbSV;aFR5VTHXf5d1H04Mfk5(!%@A=pguH_YGG5H'
    'dCHEnD(id*&Q8ZG&nj;ld12e^bQqF`$Q39Q4ouGFgOR}+SBE9M0O%@wCBbAeh{(<se!0L*yThw4Dc$@iMjAz+n&(&V+D4g_%vY5?K-Do%=V2*}#_tAIFk5$('
    '$P!mGe16Mn`$N0@;P^caOow1S{T*=I-Qzu!*CYb`50yE1WiKE=f*kd>nj?%#Dv1pIdW6%FfN+c2Et4Xw=E@wj9@6*KGKs$tOwy4Ta}q~9c{4(h%%A>y;NuIw'
    'mT2ligmy1+{I92EY|;HwA_um0&ZR9f^{%16$e(tQOTVg>k4NWop~7?g{xfbPsgb}`k>(pGbC3ANv_^qSKgOzvNHPy3#N)a7BQ;K|{z7-J-S)IGdRh$8cG&_`'
    'FK`@62kw`27App~OjZ)JQ?IIu?W=GVk%3;TWid|`{9t7sbS)4jgjJo&*<8&!<TX)U1E%qtAP?$mB_~>)Jy4|K+FA=JFg6s^n@0<gU`=S)_PB;=?q}_4c<0oB'
    '(b8e@eGgoLvxMjdo}yVuujUyJ$mo&jw^<5DfzaKmC)?BlBNp*~T1QvD#Q|Uz*AaTLYswsnU&JBr+vfIFuSNtb&fRR%ve8fIC{Y`TtD~r4AfE#5o?|Ocex0xv'
    '#<$+kY16W7&cy%gV?${$1gU>HqD{_z=p528K*Y<+yY{9@bmz^=e#{L+2*hrL6Ol=JV27FwZ1`_o!Oq2I{7f2A8!W|_+Tk6m_g~Hc_)8SGCJ86pCn;=;v?2Xw'
    '*LO5!!~B)%58C4Cq$8eZ|Iecq7WT!{X|uVEEF3@IQy5~zk}fn+9+O%k?`mh8n6N{%9y3_SKNGxA(wqPB0QFP2dxifh9;-daJ-Uq@mA_MssRpH9je5QJLL~l#'
    'EPPMyR`6!DXS{O$4Uhpac}k=9o#qhs=&kKe=Zv0~U9hd61bFC!-^^{Qpjml*0ByG+J#1Sw>nT3*Uu$AA)^qRB4pl&WqrEgoALAMK_kuTiH87G~P=okIK%&pU'
    'ec#NHrKtXb>2Hse(UzZEB^~QLCfjWZSF8@PG&=sDFM#Y-7*nyaO?pce8q6O>Ki<htYC4-3>)Su%{Y091e=Cl7r<DPaj?-9e+*s_cPD>G;6s|bnJihYO(3bS!'
    'gjIsfi_H?Y@<m$=r>w%gMYS*GyMk@|*goOqd7R*fl74V{4^$7IUG>NBA4EjfF3O^_0wk)@Q@-vSZf>(UrOBj`Nwhu={z`=~Mxy+n9A!eb_d962MnLV?vg1JE'
    'unZ|pAB95x?p9#?XGbI??$*Cmy24e`tFC#M`EY`b`_*=FHw7KlO8h>%5Bvw^NrM$avjBFQzzA$oMefdhJcSl**{ORqEx96Abzz$7Ize4g0|`jn7hjE{qq;6w'
    'lvQeFUZTw97$m`1gv4j@Y9g}rmTsuU#S7teLNlar|DH|tlGD6hdfYHlm5@n2j&xMV=Df1VxOJ9|5FU?S^1*A28Ics;ohO4=V-*W;ACFCdsZ+L7E{NJ%>>B59'
    '`B0SCfjw0N-G8Wy+3i9G?tGH=(%dc3OhQq44zo9ymDR0V=~*bOU@HFW;X9G8l#>QYmB|p9r|ztj!%jQZk@?S0{}HmYHqCPuk?6KUNyRlN-#+OVWvod}5^2;P'
    '_I^?fEH@x_9#xkhwpO_{u|Zgu^rh;pPIm|){d4>ih!?(o5H+Zl5x$9+R}4xZdlVe=DWf^9H9Oog`2k!}G}b=JaDUhcndj@csOIB{fa@%(vLhEB@EJCbaq_dF'
    'vy*d5s?n5Go2Mw3;~p>_w;wXRRN^|rbsm<g_@)Y=86=jceWu8bdl32SBnik(f($kVi*=JSL%p%u&u78T&WP@H4%whJb?P8VrNurDT_}SNYzlTwv(E67u2-@V'
    'Us=F^!%V=%jM}dO_QI0mP)?-G7X~51ssF5XjtGBLJaMsP5!CfD4E}l=U@*Ut!CQdrUfCFO<6XOx!UAH>&U7{T&nl8{=Z<tCmlt5e51Kk}u3upl)yFSFMqjks'
    'y>9t8Ijg#m4$chaJ=$7Eu;_L+54A|=h2^CX#ZE@~BWOXHs9J$va}ST1{(NPAFGFq=oOg|zzu@uu78(16{p2TQvVcM%LozZRv8y!m!`ymMpJcy}UIXXcUoOsy'
    'M82HV+FeGfn;wwBs=jcD#3i?8#L7%3*Bss_14zvl^@+E0OOooycXJ+fW<XgZD+fm4AeKa*^JnrZxUUWl@=mN<?I-{;l|%x69;uD%{vGm0;+^B%g)fh920?Z*'
    'ou!x}x4i(EW*dRDI7Xbn_rzqwR#+MsGJV4<bosyNILw<K^ulNO=EZYRS6d+TkL5{&Nz7aq2FA`VI0%bC4HSDdes2+`cws3vR56`M-1j|6?tRbCq{_d}-XOHP'
    'NWTon-ojo{g3<A2htkH1LvhG0G47QsP20B}_>HSgBF;UcItK0w;}-Y<blZ=!<somd1Tr&)d_P~Y3v6^QodxEhwN{07jAw?M#c0FhTaW4YI+ip?c4iSdS82!m'
    'cg24`^Zk%`u0zHBEYyNRN{DO>IIS*;-MWXEOz})6i17Ypfa<n!>F|nyIh?SpSncJa)-myuBq2}78G&@75OZ@FpIwZJQEB^Ab?`Q`?B87Q_+7p{`xSRCJw~DQ'
    '&*TW9%E`AbICRFW-w=VIN>}Dbwwz)Kfd8*xe<eqKJ-?+xL5LPavnm{g&5kXoG(}2lkr*yL!ukD&|1N|kZo}u57@eGLELC9Uh>VgBIw%Gf4RtcwPoG|6=XbWL'
    'A_0IN7~FtkpWf%c%zni(T|z$=$p^0cFCW>gpDfsV$&2{kCCdS_eayc)CAL%<x#G>CAG-4`DsNIiNoN&}9rf)|F9t-hb+EA%b)o4d#npEv>w-}5l8)f64iK9g'
    'gj8CI%j=$BT`UiBY?|MT(8(%^AppF=p1|wpyS+z|o9u6ir0mu*y7rTb@YVV6Ev1)I+y02z(2k~76MTt5jO5cDX)49V#=;H0QSo>L$={AJ9K;!yL)q%!G7SSo'
    'MDwIOR_cSMTx`21A3U{BhLE()=AKO(YzIk@_e@(k2XUy{L57@9b1Hl+>YfWJB;aHFoim0O=3Oe<6n=^-(Sgh1?pbc$+0&iKHjOG34*UR=+%@6meUy1;F~95<'
    '`D}K7f0lZ4j0tI-i+UP~1R$%}M_Jovg^ldyqrJ}z^U1$VSR)(7%|~WFj1*#x$vTP1n{Uky39L%BYvM9EB5YOgrfI%&)_3H6!0fM@yCR<NP)|xwY9pO_JvrGE'
    'H#-0Pc+XU}ko<Jt)az0|^j6>(Q;~QOQNYil(%WE~ki@MiCx^9!emwXyZ0R)Y%PYzLHs-C`1C>Z^#j{J3Id$jmle|{f?D_mAwm+)1^bUO|oo&oWN`3Zn88hY4'
    'gXE>*;+fW(K>!>*2j?%MFTvZM?sKnGKBFmMq&K*a3qUNqnjq1)6Rn=AF}bHFkHj;C@Ca?_F!fJllFU%lK~x(Yc(YEn1)Hg$%vi{Lr(g~LY05F#y`S-z4JOSq'
    'b&h+9IPX40TH2eBdnooe-BtvyBmDnU(@SHZU}ug}EK1wsZ`qfVb6%OIgXEjD`|hS<U<1w97SPXwE7J)3`89tr4__;yh`hsjeUYbd25~G*!S1Tk7EJ|jw4dCf'
    '2BQ1%C<3{TY8w9{C)g8+rsf-K2!6_)K!u;ZW2b%~*~7NwEVi>WTM%pssw%SsWyD8PaQuJ;;3;=&7eL}#FYoY;8SIJzRz^auqwUz&n>jp<Pr{-&Lw}Z($lR}f'
    '5E&v)>d1~-db*(T`g5fB=I|SRw;fxw^oDFr+J{}hw)kz>{B^%UuEMqk=@JVm^@7lzm+(X)Kj3E~$xf!*2g*w}b!Ty_9pd_{;Pz0J`<zU<?1hCrh~db&*;({d'
    '#<y8yy?${h>#+%k+J#S-xC@%~{8RrmQMvoU^etGk;+Sa$FbtCfan&%Jzhj;*;Dj524qbXlx#DsR4u7-m>;_{*1vAuj(0ftE^SCrN_>WvnVEq|buX%T=O0tPM'
    '>5+7Wj)MVFnNjTN{!5rs#ab!ibR}*fSry((E0`Y|e@PQ8t^7jH;sv23M7idg%mX%fzbU@W4v4YUMtvb;d+W3Y%%t|M%wyVz1fK)mYYS(wddqm^4^Xh+0bnG`'
    'N!Kb9gx5!qvLhW+vT?WnLux`=TXx>JSp4N7?g!D#;j`CD{d@km#ti&jLh5{+MWSra>VvB$E=5LH;m?xqb)`N?R$s3tAcQU%Uxkh`)xT=ig`RZ6GKzZzV{7qH'
    'X?QFx;Wft(t1^X!HvRLPX;j}zBTUJ>?3Hq-yQ_PFI;8G@W0pUf<FWQHa*^LC!`F&QeLh8WX64kxV5t{?)w~x@8f)6)4q$yHZog**pS0!+>au<(Jg?OY`jz-2'
    'qYb2_Ph1qus%8x3h}8lDAHmCUt=Ql*?vNY=_ovBWXOk4W^6*67$q3a-_G`SJCDW7cxX40KPthD7FcMq9c>^!j^2D^8g5>AqS%{LvX}j9aXX9-fhV*f1_o?9&'
    '671b^NNRn82_H&VJvC%yicbUTc2xGqwELg$7q;*&Uj2!HNGVCHM21!w0)yT<Kg>6HrG6fUr|(6eR}UgNnqb`hfV0I5j$3e^+U9?#(@nz~xIj-r4tlZSaRbrH'
    'Ws#_H%(M6UI=#A$f3mEL!^p__=Q3E05#ed9e~hKYQ(AGYp5BBrV?dA9&0A-%<guJ<I4GBd%FR%E_L9SN0H~*7CG40rux%C`NK?i-j`9ruTaY5LtS)wvElu1`'
    'pxK45eQC1FgoE}^>dF(CfZZ=odcQ>DP~o9ESh3H@up@)y{dU0b(HwSNgWHmN-K9Jx$UOG@3*7Xo1&@F(VV-mV4Cpuzj^uWe1{%=Q;;5=if~C)i?`g97e<5%v'
    'PmTPcF)sT#)uB(d>PR!-evOm1iW{q(gr=k$%BO@3w54S5`DU>ivUxf)AE}M-3ope*PvP!wTCq9D<+pIusFfjYg4;OaWjqHB!!zsqi>+yOpQEFp@9N#dhqLwr'
    '51I&*-!#prb883J1(TWa&0VQX62;Q1`I{|&S4Hzk$?Uaem&^fjAAh}iVnrJkkGy?Gbjdiy8g*FH$;50x&L5~L!KZDiLL-iBw0sqdas6qD?aa((M6?uL-}P_V'
    'qfQCEEFx@;4JcHLoThLQ3;3;Ud7cu~NM{myS5#6|qcUEfvGChpa|#0}IoKjLcZeKa-(h2jwKJ9u+<$I5P^MC7e#f6rkatVdBCK@mR43=<*DP*jhM-~5BAHo!'
    '$!o#wgw6y2+y|HlR9&GC?zn|{^So^(FY>VoRGk(+ci-$^FN&Q--N8b^cerWXeIc5LoUN8ixE8c(hh!m;MOv&ii_XQ2?yterVcZKww40K5>f7X}ue4W;J(c_|'
    'Iez3orJyyphXAk7ldj*_+L;m1^47RxtNnWMBcR9!6>0C*EMObVwLS9BxwzbpwZrki|I~_;P2;~Nn_X}=hT!#&`PM&D>6Hk(#Q09(29NMRi}uTHk=sukO#4Oe'
    '1Tqj=Fi8$^>FiN=`;8DA7CzNbD_oawEQx}#Ne$;BPXZXW8vf~(1x~Hct#%p4_Z#qcPZL{&o7e!)trTc5unx?3k@E3(&^qeVjvlu!u9zd#`%mDR*VB}tRM1qX'
    'jDFk*LrN7l8ZQKPLV=Ms{UsU|aieTdntZD&iz?WYX4l+MAgm}id?HU$8}GNAGL(=_Mdbkm#Y=Z`of89Zt->_~T$3oSyn#|?^TQK#(p~0`!;@kr*kwE-fRVo~'
    '@`68==)x?75<zN}EaPGy_FshKn`(h#Nghf(X1}Pgm&j4AD=SzIO{z3YL-V!1NRB2#Mz1S@QSB|D5##zqNO+SBrSD`F$coPp6#wouRj;B>X)For1jp!KG`#!z'
    'yRA^*8PO@{N~A~U)%~>n4EV9B0OFOkZ-U*UfV=iLDATJqQ~cksINmb@jEmXUB7cXr4w6Q+|HiS7W)n^#c!7Din?>`i4<(tdfBx2`aMjVOi@X*K>O^R!2mllo'
    '<H_I#DxWX5c|U}hW@NyUTY~|Dy@%>AFspc4t2Of@dj!;exfY2K=Qint`CnOs1Eu7CsgMUsBNBh@RQ<=V=~EG8T&GpfhE2RP-Es=O@3~a%!Hm#ICjF?8n_6})'
    '0zd!+uz~D;3IoTVo-k>e6cY38Ece0y0hm^7^fb@;^-@0Z${5K@m^0rnuq(l*0$T9DE~@uigGa`ijyl4MAl00oan8DBX)U&!doS6^V?Ossp)kN{)o1cwMw}8C'
    'OJp~Dm&BK)0gwI=bB4s$ZLM=X!}PncODa7d@*^X{1q5T*|43kFQmH5n&^W=RJO*Cmp~^LN5A&~*Y>1NmAOlWviTPjDxtU$=2sCSPlbp1lZhx17go2Rshm@;g'
    'i;urR`HK(BGfSm%%Ad|Y2RM1bd56EQ(Lb`>jq`qazgWA(ZHZ%dJ-N}b4<(L=U6x|}qd(=uk+B{@1j|x`xtrPz`EwNGV<o=&O5=3p=86G>O}fsTmF(@k>cTSz'
    'q-u_$<O`4fvAqkcU~(>;)9kclg}gX%6;xbipO~NZ>8$gvD`9olvbpD3C?%~W4*Qg#Gu%H8GCK7oZ{!jP!Jpfrp@>_vh*rr7Mtm(sG>$cu(-Yk@k!hP)jJflV'
    'bh$W5te_yQP>SVWVK7@D7gz8vn{seDghJUNGFJMkyhMiZr5FLXR7|QGb&z{^uK_>$7EJI11RI#d-A*?bE_A`KTB^(6j=JaK*sa3U7S52@<QZtH$REaPFT+hU'
    '5a6Ebq1J~IK56yx$RyF%+ZYA{&!A0HT+(||z>T!~URyY#ua6x_^t7+}cZ32?!^%d08*RI!$|~GQqR0?V%+Kd>H98`gK2sQod{8QIi>tj@ib#1&&qr=3R)5cR'
    'qQS6VxBB^a5DDk;VPKRAK4mj|?i3wSz8--Xe$66W7YPN|)?37f(>gk11i%yC&UsWq$nrLm%5GMTfS#+JPGlL87#^giLK3SUKrNvlj-(~cA+}DJ8&&D8k*#UX'
    '!ujB+{#)-7>t)JYy!JQb2J$gg;uMKsgCa2iV$_Ct+?)a=GHrmSn(yrl8YprsE}Xzk%64T$tKFyb3@=MLsa=692*P~w3-HJd14;D_9LOg%PGt7=0w#O707fUR'
    'q%`*AdRFs?!p}}Y^uh(2W2R)e{yf_{OBfjEg+zMkR<mi|URh%^gvke?Gy#3Ts10K8E>J&TJIv^jI$N3KZ_R<uTnybmqRIqkMVln+7ar?|*z`44>P2+}J1W+R'
    'O2AVp(q{j03Lmv~YlVD4aCFs6z#-C5|8&|Dl8$=ca_YylefZSmXVV1}mDInhO9cRAN6i@&!MhdK+-Qak!<S<~)_Ni$qL4PN$HtTp(qA8j8F+=t5176K(!dg*'
    '(Zd_PlmgAlxe8IinujH{n<KKg;5b3xb5@H}4&$*FSZV(xA*{(g8w6;~AKD}|7bvrZ0))%_EF{{Y4XGKL6)BpHFphWExcmd>ZSJ1tt?<eAIy}Muiks#34innJ'
    'H!Mm|GI}ik{z}DO?0`60=sEmFaFd;o_o0yi;MoCnE~lp=rbwtaCzMSP*o~TZyaW(GWCqMPo}00!%5Ib{!>IUL#KUe*JG(gKcNz*8%+v#!xE*st05vHWP=A{5'
    'HB<+OJ~g6J0x9|pEzyD0Z8t$ruC6U95~YN&b<^j#lNH}2-(UG}HD8OPk-i;DF?BxPkL@DbZ%ct53Il8)4P~p;PHVJz*5OGyskVa)ywLmr4pn^1kA+Cp;SMaN'
    'FC38-wb#?P(U#ym=yvVHh)Q92>wr>GAip&d)HJEiSYxhkiiHMLc*^|Y)#%B<I<KeCExt36`@c$mgEbOEz|N779>N=novyx>1LqgY+FEajg4bZI$#WOdSp|Y%'
    'h#gvF)h>Q*tT4qu=U07xGxiV|{oYfeXaq*-*XBaF7Xf1B1U!lozaAFem*d$|$rvLti~aJlgqCDKRacP>s4~Dr@qZV0uty34cS*&MP*I|hipr=tM!i&?fKqXG'
    'S^%Q)Zn?GdH@bpq&_FBNto+%@7aW%%DjjtPa9ysZW=jp?ng?E%7Zvqz*sl?h(-$xIKf>)d#$Kh_3eT^C+3vO;EV3)-dDbq}Gv$f~DOuaoW5vhv6)l}H<)g9J'
    'wVw)cvL=@vEYUfqM1kuFy_PcoQ4rr}Frp}dtU%968pC|m`AGee;|QUx=B~?vm|J63Pk>C%SP3Oq@qP|To~<>^4r{-9oYq~>U7aJ_5ix!|=|H3(a!*Mq;G}st'
    'SxvD?B&7lzTMXBSH}-wwSU2N@&D&~`&+-Th7IIB%fKa0v`AMa%CmCwT<o@a`m(0|rs#nUYR{Tr9w!hG0)Avhd1nW8_+$Ao@%{YZ8UP_LnLsnTq%NxqNTp;o6'
    'plCPmK*uBN8>DT7nM~f`R{wph@ZoUiDKi&sae`9c=M;<u&rN7<EP|<RT;ETf)NUl<di-NbqhF{i-N=R1NSp~TKFYniQE5zqoy>J~_iR?`Ov53?EiZd0(ajF?'
    'KLChVv@qe`0`@UpBV^Uv>BNg+OdpWxCq23o4>7cxxAl6;U;^wZ)VQ0?i1rv#$JqESHqIU^;@1f)v^h57Rq&<+ZbNC$#R)})tCKyNHSeYZ^SApd?j(co6Y8_V'
    'h1vyn*_StQMu!f(qKxFrjBehqzDyK%iO`;Xxu}Y{KiD+TA308vuQ2hrjlQ;8AM$Q0_XRE?_&ROM3JI|8l#9X#t<KrD2Bu(m7GGBQTEC`>+P-4o?jOin$&}tn'
    'bmPAyhv2R(usjn4k5Z<b3e1m?wfdd#EC9SvIATQQfI-w^fm7XRQvoGsR=($nAgy8!lNXeDySw-YQ2H^&#ab2JZ`fyo$EAAY8CMvO2d3glPn#Ou!sf3#k^zGa'
    'n_=DNR^E`en2V?Ac~7N-n0q}zFW^aRyC|Kn!Z8myjl)rs;TYx7=9a!7bYy{{@<WHA4}CkDKE!j1SkRcE*{KA!FTyh68kucQ6-gAp=PZ7V=>JbY!j@Og=$N$~'
    'qFHw(N`0b>EU0xjRhVMkubp73ul*`Wx>L<z*VQl&Pp$-YbMcD*4#|oe_8^nsajbOQtZR6my^CKFj9@ni`sf+y4=%@p@o;}_=MzoKKv|5Ex7eZi3a~P3o>MuI'
    'rFry^-+WuX9B6Z$<q&t(^m=$fqHD(k@Y9Efor6rsykSJ+iCbCNl)voU@s=K2AZRF2vw^YfgZ93qoJsT({^^0s&ouBDD*#;sjQh_*$=vgd1nN(Txev|1^dDq>'
    'ATokIbj8txl(mke;!{I+R`J6$_@hlS=tc{fUbQ#5LP6?~*0(BV+=||H^{pT58JL9ynOJJopKyM#f7#!o6If0O0Wb+!7ffK~z8huuLmvk{?&&^gfz>s~BXF=f'
    'CMRaLQI^O%kjtb@GC+9W75K}&50vW;svW@$sM`F}pJ{iXskaY%KHV0+|9nD4|BTEeep?~J8lR>sR>(-XJWU1|GJx&hveR9|fhW~SUBA=`2md4;x3V%m_klc~'
    'X;GDFag8jD>$I=q^~|;I_`L~~eQYzFCSiLPKpaXS37!Oas@+5lXF_Nao>!HKO!goOEr+Bw&L}hXMO)V{WxJl%c*<cECYmn6&RbwSWMaIXU`Jf8EVxiFOm%rT'
    'AUZy5ckwjt{R4~!V;fHPE4vWZ9^`utlxIJ0Uh*MX9tRl4%_V0?3WH<la~dwv?gUSl0udZTYK@CKYj=)!6&99%7pPD^%IV)X6*$#*zqygB;QqGqsCM>bYfZX+'
    '6!57MU~0SdNkMppaFydNG5r2R=@8IpaaJDDBL%-?5xL-es>d4r&Y3xt;SjnrgdIy+kb-<XyP-d)hpD(Q!`H#Ftgfp)Uy;NwZ~@h028_wof)YPrw}wPWy~Pr}'
    'Ha41Vee-&k+q>v;4BRWy8pwW@>L|{7*N`4VITCWbmhB#CrlTP!!%(?%pW**z=}onvoO|uUhP{Rb#1VWD&h^yW3-{`|w|PH|o^2oqqKyP8*R5nRlW8f(M6Td0'
    'WlGjoKUQT$^D4M5p~8u8Y|$T$8bg?exUr#-;29s@Uis}3C~!mE?y~T8mZXb(NN%~o!q15x9^*VRxW$1bx)}EHdI)@-q2~O0oL!x;9BIO`0td?{?MChH9=BFH'
    '{81yqQ*K3wRK&UQ^2<~hg~;UhV67R^*?dqOmgUR^jf~D^mNQP5owae&SZ=ie;q98IR+CC52<6qvlGwuLRY8Z1x;|7@lD1fPR;A0$rv~uDt+*h^P8x9p@_7jG'
    'Z4<E=7UDM@hq*$xYyI7fbxtxKh?#x}G(Ca^<sja|Y`R7iSRCD<Gh>at9OvH&3hBX?lXkY2Jt8)+#sEzQF!<3+XJIyNanTs8P?~f7VU$<nnak)GuF2jnyrkep'
    '5QY9-+gP<oIp{AfE_6Rxd3MJ6YLh2=SAxP&Z2;_bS+G7WkSuph%of&Zq?i$}j`==K6~fXrUNKVab&r!0-8N2%#&X=g4j-!(+dwdu#izD@^Lh%wE@Ueny$)W$'
    'b~x7N_YYcnMc6ygr^nV>K=ZVfYYna_E+SCix;TJ&Iof>5hZ}ar(2skEupLK3xH~f|A_q|*C4h_FxO$~BU?TvRLSEPQajG>yQ~L{PikafjumCGu+t-zTk~_9_'
    'H*hHjz%YBGHqi?ReCOP6J}T<K;$7-1*A$vY1`LPW{WpXg$~=a%I6#-l`;7Yeoh;P|fpcU~nx(oWHuww=<Pnzale0PzV`z75^$t)x7<<5#IRM*!`>%w0)F33k'
    '_^<UJ*o5gOZ-gm+yc$xjmqndHIf=hReP;4cComX5-}LF@jl`E>h{4>AtiiS9q-LKcHD(l#BBn{4AYs`RGIA_|RsHBETN<+V0K+w7)YAG*hHwp<!g|4XL2^X5'
    '1t6Eh7|V@J$tmlHOFdF=nie?<)7q@+sQB^LGMbY&R93k;4w{+Y)Yjf?IhCb6mZIs0;;^xWK_P@o%Af0P6&WBRPIH?kj8c8cAs75iF0Y^R&?@rc<5FfrJq`AG'
    'RcmcNxD%5-t}=8ZcXhe}@6BPbzZ7w+;(QAf8qxlwL8cR-&WA!ik;TTmAGr1~pr^>o-*>ig1}$|0-BvpeD}UX6DR|MVa&Bex)fnQ<V~X6Mgml2CyW1GFXSWg1'
    'Zg7b30QD%O_W1+6RC|bCOadLa%h+`e9?KYg^Gi*bcTR%siy}{At->>$-vBx}E<OB)!e1rCDD))XM{GtyQwZjR;IxUpT*cPOO8p6+$#<W7^T7<RE9@Crun}Hf'
    'Q38|l28J@N;OGg+p(ez9ZeUN+5OGLml!GRm&N>j0Q8CpL6R8|H)uS%uMnN-?y{&Q-Y)UI1pN+vGs*dE5Js<Vg{s-{K!;FWmo$#}M+LSy!$LQbDPLAC}?E|w5'
    '0Sg~rLfDw?+*D}7LnW96hNkE+8n+3B^oXIjGEx)si`Cdr`z@R8TR<^EJ6RK}t8|4Z=TI{&=Dl5oO~-z<b0iKE%RK|1C;gYuT0kWJ<YHt$uCzW`4^PAnm*RCg'
    'Q;(*3JBQg9{qgKRjM!oBp()=-BonhLf)SFI63P3`5kfl|@@S7$l~fyGPz-jvm-;?~of*&zk2p-wp}u<OV4*wM&bKBgbz56h$jP1P1GMnBnJm`<^$=fi^l{Xe'
    ')I#)6Iz9>!2qtAth2RI1LiOiQp&~6RlRxstrO!dCL>-jS%En9(BAV^p0%5-C?6I6`UXTw$1l?2T@ajNP)jiyoGiVeid+^~<-su007AK{rL~kSfTNN9{9M#G{'
    'h`Wx%C0*@s3y@c?R@JXMrT+6s&P>;4q*Z$4ty!I5;dswInH6?P2A5Azq_ddCT(3kaX4OM^>ovX=FxzEfZfvAq4>VZSFqing{))8WI~?6_Emfx4gwqB@c(++m'
    'n%jPCjU1qV{4A~Kw+URMnUwX#cmg3mb8BfCW{h2k`3gW)Y*qW3+B%7VaZe#K;40R<)i$}A)}yH1Sn;uK=5zH7^E@vQ8+OW(R7SA(rXi{9Zw{Z;V$bPadYP1b'
    '2P{`%jQQaTs)BcSvsYOm#8u)aq8r)xn*YAo+;T;zqb1|`$c8$(Atx6_0og@6;Injy3%0pDkA#_>9A?*(9O9y=$$i#xMC%B!P||j|Aln@l)wE%tmUF-Hm=TU;'
    'd4Ott8{ZL+RWWXNjwa5b#M&#>&&;>5XB){G$0Juu@BtF5&8s-)80F?st9vdE#*=fNpv1mf)ONqOY<(u<vt`$`w<4uNnSf~N8GAetKZV&u@b=mKX=rUa(MDlk'
    '7rQTQ!&M*IsRUrLTC<9-;2FLCxG4$2VjcYabo(;_&9sj=axM2~TBhw5bYS_Q)$O!bk*B*f(TN8SQiFF3J;7T^QpY^5pX<_(HuW2P7@fPQl8YQL>TxsHU@xyR'
    '7j7#&7(T+KJ4UPV>zlYylh1QQY>NTtiq6HSdnIt(bTfU^{#<WJA;iQM^$g1EBZgEsj3NN}sxZQd+@Om+L^3_MD3v>%f^yzn>L1tJjj9vWto$nMt<sZyFzf#8'
    'ub?qbUI@QC*0ev)vCbKTT`GM?&9!L`K|viYFxJ@k)rkEiAC)<BoW~EF&%(cp0C`cpnV(H7^({_D7To6Ih|uTDb@Dg<o+d~wfrYmI?-Wl;_B2#U;xxFpZSG{W'
    '7*cZx-}0-(c`8i>;5Z6WQRhB_N4h)zI1Ee^EAtD*R9KNLaR+iSzoc-!cd@3nsMkim<iW1Ku7~$e{H)i+h*w^LMTIFSBHv4;`Vni?!vD{4?j~2ub(CL@61KPg'
    'p*TE?{DobT{U#2@@^@sxcn*A5;$G`pGH4Ag1;HX1(N3Mh_~RIko))W9l~pnjaNwHPQW7KG!)1zowF*y&n7p!;2^T=2K!VjNPiy4VF+OK;B?%?sq-KJcKReI`'
    'vg<~DNy&-eMj&6dNUq;R4RUW#SdpIf>0SDtpE}F9hvQ*DSdY>0EiPRofa2x$_K#)uue#BsIDwgwiK%|4WV$R}zrsyAqyH)VjsC8|?>c(GGc#GM8^w^VEV1CK'
    '4}@+|m>yNmBU)uhDsuKpKdXdqMs<3i42zl}%mY*ium%Qg$b$B%qXt#4#LtczS!ugN6NGxl41ltF_fH##l#V(8v(dJfRrz<sqMBgQjW^~^6_#X(Kof1mtCbNX'
    '-i7hqycbZ?+%8e?P-3O~_*(M_)6-rFAZX*y*-~8g{*5Pi1zzkR?$HRzE@If@VKCh{=CsVT&N7sPlo<0!|Mvjzx!7iokiloG`M^YLTd*mg75~}&gY`qZ-ai87'
    ')o|l<^sjGHCKYmJT%Lse$*n8}x@TNtx)S3s1@{}wr#TY9w04V}knN}HrkxZDlc^dLnsHlsTO?OQM#L`ZF9(M!)pbqij69?bM<22>B~oVE=ydHkiDo&dvjuM{'
    '3i~LBJ1SKOUj(DWZWYFVt5%QPATm)mFu1P69dhqyXMZ^*J;Tf0(JhR;46)Od%WUeDXs%@U0=p9|s^1SaJwWkG{ih9(z=zuZPQ(SybL<xgO#0bbOh#V%lUoFC'
    '42%h`soi?87IccaJI$y{Xg|r{p-#FcX~adKy83x-&}FM#^=`?#d20H%CmWZUt-a{a1&OzDzY=@g7#fiK(j4K+&_Sh~$)F2xb{OBUDlO4tzS?etmenwHJ1av2'
    'YnTOt8zRt$DAo_<tk;Rmy6xHTCo5)ZL#R>ojXC3!zlYU@{y|HZ&#+yn@L@G%)Hj#AnDPwje<fn_{6rS<{n2ii>*Tb@uO~jdyczh9h4OBO#kKhQbMhQ}Qbtf8'
    'V|#k9gscC-G9Us_H@m>>(=Ds2C5@@a4{O`%4t@yc8TDS8ZWCgUd@-Wk0ye|o{s!0s1KfN_0kp1zTx@u&yN0(<vdqk18lKrxRAI&G{qezEYPp<}MzKR2*u{T?'
    'T^@s^iF~{95@_<J0q!u?@y)`5FLqQ<s%xnG8G`d|6oS}Ojo$~R<&P+|9}4@&@wAobZN^#edGKU8dUuUz<nc;$*U<l`5qzelNZeuW7s<>}KGVW#Xej!PI1N>N'
    'o)CRmx4_=$K!hUHqTkCkxb)I+NbXbPocVR66vm^vlOX;I@&pd53#>Oz@|4a9o<4=Rwk7%IfDF3%pWP<9ofgx2_RaM{!7DjhhSzCZibU;=75r1|Jaj&Jd#8NX'
    'UBUAl3%sI6cP9#sR1t<|Ez7GNs+5JwaAqvhYEtEx&%7~lMjmh0P7p~CC0{X*pRR2qz;?{db659pb6B9AT@>?hs^?1PFnDWh3c!?HSa$_Y^PkAn{Hv&o&Eevu'
    '-7kL6+7Mn*O$fN`Nn!y{dCz;yWeWHwv7E2r=FcIOG!@^<&b3>jU$e0n_YU@&lC+k3E869YC}Kh_+EGhh?x?dJ>)h^Ppt>YeZB;&2iUzSTKP0DAHJv4`M+0#('
    'S(C-;w2fOcJq-`(Gg)gYrHuAXRd2Nul}#$LYuD)qW~5HA?EbP%S#UFiYLX}iz&cd+p|}<=4Cr_XuVTPAyhCr#IfTYprDKB0)rW5WZkq&qj5byj(^=)N-${-|'
    'TVhff0=Mj?fWd==x5r^$z)r&R1h{<wIj!{IT?aJX75eN%%yUTJS@%pP5(a8M<+EwHSD(c$j*?gMEbVY*5_GX)Hh;g3^T;wAXfzJkk=4_Gu$Q@>&fUm&F_{_E'
    '-w(JzyTh^HZYXDlu<KS^xlqXlfvfz@KRF-1bm1%4yEH_e(+jwvJ@gi`u7#+HulA?z>BUN$N6R(s^Y9Xe@ndei*qJkLV0R%Ui07>SS6^XvJbapZG%N`+gPRG8'
    'adNGTZmt<BAkRn5Jj+L6YLehTqCl@tIUg)9L}^HgF7aE*d>1O8bU0?1l23*8I^owJnNPqWedhD_zY`th_T&cIe>o^;v{%Uc%cKAK(uV1?=;Uh$I2IDND>G{+'
    '23;tC$pDwNtwEd(Meg@q(fP}?{pY6P8YnVgklwj4@;SaBd&GD;>p74I9)ydTzjrel9rkA4tG;j$2V>Vp7A{Mr<wQYYyHw7nrBpIaw=T5!$U*p10`B2yYRZjL'
    '0fJEUP?_3x=dH|nn+;u@{!39d*kx{u?cE{dsne^AW-vxRTt4jg{#LUEz&&c-Vv=*BR)x3^jv!{eK(cUU;p&D&OGa66;S!Wwnv&;#wK^CfZHZN!7!VG|+gtn~'
    'k~mL7_rC^19Wv<;k@_dBWdd0;uWh`t%Iwdjygycy`=oEB^wg5|W^7&iI)Si>ozCXCA`Gif69L+wA2i39-E^8BRobNfHu|1?q*pkPr{Hg-m#i0|0AlSejDVU{'
    'i!zoK^+r%$J{JhQ>vY)a^o`&BTQehu9sDDU;PQ!Y-&btXNcpPwUybU>_@ZbyD;~Hvqw?vn4T67=z{H|r;snaIm5abYNykhFGs|(cQr$B|x7zl3okhbz|943R'
    'btB#wD!O>qU&0M)W#$=;G2zI3J~~x!II!_<{m-boGD{akgqL{>mH8op<~G0=xVpd;ERt<hY)J3yUIa3h{`M)B6&@{r0A0#DE!zUkef_j+G|Ad+$j(FcDNX^y'
    'Q6O7yj4AJCJw_3Kz`3Me@MNXwgCZW>eTMy(T}K_<z1-vBjTp{0)5i-?-z%43Rr^xzPV~^DbffeLXkSw8QD*Ajnc_HEZ{2>y0?Pr$NoZ~@M;%BWeVMCU>NX|c'
    '5>H2VkNPd-M(EE@1<@hzuEZ3NFLMV?SDXWM+b}}?NCJm$RO%_7y}*&uTs(^7;K#ojYw#bGpe!h2up?kT>Zd+hwbD<pM96Vy&ZA<Si7MZtc_sDI-#m_RnrAG&'
    ')^GLSV88K_;PnkVwwk{MH?3h1F#V@(cxkmj_>X2(HgyObKk3GoB&_deQP*^trML}f7o7eU2Qwi^4{&L6F8D4zgp%N=U-+VQvS8=>A)(!Vm%^1i2KcwuUor+!'
    '{w?HcNvrbGK_l+!GyNR)v%-@#ILr1(^R$p_p2R?-#JG13wdO=-Z1VN4ivOY138k%CS~X{drnI=zx7%w2s_AK9F!(nsXvWg5NQCeSt~IbhNRsNoahqG`Ul==&'
    'yR>7GQMmLfZn97uq9-%%Yz_BB7_wIaE3pK71Wc?sVj*Fr*s*rt04=bKdimkEf+35ZSm}j>hezR;xbEg2ck*3h>hk`+z=SgJ8zkZxTta6vF#hvRx%Ig&63||?'
    '?9WD8(^?1dnRcP^+_e)|;BgR&r3`d2P@~MKQz+)B*ZO6VrRs(hb5Zsv^C5I_`233WtdeIMzs;WgIz!x(qg&)T_}96l1t|N5;UGW`Yy3II046B*XjI?Rwac32'
    '`Dub9HxktW{~=aIj_RL)wcVPcPs*2>0~bxY6fPLLJHSJ<R)`Vk6F~6h3xGGo^N3zVzjIb2TfrneCLc1=58$Rqt~_oecOwM#!RDHpAy=BYr{+6+2B`x~FL1qA'
    'G=H?5>tA96j{S3t>Z@aIm(Ke^C&fr`S%~izyXd+XT&fi#-BX48TzZ#jXvt87oMXv5En@_@CZLQD;KiI-|5u0bVdWN?b74B=MX}C;F#lNi6{dcOpB06oXstm{'
    '!Q^|FVUx4`PQE`Rm-d&-jLBL;%r7HRy!exv0g;vL|7v1#@__7AAK&GEER6|`Uq0zJa%I$SqH?8ax1w2B2f^3-dWxdP*c|zd5ctCGEs;t{&q)6@n>qnQmJG&n'
    'a9)5PjU0TsmWu%1Q#DHJ1j84i+xhCG>)M0Bf`!p@w#l64a@OCcGU)~jblgdvXXjSQh|K$>do9uiG(5D6XLKJ`u)=#v`PMYRc<;^H8Lr7XQ5Z5$f~9^_n%BeN'
    'Pk==Et^a^Mh%rlfezoaL!^@f=qbT(Hg#<0nzW48umEJu?HX_>7h$UkJlbgxCc(Y_*y|YB8L<$P_QdJH^kp9x0?gijF8Vy|p`bbLjbeLL9o{BY(V75phwGM7T'
    '^Lpq}q%R5HH9*;SVoVXTx50N8_jke%NRLuHa1XGIkAOM$8XoO1=z9B5Za7uKVHJ*8$(6F9f9*>M7we(FMQnA|q>N0(M~t6f(0wRj$^I4mWi$}$|CJqB)}nEt'
    'Sr?cRh3Bt1>t{99zJMe$k1Q#E$Fry}YpUinBgJwQo}<A$1o0!B#;ZusJ`MQ~YMEMlk91kcT7MtPMHh3rr>lrihmqiey;O796dO&%W`K#s&y1Uuk3qQ&K#AX7'
    'Z3AS(Tc(wSy};cF)Y`%dqvd0MFVoZ>=;g@HpIyHoVvlWQVO){v_T(stHKIh&nX&o4_=1@JEvzw9j~ZY+E*;8v;+pPY*UfMA%&Xlge1zi01t)Y<iDEH%`pOF`'
    '7AhmQ33d*pz)V>K>4h41a1XVn>Y!a6-Po$K4&XKE<e9?_@CuZ+@ldfB+sa(HiF#zv>ld%!z06~pIzb$Ji1Zup@q9c)R=W|Y6*b(KTWPPuN>QK9ed6`ebw{E|'
    'M=J|+sI!yR|Ann5E1Vo$&A7`}hmIqiQbJqM)uNcx#E#Q%W4BPqwLDgK0bH?;E@6ACva9ze@{Y&i3GM)tX$R`Kgu;pI4oP@kiPd)~5Zk=(eVZxi)&HYXFo@9~'
    '{SpM823swht%r{eBy&fnVGi;fbAR(|^1kck$Is(af^!~_Jup^euyEaOOSg_IW3c2UJ7$~xf-hjtIO5pY&u5g?Y&64yV*@BSF5zQFCY)6Dx=Gu+z=`1|k$Xd4'
    '%0<29*#jD;5+_IRv2N62FgEBCrD4{df`k-;DV-QlB$S3)J4?vtjBXt7E+@cVfkXJ#IqgCa4O@fbr00Eg%kYdDfq_zti)}P1zgxLKO?+p}4>v=Ou08Wb_cYgO'
    '4RB&{ri{P+ingBT*+|$mODSGR`2;EcJU}Ks8@t{BGFAiykQg7Visr&Eg=CZr^^|V0*b=~ae$Y|k>K+Gx4*Fe+hm->GU5S+A@&^O(>+ltbmCtQH`wyLmuprBU'
    'E>dmrp~BWeYM3z^21MQ0SW&~=G(&}OMT+x?Za&R?+;n~J+%LD7^a!TtTDk)tv3a*Tp6^J*P$-TP6E|yD|KYP|&%FO|_fomZk*}xZ8Pn94mQdW8dKvm{&lV=f'
    'M&jc`7hp$1D{nWda^q^#PmS?L8?_8q4-k1#91%6oVSK>gK(yz~Uw73Jn_<g#&Ub=NaW4#N)EY<{g>S!H52Rvt+*AjSl(;tZ&|d8gg6E~>N$M(tV~f6~@&c31'
    'wIKBmuR*RN)m!-@;*X9@+?rK>Hi@>I+q~JWWWv9P1~J9nGm@7feB%eM!jFHGM>D-wOOJZ&6x`PcDScf^Tzk~dyY=`b@MU%3D;CH7#j8%9<1?<8R=M5cXcD!;'
    ')nY5L^yr!$(d`56`0s~I&<3J<a!<FK5g?|R1K-QUBN(BX9Hg}3d)J=Dn%L|dP~D|~V8|skcSsD>Y(LJsjw<zaq&~VT8yL33LVo*Qo_P?K0JwGTa63doO<=)N'
    '9mIN#zV{rv&MWLkq**|Br+iol;>>&=kxDzYFwqq8fe%WhS}QCYfvP(&b=Qtwg(`%aSHSFZj>_f!ks|sTU!={NVo!;~s|ZT<#ieWmwQn+~-1TDP*=wcQzFq{+'
    'GeY_(1iD#%HQd=2=N<%8z2;LWYz^3KwQ7japvPjLVs>Xy-fn1NE!bE0e!wYCA*kPPsGWGJVh~V!NITt_e4twJwBN6eF{fD@1a%R^#Oe4Mdo3~<19{Bn<Qw%l'
    'Zmkw(Vn%s?X&*cD1q+r4mtjH^2v0bNemBl`S`EVnjQp-SoOiG~4(PlGBn(iQ$94XMdtoj|G$X?EFDhbgZ*rnGP>4OKiXp``l$hND!t|!1aw2w>O(}%QK7`yg'
    'm4j-M@&(Z_o=lJG1jNmIfac(=!4UZd2KodWhOgtrDL}%A0Hmwx`b~k3rCpTEMJK}wxAnH7fHUZ7$8d9W8t*2$F)u^{*1zAPq~R;5ZW`QLYj<Q?-ZZ`w=v|hW'
    '>fEm5V#|iI(16=n!osrB#=&7CRPz4wdG#93y4~+Fi`F)IN@Ivg6wLqd@H3p^llw#_NH$Tywahq;ojQJ^s5`Hy5^%<!X+Sr9LnGpYaAbtXT8ffWMH%F*8&u4g'
    'ZK`Ak!D7cT_uaUZt<v-?B)lOm!;7<`2Ixf}#BI}I`2Er3XRa@D3vpqZ+o0T@MR^poSIcR?sc^JJ??Ah<;I?_2wB+EMvYgjE?$d`ScXtNoCyk4+u@u{5$rBTe'
    'pUKxz6uH3vOf8wOOsQMeAuVRy6yxKybP8l@+8$lL9bBPBRgmdtMC9fA5m9IJFoKFWd=gK|Fj>IS&sHfrEW6_0bBf(wqfG!Teu6PkXr?hoqOcvyd(GrR9jlZp'
    'DIHI2(C}{R#dD8;yTr##hVSu=1_m2+99giX%4RAm7_cXAM+UvgI<nKEL-HCF;p(<fjH}!%w5n!Ci;p28OHJryF~B8B(_Zdex9PVX*C&`;(tC;_M$*t#<el~e'
    '#H89P-6(<@)A}KXv>QkEC~_C=u!cqYp<873sb5BeLb=0QRqblfImK<A4EY9D1DW-n-bGKTX6Ya|0H?38>N+13#Tt3|{K;-j{T!1v@HFce`bO1v<&2$xIQE`e'
    'RSMUW4kGBL0oqaO%M%6UD`v=l`EdeTFsCFE3<VU>1HD8d*>X@`jYPEukkf*7wM`U0%JJj=aTMO-AauxDuY?`0np=@K&>7SF$e+cx$hD5MyHRFILIj7hpR5{s'
    'U`hvEpIY<Jk`Jt;mK;$p$F|k6=SzP~y;rAvc7qrBu$*Enl1y~<aU;3|6^cPJcx_qy9^>%ek1Cs!Aa<*8SL*95;i3HM!KC+!)!LY8GGWmVI9Iyq0(b{J3tw~~'
    'j+_g9hdQ-%?w}5uTL*WAW)tYc6ofOWSM%(}2s%!jh0ZjOq>5P&Lv96jYEP1Y`ZYL6-M2kIb-6KgyY(E`W19vO0Ko7Q6~=tw29@<hm>q3tHh$GyxA_VVa{98B'
    ';GQXsf&e0UC(c$V%MS+OHvNr%I`%PP{6sb&>|giq>twQzl5S1?y9<F28zYK9QTltg2IpqDQzwnY{}udD4HN}JSP>$9nKdrc!SOfJ$cPzvc#EJ>vlkee?4K5e'
    '<rwo}h)e0c=DL7;KpA+X!;e}K*CdTa4VIko*$AQA(@83P>qzcrGd8F08iCxx2cA#sq*Wn?$3O5*S%ljJjqk;jFlWHw6cc8t*q@Q##B&Htlh;9JV`uFn#@t0y'
    't~W+KP7FW!J4*TN$sbwVYXYN+i(vwp`tX;rxtbDWnsnyX?*(&>nFx1Gu-!`6yl`{RTy0N1c82?1Qi^x9-#H<<KjJ&{B8i?H!HICPLAf_+>L6>zJ5_!ijUEda'
    'fz!NexIibKV-8JD2b97?|E8qvNzNZ(ab*OD_1q<^1A6NI^bwj%qdv4BC+~v)9j6<<qtZ>Iow=s67?8i3Y)4y#qh@!NQ*v}}ZO2`%#-Cp6pRuM`%@r}LzqW<k'
    'C`fBSf;Z#uWDwVnD*O+yuT7ve(<WFrKr2V~$=PtqH>(&4GaXkQKU+s?S!cp|4AX*i@Onaa)zX6_pTa`xo2GI?UAasHD5a3n&wl$7|F4-mjM3`>cTpnwfMt$p'
    'mfe9~G8^?COpHK76M<*r0+FZ8Gt*u3qUBRa<sL*q&lh~3_u)46hMmS7WJOzlK~_ZI8nw2oOU4bWRg!rOP90Hg8NrQ)0-Mr-2f)e+eknH*^T2CbK+c&CpepY3'
    'Q&9?su@E(;4}_+vH`*Ba;DU1(M22bsv{@VA5<o@yg_M8`-No8zVR7c&9udkAs=#lXVW4>qnE_;#@g%lDnNN_I6hc9ln#1tXV+u3<M<>pZv2c3B$iB#7d=dQg'
    '%fBh}-%KX-V`wLObP80BI$3YwU~^yn2Ob!A5$w-k{C9$N2U3f~=#Ow&aI;(5%R7Uek$s^!jq=5XQ@l`o%lh_c7VGiUN#->Ie{SlmOyqzs76R(abc6z1SmNbc'
    'M5BM!gf49sol>d<xT+?hMlz!jD9U%}xe{~IWIsWC6ZzvlmI=3Xy*xbs4NaT_RRVbqxT{Disbg1%q(DPOaLd!;*wb^~a95Ux7*XL`76Mr%BC8{)4?5O@U<Lk?'
    '<>?j13P<wM#f@^!E&Qlo(6zg`v(+~<x6JARmZuOdyHZIy_{@Rxjdc?Y!nnwIaf(t0Tav2j{x}YQD<t;H1y1X6-b*rVcGXO5N{5sX;+23JQ`c)o+ky%4X{@!~'
    'r%3k(7G^$7<^-6}Po4FJArxfv$9B7|GrZAtG_5quoFrk!q$E%wNgH!*DQh6HAthNJsUD*Fqnq{0>=vY${XXKO=nKa)@7El=`VmjTdP||r%U-OS`C*){!x!3E'
    'wR8)>YCdd0*c>1C9iy7c1jchSu(H(-H`@m7vlL&6^qC_DM-98;TkVNRuox&cG$@aG<)4A$U5Kl2w>TZOBrhQqcU}n^k+?piD)st>5f9sjQ>I&$@dpd%?Bw=6'
    'gCq1NC*Dmb&ApGb7Vv325ra~eln-ba+jKZh%!cm{$&3QbR)C4OW*;RD;kdQnd%%tpUEenciD03Ty<r`b1X2=M#V6~@IC(bSz}}D+V?9&;Ql6Oc*63<c^2K8A'
    'Vvv3?1qtoOK+G!Z#Bpq5hPf`Le}oUL2FGzhutcwBg5}>FS{gzrX;u7CPfs<sF(!(@UBM3?`97mvJfR@l_#8*-WWw?Dg*Yi9j6szOd{2go7nYeDo;A8>rG9u)'
    '7u_%o^wKOow;5rgur=`;-H7_xNpkQRT8<uD9Rz}Bu`!5e-WAM_A96w$j82JRwA_T1FW>?P2Whr5%%DDel@(x*oe@C>{Mbae|DI=RdCoGoaLD1W+$#BM1D6PV'
    'Lg)uN+b3aOOss=QxO(f#19=pJ6rekEJtS-(oUz|#Ik)A~K85;p0!L56d`J(ga{7_$)>>U~G`Y)iiCLrNQ)a_f6|&5bqWCAFK~)Jt7Ppj7*pg(sHh|LtgYsQ4'
    'p~|Wtj<9tyV$`-w&T?!SZYU7vKsdcItk}@Zw{L^4RIXNS8zN)Xahw6}*ElFGPXvQaxZ+CRr*Y@mzYo=a46S%$vO%Uml0`5VChj*|FlC`@$zzSu1Wd$XpE{f>'
    '#_qWb<k+Z9?JQH+P0TdTyL8Wp0_op12ouOS=E;*axCfM7&88BrhkKyxCCB%|Hr@aH)lZZPZy8i!Ln}@vf?i%(-f(r*47@uB*g%~#pM!BpTDbaHoiCIQ9t00W'
    '_yDnqWxW+%YIDnk;+~yXkQ#>wa2cv#-L}G&tX}bqb*+@-_Qx)mf^I(C?!}mKLUz2D@VSHNXNU&0lLkFjKwA2<A8sOTjiOGUeVJclpORS?9{<6GDRMS0{jb42'
    'Vnou&5^@0gw=D?_{t|BH7r!Fr^-XH5i0H{%o^r0<;$Sb5B53uWO<YHPZaJ`+*Zkb9rXH!shRJ-@n!NGDgPq+|(E5bZS>AhzKtU#&Pj;i`R&TQP!8h&<jyrI0'
    'U~p%_+>-z@F@{-UZTJ3Pz=8<=kVrdvdk9J~NChIi`_NHZ_)--xJ;Y0wpjrbm4o>#0OeK&xG=P}K6HokDshH&sy(1i7OK<x-e;|Mab@ghn0@I}v4C)_~5sQ=A'
    '(7ok{vmR>QMU11ngo*Zi>5*bz?upr0y5<E>t`edMwm+Hb6Y4P4CB1Q~5SkQ?XMzOq8|^+u98vz18t?3Gzb@k;CtYv#xd+62>g>a`2!{fv>M}>bxvPzag{6Dx'
    '>7E%3M*j_uKx<|N<lf{Fu0n$k%kD!sa!y9^0sfdEiV)%!>Q=)^k8v<ofu8Ob+!dIa9{e($?&<8a>BIC%z36C5whc;$TXwccvC@Gqj11Y2`4f>VBpgy9^m>mu'
    '@Ep*m8ztE*V(rz{X+(-_u<lQ8xGW*g7~4k1HXUm4vfTqaSrLXhmaEk=$hitaR-c{@=H0*Bh$28RysM^39!HZ3K0ca)PO%HC1u`xmaa}6iYx_cgQ7c%U<TLEc'
    '|3tcd#g`L@E;`aNOuam@*~QB`JdC#lbd_cju;oFQcu|VsArS#9+o4j#yiyKBV&CwGy#+>1lCanh6K)_JzElW>+YqQxB}O!Al#GI>^uJby+Y|(aWuroZ@57~*'
    'W3P9z>J=zs{Mjn8pU*sIr8(2qf7$isg~_ZPe@^{<v|@n1oMh>wQT>=mUSR`nHYQUUQqpr0fn>9t75A^$-F}fbX(L9!A47l3!Z4Ye3x%$dsC3;^ta^iXi_E00'
    'JgF&mHz7}J{FZh=3`x_f8QJ!j^|~=wC=W9#e2vrzcQlYDEopkcH>aKWjE5pNOM5~y8mX_P%Sb`g9w`>c8Wij8u7gLO%1RSCO^u`H1Vz&f*z!JwuT<{h&xXM7'
    'NA@6~k`B9z5SyO?XRz6OIZyohXQ8Ulqx#|o<+{KTBm;gDG&mr~f8uLt)*3DI>{I+ood6S}GT+g-=D1MU?ToOcBdbo6-rto9_6qQ8SN&PAqm=B{p20Sl|2M&C'
    'O3i*z_!zLt?Q`f9B`IA+=Y0E#TOJ5+iErY#!(f%;HE1^XbHdEl*aRoO=+($x^T>Aew&t_1^ahon_TX4KM30>p2gw0q59tl(<U0WEl`nE(lqK!ztZTrcjN@gz'
    'e^Ez*1g3+>)q=M+h3Rys{GQ-PD!>8!xq(QYd>I<w<0lOC`rl<NODhS7$k}9r=YWcrY50^mQ<9v@NNrTF62Tx`sQZULm>+k+r0vS!+s_Gv3EbkAO<V_e{|Fxi'
    'S{wAtT5h(r!b0a`YZl?7T|B-y#pJEr;PJ&VG|^u!#S5d4F??ts?;)~Rey8DcC*?6ydAL<X8zV^JPmf)3nz9}plSW`-GE7mPt@Z!_G-Y<Zx}x!kxLk5!pQs*+'
    '4WN?()7|e%dP9CMTq5Wxm55N+_V@F-IAjtJxjB}Q@vEFh7`EglDLaFA2*SzFn77zM6LQZz2i>DZ$VS1eZ0(yyp)jYzj5-efmXENKnNWe#RO&XON67^|UK&Ko'
    '<s#Mva^^{^$FdRG)Rv1Y$@s*t8pUUw7qvy4w=2F!AlXbJq<>ZrsUA4C<xLHnquDy-kC}=&qa&CE2rx%feou!WMU*d(G@3=DP9m`?m~VMJDbJ7`u;+F{=d#7-'
    '3~yXCk7?>S>YgFQvihqKDkNavNoONNF|}VOE{dpzfq`I{ROBRot}D_%36HDV!^WdF>(K+cAY=y=aMO?z?wF;OE$YKa@a<im)6kK$XUTIM%3D{*#?op+tVz<t'
    '^n<5jt#N5#ZOlHm9Bz2%tJaClI%d+WvVwh`73#eiy>h2pq#D|3W7Y2tnn}A4gX8-?cav|yo)p*5{hu_Kxt`V=JbP}1l{#ns8&@<I4a=|pc&AovfU0E(UmD}F'
    'gKL(BNAJ8UcCCzhuO2V5{86TwR(|#19sENXq&T2gYxw0VWArWu;{Hv%l~8VD$N!ruSwBbwhw*G9FLSylvam#u7_6~toa$6`WT%2CrW0t4S;Tm}Xsgqn<7-jB'
    'Urm0eu0*B_HS@c8WyiKYVym-TUCoHX9T(KUzHePBMxpBc`S1+B)V4;rHogl5U3_5^Y;ra{v!r>^opt=t7wmB!fun_-ZL!sSie&g!Vlz&BgTJ0a*T=Ly#yDY('
    '+3vlqV|2aeRi+r8UDE?I`9IN1CVy#+Q*$z(FHxrlOwkRIXB-?I$HUSQa3T?+B-H=pz@0GPETP~*+}z?2qS@s;DER3Q=m4gjLTzu__oyy2tKqYW^~OXchfSU%'
    'LHAA3jyCG#!E%+~d+U;ZF!m<+42YpCz8QY!cJR>-ZYSf*%AOdtY#MTNEtsA;{ek{5D9P-0$OMO}mq4~k01lD>9hRDcWv0AhK>h}h^bsbduhk-aD~ilOf1WHt'
    'D{cr0{ux+fUSsCcZI8^YEAVGr7edzJgvAzSirv1uJUVG_2P6eisX*R%3Tu<^3+i5~N=gVZ17HqpmLG0NT~$BaIx|06D;dQ)?C)UjjOYSjPdY!Uiv3PeQLj|O'
    'r<qImh{VFsQB>GORcx!0_Ai3zQ@ccrJwYgjFiU<|_<<8l<Oc_lbeGSBSwjPa;R&(zemm@1H;%<Bq0^X}oOC#6SnJ=_<ZzOElL2iyEQ`4E=yUTXtcAZnR6|y*'
    'sjaQ!CDn_6xY++f2Gr*F3}t3VpW^Ud5W7ZXNfBdMA=V-~SRtqk-R9OosN=YgoM5p+2KKzCK1T5%h)W=^${Hak8`1)%4Z3BI3?d>sWk4x|eX9Zu?M!N_?=H_l'
    'S?S|+KDbj^8;vXun}4OlK!<G8jc;K%DvPZl=PB>f9>1SX|MTEl5gZ#q5Cy&XFul?&{P`;cM`<s|b={_GOit9{_k}{rXmU--U|XvNtB1`G#7OM&{;3$WvO*{#'
    'MfmuOCt6WJKW;oGC~(A&oR6v&UJY7Rtc=7p)IC*iv&`}F-=zAzis=nu3q=)-hIT^Er(P$XEpy>a7n?qM-j4m|!={h2yCZlWZKD+QZbjo+T`*(uCyY198C16k'
    'I^<L5I`{TWk`){LIP2<Lx6G`6dj>NfbP%PsyYd~$vs;;3NtAQ^wWfUt;lqT|>EDhqp001TKa^7nh|3gxo`1uHl=m2mBTWI7MHWq?9;(fJ!q|;Ex)Q3kfxXLy'
    'z^h9*ZfPh5>)9vv`su`TdrMUiyMmk_;S+TuqH`&)3helpqCB25CEZU=#$zD&Q)dH>(+0vbS%Z;K>i=N{<ex7DilcT95aC%Rp_<R8&SxJ)r6hAp2Ghvf#51j)'
    'J$Cs9%!FUbGlYqnkG|yBOd0ckxYJ+Od8x=GKpwNb3%%Dn)uAF^n1C;==!`a8sI>a(j*hF0Al{2BOm5%-DFnfZ(^Ha)Inw+IsLepgPie&u_Hmz5E9K4GsL^&)'
    '5$0d}`oK3K#kJ+BF)KHCS51n62FTY5Qj>?Ocj-?2O4JV?FT41n!beIh37)Z64xKYhri>nW5@$1$<|*4>#_|HfMD^a#w3Ih7tZ~nyBK)(~GX`%F_WNW&8sp!x'
    'TkQ|RqKT#z4ch#8nBJ5Lhp>FjnrTRq^Z_LD=O@I-btwxB#XuZwXigCiJ=r{;SY?QdgP=Zo4Z%N}JID#O%+q>j(xKgDV2%O`O+1&f$cIXEmNZAA1$H@6r1Imv'
    ')912Hcddtl@B9b=YUTF|VIo32m{aBbCsDo+$lsG!i^%9os_K!gQOfagkWF+D$ZdAkxRTa7fe)I$%GY1I@I7OblJ;87@xeB|LDNJm=|UzkC>qwz&$fY}y-^*}'
    '4UH~;r2C`}FjVe(Y5IliCO(jHO93Cj4(T;0(Idd~T{r#7kSvM2(Td2GWKN%Vx6vp<2BvDI_K1^&RYa-)kCu5PhkI9L|B#&cVxk)oe`B|cQf@f0GvazmUSU~X'
    'wF9<u{aPietD01TezHs7cavQX$}l?}1jubrlYq+~$ha41=#%npP=q4zlBW@=(JF`){TwmDCgGXtepfu~u*0JhKr|E0)roWfIJ*x>ljZr#rsi~?XEahs96m|v'
    'Anq?Hw17)<q->*SIG9jWcW05~O`b@{3c}b--#N4X37kcXthO&1)BEI$Ym=AjVfse8Pb6RbF%vuMUHQ+8nG3*NmE-RMXeA)Cx!3B0w|OU(P;-cNNGXcnM1;pX'
    '_kBe4+7+dn?k}&X?qHhMl<xVFN+awR3fyMW7<tL=^gW6)$V=}zP{!a|9lTZ`0K$QEYil?BOmKYeg=fe68x2PInos6WUtD4s*9Q{}N*R&62(z<eNY7;u(0%yd'
    '@;V>=O+DIH^B+3V_we3vmp3vF$%BlAz_OmkU7`~K(#oFTaQFK%jE+^gEKRoA|D~UNWA-sjKVuBsp8H&4{ZHc3f0nFoeDE=kE0E|OEw7A-H$b+%uf)UC-H|{!'
    'Dk-NWh>^hu)M<L$I5$>8c8+$A>7FrXuPef4>zGZO|97)yNtvIl4*i5N39`j(#w~yjD(FdP*t}v@mVx76`iO#-M;)*u>1ot)=F?gVA8NO*TVP*I{+!$d3j9_T'
    'EZ47XZXY5VhvcRI_axUf&<>b1KxOaHM>`4f&Ml@Ce3WloDNoFj0&F9e<_0sX!t%syACEhvZUtiJujG%cXlVtCQxA>t?nDo;7{UgvE!f11^kr1_Tke2_{&!#q'
    'tE-w=0Zs>N$)C)MQXRkGUX&mLd;1iJM=mr;>=Zx$Rwt9$>QhZpQd~pG(koM)54VfH&5a^oG<|Xx6%wb!6t$sU-WPhC9o$Cl4d&sZ?_ExG3`U87ygxpCSb#PE'
    'r5Hm(yhW$Bov3GAvEIfEy)Z}Yw`jwYLwcbImI0XO_)<L+RCC}ifLiTqyuQEq>tLiFYGriy`x_l4Uh4Btknnf2Y>S0~Nuv8cwd!6lA}k0K+#>1z>Pbx12uGCi'
    'sF_wEp958*=8_iRDsuYA868P=2b=17qHtUn_1gNw@X&nR^NB9-J|(jUzW+y|J~^_lZ)w*f{Cqn%YF0KDFJ|=)Q@R%GQxnFOZxEB$eMRHlNrnZTZpMfJ647Qv'
    '2UX@jC~xNaB5&+A0ejybJp33BFJm+B0U%M&o+=G8f&9`7Xs=MrGpl|)USMj%puw<BEC--eUry^l-!A_==5X#iPNH6i(eM-fC#t^22%ti~2Lr>DLkq4Z5lt9N'
    'cv@+L($i?z>avMJbxWDt+Jayy8M4oqQjN&42qD9YtrBDk8M?dd{5DLK3avY*`$W<^yb~y{37SKJtZX{Gp@v`m6}m3TSg{*}W4-cE)#N0d5BW+O(<lLy;EcmK'
    '99}=GCiR>7;bx3%PtG&|7~>jv1<!|eaNxW^mXQYWl|ia=X5pn7^kl1VOftt_xm?FXO6tAn*zRBxya{sv4bSF+b=v!u1H?-LDec!7Sv+IG1bCZ$E*ISiG=O4}'
    'w`G_3aZ(l3^Z0EAW4k#lN=09SlrJ_ujn)Hfm-ZB_$y%n$+hk)3&VJ^PUcXrwu|;2H*ln@E15xRZIEh*lqiQU+e(fg5O!JyEo!b{o2$p?K_IY$^FMY@JyJVMp'
    ')GZUi3gA<7v?}nUChwB$lcVEh_U0kSYL#cnGmIY?>XJpmdwSK}C%<Mwzl$6rY5FxBpM!I}BtB!3pVcL;^WVKm@}T~IM7Y%e;4s#R*h>}8tm9JbtDmpd>+JJ;'
    'L%Ej%bl!4u;hm<vfwsluiByXBRFnyt9#|YS^L_7)H3S?U6^>EP!ZR@FqQZu{%GsuW>t9ju8)V8XEm!cNhHAjnd=o8Y8sO##fHI-O%?PiYyrss*<(O36YP}n$'
    'ck0e)n5Vx-Q7LJN%jN8C3FW&oaSXS9znUhn4jk-sH}0cD$`Yzx!04QC@xgdfAMLm(<w|cG0OOs8CpR(F`x_B;Pm1HrCjHf-vtV4&T3{GC1J=rppCc<!69<q>'
    'FH9$vQ88vuqJ&MQV4gy=n;G2q>T6nmzoHTm7C1mcrWwVL1nW|S`>ERMURJ!xDb6+_p}bJ@s;|K!(&Mwt8=278$-s@d(l}_JQ8M5rjsUTZGCN7y)VKE=s-b5a'
    '$mosG5EOZ)nejVoy?&Y_8WZWZS)cz0Q$^a84d{8kl{ZZrha2@KGl_NZgD4Jyd&|by4WPojR8`yM<+pl!q;&3izi%tdM%RFMw|2g!s(q=}yn|kB3FwUoIsR-q'
    'IZ45Mx%k&`dBlyJ;f$NU{g$_0kF;%ASFpkqKswEuDfgH$oN_nI*QUVN#4}vB#EnweJ7-YwSW0j=XFQSz{cv_v5-zaVhl^P~YT1NIW5DYju@-EovMD-l{{ORb'
    'Ovmt0zs-&oK{@EUpPNwOzz|)Yn`Z>M(-%BwV^AhYuv?KbL7@ziFMJJV9SId&0m&uC0TIR2lYPOFrXoGf4)`I%OcyMu2OZ0YTNrm~sq<}h7dEa^8FY?{!NnL#'
    'x5El5`@;U=PWQkQFDO0g8nxI>Ho@5K{!zQy;r6piyb<r)pml?{L#&4vLxa9-Iy;dE9U4H3G>wD&1k@NoR2w%U7v<hB?I#oZ%-MqXS5RW03FEU-#~r2jOsgZg'
    'WUqO{ww$`#&ZG_IOae`5*+6igBHbjEHuEr}lNe%}v_mnl{w!Xpe}sbKQFh4+eiYw$k_O>uKeMCt{znR*XILQS<45_BX`H3tq488uww5a+oJs(VB<Xb_r~rNT'
    'Mb<P8g3@&W(dmV-TAjDJQN${Mxs1Fnp<<H(D|qz-IXsW*kPF1!1ThPYsHxIi#%shQcC*ivP}Hw5qXu5~eK*?bOC&K`c{AS`HzlD#WLO6W`j6RRnGc~@9iNQo'
    'J*RJ3UbM@%MsD$BpeSu1om6~<3JkUu7tVf%>U`+x<D#6W=CUEKkb;QZ3%eXFw-^rzir?lN5I=OAfC+tH>j_va^Wmregc|Y`3#-zo*{XYeD+almRcf7A{#Ye('
    't&z%?!$w`Zi-&SnTvV8_EZHaXx%rU*fr)^*leP6%|KxDvFhV*q0`d9Jk<O1M6(g;2YpNOqSp5qVdCD%Nz85yIPQ29AqrHSUjr$@e?Zy7kKLm+Diqkjrusv~{'
    'zD#!VFlj83YG|PHMcw6>P8VC@a(&f|R<slS$Zlnhpa7alOu6l9I@yPEW0f$~Nj=9noC!I>4LJa&T+yYe8Jfdaxw(o!_#D@Zf(#k&p;!RR$?3|$L4X8VkoCm6'
    'V4W4B)4KPp*r1tsDfpEUz)MdBIQe2BUmvQ9IVBpTE7f5BhbQ)5>$O8RJlKThZ7On2cfL3=2AT~4=fF;@yXxG|XwsNA7WKU{Mh#N!dsy~nh1cz>PGd<`R{}~d'
    'ue~7w{Fn&C5M_9tzEl~6ss7e#OXFh<@66zDh_{$bt0$cL!(_cjr#ViE^`P<RNRA{#yd-5wYUt{TqM#cQe8erjt$@qOt%b$X{GyiN{n{(lW!#eR^db0szPM82'
    'AQxBX$OiSLk7an((q^O3xP&&0;g8G)Xd+kB&PZZ%GsP4$K+Tm%qa%UH(&BZzi9t!oeCD=I&Y=bklzIq&HP6D%ptTT4h~e<0@bt^3EXMD8l7#j&Z;;RDG{ZiF'
    '_<JJ2%FqOq!f3Qpdje0C+nD0PFNng5y;j~6Z#&Neh?Crsi37Nn&rYgFuO=A3ZWAV%?gS*yGO*|+nsENw4@)R>`vfkUNJ7WHC*vCUUl(rF6Cq#YXt2Kk!E4Jb'
    '4PG$YP~1j9=EH^l%&0xDo@THfA=@LpN7U1*(rUpjE_b?82M44AJJV;xZtQR08iriBa^X+**3264yb1rQzEKGj>HCfQI-7F%jv3+$i88t`S`9(O<522AC)G)w'
    'AXkBRVYBIsQI;@BafesBu%1FSNa>DFn|+j9(IqM6rN5^<)+4q6Rp#L=kiygvwN*rNH<VH)zGJbT8QW*EP~9~HYrbhjwFK}UJDQfw{Q6hUswCh6)29p#Nn7-W'
    'GV3dy>t~EMy*o*G2aLK_vWK*<V-HL;N&;>58=;JKxCV1S(HpquxQ5+1!}C(bI27K;-Jj|F)X`ESkN`a3z&Y*?$(-=XQVYR%z%Yd?{`UIu+K^clM+R10Hyh*~'
    'gJceOQ-tY*Nm&RQp5$y`L9Hzc+L{;J-ZR-74x;53pnA~9T%{`q+a;YwYLg>g;HlhqgsgvG(a~<kV$0A?j?N-KS>kXnJE1C7Xg?&QbBdpV*AlKk1X5y9j+6sp'
    '%{`Uj4VvisvlTAX^F$BuE7(tda8u{=a{L9`Ho9GvMt%sZVGU!QLgvKsmXioh&e2|kdiSBmPogvD-ok7=1#i0YUOh9y$#y6T*1tf371&6SUcc8XJl&E8$|Q!j'
    '(E1<0sX7^u7aztCWV_=I&DSd(1On#_)M(j(a=zh&sH5yp<eV+<y5QZEsJ3Qvx}sg?&!NWVdCI1xh9!Wz>#i|LSFU3J!$cg(r3pg6&D$x5()H|k@FaqNKi&37'
    'TK@F_x{X5ou*k!i4bmy!x?$_x7InR_f1;cbz5Ee`LSP)U;ZA}8h;Ps^;`k7*7+Op|T&dHM<JJC@kmug(FY%bfid%Oh>YK_;xKu=GdB1T?#3$R_r$@7LgTl%8'
    '?3^)j6zd9K=i*h?!IUDa)#qs8f>D=AdpN6yMe~Iuk56E7z60-d&GVB_>8-gj^LeS;>dN`{?KI|EuY(mx_rw}-2MfJhb-d;;$_V3go!VyVU*iiC{VQVB3>|Ww'
    '_@w@s?2t)gZ$f1%v67wtiZ~|+8r5<x07%xJLR_~x-znjI4e?Gt)wmD#$sy1tz&qDmbajEb!jurDBiG}iS!(ApuQT0*gARY-mlm<=W?1l~Gu|3b)L#)UY)iB('
    'OEmhL&;RirCq&$gbidUuSNwI2sHwdrNg|qeGTgy%7ih5{lM>^Wtlr59H-ImMyu_|h2oE>4?N2QD_Hka0K7$(qWho*bI61eR2sFB5jvfFw3d9l}S{wW&b@?2)'
    'UH)NI9G<k7u&szV5uKeg(#o~^KZQ+5N07)fS!+-q;tzBO;ZcXsj^696Ta|?mR<h$VU0;m<^j~jR4*_E0Tc4pRr?F~vR>RGZn_^0m1N^tF4IpR#m^iFNQ+A|Z'
    '-m=Ok+3QRuh!n3F^f^5)(O!WGdO?5>7}0KA;Ve#we2x__0FBYjucj)yq}6V$Es>Qz5-We5Hn{(@kS;GZpDs_*enK<O<qOMGp4Emm>TyU{Kx*AscX%1)0!Eb|'
    'GTo#PICBz<tGMz*P%ZYV-}XE~B#vP3lEwcOUXL+D0OiNVaQsQtf}Y_VK#&jFD}xBX;R5qAX~73*H=zA-)(!mW78=+-K;4dEeqi<EYzIdHksCuBt(+WzC6+p$'
    '>9Jz!b>=wt&r)G+ELsnm10@X0y~9j5u~0;|zhOLNh#H$MkzORHUJT(e<LaYAmkxF$#mb0KI7X7_=g=*ZFxW4Bc`Mo<tDz$0P>L<z*j3b;O_Z4g0;SOvDsb~='
    'hNSu-rQKY5fk0J?$p;i$LKv80X9%d%I<?%;7vsVI1t5i-_cc~Wxf5m5FIQBOWL~;VM?e)t&?trH`Z04zAzj?QI(neYTozsNLKjJO+Nu&3L^e#qe@rOf?6>QG'
    'zza*u;x#mZfAYZ)DVMV`9z1<yj8|6raH+-CMtrZ}wEq)?O_=`N`!&jb@Xj;W(|*C(A!Ch#+W;PXK85WL!1o8D)CbXt3poSRKBq3|Sij2Cd?J&=q)nrBt6WQC'
    '0Gg{RJdqAy=6LuIt90!#yAeq3CJq8I>C;R=YLxzj-HoJQJV-@U*4b5gtaWfU8f1q$H;>!oba&>QSx0$#Y}Fsnm>COFq)e{>zOjwcbfHo{X0hbDufEhbq)ZP!'
    '7n94cGGs3)vO=1jtC>dsQ5L}T{b_o$QDT4jtIiTUuY<Vm10vV25{71j%XV)7os5RN*OLRpTx93DY)e23JhEs3T!?C8GU3R1o;>wqpqXMxa-KC7Ag&M?i(Yir'
    'G8vVSU`payccJ<j)cr}3!dZ%a31%TL=_*s>EO;wbOH%6F@_>z!gDe<6sisWXU!dK5HfW#Qzrk>m@P1%Bi<+(h`nWQ@va~NDIN4ZB_WX)t)~`TvlddggnA_RX'
    'dRmQ~M9TKxQEEpP?Bq%LsT25@Lb$<ooMit}BDM^*rG$Ai`VGy4r3g;$+k2NOtF6kWd?{}qYHnbb;lH~}ukx;V6G%pywg&v>JdoyioTO{VQ=MLxLb||e70BaW'
    'V>RM9nU_|*{IJXhXutiGgv3^Fn{q*ge-C91Nf-`td_uDZl7jsOV7lpZ%@!xhu2|*tz@juIT_$#A5xZ$40BBCYD-|)5DlV&|z|B<@u^k8-tX*pv5ILMwFTWo('
    '-KN_4usZFu5|JEG4iFjxsyxM#D`GIKmu8DcY_rHj!%F`Y#&Jr&vHI?3OOp<S$B^MJtsf5GcYiahP9J*H>NoROR=WiyV#sJT|7B{?=ZWp9Im(xFRAFMH4j3P%'
    'ZEOb1kovNwv5cpw<W$QT0O$>YdUu95#E`##xRG<ufsQ8^-rA1E+h>^L4v@TjV}R1K_ZY}!?cn{TF|YZ1F~n$4-9@ofR{gMt0jl5GH7NNi`y_Td%)Ym&26*V='
    'utrI=pgkCrCQBRWXkb<h*(AM$>(Gso*y{H9$iIDFK&B>zZx_7D2-&s$S50*6w>sK%@hC@d-2e?&sLClb69_zz7BWoj>$UN<OntPBeR=P=seuY{GZ5C)&*yR@'
    '`}wj{a82^O2RjWM;ntM6^3ddYs|)lzGT{f0`;ZHv+CB!tjtCFk@=!Ul((4P;Z;<~r3q^Sk*Cd)?902j#FcFr$Zul%u&0{d)>MLK}{5pE;CK+H5&=kB%kX2mG'
    '_yN5MI@+bRPXc8yeajqY;(US!Eim<Z@ZvIea=?{6rRjv1j?GGVJ&zEjDGuDgwLXWD5wj+rU|hi6a7G5XVGuA?&LUoN?@=!sT4Wj2-R_?3=*1X6`UTYK!inP{'
    'rsig;$KqP;EPE13>h6BU5@vG!mao`*lw1tvCJpNdLE%}%Tac4*5C>T`8TOtU+IbRQC_5;e$3_*C;th(9C|FfsOt`n<t&66z3sj&NE+4`WaRyd`CtML19`ilw'
    '?1Nx^F8>LLP(ijcTLXEQb{_O;AUVlmuu#FF{AeSYAkI>3eV_GuYoR}GE{oF`;SvBcFgI!ydBOAnv-SLF108!6P`^?gboD<hjjtdOEcM69-UVsqq-`P6!Yw?J'
    'hFQ_WL0{2`5El7Hq);Bel!RaB?SeR5i-(waVf}Rxkz*933~9uRdFP0}sO!+g8xhb6wSXfm<cafpJEuJi?NEgWSuq92`4WeL`PD=E$dRhN<ZCEB%Ny=D@A4ut'
    'y%gT(+Y5bbnG!f~N#NO;3Rfq74TG_*FVWW-oT?#0Muv5zZnO>@qrkqUvxdD5Boo<615R%T;}wqv8qzT=zapGkMXx_A0E(x(d}aZBakNxrzkot6vMEW<OE5rB'
    '@DzI+l9#QZjXx%ru~wkJowK2s;lE87IZb@b;kTn@>r&4uU9K;bLE4unjMj8!4%VE?e!)bJ7n`L&X+bis(}qU?FAV*3BiXTb!d^P8lzFZ#0|ob?+j!x*QJP_W'
    'PRdJI1stphAIV4dKX~ijKWGe)J?!)fKAcD@wR)D#9WU15Ji(~r#E-BXpi0f8uvBgUt1~}G3kYRWh!2|aX%i}<wno0ERKDbrjGyS-hzVX@3~D-=LJhD9`Sfq`'
    'KMYTCM!owhuTkoY<dKt)CotQ`6wV2?Vs1hlWYI71YAiq9#Iz1jui3ii2>bkxk?y;$g;j4kkqK%B<vDMr2b;w|NkHJ5U(15x$gR5^*(`Z*#F3SW8qg;Ch3+G{'
    'z}!z)4@o$o3alL(zuvCB1fDy+a|Uc!wgVzCd^nlyfz0St+9pm}vr?)aiS%C4Ke|@!wS~qiWcbV9oE&EJiVkVvxV{5aMIt8@*apghgj<rL;{1f*)-4t}#9ooH'
    'Uqu*`>68nm%dF@@(qjIZ;tmA#SQHfMG060yY@}-k3Dwtf6D^kBiMgVCSQ`{I9&@#*EUEK70WW^;ivnV(1i*NryZK%kywbGIkm~_$NUcBt;cUGc91m;riLip$'
    'Z4?a}DU~~gbnGP(i`KeG|LY`lh2i^Rc(OH9R0>}``m35Cz2!;2;TYE>L_pL3by=6hxvmSwEm86gFS|n_D4x$gL<Zz9DNvhuUT549#V1Uifw@D%dqE)p>~gG;'
    'qvwL;0*qdBhEM#aL5e1VAo)bv>}B>(7l`2Y+mE}&mlIxhuQ(d2FCCy(Fya_&qWFM-7ZyyZ9)`r<57fWszfoS6l4*d4F|$KQrB9m&f9Z;sbOO-(Yc`V;H(RT8'
    '+j<bI2s!F|XJ+FdmMX^6bao?@?elj3yMi#tUky=BPZ}5gro%H_qIzLwR#n9t)X&*VpQUlUcxFjBLw+l_Bh1(ms`|ElW~G&(1eOAB%4gY6Xo<fDlKGAI=b1Y='
    '3LNXtdjpHi+gbxbhBsNZ8v<cy>)>ETj`&eL{-Z9$><`;!ZT-iHgBehY_8tm!&YEM9)y<8CDOY0A+`38@D!resgrMe=V*YEH$>dF9j6Vts-M(1ARM6<xoW!3T'
    'a;i)!2jmn!-wX_3Qo11SOPmm8XSL|Bs=~X_-UWZGIXbhp>;dvErBFLDy*|)*>)|Ob4-pe>b0Mhr9~U5#bP~>8IlNY)qDe>X<NWS)WVjOIEBN7Otg;X_HY2L5'
    '{5@#v^LSsX9&GZdu(_9IUf^eN#<KyrV<%8wO1nvHHoNLOK568KwY)c#MBscEXuKg<C~LTqIm*U0HAhYe#;v=<v)-+J!<#YzX(&FKjDi1Z10`dLDN1I%SJynz'
    'yX{rKu2`QD3;T8mlflz*>zS4~?WJrMxEA;hPCXp`rSvrjE6MjH3;dK+oe@#BKIE(rBKIXvir?NJuvGUq!Q%5T6V%aEauUX|`?=usIZ{8dw8Kh?)7<HR28`*P'
    'g&}m*9DD?}OS5IFlxcC%?%lFQhkGh#Ik4jt3v#8K_~7di!R&^x9G?XQ{6rBb?2Oc^3tR^j(NnYVJ@;UErW^4MS8HYnH0xG%=(jUY-u+`CS_@O-2BU2vGb9}0'
    't1?e+g!pn^)fdmgu|pgha^YlQU6QVD$Ok#9XwBa;n~@YIKqKpcFC0?JsF#RIOdHtkjeg_0486<PcxVivO;O@8Lg2nDwDXuwT;|I8H06vX^I=%<!tx!wn02Y&'
    '35sh&G&g$u^{d7E7<>{nt96n}*_&KVK*UPePtC~`K7_ojngtJL?y3p!_`EW*Bux3j4ca)&$91~N5NPNksKT7L+|ej{7$7P%`oqnJ!OqpDubQodkCz`<1t&up'
    'i(Uki!T4biW^<V?yR58ue!Ls8fALe^Df$DIy-`5PYNZ!Mejr^txxLfGMtoc%5Q&Yqya~00?TOI<h9-F>1u<f8Rfx}m^qXcvPsdp`xw$7U)`@EkoR~IKhOgtC'
    'E8<rh$%~ES9)Poak=D=F6GX3gcbE|b%VDKIaQ|b;tCgmn=Rf>ArQ6CRN@wEXOUYzSiQ04oK=@E?3RUWCmWPq=L?6nbK(#!`OK3wRc8GZz-_I)^HF%tPk-%93'
    'd^t4KS~S+^sKq8CMWf(v-APoj8}YyB!lp~FF!2KAk<^q1zs)5l^bnQcaD$BeCgto*K#LFZzUdx2^ed|E`gHmcesvTuLNSlyZR8bWeQC1TtFi=f>14yswZ&UL'
    'JQeCRahJbXDT)d`9Ql4wFGB@oxAav|(7b8X8_c_qT}Y6+-g479-v(`d2u7sZqdTF1+EkwdRZM$nH2+#N8fx$eAX4ejm>X5^+G@?+tM(6~6y4qxS{YOBK(ab4'
    'M<fn#BK#IgJXv&e==kq}45gsuCe;K>Q4mhVd15{ZHYo$swJMu&elR|u_5|>N>_+Jr0P?a7bP#6)|F|!y%gnoO5j8%m%wl&VfCn41^xVPsA~E_8+kolT!w5m?'
    'X3w5JZk+!wn3X<Jf*^BKmxR<O&K|u`6}&?ed!jD>egYTb{G19&$&Wqc<0)MwsnfTZ&J+|@P=DQT;BdBI3on>m*w{p<PKokoa{QEiG6^1P(L?W!W{sgw!fWo)'
    'q25k^+W*6#CQcx121fS@W0u8fC#k&Ts3{|k*JA&D=u!CmHsO|`F{|2aRW5C++n&z+Mkpo!8^Lv7`#>d|jzYG8g6eDONf*Na%lF&`T?RQqjRci+n*gpqH`2EX'
    'fD%VZki&y#VOj+^sQXm0>@LFDyWe>|{CX++#GDj*xICyblLhxV%-zrNp}|`xM$D?0Kx3RZan86J?xGb%4ZDo{oA*q&+!k9i%I`z^q}}aoQhsr!tD8|^a8>IS'
    'qAXFp+Zm0jtc8kHki0+d_LW$^eVF#e)xm%3sd(of56Hc5TgeNFoB8y-iv-@lhRa)1644b(A^-F%#-(;#xG=08WcWQ7fd!A;Y8bdCie);%7&DU>Z>3>Q``BRu'
    '%e{~D_GO}=mWC+!fs;EBMrK)S>4T6(^IZF28-w?tm|2<h!1a(VDF&S!0u=-#5<v}*yXkT;#(E-S(=XnPY>2`q=R7lG;04o13v^VB8%nI{65%?@K_wBncGPNy'
    '1P?G$$PDru#5_jgJ{uz2k!36Vu;4BJK|U>Kc>n9LU(Cm$8c#06T)_Y=AVJ(ZK=<k%?|B)MK=A|T4?MsJ_3kqcG2d6QOCo7G@`q9YXVp#-UPcO02!U=+Zxij?'
    'g&g|nUUl)Docy*RY1Ix-xbX$lcdPz}@6?&Q#zoU*tZuG;i#S@$=7qMwZ2AhPq>wFJ`Mt+bKRa9o{2>;=J`zf7!B1Kyj(XY7w=asBwyXmP5<6KdUDaJCCOi4Y'
    'zASZuf(}MYSI6~aq$LCeIJ+qP?o2+jjrt=a4*C3S!6#|VrRB)&)cwDR2naEpuhwY)@*d)8*8i59wgINzt-VnrovjBO+s}KYinbyhhB9Jm&wpdANHmWHf)*EA'
    'PHw@MM{2b3F$D$q-aXg0Z`>RI(3Kx(mxa}OQI3Qw+y3{`X;D^w&4_Pu;3x9fcY`nl&Ao>Gdr9@6%6s(P1Mc*XG>n))?+TH&Ubq*EZSk=+Jn)@1qPh6}1Pu}U'
    'ic56471U2S_kShZqih?C8tQy_p7YfXgdQnXi8V=lpwH^IW&LaTYnc4tC%sCsV+U%btB|O@zO`lTM`%y4hHZ0y>xuYM`CE61L-6J|9VtuB2ISr_4Dwyn0yM@Y'
    '-|IJ|P77v&e!5OnQQ11*kHYn@M@h1NPvndRH6QVa=3M@xJMfxM&hnH0Xrcj&T`fk08((y-{HAGSxs0j(nm6Fxo)Bpev0@IkmY#<7Ad0_)FFk2<Zcn$52455N'
    'vz3fPbHuD{S)N(a#=*gG>>tC9hflzgU3=NjxjKLrSGhUjcp1$6pFXf4p(w{*;1$4ENK6RvJzB?qpEC+*Kx72M?EMVEC%qiCg;N+#EF~daNk086@!?Wj{Q||s'
    '(3U+23#7SF2)lua#LJ<(ZlO~;lIR)(eTClAyn?1wCBUSn-Aa5*a35nF2r>gV8c{j;aVuaFQ)@HXzMz30%Hq5(XTwstB&{;Ur_bx3M$u0ox$q~_(aNh$bZVOG'
    'NvoaPaWlCVri=JAt%H<`5KK9qSqunX9jnlGS*ao6|G5{a&@nk_(Ex-sv+z2Lp@99M9LUQVok9r&(b&Zuc+TJqfDkYHoarn#d+wsb)Aj9CW5^Bq#n1ga_`*8P'
    'iY_XB5OAS_1q*D@!#?atX{A!AmeZo<7F^ONSU=E67*}*Bf?N)aC;ai^7jZIX(3y2mib58muKjst2!8p_*LCRhY~f$uyOu&M(f;7qkYUoPk~(a!RlO|qC&&e|'
    'X`Z~|lRMp|-DM?>JJdp8JTm2esH^Y_rb<HTp6exnlMa2y_n7L@3b7fWo*{v6l%i|?S##q!qlz|Mbti~bW83+nY~>f`3j27dAy?*cC>#ox2ERFIui$+1U22p*'
    'ydASA8Jm$QC0>r9X*;DXx+4N2fg3IAQi3gWDzC{lnm@LEf9<X-UlHp+M6ZHg^2u*?&F09IgirhW$&E&6!M1^jasH>~75Ii6qA={L-9j`WIG5lMd)BqHVK#Fg'
    'E*YhOnW2dNDC3aIium{So&+LeONNfwjGe_hEA#7Ul2%J_7*B$QdERS|CmjI2;vxNnzh&tm8=32|x~qTW<2<vyk|xEjn-&l+D<lD7!2#goBVVt%XnytE*${zv'
    '=0Rb7*<5T-8stb2srXw!T`uF&>tZT<249Z=J_jblq}Mrnh2znhyq0q>=h)UKGO%)NyhR9_K%>1)DW71$U~OM_H%R@A33q<{SXd{Vqs2i;nu#^6Lhai02aIKL'
    'Iwqq#K8LmGj7b^cP~)hWU31#Ycw*qAy;GWj#%nG`G;k&5vXN2qk_1uY3RXkJ_^i05s)KmR<!|0q%XX|)M{E)ZF1JmsD&@n0BUy+W$im6`M0wv(9~Hu!K$0M;'
    '%%Z0FPXp#LEuTNoMUtM(GfjC^s<Y~an<ZgJqWd|wC#B_o1RvEDj9bh+=BY{8RTyfyM2L~I1>DwzkQm$1ljU9`d={@2l%{2kK=))5C(D-2RCtw8@e&xY|EYWT'
    'V4qeebTNJ<QOL_$5YIe#UOq{&VX4CC#~O?61By(LE3qXIF(IS`N7c8op39S0^byFlE{doq7|)34STDrq&$p}{foTj7*{DOk9Q0P`!^6yvMT;v@E=e=9pQ{P<'
    'a44}v(g`Uwij}fmX_dP3H*<cfNm|897HKitN69A*sY8qflC+<~sMIu|;cY+GqZeT)B5T~oqWp5#4T$+)f^HhoUHp`K9e}~8=^Lw4RV3wNWfCb-I<#4~G0dW}'
    '8_@;U*fgSQL=UviDG}_|Uh%Dr>lGH{z9E4lD`f0-(ilJ%;D!d5^O?pr2V0<b8$s+b$cbM;vD}0SuRzLr>%rqBl)(WjJI`=5N5v{Z#w<dHF^F6N2~a|sr)bEh'
    'OUXmfi)R4Yb|*XIS6dp<>+SpVqklQ{--FZa!>tYJu~okiyv9kFik-Eso#&&pMR`nYWhIl{Wh5pnvJ4{CcLcng7)}{E69lPD-ZaykE7Cfin399IJMYI&z~<rQ'
    'f_arZ=j?O;=o01^H19?aedDirm1IL*5cp9BRxBn-dyX56h?dI1e1?m$GyhT)m^yVu-rZ)D9C{hI0J7T!Pq}-5==~a2I8^cq0^^g`XhMj##W9-66pdbiL(P>X'
    '&qh_2J}>`MD#r@(Rr~{!&5|e%CLq;VjJ_wgm|`EpeL|mD5!wDL%vZ~Nuk1IaP2b<u*$T-+%&=MX@C?bOt@`{Y><YeldwA8yfks`R_jPq==q*H$_fhVDf@`1_'
    'ROhs1_l_}#GhVdD<VCFGc*DHn#|#Lpq?9|HjcHoD%#zmx|AZrExf~n255VuX7Yk*wVn_7tIp3r#ot5LaA%+7E#7e^B#myVx74b5I!q^hF8NmkisKW-%W^J+E'
    '*V?ao-guIVKear$BhzaD`=~gsOV21aMSQmZd;6xhg?e`5uR5Y?wp+ScP9LhtI4ztt*5+kqo@FIc`M@tvP=8y!A8YW*x2%-PH5#J07*0i^=4@&*{_%L~0=T_+'
    'eTe|D=wiA5;|o&fI->{B<a@&QwqxRuKmuv)&v{#4?aR72Z;xGSAMliy&V2M_Uk0T3C)za~?{m|jqjiz2TD!q{a7wfF&$rw6;X2Xvx8R=g^jNL28BI}ht7Fu?'
    'jX?s6Qf4Xh(+~aq*oS-H>AJec!hmJMA;xLg-1k=-i6%rD;5$%xG%B;;DOLt(p$8@UXyyQ7zK4>pUl=_oikv^o5~Jjgl}Kexi8(BD6$1Fch~oD2orJ@{S2!jA'
    'UPE)l-d5Te3DGH`X=l_4?mlfjm#YR*a#mx0t9u~3(`JH&;O3A;12R}OmE5&$xdeq(Ws^|rZ@b|@CIOL?1e%a_rSH&Xq1hV2e4;CPcFiY)W)u|#FaSTCz1VS<'
    '$orYou80-Qr$MzEhT&B`@TB^y+O50s^FywUuZz)$QZkbhT$pUv&?U#8$J5#wS{km*49ibk9&23@=c3(y>g?YPQtarP=myW34P3Ov=lp@Ci4lgjYrtN;5(c&4'
    '<0IQESh~x5#GfQa=l@^^$`EY+_!K>yzqNZwiF(8%fw{(*Y-NvOfqHH2k5ivte*!tqsXa|JM`4%jk|7-a1NO#jVPRr}0z_}_q$YKLao#L%_)zY0lBK`X+}`v~'
    'Np(&LB^kJA`r^(%_a%f+0A;&tJz7nst>^>GUV4}ynVvoE(BekOFcwup8x_|d7Jdh9L)eQFX6kw!?tr`*C8Kf>E6gAyTo5pu)^Y1X3!c_lDh`d-3Gj4{&Wdwc'
    '@@KhCO!axBOjc!+U-73NPA!nqN^yd-P&Oxtn1bTulDi7#-uJM!%WjO;LZWa$MM1wsc({i8TJ~;!XNG+fP94T40>nh|$@LRfk9iUhVlJ_#v4I8J6mf{n6w*qj'
    ')_Qkx5Ny{u(JhAtaXJka?0|<=jAGEY@-&UPkOHB<+{ma}($c!Hmxb|`L*Y4tCPxJyQO2Bo`{TpRh({*5^J5-ha8Lk+d$H|&0k7nRrgtx;rvd@Lf(x(+X`a~3'
    'zztz}C!vU7i-}g~ZX<RsN1Bq6)&u+v{dPjfXQRVES|(1$y%a!aHKwaclW{?icoC9i`a^KJlA&P*9~{c2*9y7qrQDL?gknY9Vq)(PRaEsE7oHBk(t-`??f6gO'
    'E>aC=Yg8M$8Mi!LC&;YWQtlpclNyY-=0_=&DZq#a#ISt?@a3BwGYZ+qga)T4i<;%c7NzoAP5gtlx{MYA2b#v7xQe-Q#k<&iHeDe+aF0N>`FVQShH%rAa$j=o'
    'cA95KXx{k#mTidiUmr$n#Af6jysT<5A{&C!jlX$i8&n<2k7;SfQ4aSh6$3$-KWzxH`!~hT^FZ-h^NkexMT{>*v7kB6uo)CfumuX$8Twc&SEuhkDQZP=5aZRb'
    '4km*cC4K5TQh1cD(G#p-Yd;T}F2<;p%{LR)Z9v6Srn~?1|M+XkUU`VDrEXaWNGnZrpy41;P%P7+n!kVbcIS7bcz2YdGD2E&kpA-BJq0O#O6kd|?y__^L+0iT'
    'usdEUfxJS*x_Z_M&9L(7Yz;nkXh;kXn)?w<U{yCGD3uI`;>}7cOP}SQ@*ca%zyH53x7;GXIERQ6GNb!P4lsZyVibkGpDsw9{6?En&pS1)PBCH!zF!o38Vvxb'
    '1A(~QHSg#Rq|%;8vnw^$?{V9su1ZG(s#f>;Edt?_zV<c8LKX}Utj59AM%zYnX)2pTwWPaxy<~C2v`ZMDcXAxwbU0UZvS(QG5wQ%#jkAleHdiQc=}=V3As94?'
    '^;XQ^Uy{D;e9p5Qpaul3;Z#w{%t7?$xwr|Ye2f9oGm=Py_Kue8t405@pvoXeM&_OLf~L1|hS+uP$0$4NfJm=N7PcG#)K}m4!D20%IYiqw*>nYi>u;9*P^L|d'
    'NP`-~EyomC6SZ^Js~qKsK#Dn4T(E${=OHw}0NWpros=i)Xa@f4_&T+*JaW4$^er&_M0ZmjtapdpV!;zCCCv^V<YP-CNn{Z%STqyz<j1FeMe9cHTYPuiY%LV)'
    'A#hG+di<|>x?@CR3pB6Cp7d6edamSsbW@l0#WN#<NmvCkwySdGYlb_ioh@Q$<gAn;>q*)1?A^A!;}^d4D=ZTEa_=te<hPe%+zhbLBIM(MJ{;Ul7+pl-i#>c|'
    'R=&_W**b|$rt~u81NYC`g$wSFdgW;K-$1@YqT0v6yLXbArN~GW(phGRY_7&0dAjVYqT7hnmoz4Jp8PGH79(UWYD_wZo!8_~#S#cY@s5HI5cEuScLXHi+oaZv'
    'T_2`s-Wvl?TOrrGSi2VgQRs;BvI;NTCRs9!v>wKIt6w%?hRBtK<7e{Tdxt@m!e}*Gg2Yvvb;^f7J`p{_!~SW$AemUBeZG29T3R=Xri`lf6HO5zmSN2XXXYDI'
    '=uPF=906I_>&szq9QL`5JBf4-&CV=2T#ty<RuFoeD%tW4SJL5nyc-yCwFT3zZ|sCm5B7>)TR;(3h|;3&_?Ve#!v%Psv#f3A6NwQ+LTXr=Qx~3LeHQs9MP9L('
    'nnOgW>l1=*(S8x6u(1rPG1cNh;_u}9a841%Xqb?lJ+;pms%K<0Dkm`_-*f!dmW1iKg31d;cOR$ex9{fizs7Wd2#hnb;N{E}7mNaBZ<F_tu$=5HC5mqbq}C*;'
    'soQ|qnyCrxNo7tbjCg<gU<*Ynm6MGu7s~!0q|0s!=T)<lHCmh`2>Sank$-{K@XzekLkSmRd%N#}GRgVcQ$1~(B$o2L-<9XcI9bB{BH4e;)R!6Sl?0$d{JLP*'
    'tu56Vk6Tkr`+hy(w>_T@6=Yi}MR9)s&qMY#dL<S3F@y+(-a>C(7o|!S>zmr?i=A90K|xytmyZMPX7oexR7D{wn!w=MC$Q@44lv<|13E-710rkLX;pyJEpi}$'
    '`1Jkh)mzr1MMXj0wHc~%jyD-`6>l;4U-LpZYF&aQ#~TWso`s8>2u?AIDLwj>%YBLM7t&-%PIfo|dvX1l5dSYU#BXthjTl!v58SS86V~20t(-J#vHxKqiw9l}'
    'DnXq#%8f&_rSf4nSmy#9w;#H{?bJKJ@7rd8ckuXZy%iX;yO|^;dH#h8f8EqvxrMYc6)^E%@WJd<K600liz&}jy^!HQi6hN7j8W^_(1t;c<$BzQ`OYSm=qk;w'
    ')xw+E&R#h2N0#g|l#Q$!Z&YQ#{^S>Y;Ca3T%^yHi5Ix$8b_7^tc_(dUq$vw@bbAL(A2aHpP~}{^;{m{y;ki91hhvYRR}?|*Jrm8}f`fRw1oEo#1tf?KHW6)q'
    't~ucHrD+u`w|>a7%LaPk=c~5zJU8}`vH(j&zHhBuvKLSI{ANl@EB4H&ehg~&77I0olYQ92hIt%O?+0shVP+Elqk`AlN^{O#y1m4KZDux~Wq0pcm!RoDN$!9u'
    'Kc5>cLHCjsRxMvp8qaUTyYCVsMTUj})P#Uuzm0<ay_{Yo+^RIQZ%GBGe0My`br#Be<~Hqu$+#XSm6qC82d8r<TD|e|m6=<owZ|=fP&-m^C_w|N=2g_{xFpZ*'
    'mxSs^3B{-}ch-E0$|oilZ3sHz!DRobDcbwR<ns8C55*thbO{HU<2VaFj|QFc{36A!z)gCxYRUZ8WQ-+PETRl8uzD>Z+R-mYHZ0Oyd&$-!i?Dyr{qiprUdG}H'
    '82jpK+vOTvy`+!0<Ordh3?h^R90dYM_Rg4zBR9H+R$B50H>99vKhcXEi9|}JL{2skWb)7?P#hp|#5NuJ7MtRhhrZmbDDpC7a78R)I9klP7!_)w^D^<pIw$<R'
    'NTa43Bhg35X8UlOk~k$)E1L>eA*=!4OA)lusvuC)$_FAJv3g%1SkBQ2%LfE;G5_4P-8&T+83T86{i*>O+ptW0vhwY4o^faIEC0aWS;1Jz2a(m%6bPm3znOsJ'
    'vvrzV%dt8EC`1M077;N{K~T)goW6VDWV(E1M?E~mq(w&)%*$axQP3f0|1SRQ!se+FzqUjW+usAT%23~o$Ev{Vu<{=xy4~;#kQ+SHMnz7ka@q6D6s~uwee!z8'
    'G*`504mr8+eK(tG-uyd8%HNpI>J{rvpP<^pI<Z!`gFNlxqj?kSzq#p#8}I;v`LdUzUg&v^d$Acl_Tv}|&k|=RN9f==xEaeRp=ypuTa+rJw}9#iR7rm))N$7t'
    'fMCAU4!_?PzEUg~2jVh$tmU=wZGK_p7UGv?GEOQZdGtLDayTJnIOINr&I}+!a7|^Tat$`3!Fq1{W_Vi)`XH^mO4;Ou(wCV2TM&^#q-SPc!ATABNFQRf*`0*f'
    '>4DA$IRulStinx$sWYW`;s3I~T4_J_Z>;fvFK~00b|4=mvZ(i2KMC9(vQ&kLu%;LGPL0$B1A*52-r>x#<QuUBz~i|hV$yIZQc4<ua-8FU!&Gzk4Zh_8S6W*-'
    '*wIoC8x(@d#|Vnh$jh?z^XHEi{@huEc(mOcM!L#VhSRKLBjg^NllD)}cprxX=Z`0UDKmM8`6YjF-DE&VD}eC>9A(Gy@ZYbF0|g}k6b`zZ&05ZF>=nDt=(rtd'
    'm=(r>95N7-5<t*TLr5)ti^bC<T{?qou7>{S%*Vgbb5+r9fCD{h3&ORaugI%b0j`F7;PR<V8*ivdU>Iwq-7?$hCZrrXI`r;1Yk5nwOF>W&!^Q)bNBr@|ib|<5'
    'bqmsKv{Ev&mKP!BMoDFH<M01UKY%<9bjV!}5CW2<Y0Io?0=0NvonA95Qln>5!8Bvn90|a{q%m^^5g(8_lRN5||4FnR&il6fREg$d!qK`CpPQ;!u%9$TJ`|&1'
    'khk>j2^rE!2s-hMhKVUT?7uAsqD5YM?9qC^cidBmg}4~pm{Z5-c%OB~7wTe0jOn)*fv)#OGbljex6@*EkGJHQi;|Da!q5#dv9Q6ax^|;(8SFZKXE3Kw>2`lM'
    'T~6|CGbY|iVob~qapcl{zkoFF$A$kG+9cvU*e(qP_m!UO+O*lAle3IL8n#(5qKdQLzn~CtABBsv%*D)nb6TE7p?lol-(I7mY`+zvxMLFwRTaSrK}B~>4j!Mr'
    'VceNgUXf${_+=C}&txDz(~Ej0M9z-y?3ZT|r=C90L`D4O+{(Y5CtsyCCiVdz5m98m<Z}sV=4Tn$b1X}I|1lsp?Aw^a$W_9RF8}E-^JdZtKQ4`M_W#8SXu~=I'
    'N}*-f8%oAl8iL|(pyeq^dUO<vATT=Bqqx@InahGp0?@@VeL@LM-OKL<qXmf=v+@tH1@IN~0&6E%33;1_Rw|2Ativv8PyZ~q@)!prMtArY!kd=-#Lem+fu~e)'
    'Uvvg;k_lqpyqq3ncJTYVYUZarhwMmi6>#}#nSI;@z9*K{3u_g7AX0*y2@sE-mh)@kC{R}E7whHJAQ4WFQiHJalwt1k!v{Fb#sNBXk#_y^=J@X~<)5h94hNuH'
    'sJWndlHvs8L@~n`&wD?eB;CSFl232$s=k+gxR<g1@Qv?s{1z%L?{GVi`>68b!ooa`hZFfkO_v*fD5hdzkmJ%C%kLS-0K&;IG>RR-`6Jy)9eaY$;)RukJ!FSg'
    'W)dlDYuiNVLC$45p7SsgqP-I&r1UceccdOlwvYV~by|YOx$0QC>N~+gDbbjz6s);5o#tDsgZ=cd8yCsyCs0Q(Dz&cb)xT;5cSF#m;D0e(%+Yx%ZyGFdEVYOx'
    'jVCAfPg#PkO1j2Vu<6hk{0_!S3^g<fPJK*9L3U<RN%VPzgFv#m2lY$;h^OprL_A5xU0KA;=zgy<y%+=Fz-hT2QdQ9}E>B(}$kA#84sUX-fhrieRTs3VDn9R+'
    '4^cxv4BJdKSOL1${Yx6B7vvOkUb7vV048h28>%6j6?~@N<*|y|{d2q|6%U(wSUs|nOIvIN$5)Q?36gh>4L#kO)YCA{a+L2eua!DC>(bz3x}H83z=v(<Xh4|w'
    'fo?j7lt77`!Cd>{$_R(B_hO0NR9k@Z&j>;s;Gyx}M+E!637a%3i5W^m7vGnPhQz|0HexPdL@7w@Ik$_%$oh}?yZO2Y+()*<w~g0pA3lG!9afi!JzJ&)ugz2?'
    'ERFf~z~rL3qpF7qC^wOJdlWddnrRhAK^X%EGTN(Icgr)NQgF*E5TUp3eBi00x+eMc&PKJG52CxbpI_`R1@A8Cx4^cctQfX1)^`r;K#SpFfv>xdPxcjh>c48*'
    'a<uczZ<S~RI8Hdk`XQDN5obrG%H&?h_ndXd2(bgEj@XB^(<n(9HBdd@5TX!*zSNn*cW~ft)}3)s5D7BeG@QZd`N%He?jk@hZzG35Iv`n`P2<~6I<$}=Ku0I!'
    '_K4a6+Bq4J>%5=k<Sl<1KxGkClw;bmu+F*wq<R9TKD6Gc&z1Urvn9_@-v8z2)Ru812q@^f9`B^(Ua%r#G-$X8C*6{edstw3(Tv&$RC3Bs08jD+K938~Ctfv{'
    'N}FOu>BGTQ$-b3Pk=gk#;ImMUb<!88`%NSr?i6Sk?^>N`5eThSefetYm@yR_e*~k5gZDiC1H2-E1Nc<VG0D1me6EZf7PKB3Xn>LD=_1_qb*W5Wd&u0TVH|H|'
    'r*`!j;O&fq#`AUxl6Ynhjfoi4CS7$G--ph4YV=$r717!izb$z;AgN&)$!%Pb@4W&-7j)$queiGG@W<g@CIxwKK{~4PtBOoJh<ladDV-`f3-8u1Xa?|8E6~wk'
    '=nwpm?F|h8&=$L_tP-0)(IEr#G89f$<z5vn|Ln)4<MWE2`qQv8(-)b~BMOz`5Vd{14Mjj#V!aQlxh4ZBP7%Ar>1=BKesO8852LoX79)BC^-C65{W6Cu7sMmu'
    'Q2pX(LF<Uw2w_jd!pi}>s$j}4D~meIv0F3&tcFHaH;O}4n*kqa`!Y-tze=)wdIB09n(epLQ!WJ2Vtnt0$(p6WeU;NLDgo7&0BNIK0NZ?tIKilWnE`YE^|`p@'
    'Jv~^6AjHNm3aCHP&-pNI^w$O&_uax}4W1;7W`+Bl@b-tHXQ^rAYP0XN%4CHNRy)ivCrx`5eAi@AiioIT1_eO5jBehw!u3l6`-RR4zgSIp=T(J(3XEX4uJFG1'
    'B~lAgHy=<Ns?7hg$BN{0)o@72<O&)4+uEsc?T<o=h~zvBLiQ?LXI86)*Jsxs#5)kcXwSCQopr2yH%Lx4l?JFkzV6vQfV5J=5Px>cMs`|PpF!*gyyF%E$Ax+B'
    'Z(b#eXEJ?nhz9hMdM4q%6v5xozqY^`DP9=LZCd8DH!W!FX|*$uK%OnWZ8oa)Zl|&Q*eF_+IfioG$v%7O`X(kh!EXw?d!%bZ9EB1n1j_P5=B7_UTZtIY=xAXn'
    '^l;*P`HeqDzM5o)rlg6AQkWxpp?k8E*I06C6M&1d=YSQUY!*7s*N<#RKiVKmKwW@iu`hgFF+~I&e?6%`C<AhSKl;CiS>S(DZV~TWOxB`doI&Hm=H)C^S1WPz'
    '-r!6hWN*4A9H}#;&Ij9WAIOVu(xI##&wb(b>zWb*v3sst2N7EPFc*X(Lt`RQFbJdr+*-gUwzj}1@dlC-(O>|V!|q}RR&AYZE*LI!mSdhrzt7=B$)i-H9QnO0'
    'j|bEa_H1jC>|ZGYx9*I-udQ(jzZI|^WFHwe@hpNzV_ugr-f(xpY~$CzR!jnGJA3qzKspfVT7HPSWnsvarL{Ul8xvqYjc4r#4U;OMGcOYX*VQcQq<X56?RMj|'
    'bLDl`<l_q4K;{&PvIkLqKEw(eNhGJ_40EO7a*Fnv7R7M)8T`}c>CEp$9Opym_(FSI$>e06kda=HVNxTrCQAW?&-V@wkVp4)te%!^3?`ks!YGbNfiq6Jd8vWl'
    'sq}wqw>GgPYKd}^c4Q%P#5x3EA6c0YN;85d?Y`*!qR$UyJ#EW;?Xc4^`()H0r-%}w@@k2=Lzt4;yI9xKpm8%v?!i5ODI+Oa9}bTLz&1E+`tbh-VdTijM)&B}'
    'LLxM-(JxH6V)x#$v#Z~`1!kXU?fcLez16GsW5gx&BBJy{MIj&3;;eR4M_2b$^#q9(Dkr=V*(1qaO{4{Ra}L5^mwDRQ;8q(=o4DeDP!>DcVXB9=izdLmFrW_0'
    'sXaT=T=5ycz#ev@f%-_uAn;%7-t6V6(oqIC*}_F)W+dF|XGz_{Ny1Zl$15G%#>~~&YO_IgJX(qOLEsL=fnl9k;P#0X_RZ&6Z5f%mvEi3RMHgPEOgn$Yr?01h'
    '{I`#wUwj&^O_kocox)^R<4&HKKQOZFV0Z3>gS1|bd=utnc@}8Qu$*KAL;n6)2JTe0Tn&VHd;v8Yvp~RDpvft5nF*P(TT|7u5tf2rUz!&4Cm=ZR4yc{hp`SG6'
    'QvUwTT42avpf!}!tKf`G+4)aNIE)e+=?IeU5u8u$@5;65JC`FX+;$ED1y+y&y3`Z0IfkuAl?JYmaw&U|X-ld<(MgUes0jv<K3m=KWr3-?NCO@A42T{NOdovn'
    '$sA?c-s2NMTbo{CPC}kqG2aP{(OdPcsr(HtA(yLNpk#SJYqLY)7%$d<t@!HV_s?)AMZ7PAav~251z%n!GCsZ6c*j0^0HB$(^<_>CuR~f;FcXwF#(lTBXG!Gl'
    'wA5v&EjbQ##lma=0t2I+4hD=nA!eusr=gny-FMObnB5q2@xSrV{yAfI0%`)95^YuKc02&!(Dd1ma>~_in&ijKMiELV6QrzCa1y_v_oaHE-fOD>uE&-Cbhp2t'
    '4%g|b<Sep9oFIA-1-#W+!f6%wRLzjwRDtHd*7%t{V?dB9SVP0d?-x5)uTp_Mm+wwI(J2Ee;FX9~7h;+>tl(Yp0PjSxUlt74Ut}}wdPwrjcLVS97HJU+>^bhD'
    '1pf@trsA;1XEZMp@wc>5V-xL<%VqThS^Kc<CN!8jWYZh*HbPrD=6-8$w6Q^iYP1rWQBZ-+eO8uPl~PxfRbx#g;uSXkd%AXLG>&oY!3<u>ACIDoaGm$0o4#~6'
    'r*?UsMY^E3W@)31F>z~yAqFlwA8xAmoY}rj@;<3<*~r_NuBJWVuq8=udG0Uvy2raFjHP(LBY%845gbSb*T<|x<-?v!Y2(D!?!@MQVo)PEGDZ@Hrj^3RcWHF0'
    'K-PfTfNx>dX9RKI58Xm#lqb5CC$R>;S4dz1Wy2ij21o^T`!oHHtK_Uy^--}B3Q>?|tL^TJmWm9mIfgpT2zM{IJ@FYA7|cI0=BhfFC`~ECXz|lXp+Bw?Vz)7K'
    'rojjygKADYjgm^ARWOvopqsm%{xrcaZ7hDSbh5OtW@KbrIpbLH#{qpZuv$|F({&+<>+3_xZ4$nh@GGW46HGq@*jcQs?-&L$64hBnhyiYaZ|zT-*cqoI!r*o*'
    'gOI4`<P-x{y3(fus4o&~qnbw^vt;MK4BE*PXD^<eI;z1!yN(MRK*p6~2b6+$awXs`L<7iDhdiyo2?XTiU7Wp85=q9bO&k|q$(z8jojEq1Ois0pYPrvlD1CF+'
    '69M(-m!_InJ-r*Pua}<wqTf-yaZ}XF^>4f{xpMV}>vpouE3G+!IAqO8psSeEw@rQF8*5m+!JSQ}x!y97MTajfk5*@LBd2(sT0lH)pAKEDU*S<hT+(lO1a0Qh'
    ';cKQZpDboqC9VTV1|E&%>&5c}1TI}(U`u5S%(e(77tFKVV#DtQz$0|^>=^$|h$6#RD`y}rmmrIf=3&f#oRipC9f12PpZrN?bh5Ar=0wdsNGVl9ziv{3)sKxZ'
    '9$hwN921Tv(Dl_2mpI6M6&5aoB+KPX19Obog!~V+hb8jH)$=Y;2Hd~5Kq-xx_UW(b(dz|bp8)9Tq7z$jq$Zxg%B4I)(i(ftek79C4;T<X-riUcaRDDqj`pzi'
    'f?U5UHjo@X9?^yGyJQYFAAFavsTw4I)55VqMZDL2{dI?;%Ap2M&>^8We*WZEmPDfl)88=L$A0l_7eu3@f^I7q{y|@p7xG9VM0Cplx=S~wz!j=GSMy7;LaJ8E'
    ')F$}dz~=bb)EiwE6vPCF8=lcIV=Jj2m7e4(MbrCW9w33N4;~?Kw@9^JBRxn1XvzV+W=(q6u#Qs70T|Pn1%?@?AkoFuG@=4S{tGnwm;>f)1J6DZd2dm}0Q@1-'
    'vZTpA5_9KAr{$}jjRjAX>zHn9K<ja3791;CR#eYKl!g@2eD=c%gNZr^O26b7aVE#?n9^<(UTeb@s&XC&bd&Ny{U-zNsAvmJBb2IJ?`dQX<H=c0%K!bZe6I1w'
    '=VH&WXD}Q!_}0XY4~7Z;9|w={Y&w-fRZ!`p2CT<c9!;@eRV=3sCb|L{zCQ>B%vhMcO$xtYggw_b(JVY?Fc%v4YGk#B1iboIN@`*MNgr^mfO4ezm2H40x^@Gw'
    '2-w}J32QPtz~bEHD~k-A-pvQHb$#&*$_YtB?4phz;Yge>l%+O(oRFS=i~}Z{#3TDz(8=k%8)aVvZB=X9Ijc%v-=8dI9B_~Zym}%>f@o?Uokb1G7ID<^3ywKS'
    'JO3B?AhOo;gdh=*DeHp7XmxOK<hkwKTGVIk#UMh-ukA9v{rlfv0?xgiwj7Ck{n46Yt5W)xG6=7q|33UKE;RsA5TL&8{H8|hi3qE1X>755KW<D|#GK~9bzo~}'
    'xfUI<poG7IOF0qC){ZBT9HOO&<g`9ge9Q?J6CzgAKiJIurP^Ve5%HqKaT?{u+$k8JN9?B#bjCNG@UPUn5u8slf1;95-u6;Q6DE6o-7!zhSSpsIc~dU;y=hD{'
    '*BU;K$H&JkU%4@b&Ebp7<edAGnJ<9JCDan$CbDN3B2{`eHmpWJ7$=l?MMEQU$Hvvk9U47VW`r88cyvibnft`?z=3`J&M_F~ySy@MA=X5^Ie&SlZVJPW+xI}j'
    '{LzTwZ$d`Y@dvGLw|g(rZL(JnW<`VGDtzlZE!GhgP^4L|n1QF_4>G~Ae)q|J)fLX8w-T47)7bEe9&(E5(N;GGQD8kGC+6v>DA#zj*rJ;}()F%g#?pFG_@uN{'
    'IX!`Dc_Z1&=I&a~$7Gi8DY%P#dCk<&6tr0IvHQx(T@?C)#QsZUq}=+?baj}v$|1%dAZce{x6?GT0g{Q)^ZmY1PO8va7m%i=G;$VQ<HDBh)him8<c^rwQ2T#n'
    '{x~H5V;JDZK{|)=SJLH{XpsemFb0?r^)6|wutc+@|Ac?#pKG_*UYq%<Elc~U^PWH0%Fpij)Mz5m3#4s+Z9PZ|ExqQf;aVUp!@p`nerp6j`l-({+taf6{bJTh'
    '3y5PbspmOJ0In=`@CBcf;9)imcaZK-n-27dGI;zmm1ml*9~#6l(Q^AtQukF5j~!m^1z^7$?qbW7Ae;jG=m%kNu!4enS;ft4mj_qW=CW!oSzH=|%Vf(Y%b9V@'
    '<ZL?oQl~INzly<s(TBavp+-n=NJ^t@!}`vq<+5qxUqQP$L{`pGS_h?l<|nnQk@(hnPsm~7cA*qinNNX{pzoudWHAFw)o@lmG%1(wuP(K+xhpx;!3Ipt60d^1'
    'A-$4skR8><nu7+6PMD!@MOY&<#(fX}8~BU<z_xRFlM@E24}``qok>Cyl+}T&4i#&F>2<!d#AFrkk!{?l*5lK*k<xCR^Dt)b5uBEj1)5m0WiN91oAILDe{Ll>'
    'g<0#gWuKN*jW6IVGDq@r=7lvv)ALtE(jnJJ@(-gRd2oyLqsu|?7oWR%#Fk7v#wG)tYllJNfG2Ex*^(T5aIC6iU3VdfDDL?1?Dw?Z$?tp}JZ&DwjY|sgu4ix2'
    'VV*#Ye|!4V%hlq{Wy<n$H#&_-)rgd#+)z7`ba~qd5nS9^q7KN0<6)XU+4zGz(OLoM(QA#~>&{r5XENtJ-&{TJ;96UhRtP#Ikt>nxZy!J*)W&Qt7YP$N13yM#'
    't_t>RDcgG<L&GQJ;kOEC08MgdF{u@>Cz3!E%(sCB0Y7hYw>TWU>FnQ8VCmfFA^2H&3?S%qP}F*a8?$XEbVvCt**q+&T$L5Vfnlt(UpL(y5stp0MkA_5v>wez'
    '$}plsee7-$lM#PT%SRXwXSqbtIe40hT}XGCdrZd7V6i>@NOhp@?A#%J%6orMy<YUQw<1{sT8$iW+>C9v6A9_SMmO23Kz-BV*X_On<etz}n!55F*|E@I4}cp('
    'E|^JTpu#M*Dsia5U`>;snJuie#9X6}16#rXB%F`m*IIOSL0-U!>%?2JsL6(A)77cR<3%o<R?zK_7c`iUtgzmP1`>J=pU?fUm5sm$1pk9MEvjcdXPMO>7%Sk='
    '&KbV`zi*8&$<lVhV5J--@BF6>nYjV9co@PWdtuyN9iIF`Y4D|dp2YTHZW7?FL>bG@tESO8Cz8pBa5{hDKV>I0QJHZF@~A&1P#Li)E!1z2PB3H??G(s>HR&=u'
    'h7kn>yCAU$v!%RV>GQJZ?;@g897CT+TAr)TXc$CIz|dqbHAOnnp?fdtg<B3r-l4cnS&SgDPw{jDqt^iJ3bJ;9w~H%Kso|DpW}j(fLD)VGwH~VA3<@Q^r6)oi'
    'cS+Ab)Obw>!C_c8sfKm68TSYdmHnb(o_*X6QLN40(haN`WSypY2i#4JP{U#u6aYnV_jp3?X?zc#ADk<g7m@oM`rwOZD&fMZbpvMIO3U7AkAoF_iakr3Vm=Yy'
    'rkwIx0PLP9(RTK+R2>;_Av-sD!?)!;xzYl2pF$zbgt0XU^N;(`Bd`a~ddL)ZdI96cX6_Lzu@Letf+UXVk#hZtrx08)YSm6}NyilqeI&85J4bAKd`tmyV~xO1'
    'Ui{GWH{6&9wA<8$e4VMO5rZ2)#TAF3YL;0bNEQl${b17i<|ZK$<%(Qv3VR6}`o4usf=#Xb#-c|25E^-4#eDrcWGAwHc$;a+E=i2$sWm?(%qjtNyf)7E*7m$d'
    'N3S@}AD?2$@EylXILMWkwp}U+Vt%<AuNf@kvqi%Ax9qBABwwhqFvG_Uy3UTbs8}N6{`*=$>IxU*{x`f+IYZ?kiOMLBV!RF@p_hRqj$C{SYeY^Cr)-Ti%MGIj'
    '8W<-_aF1_qX8(QXD_=<i6qh{%+FsFt>6q{k)FmJ!u=#bFFqGPiu*{yn6kKPNxeFnWK`o}Ng)g7vK_jJyeT<5*=eQPLbi+iz-i_5oKH2kIRxgCiJ{!^&<oS~Y'
    'M1SCdf~4Yf&BFlmT4_K&-$F`cx|gr;UNk{MJ`J_g_z(f9*3ZRU!WrD|`akf2jx;}wI`n7M5>Avb0ufl%X~)Nxg61jKg%(PDEQ*tt$A#k}T7egw09#*JKG@#&'
    'Oo~o{3d{yjJZB1xkT46v^Gks1%st4XG^T{3V-PxmaOyv!*6oO*tTCbWTZT6iUDA{x9Va+#|0QABR5aJ+#LZ2uF+xH2GrLBfBbQ8)At;N6nGZX^lXF#Rh-y2E'
    'WUj7y%YzF<r+&t^-k$Lb=lhy1Paq<XN{At2M)G}PMr<efw)iU(p`cv$sNB4sVz~stNQWFt@1@8qwrj#cUg<jQrs7wAu!gLe%Q*(nM(z7u5S*xNxW7EwDq_Gf'
    'E>8!uNqOw_3T`mg{d?!e4oeSEVKKc6&Uq4K!Dv^&RP!0m8gioX6jLk?5;5Yh=0z2Cuo>nFTuA#@kT4wU1y02kcfK~$r3)uexVb#eJa4BG+2Q|TOp`^Bjz2gY'
    '^8_)%gpL{=jyCv9ahK;7eAT{BK6;}R-y4Gm1;Jh^VEeZJg(@3d8R1fECqr0eT0>fE&W|{s$*5NM+&?*ltsVSj_eLXN%RYf3^{5LDm`pial6Fy$vz`or=h!d*'
    'XB@T~qU^q6Nf+(D4*(^ucB@lA5E1IYUw`4lK)mJOBb+(vpZEE}03`MSRJsg^pElbkz)k6$Rk!XfLoJOB$JE@@MvM&Ll4^th$>dgNDk`rrZ{jm7w_&rFN|X4F'
    'h-i8)6lq=ITFtElib@g4>p$L>aF0!7oe;p*qp!$Ya+2A0#5lS0jGzB%rMH$2N5cIk2dLI2rm<O4mE5W5t4<jMFn`OUfH8>>;#Ru58>c_s7Y*MRHA~#r?`%iH'
    'q28%l4@^Ysl#sOoY6FLyL&?i>4N?=vCJO{T3Q{)au<?|b#BgD0X6e-K33eloOZlK5q7w+CWk79oUu1CWd>5fTH>&bvv?u-wR<gV<pnPl+gh?Zy1_TB9<j7VL'
    '09d_<-)=K0F|GDNgC_GsvbM#mA3{D}_<r3`|G2b562C&*o8ru$n*iij-K*QQ8JFGzC$@2&85q#sbMM8ZO0B7|II*BO&4PyCE&%h(i=lxw=zl$W>scCi6gzJH'
    '_y>45gx;}DDPPkSorUU-U7(LpDbgRcaPAc&po`~#Bqni*AdRxk1hk?;1~_pg)E4bY4T00Bq?s1f!SE%fZeWAr%301yCP)MaUg0QQ5qyCngVIo5QE(?}c}K>}'
    ')+23HtZVC+Na54$DRSXhv0;Ncg#N-WV?i=*F+o}B?&Ai#_P|N{5!`bvpDzLp7c|OJ0Ys2{ncik*6Z7?>zqI@4)zMQP@J@_eu<{XB{4=O%-_hr3gvDlem>|ez'
    ')ra9t>AUd2Gb~?sFJ%>7NrK^<2c({W`-9umBQ3v6xxXNV2%BnB9)+GI)<QL6mz-<9_BmVYtedj#G0scRLDleGjOTEy9y*WHjRZkNT3Z!l-ijontvrla7X{kr'
    '3&G^slw=oPEs8S8!N?igztqsth6|X1uVf%Y$j5Yb$Gw^><QgNEh<9Hg31pHm-HaYK=f;a}h)B1r7WolU6@X#A;#j&^A5NFd@%``OArfb_vDeQ{KOuyWYq7Yu'
    'm-rLG!{f8up|gL>hpI1Qo5VxUh$~~|l&_x~JpSc{lZA5b`b?bGoKr;4qQrljU(WwL%^V}@1)J-$y@^$AAN^Tj&aWW<aJIE6pVYSALX8-Hh~9zg3ZU0P$s)Fi'
    'Uom5<J<_2}%HX)$n^PD2ePSjZh*&SUedE3!GO%Bcll3}w8WZscq{RtVm>;58^oLU59n+suHNy_eKJy_q2%)#{ddayAZDG+*pjSiq0x7!)+py<#Gl8M12Q*n;'
    'BW^#G`FkzUi+h)sNPn`vNl+#3b@D>P?x2l4n1k0XNi6<{C+%w><CGjQ1lC^`2yxlu*{lFsv_ZvKYTQzRII8&BE#Xdc7$Y1{;8cTd0kI{(sy+RGsX4}r6Y5!+'
    'MH)SxN}fMO%$A7I2andu9AUAf0tzo%HM48EQa-aM;xNr!@uEDlVX>Ax@*WtpDzZtcS{{9lAG#>&&8kcMjymw(aww;H%*~fQ$E#k3?m#T#GvKH!v(kOmiP!)Z'
    'UsQzq23ILb6+1(;>_rtoYjRhjyl3G#>W%%NdG+1P1S~wjkT9B)+uR!47H*CE2PqJNQ+#T3&de{S5La*Nat!xy&@zQqTd{hySF3CM!FHd_I>e9!LbUffmci0T'
    'E`bCZF>BSfuY{EH*u>~ETfs-*P1AdHDi_j-K-u9Fttaf=39+4oXb-nu@WO{NY}w*{(Wo)P-gwgUqYjZZI_{{#5a#hn@}y(kF5m82n9gkv67R4=${#!k^Ht#^'
    'E~@0LomdR8*W?)sjjk!#=)4g*p}X^(R?-v<&P9i@1p~pymcdqjpJ^Eeo<nTknTB}(n^UluNRBonF2wl0jD+(Gm*;4U&EIZGg4}}Upf0=@tepN}I~~$uNa%Z%'
    '_t*RFsx&rooMD$Rnmw7p%~l#IrIL&N8;`aWx7)-p1#~semqN#Ga;bbF*0Q!~^qA1UVHMpmL-@lV53V2KcMOlSGN2Ab{ZRU}ZT(QYGBO={sRIfOo&m>;kL=2{'
    'EMqrE<^^Sebmd*vU{hI~z(>Ds?D#0{IvR^wwZQa}Cw2$8g5Kco{s1ub{<YZvyZ^)BRz2m0HNfz0JI*BxX3QKdAV%r|ASf-Xd~8mVo*Nwsdx_ew7T)xq8sx6i'
    '?I2?)0XQLe0V|jNMo$eog^|#nh5p6IjEJ0Rp1*r?3AehUI}#%-bv!8gkdo1Pcy5C2c{&vo87D{3`bwhu=|<H(4^cijz>k}p?G2u6p&RssLC06-gj}>9e<G`i'
    'fRzvLuJO@`pL><;RRQ^oQzw9h+4X|=;p82n^ja*|*0{?D?lg0DwO{6cGD-@X9)<xtl~Mt8!(wYEtN{u1x<EP*p{JR-G=DuC-ulq0U6Vyj;>+4=fcZKRVise_'
    'mey2m11@iH^#~*Yj>-CZc1Luw@zVWoUe<ZH+HHl1Zy*+{-NsOXH*_bPLTx)L71kKhi)_+uKA60pc#5jF+S^iN{}t4`Aq6}hbr6bm7;!ffMkn9hkq^#a+1*xD'
    '37bqBCXYD8gd{v8!%KlMTflAFIRugU>H5&`J&P$w5@8o^Zq?bCnzw&tH`Q|*CE40Dp^&GIC$~0YLnRUYxchsq1z#A14LcP_%U45k{#5mLP#z_5A5Wh3y3a2x'
    'v>~VI^MMvV`cOI%=iMI=QhKR);vQ1W11|vJ(KA^5bs03P73bI6tW<s+Dv2n=R!tgY5-!z3?=OjkuRWA&@5Pl@4Rw9nV`OFY4YfBCK5a|g^>4tmB8t3{cM{Cl'
    '@K2wdyY<c1j3kGoLwaO*-+F~6St7FaTt+MRU{RG*p8?ek&UJtIoS9Pj9nbfKfi<K}r24Bz9bfPd1lvMtrQU4UABw-@x@a1v9I8-^Jj&)y*Iyo4s^%E#E}>c*'
    'Ook*g0}vy}SF3<SfRVPrzxJ|jcg<q?KZLb`HXS}6tZIihjH)#~#FvN~EqwKDI%<1F@y=Wa6@I%mKxp&P>>CLl_a0YRbeam%!UF5uX=`C-kf|Ni@xJLi9+-$W'
    '8rAklRu!mR76>GlWqVEI8Sta~*m0+%EARpke7}+zH+B=MkaAYDyXQ4PXOC!zCTQjKMor3TLwnD`2>-5#FvAr5c71QD$7d@q_>OQkzE!3$AjMNhp1pvClzW0z'
    '+KqCMJ*M3~fi*{i@ou_zWXH4lC6jHIu$VTd9JtzT=1#(tt~dS`51Lzh3|gl0A+y--HSxPKeJZMaMaF&wB;q59H_ae}|8Q*9>+<0ItT_hZ=j8YI_#hB7koK=O'
    '&oD9^vN4PDu*HNvi#!`IODu=2B7nSB_>Kr;i*O^~qU4UcbZ>6(z5QAx92ehE<eO#T^&$*2T5dAsG414WCCav)=k@;jWlYnPgvRfsdDD=o2q?O(L?eQUXFrky'
    'u%~k3M`-h&`9X9k6I|;l?t-Ai%J~j8q2DPu8#gyv&!d`mJy=fVN9zEIM_ott^Vl{DEH9<>`86m@3}D<>my0{l&IZ(_lE}|0YwkP2)LsgGE1djVheuI}O_P<t'
    '&YKaU_K-W@pp{?E(7;A!uewY@I^wUDCM8p;WZ|Av?4HlkNQ{^h2Bs>~HEH;kEM#vxY{A5_k~4M2FcU)eaJbL0P|v1~w+<@h7aQHqI$>_^4kDFdz2FA8@^;$x'
    '81h8tuECZG{_UCjW5>wd=Fo`kuBpiEOryAeD|13Zee4no(u|O?=8Lt7Wn3s7NI&V9NrvmiQuAyJEkC6lRmAhBG{^{`HWytsp}iTCTsy5B%j+r4<WJG83kuX('
    'wlyi9Xj>zV5szZ-oJcOF=gn#Lo8uI%a6^74Ir)1ppsG<RuLZ;(<01DFET_=1T{|F1c$>gx-mXO-XQJiPQyHRg%&B71ZdLbm8FLAAz`_SI&!B0vutb&@e_r$a'
    '&kKvdC(LIX>Z)KsR3^Jq#z65AZN>U(Jhq#Xpt>19l@;q~TEkDD(RZ;Pb$)4rWUy&`gu*T?Xe3@wx%ud_iC;m;yOAma$6O~o4A}{b8IX+bsL=aVSb-k#uK?Gy'
    'IS&;r<^}yGGy@U#LRcimWiZB76#FyN#mEO)T_w$swim4nRXYqrOf28%e@gS}>+W@-EqeF?gy~0%OmjS12%=f_;&dbe9rbUddh$D2Sz`$RjSK98&o2ybvqGLf'
    'lw$U=t^?4>$)Yn&>K9&}e6P!u^m`sxV^P*m<lS^&|7nipW_yPqBhQ^S_}ZKEYDL(W=cqe9su`rzoVfn1t@YRisjg?(v9c;Q`hpfpg}^Ac(qp)wQ$S!&ZIS>n'
    'dD!(t076e}yvZPxaB3S*t;Wi;$9ADnln#1O))AGbzrzW%SNW=ep?<T5%1E1-GjW*NCsiCmYmYYK1kfSn6++X)3S!P6?IXJAJ4s3<?e59+EKk*atGqWo18RL5'
    'x=Q1?V#)!-TX>JJU5|!)uLk?LR}PnTVg2%?($!|dX*P|x*@8g@_JTHiGu1p`1E$Oly=qmUz?sW`7ot^o^qy`1GWbju(3R|jCMb=l=atiYlQ{*nif*^Rlz0Dl'
    '*TF<fnJ~}*SoE>xS?yItEI^0)pC5b*$l%*-l0t@DBxkfvpF*Xn4V`O^PeLY4R+$CpgxHgh-z-N2M1mIh!8&U8Yh@`C?j__BN6;Q(iql$gu@g<sxT$s_9N7o&'
    '#&&!eoqZqaj;DyXb%)dGcrm}h;)BbSQ<GW~Em-s8(T&459eZe^aijN`y^Z;-RQlqBvt^F!M<?CEH#ax4h^(bXsA^?6tZLnk;p_G?b{U62#g^B`q=LKryve**'
    'mq7di*^`Uxb&qIENOqgX)`aq|LEWc?r&WVVYw;{YmIVQS#{$JpcYg1GLs+sra9Y)g^zhaHojg1--omr1#s>$vn%Gw`h7;&*sOt}$N0(x0P{4NEUPngF!v%EN'
    '8ZkchRlVLC2-*(merBKlJm5y!V?!9fosFjP*wsbqnP;Vy;(MuSniPe#n_PY<-?)+d-ZW^+QWf!$yreKy{+#Hrsib?%rpf$qzAbomBdOd@3eN|HI2SQ(iuHMD'
    ')lDqP*#>g0Jwbz$4nfwIh;B&Wn_ARb#sB%x*0OinQsfi#tyO3$xcH85upKSvNFA!|Q-=iNOQr`P3NjvDG&Nw4#q~GlDgHk6fD+uMpm(4`hOR@ujUKmdq&0)Y'
    'AQ0(Ah32^n%<Bq)enoqT{lrz{Qb{$ZWAiVMc%%YZbp{CEJa=%a7w_v*t=Rz4j=%JdUWcEkXr5-!L-$-4BPn9#{scocl7cJ%XKhb`=~GT=-uu9wusL&*64ywq'
    'zMscc>~s0{tyMbFq1*j62&`YOWU?5}vWQHm<LSpfCm{uBu=5|@7H1hckSvcCi>4=OwV2lVAuL%^&*Lw@L6MjButuq6SZX50hE%M4s717J8dQ!4j&eNTDPi<F'
    'enQqvVAgfTi5J8i-Y=G5%@wwk5fT^l!Mue8E9D#`Jxab@J35u6nyjwgVu0u#OoNxs;q^RKu4z;C=c5L^VF*bb<hZ+pb!F#8)*Dg7P}juneKr-RTX>exazK*2'
    'G~6L(q55Btfw(=-jYmxg4ElMXWD|03-tnlz*VS<ApY|FGMOlx(@1OvHkK!CrSpV>@QtI)4F&{pAJU$(tmxg_h7H-u@HTUgL#-u%?qClQp(Y^1TvsPHDW5ric'
    'r&hf-vBHCVar{v*(o5da<Pwrg)i}9*X`%|+gCha)SuR@K9e83yWvrJ#+=OYO;7zOA1aMwHk`w$Tv52>Va*fdqD`C%Z|ENg6WNySIp$01{{p}Q_nqm;OcOASA'
    ')Erzr&)_wbZ{xFRF_AlPEh)vBDm!Nd$*%8lpYpcC$<(%EJWwT@t6LZqr5x<v8S{3qi{0)EscI}5Bl;K~$&|zNJx~psI42KflZ}>tSsZ<B{J^8-9rIxnqE)Aw'
    '2-X{gR<POy??iLI*YUi~h@3``-YF{-H?T~!i>L$U08YAMt0A$Ix#BT!e|p{Z$lgo_tH=kPdtKm;PAXP2rf973y%1M=jfmj~Q3{OLNe;>!SEv1}q(vXdQ>J}s'
    'S^Hxz803({M<H!`)8<I~lb{Gy3p{E=hz&o;XZybPXL;YGVGyhD7n>^K3g9Noabc0-T`Zc^(M|Bw#so{XaKZX>{V_0NQR+L%qaLFldWQ)Nwbs-;emJ~)u&U$5'
    '{=<7C+1@U?tC2y!y)_{H$~T9tO=r%;tiINmAz?eTcS(E=@osZ>paN*LP4(vJACQ!GzXak&%d&8#HVjNPRAli8tIzsie#GWl%pjK~$u%CiU_g%eBD2~tNliGS'
    'XldE#nh@0g;pJA$&tC232*M71KOy3skm_6Zw-EW{cFqQg7+ris=&$cm9k^$%jpf|su^&nHTrFpu!nkTi?J>WNDAzZNHO^I_O<GNEFQn%3htB}ljPYRYg3?@v'
    'ny(qeKY&@H@(Mnm)S5>3NPq^YKwy4aHcsNN14nf7W7Kq0b60d}m?3)TjSJkF^7Ra=@kZVCJk`hM3$|S!kH)LzJa_Y;SBo?E{~j32Da0;I=$RvgUg|=p_gE%R'
    '@SkxKNxZP)77|c*N>957x14P-CX3LM<jN5Vx2V#(^3bfl?A0OU^XssdeI(5q4L;b=a9Y;Qw6<~$nv2S2H0G%=FJoP4<k#~-*Lei)3ha`Fr$slx^oa8k6!t<z'
    'AyAtwGELdvE+s|9PB4T#;RYap07-YbI8T-(ZN$^yYYM=Y;NCg}6Kua)CE&(ynt2O@;mRmkHN~qc(ss!XLUe-rZ$s*T3kVD(8q4^aA}7t_X$29I<S1pYv48%!'
    'P431|vdnLXHAW8%(Wl;NP5=bNQ1+V*_$t?ikSCgxOfV7)t{3wj3}j3tdsW0c@M<GFm(0K00@E*|=pMecCl??PHAo@tKzt|@+j#@ud$zf~ZbkI^4`F$I+A~pU'
    'itiP)6J@GqWuMXd?|<!1JlF?fIm7buc#9}Yf!(LJaX<D&i&{Oof~Q_CeO`b4<iSAWtkumSc=9%|sxCO*v@0RzK)JFLnFS~rNPCJf$|VnyLbPSmN$=6%M*uSB'
    ')_BnmF86IJw|u{`sm&}F_U*%|d;cVeRuF-$Nj1sBA<PD#Z~<K(z1#b%^&d@pn^3HHoYU7LHA0_-BjNn^7mDI!p~=MsFC=b&W1Q^O;qpn<ww7DmK_{(7cN9X2'
    'c0ie%jRTUt2FxE8la8cB^7ZP9a;k?P_N(3wzTbIVpEuzG*R63az2ZTc42Ob3ZeGCA8lAk0x3}6W6`Ych9L9E!Tw9}xZK~ci^dO2e)hN}2c1aqaXS#3IGWPF>'
    '%Vb;2Y<*z}Gr5SZ=tVQInBg>Qh}_qo)bx(nGVkr{A2kc6KCJrD&%2k5QW)bu^6l?r>@6*k0e)+@=K+;nieW&UD-L?n0)HJe71vHM<vHx^sTgY@XM!x0Lhv8L'
    'uH8gp@!%HmmB5ZLL9g^bIWy+Wea`H<CoPl2YNV=0E1XN}WrNz1;xd|}v@A6$CZ^s%<`*h*9e1g$oQhq$gd0J&b2}FbhlMM!lX$@j0Oo6EafX6t)t6W7Jf>+='
    '3ecq6Y@j<ds29e@ZXDrYqe}P6O_~TjD|3jyscJ;ytser{J{VnPj?zRFT2#aEC|DIcrAPoiTBTb@mT5{`0Jy_jYV)JlcFFtFJEb{1=nXWb_r_T+=y_9-mQ0$_'
    '#p`IWCJBeU8mG|B24Kx}TpBQNdO~{Mqqn;A7OzH)8plp2a+xw!(<n97m>5VuO0IXAq>Lb49~4LjMoMKZBpNqd(eVR%{I(5ls2Ok#r8hVpl^`dQzF*iyp+w=K'
    'UQ&HyKieTkDwxEjWq9e-F!7WJPWVsB35TWqWAM@^W%Scq3^>06Y8b-==~v3+YFd|Li{+gaF#bM3a8*n6b%UJnLGUOS)bt;6wx8+^tGaHSiwK|qHfoe)T2*Jc'
    'n|S+6T`}HV8p)Ui!e~jlB|_IbUl;D@WPjuJ$-ATxXKNp(Q)B0risJQK^@v8E92X<~&;sZ{_t^U6>ZErGOd{5_j_!vMlD(C0xeFI+&{ms);!amjKcXikO76uK'
    'X=nH-C55!9xjlUHcs8W6a^YenT1Rn?MwcwpxzVd8+f_L~2x>q5wMw-F;Y1NYki03816St&BkkRHn(`T3?l@}u8sk`lou6aJ0>q9r>J31#YWbA`c#@`v4ReZd'
    'JhXHJKo&FF<`gD3cDc4B4&wp)a<RAze!O?3KlCW8>Re<&cl~7O67q;Tn$1hn07Yqrx95B{#|)Est1QeelOiON#>jlk&xHDDr|=Vw18m*8n7)l9Aqo4djwkW6'
    'y{*m+)f)j@{`umwXyc6n{PSZ3ygS^}q(4nRk*-CT!3@wJux4qVDs+yDS9PFkO#$rPa_!Ywa%UE3(lUN0=>H@~eei2Ej?XT#YU}8<vJxx&xJ%qu!fTCGODE<z'
    'ST3CCR+@@EEHq#y4enfOZk&PJWen>$9+B)tgWPtF0{cKe6Nc8)#ULY{%OP1z3zvSOjR4&SUfgRQL_a){b4m4t%$`v_HE{02S)Xa4F$f+OA1H07T2zDbB}!~D'
    '3-GVgCEwuv-e+HnGD&eaMQ#XMV&#1rk#b-*3sygAX~_dPGq%u+Az}>E1j|3}2A*4zUT>=!+mbonAY%4Ko1V$jFT4*3vLfOV#uWml0w3-}P9&l}m3sr5k{679'
    '^-dDgpC3E-f}~n->2<+S_R<k&Q%vrt`>azgyPh;*H4p|=5}OIF?N|qh{}-@@6RQ7W43NK9_5Sv}I&}FCpwr99J4hT!$7MN-Z)0jMg)D)j)Hcg0{nrW1;;sjc'
    'r4ZK%%d+ow8X692*;c20O$8FyDym+};utf2x*&wm=ZSL(pQeNtpSD(ZwyIn07EvsTk3JePgO7IuzM;t?YdCjwpF51noqjWMNOA2DHgV}O>NBy=8Y*w4KYP>8'
    'fE9Eac^qlq!v{qaD<M@YiPD=6|81AdegDAw8=m*}@At`jGk8wGj25F~Rl#yUA>6~&uOAopGhp5$JPk33bobr~m*FKVfXGUb^$P0Vs6orXYIQ!qJ($42H69B?'
    '!5kz4<z!31=O_?pI}Q5(Td#sMQsdGMi%z4-!0|+F33Tl-(tFx&T}V*FJzQ;NCD5|p9~J=dV<fnFC3y&HiI&zB)v{a4w!6->GMqI_{wmb{E9X9a)0^0k_rN8e'
    '&G%{3JKQQN5bpOzf_wxC+y*?hTvj$EwFXYax5R{nkGx!UWWK^GJd;9zDoidYQIwhXJBZ9V>epzRx47bWElr*%rtNZKBO}qpG?}xo_bAQxF4!4MXYq>6tBzZU'
    'k}}&d@bk4qzT+I%pk_A#ZTap~U2p7|+z(8kE8u5Tq2;pS#9`51Wixn;h5cDWfOMD>X4N+-nzGx!Udstjc{F*MTr7v~*d<^2T9^txFw*nKv3?)M`HE!5O(4g+'
    'w)*jKguj+)Z>!H`myp;LxjfF!ax(Q|B+Ck}!dkN0e$PqzS|;^*Z*Md}EV{k*$>qMj;N8=?>z!=MkK}X}%lV6>BM@qAW7GvMy&kl~yby%icJuj(XBED8l-$6e'
    '3R&jK{Fdnmy#qo4uibtvc@a@A8O%Fo2-?aIubanzVlwQy72d%v=_;-Jb&{a8BAOT|Qb58VwZni4bC;X7gv_BOkK?TtqlHm*6PoR&nb(+S>9!blPnTRXfqbqG'
    '2m}8Zjz>4RsTxZYN5&RN+S~a#EkJxxMDFkmfuInEP-QmGt<aZlIvi03o(6=Ua&<+9#t~eUCgFb!=Uw~siRGEE)<CVl>5*pTLOUb6r&(|8^eiCz)HRfJ&!$v6'
    '12i)JaJVXpr0Aja(5$-$jtj<R??msM4Krq`H+!juObH^<3nr$c->@`l9B0{tgFzlb1fG_YGfkArDjxjt_!*d6JM@^n5Es2g63alF_>`5O+vpp%k`IY2U~mPw'
    '@r8{MtBkY4Ycp0ukDhe5{iE?6fEWwH9zB?+LFb9DxcuN7Ql0RBgXKdd<{hb>Y$kOZ^G+3H!O**p2SWXv-yFMXR*A}Mf{c(Ij#pNBk<(=>0}f#EG={j_9eYy>'
    '2=#f+aE<BGviq^tk~1~yNH$}Lywa6S!q}B!3-Qko#|Dor%2KPDy+6ixBv38SOp>ucx}_`x93J8Uhh>zMUQUg<)}@l>tqFr($NV)A?iHSZ)%9}EQ3kC#LY1GW'
    '-{h}Q4&$P(%{Jv7td{53<qBHjc<-wYK0^=QYDgtK(vzv*pJ<Vr08OEeR*}a1W>KPeTDKRWL^vT*E_ywGvL%dN)Ust=ju$^P(py3Mm{JqK*vN8fJRBe+EwwQh'
    'esat1gE*r_!)j~mO1ZhldxhM&;RgHM-C-?_F;AF4LU7rJU-GiMUQ6rXyffcONf+i5N96g7h!j&e0BUg}##I&;9+g~b7lhFc-#xM6vS~uBG?TFiVgz(4gf9~p'
    'LBwSA$>)?!f6}o1322q@+VhM@uQlu<*eD&@Ys8z~fpN&Ctd#04$W>Q=mf@zW9!N^T8@z&gn+QT5W{IebUwkFFiSYV8$a^Q@WC3^h&5;7-1K(K!=VSm9Kb}k@'
    'P@M>$?0o06M?O6l0Oin3?P}e!lWLKs(mN}E9--p=_PAVv=R$q&b;wP0ta1cO;MDVO$6)5yY7sSaU_lM*E+%-t1GQ}X!x~)~+06~^$qorU3lU-EB!6^^w*eN*'
    '8M0(&5Mu@=g+PRI!B}GzkPGER_?2ntfZn*YT6W>o@F^E+>rvcHp65dkH1xwcc{|`Mq*?H>LEoMJLdvjI*0XQ8q<^ELleg?4tIuRV5Wf%x9vU&clPKzJO(~Y@'
    'vX;&y`mnHA5pGZ`k^wMG^f`r|qzdt|jhBNo{3LJgs6;=eRGMd{b;-C_bq{BrOlPudURrg|I1-$GtK(qpZ<DYYvHy9q6<HYQ{!D;EUNJLFzsXJ1bH;(iZPEX9'
    'nryEPJBFT+73MEe&c)Du2f_SCHUxhymG(vmv%IS#O7g-ItfOmGLQ&@~MN}dt?|o2utkv4x9<A=^J!TuT)V|DN?Gb~Gu{zR`_*q(Z^#SAGAu9)5E@o3V7mOw4'
    ';h==iWPBG9`9z9Lr?$Q({8;zZv0iJ~WrwK8iP%d9IWcyYA#wzmRaJO34}^{e5l7=nnB&_}?KTf&SCflwifRTbK;vRnlEtRxnz03LoirU`dpSLj(b>b}Z7ob7'
    'Ie?lRDsoGMmZKCOdQn#}5OUyrxoK>3Vt`!PHzk>vQQV3`<LP+JIDfMOPuA;H52t*G14S**VK{#E<njs(*UA0U@b6n<$F}$$8Oe~?iL@wN#YE>Bx4xr@`Ajg2'
    '4LIRG?r}gf9qdVG?ZwfjyDJKK=pUbEH#7b>uw~JKOm~3ML+9g;nn<z>{Z^6a$srhg2IRkk+VV$qE3L+?Q?>usc84F913gvP9Snh5B%fmN@bg*2)t6TfW(%p?'
    'O5tb&6|tQl5&#v=a3zuAs1s*=<CykGeQdvaat{$#4VI$g(%pH`)SXu`|48W@G3~5CA<E3%hFFYtp98lMpM;O5lmFeFXYmxOj&FZcVA0lU;MzQtts}eg#L4DK'
    '=7UZX);a0C@Y}QbF*r}@7=j)#%QVjmgqjn;cRA~3a(j1vggu!!j{9lHRg?GYkWI1s3%~8+Hw6EDEu}Fc)jn4N6I?A(rre!Edr9|i->>528AxeaBB=rBI7cuk'
    'suY8l9AgkAW`8(b)!a?yKiW+erX5ZMR4%|%2jjwtdjSGn#Q#z;CJTRW`gXePCXmPM=4*HEYhpMylY6U!CeZ=RAsP9F5f!pj`hE*HNkBfTf{B|@Ed-Q>s|Kdm'
    'tuPhAZJJ&Lb8x>-q!v9}n2CW>@gAaYZ^1_pu>jFY2+?=b_+___T(8Y)Wsc#n(EW!ua5_3eO(y7|dI6yBtWytlgh2Qfj6nNyk>dmGvS6gCO691ytQ85#usY*B'
    '(4XJ-<Ft4YqT@YnKNY95oN~HqpLh?ti2MXHi$!TdQ7X;|IjZ7ORVA%dQ<3wmn=P6m3Z$`{il~)#hZN(Q6@L@1_XF@gpU03lC)EkH$!w7x%DoZuwYx-mc9iv*'
    'AId{N1T9peN4=(PvW%IqakN!u8eS;|qYTK0<LqbvMimcl+deStsu*6k#J<JN;+4&S)}ALj!tc>VXW_I2G5RK#dgA9@qXM?eR5xhl{E94=q!g+!bP2--W`4?v'
    'kr2o)D)YZuz<E#^yM403U21{GSf=3<P8nm0Wkc-nIL>+nq{x^V|C9B<OC(;c*EVfI`Z^58mv|X2)6HePMCgzlgG=|!^i&m+P_hvagRMlWPzgk@EUzxN=AB7!'
    '6lNNdg#=gu;20}3x0OEG;PSPS{Dc6ffwvhg-VhA~b}b+}Hy^7u|Kk&wh<K$w-9unisebcUh8xLN?_X`vx*&dHp;)QcUqa`%EK1osqA=|uT@WuHsR9y67W2;6'
    'wT{iYd#-dUF${@*V5hI29jn^QcbZzph>-697rg@QbWWoER3;k+^RyH5PLegF#yAV{Xe~$V`bMkyg3R3%$a&o=6U6G@nqp3!tBJ)1-A0`V)%%gQarW@;Ihf|M'
    'SP`^w^=WcW*LBi5r^o$76)VnI1!9ig7uol+Kr`K4{Y!MqXCmEhsYJ3Lrj7zG4@GTwz-vaq)vuR&vGBv@8!XR@QJyCY@W=G}MN=z|Y#!6@tu|aTh=GhtHuQIM'
    '9Kv8Y4d2;w*8GgmK#FG;cM@Ykmglq4H_lGk4p$!(l|LA8qWbtxvF6<qBBg-usIQ}<Mg72BFoW<Z%rHHecqu43NNxjoQ3vim64-zIlJu!zaLGTGNM*bbt3JcF'
    '@aqr!K0F2+#v`GT?wIR~8Q(GBHKRNI)+Lt_78TIZov$~NkxgtNq@^CYTBCDiOR&{8SQuQt$DnNjkHo($ZbipuZ33S#cC^CKx04LZJ+D8mFpR5d(toFg_&@1|'
    'c_Yw>UK5mHt$d}f52b6y^j2#HOE7Ef<EqbKC#Nd~gurd?3K@8)9O#!86<=$z8asvO9C%-~k%$BUZFA2Nox;kvpPV23SZj*mvE(Gih{qdEKLfqi&#0>|DpA5#'
    'WKrW@OA}w|dr!80psfX!bFD;hTV<`*P~_QK@)$834tP!URW{Gv`wZ}larB6avY~HzU%^jDk$;)_YCSDvVt%(X)8YU6b8s4$^*7~=V`aCJ-9Bx>5M3#&ylX<R'
    'uPG+k$&qpA*6JHc?n?-okfBT4jgs*83yAR9rAdLaUIG*Z@Sm(lO>Ypv+iK6<TRh$aKn1w9b!Zd>PSC~jr5}k|x%c#ZEXFKE?$5Xhq#LKCX}6oBiYniL1cQqX'
    '`^Vh1V74}ZRZR#yO2Q5#-IWmIQX`oyik>O+50SlJI}8{|+6{3(Odme)IQ$U_vu?q-&N9I<Z1){fR`z+rM^2(oNLheBAw(2|PWr()dkdR@7dBbd`klP?x=rGg'
    'Ewu8Cf>IeIM$cT8fO~fRo^wth0~S<a{`)eQfj94c!K3xMmLX)I)R2o07W@ZA<$IM?Cz(fvuA(0)lf55sq10UI(Xc|SLf|f%J^TUrr1pUL?2Bkh5bMo^!_@vZ'
    'K*fYIg}N>Awc=AWBLD2;k#3{`sP)10YbHg<0QAaBgUcQKKo1I&3vIAL*S3tEF>5NPZRC}aYpP5m>1~&j>c`GJG1cH{;eJ`URJ_n^`o0wTZGNP!@ox|eey-Kv'
    '-ID%-ZYVl8>a427CI>Pf#pVZSe4oS3`9lxO*2X!{0CSt@#S$4@g!luyrH6`AidDSKAm2`~Tz_HpmUGKiny`}IjtVMYy8kT`#s&z@E)BK}D~<KSdxv4zh{rl0'
    '%7cgY3vDM`ZqJAGYi4_xs|-oiiPKWmAT1MTm&D=RC#=EQfzHVgOohS)0ov<fQ`$~!0(kdfO6*e*SoHmga5iDpk1iZ@GBhBRNuaQ#Yetb^6-(P-FCv>cgZXQj'
    'B``O#MT#cylfHAxQ%6ABg5fpvo|Hq@2**r9!Ss8SLMyy_tU}h_J>KpMS)e4@a+}^WEuuwgPsqb@(<xS&oi3t>!-yF3oS}(cwE9q&W%IN<pjoIH`J-~mMCmJ8'
    'DO;ar!DZ;`HI6RXIu@JttR1p(ELTsK9mp+ELb4RNz~_^t=Ly<H)Ror?lIPj<Gn2KFyU$mGEvsegsB*Z=Ul51-Eh_{{-I6GKd#T>r*DT9mi4{SgUQeHui|*Z`'
    'n{xu`4K)23d5wr#@d!<^6q&T2&kp897Fas_bEyg@)McFG$3#ZVrMA}Q?JQ{deqDc17f#!DAXt#-U$waZlt(AjdZGqg)WLlVVC2#j1TbdD4E&ccv^y0{A_gCj'
    'H{1}4TYq9YUcFFjlZMSe!<bswns&?JDdn_LB1_I8wdQ7ZlC3SZ14e2(N9E+q$%8KJs78Q>Im?jdm9sHHxl0D>Gt7QsEe^vVXKZPCYn0vj%HOLzKlvpFI|=4#'
    'XfJhCkj+v=auhwK$u#r7M;o>qM7M%R;iAqzBk1ez1hs%?xW7~d+#-88q=<?yHdKQ;ZK}EeNO0e%H!_=9k3ay2)>Z*^NV}3Zf7HUt#eEf#`bH}0$hwJ!jjl#j'
    'a^_OxMON%)gB0IpX#bGal!v;=eKqpZypg+Kd1Bi9(EN9ldEai0x!1W36Nv3&c#qnPn(m4r-joW#1Ckh`_ggzdIeG@u)!av^q*?h`!(2PK$6~<W3=$)o>cy{7'
    'vvQa+<HRNNiPqSl`3EMc@zhz2bQMgcyDb2b!4`Y5wEeo2TZ9C)r`Q*cSfeEQX0Buvknc@xiLiOAbRpM_Pa*u}{g5J0YJZ}ps>9uQWQ*SzBYvI?enrXCVfxDB'
    '*g<UXg#s;<v0x+^#|CiSHMW|sBrH>+5~IW(TjKdLu1zvJ$0vWsTQTqLnpVhekc^)R85bB3r#`?p$~Kw^@yGPW7Bl1QOPDBa1@*W@gQ*^^y?kPYs=i29gGCio'
    '21<I~P(LNTb{%n-sed<0T|1g<BPXFCM1J%I8car$bDV_nbIv*UVfl%MO%6*cl|CH!Fv}P)I*i^V%Pi~bI1Mjm1r=s_OGQj=0xk#UT1<T-Qpb|xdcbamMuGD;'
    'RUZ%Kgg31^%%V%_m5XAK2rkQQFVKsqtduMnHTp>eZ#>qYzW?Zrwhi9*Dees`o3Kp}J*Ch3zH-Gl&rW{XBiVcLk)#JYr9s^+bM6<%6etRms`WkdpPglc0SMI?'
    '&HyUg6!8=4Gj@tls0w?G#KC;!1Z`Ua-N`=2FPTabuxEiox*N0@5%q)bR5b4geL;D;dUa$1sf>tRb&MGK@6pHl$~GlDJIphd1cvvf&wW|Jz*qqX7}X@Xy+%0#'
    '+G+vJlmU%nl-l_RfF4W=yAQ=w;@-De7_oS`FTulXmt?#<=Sa1SVNNgY5io0t4j@uPzHe{Oa=G0-W0ZY?z>=eQRe*IjG}xA2*nFmE7fp)Fz?;=HKd4b<xC+Jj'
    'Y~3=!kAz4Qk*Y#4K&}9t9NmZ1=cvnk2@!fN?s1h=TBi^n+7iYp=2ymKYItO)D$V&Ddg31C^qi9)A&Y=z-)s}39Z3pQVTSCN9tM=4k98En_;}r7wEPIHfU)7R'
    '-Epb|r>2hwEDztgSoi;@u7Ap>(d0!b<Gl4^`NB_K8UN(5y5ZGy8!w2GxDJHTc#0OQto;OiCNTz%pkil7!Wn=RPwJC%6>kKp1}W2Vo>WmtQs1e_t=(3U?3~~*'
    '7GVdx*(m6hCo|OF?zSR~c$8WBzJ;$eof9D`VPbfDn2z{XN(<XUxgTRXR!dk$<UNiNZhqf2-8Y18DV)L7qb@2t-3YXDf*nOAESK5lDFeVl${HX2+G(&Vji**A'
    'MFF>oAbKZsz~$Kxmp0H?3ZK$YuA@~%Q+stsU^|$WXqDWiZJgkh1bNbHuWE_u7Rr6Ca(|HQ$<zRN5<UFG@(MDg<U>*Gu@hs|Htg#rq^!7=l?<X=?TaxhI9ER^'
    '2vBY_lm0P^rN@7TZ3+Gy8M$2>8`R0L!{!mChB8H*dWhQ&X-yrgsVKor`n0IYwE-6a_Z1O#R`x6GV^J=UJDmPS4E9}W;=Vd_Rl&$^H|+WM9LmE7`d#(Y6xhEq'
    ';HzvK@3n2+c0yf^(ujybM6^1~)&SP&N9L1`3xB9r)#L~r$B)2v7lydiOZ<s^UjIwBLYtHOnd;e<$lQ<SZn*`cths!fxBmRZsXv^w?cvZh#^P~3r*_A{po?Xu'
    '6#BT~3{+(ppn1c6Eqp{-?I6UdT$4D@*f~zpT3=$sv3%>tF6?<bN~N-7?ao3rKpsQezMkFGW;Ru1`55nXX?*C8NZilsbX)a%7kwe2;MX+xrJV5VTS!w%(4I+f'
    'QWDdaaa_DLcn!m%p~Jl90*0L3nOH4D(e=&${;wYnKXW5+EHCX=eH^lL4Rlw6hJTn&)0bsQ$t2Tz(H_n~SBPakx>d+4IZEdxE!OUvm5#XC)6fRF{o6Te_bli?'
    'FQYL6)0{Ilr#c|<_}@}N!r!1)zMIyH2k?y(l&@*dyg3R#xP6HipxO7JErgsUY{ncZ&VvZbZgNqx6!v{y*3jXG+03rxpzLtlhS;$Q7AXs_<cm+ga4~|hLA%c{'
    '={@g`7~EV0d?GM92W|+@fMg?`OHQ;CU#y!6Eg0W$4$0X^;~;5d-E5Ox4^!vuHjt5Twy>~uZ0@o}*xW=FyHqgNKM0KZOmQG2I<)y2m%XE|8mISw^$!wyEL{^0'
    '#foqs)8^gu0W?U^UFL5S)U(2t=~XC;*HTgk#*#X3>k$xoVZ@+{h|Y}3&DYsJ_xy5<ZwcexO>=j$S$tq|F&>5Kh1Q53xLY_p)~}m<0Y##02xsZ#R}2<wVGz6^'
    'YhT;_S$aFi63(h(62~uu@j7Z0E8Eekq7-u8)YP<YNX(}KWDx**lstLV?a=n+bE40W1{smUhDWpYTs;o>+y6S{>+vOFUKq9#^uktVimq{#p9S+g7MEfQ2A;!V'
    '4~ZTlcO|3omb+y#6U9-bzYA7Nlxin5vF;iYS86ePwgYoU0t<bGc+o%Y7c{CFZ$2uErd(AxU7}6?7en3gM!(Ld?BQB#IyQRRU)|dpE>d|ssSEUBvnLmBGPLIp'
    'Ez?BB0H_i*Z7C0?KdlW0(LE_FV+Kg`LCV~!<^C*KkH7vZ8Tmnp$eb<$CLT%T=1vJCU(PKtSdMN}yaxvJ!R%GIxAClv_ijQ=HiK6V$YcX({t{*heyjbtTz8so'
    '?S~2>#8p@~eHJCBA>kYhc!;Jh*o_-JjOG#zSijGbbw~j&;pO8-jMNUl&kg=HE27G18~^AgP?&A4V6~GK?TpXt`Vc$zatBR6Ex#*OLB%bOh(lJXRi!p!SQuzn'
    'K3cKMZ__zGTKL^uiyzEekpkc&<uDnc5AHXCfPJ-8hUTj50eirl{jVaG>J1sW6~dfjxZ1XCTf0NnD$k3QU)Xw5WQ6i)R|^179zxGSKy;3HULaP}RT+)DyC)k$'
    '6Fh}ompL&!G#bcMUxd0pH;gdb<{sgfEm0|gC`W>Z^(9?z0h*>}yw(&^y!EDsjWvES*;9y9(Kn>LzB$b_3$Fcra9tB{iEse5&3b0cghBf!2J>ZH7}z^zMtl2*'
    '@Q)m8LtZ>WCk~F)P&EoY?%VrL-AW{2Gm~$495=~{aPl(Vfw)D77jtkX>ZGkkF(!kiSGvawlS(U)?W_h}s{e1RJBd+tRUzDNcjzQ2WpBk(cuSZ-5+$0cR8JVu'
    '<C*C}qGYPM7$~^DlNLChFKLvY3bX_1co54_kkny^^GF;32Qetsl$UU^l|OkMMd=U=JR%lqBW$*==3Pz586WQ(f7KKfsa!<f&fdg1dLQq>mpjoW!9~g;lA)D='
    '_qt)XOhS#4^H)vABJ4Nck$Zm0JgO)d$*ja)19X>!Que1Mv+*EiRZpi^fasrp_dQF$PM|S|Lc?7zKzEG~_h)g0H4@%Q#a7N>5PalXo}2dM9g;-0w>XYNOEWF%'
    '2JTF*Fca5?D69QPub5?px~@R@DnXrgS~?DDj6>jf*?zFw&>={Oz_^%2_i1N+n{|+o-hu8cbe_J0T%J9DN&wubi`Yv+d%U8h8Df4Gf8E7{WZCCgKsgVH`Av8e'
    'cOT&W(lA+LP!3n(FBGEXfA|!TV6EWvEo2-1k5*e_(Z%n&$w{!}ziEtcTt)TWoVhJk(nKhp+0bS+;&`~8|DFKXmZ)3H3U_VeBgG?6wJAwlB(vEI++Nlb6QMHD'
    'lqZrmFxX(MfcwUC*GMZ#;x=TEB1hxRAL2-qFg4B=thO;K+yWbX+h`yHMu6Bfgteg!&0xo?`FZT|J4MXxh}E!HcHM#M!_yOw*Oy+z<{7*Xy0qOJUe$VM5NpBJ'
    'i>9e=d%_5vmmqJHPGDjKlIoZlg0XAvjFMwdheE=1O1_iRoVc-Lp#mf_t-eMZSGw52)!a|DwIQ%v4iLn9X|2fB%A`w@D!0HV{pWR$hIE3d3u(l(h21s~(N`9c'
    '<4XY|Zl>4{$6KRIH4R$yY&MA5zoH7&BZ6s@h7h#aQ*P$kY{$PPfHjeWw)I@n<`cvQ5N~7<LuU;X@TSo;)DxGtnwX(432_T|2+_|~-mU4^iqlM_0`<_Y4VbZ6'
    'bP#kvW>k4M8X(A0Or+;8Y;sWXPck@g_Njbd^fDfXezLqSKQ8gg^TnrOVGw_{|1SJ)L}x<>Z(wte>*k&EA(S1k9b!smd-aS+_5xrm-nb?>jck<_llC{0uv+-R'
    '{BYP@2=Lq5X~qs+mIwKCLijG@y7Yp75+SBBhdrX^_3<Pl@626)Uzrpuetb6w{}>b;oenw-$9=$gW|4jR{wke^=A?hx(h1(@*#S!;`zY}E!kjs!&OR6Di23@B'
    'A;qu2|0!qHp+$ul{04RaMU+s}$(*$1GOm<#h|6?Ya1YM8w^6S&rdY^p(Tye=5IaJjC5IP<>ag#f_VJyO8XJ8I!oYj9U3u)O&!gwI0Pxl=XPnaIgEd(=_Kh)p'
    'WD01^8%a9#Z>2P6g5sek)>i&%%<k#O*o}zo64%4UM(bjz_j98{<F)B%XZ<L@>Kc8~66p<P3HA^a>+u|z6WAd}$W$K8{}!0{lDWBcmkBV0D_@8uW6&z$Hr*9|'
    'r~axQx%X^G%cKQAbQXG#oY56IN9F;J?EHD52u|B819E(M#xORDU=)*s=|45o2)w^mPqe|~hFhG4-h{5|c$S<n#vdlW<+uatR1XA*ngpvJw<nFyKifRS^9<hW'
    '|Br1-z2(CHLDVmn?dHf@fMsrF{))|raZf)e1Idr5IJD1`K}iZ!=sccHWi+OJ))<{wF<D;3fovnEoFhNDiNc+|T@-Qi(Sh4Y$16L`CD%mffpw0gZ@W_?Zsow}'
    'q6lLn9{Om5E<0NZgW;k+iA)tW(*dc3nd{csroK|ab9JG%$l9C}^-;@~9{&^6P7SssP~de`hl=wKuACdm65YxBsp^e*nY1;{*zIO}G(&DlbA0fr!oQ53p8l7t'
    'CNR@KQI!@ZcnPjO)-cwVQ14AOISnQS6Stsd?UBvAEBb6q8+eE}LFG#%Kw>6%{;ka71fJh0SiIm1c#)5A-+P(%NOjwBF#xP8*M&Al-nfk`D2`|o)skuzDqxtL'
    'RBc1%fdY4o)zEQz6*VkjZhEaT7#l5*YN~I4YW7W1Xy3acC{KW^s8t1?S!;FCjCxhO?-7f#ptIq?aLe_GEb~H|9tmb0gkS&ZHV{q7!_#CJ{{)Rb=X%@BnofZi'
    '2rTVF3IfCG)Hrl8J~Kj9gc9n>&{QMa?){8Tc{g<4tRb4Tqg~kd5Y=u%b}d8zD&e-+817(AUaR#$$Du2w=_;)x#Tx}GLD{nqeje1Ra6N7ya7&ff2M50jIY@PE'
    '^+_c<MD<<2n)|aSpR~HwcTyDtxw=Ayqi3<km-INz=1ZYcOBW{&aFzbgv|z@S58<ibApa9v?DCTaW<Zs|4uT?o2YbOPG6HV`qXubMCd~#WzaE|0SJT1kEpd)x'
    'U6oLvjrRO!tdc^rYaT^qdM^PCoDW(}3khF+n#PkoXBD0?T~)7bDsu2_h(LD>gIA2{P%e1bm2yz4s{qS*bgOc7aGf%g{b_mWDS|m8uxVhgQk6I-&xH<JZHg>U'
    'N0$WN?bZyUm*6>8W@<OfnTs7UU>*S|MLN^}b{BNQkW*r-&oGn<oICC;qtz-J@ZP&W!)9^MJkfHgJf|Pyei|=4XrM{xiJuf%oHI^gLjbvU$s!Z3XG#gv<X6|d'
    '`v1Hbsi`NFCS#doemSn|IxUY>iW5R4OW+IT+L+QQ5Mlz%uCZ1|uM}nJ^aeBWDN)7VuMtO+rHF)@$({fR#(?aaX-`yvqA<SCa*QQU7{hk82|WDa*>0%qc>(nG'
    'PJ#ygfTVCmyHT{=thQRPMX(2h65P={L(hmzE4L@!a<4l_-SF&b4Rb-zU2A1BYk4Hqhpho=D0PaPS*h_wC=}D1!tkdYI21f)%XJF$Qm?a7{aeElf9|PQwX|=3'
    'OS&{fAPp%H<5GVqt_n{DyVjFaa|q>w!`n^~rOQW%172}%+XXR!Rg}o-VEfb<X#2267EXi<%r1DYH?I_c%D)<`dG@^$-w*d$6C&w3Bp?Sw4<(M1$&B|}O4F(b'
    'phhJXKL5SX?}pEXgPx#=KBbUCECm8U;?Z*QOg_BuYL?`IPsrE&LT}Ey8cW9Zun_j7*=mXv3`lyCEZ}e!Z|b9}Z2);p8v_Jg(!@Nf>=K=AR}$N);o0UrdOkb2'
    'n1qS}8Cfk3f+heDMH-R?(BV-xwj<`xSOsRxu=q`Vv$C0~6-d-i(81E}om}o`I>%$@8*(|*K40OfQ{8sDaQwFV1t$I4kNet54Ycx*GZlH)-l3Ry>p)VVTV%=s'
    'F={zOE8rn7QabgS2Lv!5(0+`WljPL)6Ij2o7xrZuYSnD3qXV~`()xMAD&;(SE7>)OXqh8P!V9Pq@md?kT96sL&xr8IRG#4t9PP0jP!geh3?P49JzHHUIEvFa'
    'Y%xWHqGFDyJ=hW6<@`X304<w+fK&A{gDxof&$=Tsx<j+A+wuF|UYH9#UJel$Upwx;*zhm*bJRPMNA?)b`b+zg>$G(obDnq*{5g@?X1zv_5y6KIHub1}UcCEc'
    '^t7&#`ra`U5VN$4CS}m8;6%IiSOyTDaZa}c46+~-6W_!?M=jM}$S5^G)m83ETi<id=1v9(pmORoyLsmbW!=)%IO)imCp4JB&(kr3-6e_bEkdX{WB5<x=&zKm'
    '=Y4lgjAk9xlkcxS@CRX=;?)sn82VU6A)m6j{6gfSe&m*YwLAkP*T+!fy<LBgxH)ZFIR~wrs04RsKd60dUY>3R(*k~)@!iqPm*ODx7{T)mT^!;?fC$a06W(q8'
    '0zf>+WvA2+Nv{hF#10ylA6Upk3e)DAeM8AyPvLPg1#rboF6->nCDX?)fB&Q|{&b>sw<{IHq~fmXyy20rBGXT~iEHkLXZilhEK!<w8=VXUhmSzfaxq7|_6S(|'
    'YDdJa1*MG&d}|BzWx1wvH_)rQr}7NC+bq4o9c|vEM@W}{uy&Fdxt=XF8;sd}9$Om~4=m@@ni{9JsLZMx6RyG`M28w}!0OTbc@_*Pdy@6&(Mr{y;CHB_l%)~>'
    '=0P6eG9NXOPM610qPhFJ8k`1UIzHc9G(|*O7|q__G3(vq+!A+5w)C-jb36H5`){DP_tf9vMx~>#Ya%e*Z}Hy`^=%5HBD4q47~+6|Lkgulq$B_WRz?QysZ*F+'
    'OzpLX)5}-^1#=BS@{k8KwN#8CU7AJ=&0;MUmE6QPoEA$*iT*$Y^!<v|v*8pCiu-i0zB_x>_PD@n6avaiuq}H1u%5L|gw0mqGvt=F=6y-fYCtt!igL;2M6M>y'
    'sehO$t!#tPI7@(dpAc{&(axlD_BPCB^%(6rHl5!N(C*|b7eMkt_NC|TXWGYdsZQH7EQEGk^7&J-w`@qIJjVe}V5~v!{9M0dbR46~S0h%)-(nh^5e?*#@!L3H'
    'C!K#kY+q4=w~S!`cJkh3TaPFQiC7^p3}!NsZ}(GuSLz-{FFO30?>kl{maE8Lz7!62Ki`HF_B~FG`bro%{JY0Q#Y%Z~iOW+`wons7&AfD;zw2WY<JbG|*14_8'
    'a$c3%Rt+^t3zFk`PrV_QbU1)`90JD5mluM#E1x*A`$))dC&W&IZ|GBRN_1iFBNWu~HpMpu6B4XfhE3IwpN{dGg}8;^NZt=9WnKgQbXm&635@SM`POn=UcmCl'
    't?g_5stv)84>+pIDk@>kO|cf|(}upc{G+Q#0DMaUuzkGbK1HycIDTV}=FkVWjg)o(bKAhHJ1pSZ$moH3<}f1#$see~oYXgKx)|wnzTKfW9PQWa?xK!P?NaPr'
    'GRsTP&#y#|YWIRWXp=f;7kAA)60EDArqhPDtUcN<@%?IycARnz=`YNLF2LJ+tWhv(R&&Y~6wX!&aNiy;HlMgs-r6a7%I<wqhSfFGJXz|zAtpN6)C!r=;rS$?'
    'ORVcH(7eVk9uDD)m^y~H3l*R6jQxp_JTlBIv}3=7!}m$pzuyl1MN<$nBD5~qhYv+yXKokj)?h~*R6JpP?k2POyRSaB2%<1H+}Y0}fdIg8c6an?j(||IIYm=d'
    '%ulPaI0JZ*EIK+1%ykW`)T8vvUW#m6ZE1hzl5T9#(0e=`D0aOWEm0Q|3MO3)jUZzaXC*A9Ul_STpV1uu{^x9~ebh1*37Z-<N4)=5!^o7PkHiEkS8a4`vEGLC'
    'd==fZpCk{c2rq%+K$)U_CrK@aZUi8X$q!~+nqF_x^E~4#6yp0U+^z}(=+!+(qW#%}H#;WHFtIiwf|xC2u&lupBzqePT835yX5?|rOq|3>cRIAHDFiBxCxM-Z'
    '5GvU&+N7)O%pzqIbG?j_!?$U#maPL=mm|1YY-!*w#Np=?=NV~>6yVQg{a_O^oJimS6Le(|*wco_>GRewr+;sKzp3n00~_CzX7#_ZX{BW(OpDE8K6Hp1f5|Wd'
    '$5KfS5)2^d9t_VoDzZ)|a{^aYam+J=pDeW9W&jcJ`D`@;lZ)DG?@??>|J?RjFkw|NtSBzl`Xy1fqZ%V%*laeb{uo|YkeE4F<!7LqljKv<U{d5$ta30Aj<MPa'
    'yxsj>uT`4woNxw>c0kxU6sC5KsUnzo7)rk^Gg($KsU-n_muX-FV7+uEK?G-wUwecNQO>aT2i2;(Z||dhVpf{9p|ODPSN2HE&rs->cuDN&9xEUsTIi(mK|_Qa'
    'y{y<2!fe=ItW&TIo<?RUHr5IwN{mmKY9fF|A%U^528_TBGg1MTIi<;s+Fc0KFbd4;1D0WIS!M>pF7!m1)NG)I2?waGupBytvmF8Yg2ITm#ieY;ImF*CuyAJ4'
    'GaU1_oj?VXFS@A)e=rt{-`9TPT`VgNQ%*L=6PdpB0e`(j8p5%>v8%A31sm#>K~s-Rb&3oF)DApJf6ASX+*?2fE3sAY{#M#kq^vabi1SkWOOMo?W{(WRvz@Ww'
    '@nQ<LTJLVS<)lszrvZwRm$D`SO3Vr1PSRwc@U}fTvO4Y&l_Ht^KzgBbsD<}pxW2PGZOZnqn-FN$oxWhDu~&F;nLQs8NROLd#h-gVj8s+>?Hlb}VAiO{&Z`gu'
    '#*|`1Yt5tN?A$k8n=PT2y-a%}RWm7|_9_1}ewp`$XomTIT0@#t2Sf!<IA0c_y8cVq@5sDV$8D8Ue^Y6Dm;iXZ6oV0+7&mX06ro!6lwnw!UK4h6%VEa26sg^Q'
    '3HxE*)G!uu^rqXXvz{a74wNcw0cgFF{8LNwm&BNS0%m1etch8b{uGbU#!I8ZDa_8tgWne?1>S<V<A~!as9p88x9#w#mLSoE#=NDlNy2*ssURk|-y!5n${;B>'
    'yf70{*`-}i48cTA80d(7K~PB^c%DcnXVzNSFQnfMq<>g6k07>4>_s{WM8+{ngn<<a-VmvZD`V^Kcr~o&=dvzuzMt?PXD6sN{|aGNgNI0+^mPHJDrjZGl=Kc}'
    '!r?2y!&dxfaL3{YQ2PDJ!;XqAp`D5U^%26&4?u7Bi{F-)=eIT)pu>k{2sk8)1j4=0CMC+iL%=PWYYk^wpDYEpw}^a)L~$GsD=5Iy8O?#C+0F;oHp)DK4pR{?'
    'Lw5z`o)bS%{h;3VMR-Wp&hI2w7OxhANXKZuAg1^Jp45j*<(~O3fzu$o?O1TsVWm4J(jJNv6J?h*c!X6SIy=i<CJ=cM*0n-9yDjcD7bypFrnVEjVx;mN>ilar'
    'ZD=7zr6`dK3uKb!olSz_DL5)Nr2QWJT^mqRPRe4oGrmUFF?$iCQSG1p8>bq%XW+-kFRSGRyhsoiM&&RIT<`^JuFmWgQF)RNj2Qqk1y2I3boME0GJre$!R_n{'
    'OC|pkYA2^=AiBN6olD1B|M$3iq`)UesO$b#0C$7fX^V5xpj7vA*VRE4QN#f-A#V~{h}%sv+qMiVppkVgCoHw&n4U_5k-E`pDk&?cVW*Hc^z2Ex^<yZx-G|;m'
    'Ngqc<r6lbe*Ye>FM5@nhTe;~%tU$)6OQ$)n?})zY{+m89J0#2{8i@*mt?Y7N(8p5V$wKF`WXu})?_$9Xa4icXL8W0e`_szFijbzjkLjucK-I}Iw|nEq1g#5@'
    '@`;XSoD*P-{wQqc^S3sZmW<?b!T_)C7Y$JRt$di^hRO`uHUU(+g{oirOc9T%EtsFIPOF4uz#*6~y40DB9k0;L?`8ji84LcdQf(5&kYp>tN}Ei)3-{-EyXyU;'
    'EPa|*gl4Zr?ao;@jr$&Z{RNU%Ie=#_${X-SLD~sQY&oVM@jQfCGhiBjf-db=vm=Buz6$@l$nojwSjTZsEsw33;J-G2Z@(TXB>ce2-|XR~2{V|z`ZG-gxMlr3'
    'mmc4g3W6$>QH?b|8$C;NnK3zimqU~ap=$W&lPdsGs?==9=z3v8ugF2$43ZQd=*Eek-%ta>iIuK@rBjM)_4^e>Y0;2yrUyJ)KmR{-2SD~BwS-qI;NU^XC1w>H'
    'tg81(GZdu8TUvNQN6v?I{h~^Q($qv>2nFg+1b^Za_Zmsco2n?c%4M`OR;q4(h<i`6^^5jV05oByz$tifl*9GV|4Ri&Y-6Qok~#HhUlXz`4vLDofvm#w^g!2v'
    'gyvyIOwWxe=x|-$<W(;oFSYu!C3n6pZ~~7c-dUv>RcNWrc}U)4{-2k+l#@3gJs1Cpsw3@n%bkWWkO}Pz%|7~o1A?oUIKe;;KKC>VRI39@>A$tK2cPI(K~fft'
    ')5`2><4#wp?D)R%qSs{!-_Z<mz6R0D&(OXYICz1ZgX+$ft5nO~__^k8Z|n^4A>CDdfn!R?jEzle)wW(NVq+=KINAEgkxYq$Zpbh^Y@wY;g14X`Bwi4x61Ep7'
    '5Cg-lX9OT{!cIPbG>|%>!>#*n_+4Drmdscr2QZTIpaGiI2?zZB=uXO~`*qbyXsZPnd9n>psHRLbISTh%q6hFe_3$Xrns)1S-E+$<PW17Q$52S|42r@Wg0v|y'
    '?y)Xr8?MYkDeE3c2z1dl{G|x&O`?9WYg9^bPlylQ3{rqrl$MKs=oZoagj=g|^xoc?_<;m>^x*E)!>Z*ia~rp+2wqeCMFPph=Ttr-r8w_7S{nhig3qjmaxCdb'
    'nHJ`ZN+xBm$h%=HE5T0c@D8c%vB=IHA|Q}VE+w3QGNHr94HN#R#iaeqLj>!2#}-KQ1W(Eimeb_V5VAhV(O$wdc{Na>4d7<UqDMhdRO%@}g21LIR{)u1s;u!z'
    '!(RnHi@bfTx>^5e0C8f#$i`)$PyRU(AwXNuv`DKd-W#{Y<>nr+uPdoQM^+QVv-L5=1G`9@4M*j4AakfN`TwQJ8)0%F0yM++2qkYvJcD#&dNVBJ7r~~$J)FAY'
    '@KFs9E(A%i<tm&{2bywY{`V<WLH0MQodajMO?7OU!X$q5j=%-N`8taK0@>&khEOCI_Y9YsVTwp-#zpRs>a!ICsVZJu1ZmyiTyd$hmE(<AE=V!N;3tA&<07?8'
    '6}#U$H`x)TJ(u$P9+0lv)pHZZ{e;cAdKe7~e9r<QBG@!?oIAd(7zq$*z=j?;tLGtmpfQCr127cndfC8tPC8le19F>Vf@3^~+ex$D4Uz|zOwHR<#s2cW`f}sV'
    '`95<ZAxHH!<FDrI_8bpPfZqbd-ckh_ez66Z2{IOKP<AlsrvdDrg@C17n5??jY$i3L=bnn)gNz!UnQ3LZ$%ziha*LZ=uS`P<lX|qawL+{AV2X08k4H6=+#4hr'
    'q!#*pl}`6LKXw_sQ=;dwp{Wfl#ABk>oea6-%lczDF&YVRZMLZKl;;A}B|w28>LF9~J6o-*k(F(|i)Hj7pF_YcPDL_MHfrRTZb1MP)3W=8Y7{?Y%MY5+jVdW;'
    'B%@to@idG}7p{$B5~AJTkhb+Bhr&U))T!4eFAv%eB0{ei!<=T2W>gZ50|xTx>X%TbBB7H*)zyu<f-^MKwNLA}{g?kcl78-l1gL}T?l!K>u(6dfle4U@{A_Za'
    'kXi6AsJF$UQs;nrF4551)Q8SR6O~Vb4>@A{s&7xFg`a7lSC4}j-edU7Au1mUclmzq_#SE5AhH#5HnG5)NC4G^I;S=+jM2`RPgY1o_To+Cfp4Qh)x1o<w@+!u'
    'XSfp*jh2W-26kS=q%R~cRactF1G{QVW`}zY9-M-7&z-AIh7!F0^&$A7ExX(ZU?lCGQ5~_FBa;=Y-d5wIv9fdA;+(VxO2X}5#fPog>#bK?I*`7#bKhjPHVig7'
    'P+PZVvuR~hRr_N9ce-iTB&S}J>5Up~dUZxfB$;6bVjTO`bAp$C`Y|EAL6Nl=AaZ}vCz%*d{Uk&`R4JCEl>WEv_;2Onf{Z4?0v7N_ubOj9;tQ4T6nwxk-M@jC'
    'h!tCeV#SuVYXjCiQN`#x7?AK?@XwuHVEr`{Ge991*OS9Ms@YQ89Z!Z)Wyw+5P!lc`04Ds?`tx{)CX@GcHQBFI=-%bv_f>wPGRQ4&DvY3ZHoZleXr6gQhx{~5'
    'RMMsUUXD0Gr^dY2McnpSmYbEq^HZ40UyA529m=8P@%@CWCrT;w0Or?54!n3cu|lrBA9I-94yFZ20pdRe?V-rSoSWHQoiR~5!$gh)e2Dw5m(FE%YCC(jB`brp'
    '<*pf}4YP#nnT1y027diMJu1Jw=kge@_Dsp7iQ~Pw%x8-+hH$)=lDi<(s^j&Of$^bwWIUv4fn7PYpSrEt?Y!KL2<LAM31S=oJ_NO#?B({Qr(N~Zc6b_1FJwf9'
    'flCEdUYjd=NFR%uJT1(4^rzE2>@6upu_MC{vz=#jA`AYWL<i`(L)s7_@t=b6y{0ZnYUJ<J>2Q47g#Zm!yJ_M$$e*?fsJ^-&{q^oXtnk<J88+*JlJ`_&56-ok'
    'v~BL?J5B<}@!5P@zVBbtPS-156<fZjF`$b%I|G|nTZ~xV+<1W|lL8#HZcZuNJy(gg5631Rg2mkTmMqb7gn$dcVQIRAgznXP0a4KluQ3DYL-5$#RDv;aTefj%'
    ';s<ZL)z~G&pt%}(n0no6_M@&C2jLNW7$Jehg~ICG_py^C@dOlDn~?~QSY2tz5-94{9?TJz#Wvw=YE(9mf;~hAxx^R7TzIzAMsCc~%|20ZmdU%YTIc9H;JB8D'
    'kkcXIq`4My1d4lo@mKcm{d@%d%TV9DSw(@sJa+*vK`UXfr<i&`<y|wW41b0b1rv;xi>J1jT*!V`ZKkT4#j3|wSClY0z0MT!)0z?1PtGcbN?jFL+@E`1#-EHs'
    's=$4hx=;XoP%^cY<W|pP<c^jWGh&MZ^!?0x%y`o!*gkJ62m7?aaX3>tE%HA;2amSZI<V(=pNcs=`VW!d5K-jx`be!J8AC(c4cYf6Y91Ds@qaNuCw{`8KXiOq'
    '0jmIXBG00rFwt+^a9vr4Df57&kEQqQp9`!(_#8w%hk#`8{9n1a@9(r+XRss<Z(TTO>$%m9G(-%>fa+x*RkYt?ihqKXVu==!9wFSa!SHeyC!0*SO+8h>)*2;E'
    '+*ib(Z~AAfujY}v@r3ccoIL0ZR^zXr`m2!|Df#!Cww$FqGFCy-s_Wp|ouzx`R3qNx+Y=K+K!B|&^r~Ghm_}Op@Eo0`!+!);i4e!z4w@%WUtKR2e;%ghsmZPX'
    'r@ym}ML4Z``b%}SQI#J~T3fB|JoGe*IbO;6f3kiE7LgOtFaKnzRFm<txU`8o3|KOODcO$5ZSkO|WUC+nh=Mt<q|Cu92q(<a?KvI&Kn?CGS)f@hl49Rtp+kA_'
    '6qrRrPz`i)TPIveL-XGdQe?vz*kaTQyy3(3p`Eo#>FG~cN6VM#If$vILnvUD)O<S7C-L-`O5|V80PGRllMRBey7C*pyKkOh5B154t3(nOQMilJVB^1Q(`#WQ'
    'gCu9oX32|@#OY`Ew%y?mKkoG{Xvb3Lf2qQCVc{&7J4(f|(dj9W;{KJ3hf^UB*20M{qHuM`5+o0zT$Px#AfJ<z9GN)oMA?J$XLJuVmzJzK8Tq)-$!W5+eMdEp'
    '|Gv)uA~TduJwFYUl3_|kn?ZHF%#&LHfsNW|M2g+Q;6)s##u|pk&f`H^d&*C&^qJzG4I_q)7&V-3ghu5LQmD+o5MJ~h461xh2)V^Z36dAGhh&E8%Z`K{mM(*w'
    'Z4=`hwa0^n6Q=;bvW5o_>|}vD^xW%0IB2=2qBS9<8CY(?(Z76{=lYXm>s!O`my;nkyn3orK1o%s!y+kc5@adMaeRFtR<#vl`aW?8t4FxX-^{Vr=T4kq3w?GB'
    'SG%p^D--A-fYzZxG|LOJ_;GqEMfuT8K!fWdFx5_R%1b@5Mov}PAkzJ`nTyx3Daz9X?u?lHmTrtay4!#=!2axH+hHnp-;h_?KEx_vYq%7kEE^;t*rMOSv6rbO'
    'dE_c19{Ccckh%~b1T$)Mf&P-w!J|*}4)h(EQ(sj=A5L2C2rD7{i+$%-PM}w7E8s_+-9baHvqlkg=shfsdQ&aWd2G2Y0q?3e1dF2RX2VTnoHykAe0&-sbYuZA'
    'VfTs|D$CEF1#{t!xc9x3#$9$u?r(oGbh25cd8mZ?D)PzG60DyhtYZpCZ2;QWI&4XatAhNX$xl{Mym8mX`&S51qFkek03;-DWDwaa{^fNnC{DI~8d}36i$3MB'
    'm#y_TCZL=ExPrw?8>@uG%r6xJF-iz0XzIAzYEr%f+sbe!S(V&-?u3=YZ{G=2b72l%ffj*_mPW&}232unZvm%%Kq2=l>h;ZvEhjXdW)0;N_8iL-_e!?njCBS;'
    'qr6TLgVR;E=}eJm|J{0g%r%s5T&h?@$$dwp@4Gc|gVPOW_-I4by?|I^Hz$tiP&oI&fVE0HSl+q0y_`+LdCvSm$w9k0Q?8MjDw!szfQ0D?RX<lDW0bu(v6s&%'
    'V6Lm#3myllQOf$etl2N7?_au+MuF5Pa6+~w4;FQQ^=^}J%_@`8xa?b>ytJpOi+M8-=Gl&p#XyfbYJpN*=huA@JXcq!btCUT%B1PErkm9R?$G&GsDGP-_-0v>'
    '?|fmM#=nZ|;psK`I3(>>i!x1ZOi=fc(0mG!r=MlrD(>%K{sSzo8l$x+VckQBA<!eE`r-S$XBw1dNT;XusigBdQu^TFPh?1o79D_9gTzgeb9!245gDIRcvDr}'
    'I+Xb{?o(!X0tN8s+cUBtUDa{pma339vh}NH?@NfMN4Q%?_sy4n=&B?xsPAT>H%Vj0bV&VTex0xxReZV|o*0yVGm9#mTx`?hSM!;rO430VstHj^X8(1o8kFw{'
    '4Fr}1!azI)q`>KS?5WJSx_kbV33}^fbzA=(YWW)A0}q#JwFd}t*@}dk6g{x(P=MCLwNL^2(P42_6?m(Eg5z(oY<Et&y<~MUc{H$fqqIt+>mW6@eHp~frPQ{F'
    'NaTbBd#iuMR=MJDeo_rve9+T5IoqY1c8H%P=pZZJukk%31S&}0b~S9o>ueQ;`ZK^aRvdY%3F{2ZpW8Na+s5++Vi6<M29fma04_$Id`*2VRru9)sMJt)lw&hb'
    'yt&0Dl$s=81}jwsiG>!=BAea2Q0(Kf$Op?$)T$Gps`5nu{F-Hac${0Wt)Egd0Zg5kz%|wAKoG~K_o1!klr=uXfg#J$^Tq0~(!-4nGizQh2<;X|>uB1b7_P4`'
    'HzMq2(G<cK5XVxQL69I1=r9~nxzU(RMby1gsim&h-kJ{@@;mCnGj9~1w@t}pgQ$ntUpFm9sYZowq6zRN*MEA+k8cOQe#Nt<s}^~ZhR?*LS^42K7gt(_84hu7'
    'eNX|_{`HUhmj=kI_>vbPZurJQNGttpuGzH0!~(qj&dAi<NLDGTpv)<u))Kbm8Rei+av|}Bo7)>{lRfzgl>BoxaEixsHOk=UV9;9~7Lp(ub%O9jcaSFkyHnH$'
    'wPX;^!nb<HI2Pono-WL>sB+1CPZa#`&>W#GDB%%O&grCTw|A2*<UDam2-%30N<UT6|F?<5QEnKu_PJ~ln%<lFPP4Ymna%HR^}ckAvnK)?TXF@QxnJX1u}tXD'
    'Su!p1tTMF{;<qdRJT4XV+sz-B!a()6_lOI-u1*F7NO-kGSu~fCY3TMAe#k8)uKEIf1BEsdj!aC;9@6Qq4R<h~6Kd}2W?8<dgM<#|m5IMdAuXk+izAM$AlCpM'
    'FoM_0Q02x>;rw|uH>adSYLrmX(&Dcueru!Lskn7rr489LLNsTmLB!9D0BIXfP=~yZ5s4HXs#40F76g7_67jePDe*3Ujd#a7IiVV5yl7d@xnvbW!I2HwV$FW1'
    '4r8v2+z4(Jc(JVa(=a<7^e%hVNQ-k9lws%0C{HI;iYKE=ITBi8QfTNubEin!A82DOrsCzq3YPFu87fLOV8XoI-HI{^EFZbQJ3Lm;G3#+QXct(^Cb%L9zP%$Q'
    'p}av379%T*kn+Xy2Cm(!$$^844PcoLKwVr@#iEB0F<$xS582*Ue+0%e6ax}LZR8I+>4FrEzKAWlECj#JIE&2<xqWQCF@mEI!H0*y!}LuH9IqdGXxi0O1r<eO'
    '3*o*@Owj)VQEdy`fd*eL!Tum>Xh1o8jyv6Af|@|yFEDC0)n$KS=GPM+(bV4tn-0a*_{6_}(;t(I&eqRa>%@Qq0>s$T;WnN~f7U-^mHY~*<)?E;XLH>pX3>2u'
    'e7dK;kt8;mH9l)Gza|nFNiqy|!!{U`0sZL4d{3SB*Y{{Kkvv3iWuR6T(R}<Y6kF%de*qg)D2S)W#TJr(<}B>OgE*p>v{jL3_qbO~-$aby9;|WD6<cn&<-8_{'
    '>ytf{;|!+T;kF8_6Y#wT%n(aU$8@d|?HHGD`{>QitX4q4Gc9yM)~Ku(<9ALA@|6cX1h6Oeks4kMNIJ?wkCM}?beK#KB|}XXZE?^z{;a1W<!N+vwhsz1oabJl'
    'ro=(?xtdJ9gLgFgF>6LJD_#|SI#4xErk~Vud}@(2*-D#_O-461w<{?&z~SgXrosOP;$mPfJc1v0QQs%%gQvQ|-p_+r*Z$Qw1_I>p1svpyqFFDH`Sy^pyUdk*'
    'sFAZG&s-AXc3>(+^jntV?e7ayx*(*jA?Vg^;1##fZ`iTyLcd=oPx?+4EhR#4FV4PFYR&hnh#A;w$zD@BXSA~AoVyQen3LKekYQpHYCtbfTZJVi6J>dhc{)$0'
    'Rr$+kQ6ro2ob>{JubAB}WU&_XuAdCO?#c}z(@ZO|t8U5<%l%KPckTSPn>dj1|G~%bCKkEB@Nu9D-J|vTUMYPo<!7}zZsw0G@v~}J1alijTi;0=)gk^|yJ9|9'
    '2>HFwC;AD=-y-m2_lkvRh9HQ(kQ~s*nOO8<A5UO-4=-K=)r4i5bqcX@|4k>Lh@M5I4MLUZi~d(hT9B0H=XEqxukkzi<EMxPHfBvP--vX9aq^L@{A%zUp0MRo'
    'pZQ%GBpV#%a#kaMRNhWT?aR7_LMSqBNUBJXx7J`ABpJj#pUFS)#`$s|4>NvtJ<b!GlUX<JLx>5ISYr0lLUOe@l>gZFIpmwB+ZL=tAhj8H5)xkX78XWEUuVo;'
    'Tkv>EgM41RP;e$n!d!5|^q>$mNoeoWyr43nn3+R--0wP|^>aYb6@9lERcK4Fi@W;^v$sa2Xf)^P$_Alrd@a_J=>RWboSPqhU_%RS)URI@&H#HN=r5kU-Hp$&'
    '25P!I0GI$5@fsM{vlUmyJ=HDwPrF`XcdphDbJio$Zx2eW&Ved%aIuK|J6z3XUh8Y|w@ym9r9M}%ih7!7hy+G(8)CE86@7O@?)Ry8z0IXY@3?m|k<`z0T~D6X'
    '4RtJr>dq?{!mBv?Bhn&!Rx=CUL3HEb?jJOGZ*6f2J~hQb30X@0RvhGF7D1BR#DCmK;Z!NQn)d>Y?(Ih|Dsg`J4$$tpAB%V)D@qc9XSc%5!ZPr2Y{k(XL^)T3'
    'C%6sz&)9pl0CI%gcPO?eTjOQQchehQGA^9eN>spB<MDtNAC1u?2#edaD^74jL;!OB6V*Bo6J}1qcyH+6b%%d4+CiI;8Nc6MSTrK0t4qp&U<o7ISb}3Ec&}@M'
    ';ruf7FJGP1Z}tW;NDr;8WA&ijv13EC<O6FG<xpJd7I@S^NT`)I#@!#x8SMF(F^W~6SbyJI=|oXFTXOH#<hg5V{ORVyMQ|MC8aBA<ytQ`N&C?BAMl1DmJ^eQz'
    'Vql6SEYs#dBIjw?ACnV9B}xEt9HXfgt^1ufziT!AIVyHSm9~&gKisx9Fa$Oo*f7~GZ(}!Paf*#;xg0*^vWcY9gECppAk^P;1n8pz<RYwFb;p8hi-&#<jgAR+'
    'J|2dE1-ow)T1EM=T^QOE*G2HTN79JDlkEFi<yF&mEZ2*21q*nOY{G*^TsbF)P9bcGI?Nkgy9|F{kMmx32E%NAQHeRPfXqBl5+ZKm)IRz#dD|9QEo3?kFJ|y;'
    'xHWEK;qDUeAt<49ctbnkp7wPE4z>B7K}V7y-RS!48HNs4QS8l1iO=m|B>4(xIjLsmJeZG=gm=togXo^^_I+k!G0QZPY>2(P_s@t(J&lfqOd*wt!LzDX5y4<~'
    'fzap^02APT0_`<e5BBu!<W~1exK=i8>y|svd}6@#$Ar|AB>)LyKKLDFdYesmWgCQts4h4ocUXPtRX$g~H6o|zSN2@7{9ykvf&f!frnp~X-fG_J7_NWH`X^lc'
    'Zb(WpC~tfW0#AAV?LET)IBc!DFX~Icu&K~;SFKMsZ*nKdig|l(;$5Dt0)|csWsuCDo6cY%OF4Lj;=Q8N2ljP|*#r&px%?G^0SYdO=t(<b(OJ?pIZZa(Q_LFk'
    'q2njWq>O|WY+}(VFh147HdmR;c%m}fQ`35I2hI5m>JC}3>-L(KOEZVhCVst@g)bmXrnrkU*+BA(a+zd0ilqU*nx$>i*&t=PICe_L0|H%vyJ+<QhFz6oa!|6<'
    'Q}Hf(^t%&3dr&9vz<Jqj!S^L61DQ@DHy&?;IZpD0zdhVX7dd)}b$Qe5S&k?g;3pnb$Z=cS@u0G11^OBnv;}^*x~x4rMQj&xKVMb}a)AJk^eEBkpc|@^%Bao)'
    '0Stfm`7~K;7**bn`t{Dd6^yUsYN%_!O+bst9a?SM4;sJEWgm3$s{jECYTl{yL$4zv7ZqW9puKt|?>OjPc^wAW_n_tMsC#L63Adr710B&9EcM<#2DuCBKDiEy'
    'V7x?F0^fX&n=O%L;SV_}ihC(Z?HEs^;;bLGp-=`;b|Ga_HS}u40^Sg+EKv+6t>#dTF_K8umO??&<{f)OKi9A;si8g_gaf{4Mzx;Mj;uXCVK-myC0oSrp$xlo'
    '!I>YqVru#DbOp@o$TmpPj}tc%L^RK>GuAn!QWP8jb_&ON;k9iR_NJfKkkupziG0k~`K_yNoM{E+qPErgT;Llxqm@+aW1Ud2P+{f?K`4S&TZEVW;1)RIFRWc9'
    'AD_sp^q}%nyGKlvhJb`49RMk#%k!^05SOp%2JF({ssC2(sJr9*d9k*O)4=mdTP^is>8$$Bi~eV|0O)WiRwWcl6`{Kjn|tq6Gwp0`$wti?LLSIz-ra`lR8C3*'
    'C|OL)apD}+a#M=M_T~{0@pI$22WhKaIL^2{5p)Ovb)o&CTjPOSSH>vGHb(ow798;D-{4FAYV|6Be%cBUJ6+|kD2LB3uq<O=zrV6^tgK*`5}D<D)U8NULrc;!'
    'H!i}IC@Q2G!ECOQ*9Eqh9r@^<7tNka?Mt$b?(Vlqm+4t47D!Yj{pJ)hDC4GD@?BkrFe3=;JzMwKk*9CN+3}&=Ld*_glB9Uzj`H-k^Xj_E9GKj?Dg3`=d@9_`'
    's~YxuvPqO1b!J*WF?3Vzvhd$@P2OO^W(<BTqPr07^BYH_E7HEP19?04+4UN4Uxq!1gwpZsnxvb37X1j0J&e7&;{|71F^}aY*x-m7q5@n;XgYk`g^?rEdD6V)'
    '2=%1V@A-qu0Pne{^Rh`QyQsN-Cn7mg?21*05u?1~Iz}r_5+&;RN06?rNhIF-xp5BO(Y0J%<gCuXW92?KjJ7mU#9T|O&TbZW$)jZwPG#1ort&y?fFMIt{owO^'
    'T5qS=+r$@;s{W#y9?E-Q0ais|R?Q9)DV`o7a$S5|!Q`BFYzA{DneqK|!k4toI^cJqtfJb;5yMU37#}oO%dEyf;~nq~mdi87R8x&Q&(aQmI4@nE_){Hi6)_j7'
    'IBRjXb_)-}-g=$VMqBg4Q6Yh4m58CnQ*HwRZh@(|kZL78WMsua9?g!~PG=pJ6TJpgXjE-eVVLd%i^d9+M`X4THH`@qkp3P6pQ$Ipn7L>9W47*6P$`cZ^)~tQ'
    'VFi(mQ>0{MLEKT*+aZmV@$y8K5T%_lK5XyU_N=5>gRq-30-J!MZ>(FDkIvU5ezf`?{~Ce%UhTIZM^oW{|LfnwqcT+zX#snwUN#&eY$kWOu~9w<Qh-2m+B=#U'
    's%sngXSZ1$DQ4y&4Y5SWb<JgzwwMSR7As9XqQXUbua9$<3>EStBnfo1!^G1@lSL(sKMprzwy=UO#h&e8Lwzz;DTz4o>8bslLLP=|5D{fSaILp%e~^T;j1O1G'
    '=f(x?oR$e|Qq!AjNsN3Y4X^{N1~$L<SPqaxRa(rCdohtJRFf_AM0TymvXr(z71OTH{l3%e(#pWG>euad_QZ+VVo7>s$jv~wkW_4~NCfm)Slru|F2)tlL~#4)'
    'Y-_j-l&w%F=0jE?z0q{iCkm(VSxkvYlFXxaA{G%-sg7ZkZ**n*b)j><pN`msPQ`IRipI7kPSWeMoEZ9@6kJO^;itmfkfzc8Ch@+~(tce5X-~|<4W_AK9k`<>'
    'WOZ2fjVDv?9r9x*H5JUVZ+UsCcW<!VcE#K8Vo)w^%W&gb!PKT6fx1lrsff}O+<}u~Aj-gTDdY3hi|Dq2gRY~WnydOqUpILe{jWw@Mf;>?bHJx)kt&CW*L)4*'
    'ddG@V1~6QKKCv2o4cky<HHhDOgYv2O#BERrDpUvo5b)7-Ixg9?1VL^l)G(U_(jKIzPT0uNl%-7&yh*4^Lrc*ef$<>YT0Jx053~P-O(I}^Wz1F4+DE~s&ICi8'
    '_otrb>6$CO;5wj^iFs-;1FKDS0H{M>$$-w}A^&){+uy9aj~NRdx`jk}fKD4ldL}U=?&2Q!@qabF_Zx^xc->Q}PyF4jX^AX$<-O9v0~PTiENUh@)R?tNclp;i'
    '9h#vkeu~qEmtLU1#W^pHxZQqsGPY0bHz0rh0=4-0xL-Fp6rJv&@Vgne9Jf&(<`ASo4=uhkUd%hdyGTRQr~^xbK_yljtNhcAeUnc}6gQAThqj|Y-t5&iHNYz{'
    'Xe?9V50MKov(7gc)xY4H1~$vFxA>|8#kHUwdk$1Ar;saK#{FV%amM3@HH^X@cB;dOdeyjOploVd3SkIoj=>804cUYog+)PfK32#DlssRYOR`S^?Spg-dHY>)'
    '+4P+YdmW0DLgtR<4Hhn%mmBJ$<fxH5A6M9M!#|ca(}$}wS^$L0Dz915+Lq$#fL0GQkkfoa&ws|mGdAe(7!7;3J`4Q2nTL6+LSV@BoZvil^dHynKZhp|J+Y^z'
    'z%~}2QZNZUK{D&(*vzZqI@&IndWd3XIB=W=bAI;n+6aM@y5@>DDtyQ*XE&ZE)4p_KWPbnfC<4Hfr;8E`o8KC@nX)SlidL){;J)j<0o~vlit_20`F7#fN|JO-'
    '6~+OYP2_EerxODM?|WPrdKBoFz$pfilETQ`iDTJ?lXRG=op=C>aQEoeby>|ujvj$0>!1j_N4ZWM_9s*&D$Us5w2X#e*p6*74zW}9d=blXK5^nM2XmHI7j*W6'
    'JJ4<VSPRr5h2?EYHI+os{LwHe0<?kkYp5H3q4eKETTl!0BNJiIzSJotaxZtVHm=^8)CERuB(B-uY18M1(xQ>zO5Da-hCllY=NJ)dC6wQ?PJo?o%Ip@*T+ovH'
    '|Fn1MQ3Ohq`uOi}Ag>tI_XYJg?Q#X#qqbNDQ+QA8Kk-+S!ea@cgt|D-v;>s!$EaEaf}K~pO6?vxfVohChfkA)wp+$UR#CRSdB^F00g=!b3<IKvu3jto)t=7O'
    'GZ#WGXol6|mldtwu17-hJa?Tx8jx!B38^c`ss_M;Ptuf4My>Zqp?Z*TR;>3|OrgxMlz~?mQ7u+(a(L0o;8_i_@ap$f8gPQXeLSGH4R0{rM^dGE<#7Tr@17K<'
    '%G~+zm4s{t6`E*7xj`tNx%h5}p{^9vunhCf9lC&V^Q|sutxTE8Z_3z%3<NU*`}YC6hlS~0r%w|k6bC`}=M6@KR3adS;@qu-cw?QC8mxLZ)42_aIIE6T+X#VQ'
    '0;zR=V^~Do4(1%0Q<1H+g8)4|v~V?@Ad-7_om5ki+i&jJQ<9cUAEx;oN!QvjvV)ax5(c0|HzAu~TQ^f^Y;PBqv;wWI0kaTIgS*^ZG>J0UtLv`MHwP7N_s}Mz'
    'Ob*3gGP78eJ|cf&G@-xm(tkxfQKig(EUz`Td74a049$O5+p%7c{bwHEy2B_}ra)gD0}*{v*O`<fZeN+I3AtTJ>yT4kUmzw$P7+RW%c84#hp5(e%f%mQ`#K{O'
    'FO>!;EsE&Ju*%H6csGQl*Ep#_m+D^25mVU8&yPL>$J)OQQd?g*^-A*4cD;7isT2TV`WjBHnJ&J%9WsaU`jjCU&ZU$FSqRVBoLm>s_eM0!8!0SM_4@t^s?WWl'
    '`|oq2K>{qJ6fDh#vkXFL<_;}l0=kKIzX}ngoxgJQ_Cyd5G>TAaUG>QRND3!HUeJDufi`T$q6E#6=EA3q6V2Z1abQFTyGXC1PVM8!KINp)Ltp!`TUgT7b9B6)'
    'UU^Hftx0$I`ddTDDxGx8i3y^`8Ix@WlYgjIqkH+@-!?f79NwQfPkJAm_4T%Sdqxnp=UNDi7y^-;kNK_e7(@6R#pMNtru9tOvlv+a6ERgpgR)9X3^-Zt_Gw?='
    '>!=d@qfL9Sf!~kF7n?dN-4<MmdT@2hvIm;xu`ydps<fH5TcbkW*^&7MDMA$a(6qRV9i>+sngCQJkSSRV3SR6}@-0{Drc8w^+khF8x#CrgAof9?G6uHjZL*?u'
    '03PD$S5O+m<$J5ycv10X>meO=OipjHi~TJQ_tx}FgQq@85GU`{`g-*XB6h@G#E<*@?|`SCM4(;!hn<*(oz?fPI&lY=-vaP{pd~@3V!NvtPtdsf86`l&hhMT<'
    '8DrOAv(K%xsj-M$djVGou?7F{vQuWl*W)EhM{_}jum850J{I!>V;~80Wn?#k0T$gv;@=@hQi>=kKDL43Z`a;_tDd2%#Oas@_XVR7M$57u^6=V*7?fF8V-9G@'
    '&F3`eJyN6aOD}@ZcOU=TF;8}f%U?hxSQN>qV#1c_qbv6h=4lWOy4?-3-sqWp$O4st605U%21-+R;N2Ejd77azL&uih)y^ez(%L8HdXBKlhpQFt4aus)*uV7F'
    'H;hHyULW04Z)a{%Y%(KDZ`>I$i4}+|c<EnZ8`)kC`zOpHM)({{s^3e!>q2d=31-b_#&H=F&`1dpf-z?LZX~0}ba?An{p^mtc8oE_t8(F9B(L!*$eFkB3K7^|'
    '2s$21fn5x*S~18E<{_gAS(d$aI&Y4&cKj^qwiHICTYYA|FDt5Jmeb@JX#iDs$R;oGsG6w|@=a9Mw+Rfzla05E4J0D~^^NUz*u2@QO$AGA-%_RGLk$!eiG}B^'
    '<p;8aTsEEhm^sp|c_tiz$96Dd^_e9AtY;Mbs4rOd`C3ltUl;op=V{^HS<p~oEqj9Za2oiSB;6j|$#Q@X&$syB2gtAQ<x>V`1$HwjKfE9KHmCi&YMzY~DtrZc'
    'b-k#vG$$Yky}O5aF`fcKx4esDysh(CVu*fyrnM)(GJ{o;w_l@EdV|;*bO3_1Fk(AT4GuFya9$NW(d!P)s?G8tOJBkB^IL1+`%X6P))6JqVZpn{1qs+MUrkfC'
    'avL{t;wU(Gl^=AF>bQx$9~BX(+>+)U2Q|aO%tA0wHC{HRO!W;~6l?=5A)fesJiY$0(veFG?$3enZTaf!+NiEVn7VF2fgLH6uiC8YqJ1<a%F4UNq1r_ouBj#@'
    'Om%_TMj`O)-G8g3IUVpj3ux>+rY}4L+uI0V)Xj|jNi&jycG`L_@1&9UI91TDuB*twrx4$TIcNuKs93?-m_-N%@l;YqAMZRSzz=@-0LdL0Rh?Azrc7=j!EOLp'
    'lUaq>%eEi3(MEJd^JP@<tq+OTMVc6Ao-OY*%u;6tq3tMTS&hs@Xc2?6a-ab*Cb-S-Y5g#_(^iH1OWYsZGG9SIqzqP30<67(Km@KB6^+z@`Ohu^En*kRPKKAf'
    'PlN?aJ8!0v>3!LRd&?FZQ>3BL+Q~=~AjzJ(_hCiAvbRQ4aI3ym@@w6+%Ps73`d5W4CQ!1@Cran+mGe5IN*XP<SMf>Rm#=*g98WmMU?_5#SNJ}a)lU)NO36(v'
    '*SL;CQ@?;ueJt%Tz80g29^>B^!ev^Te3Ug@?)(2sFGsdK^Wws(Kdg)YU98^Ld?mGXHO!bxG{}1+@9pUPjZ@j@gH!!CfGaQ)PS^Ni-%(=CGGN<l^X`9xUB{2)'
    'K)@3_hp%MZ&X32Gl42SwCr}07XW|P$Tx`j7713uWzIjeCV?ZQ#H!{NAEY)sB;0Pisa@(F;>7oM>9EYzB4`8uKel|TZ$Zjgjr4Pc%=|>rds3VGnC7=HkisXSI'
    'VJU}e^F%HwXXC_(RCf^_2D-*%m2t*kllXUUMYN8Fo9j=P9lw%>0UA%uv|6jqYH<?hBKh69evh;FCehHuWQRIa7szyAQOn;t{^lyaX+K&u?l}f}ZC%$9pnX--'
    '%K2GX7?VB|{v+cqYy$q)^*QeyW$p53%*0!!S^lV3<^xx{mx_p-*^hPNQo<L-(`4|1_xk{r(208wrDKhr=d#>jTf>1t$V<wB^#}rVYOK$0%m&`iJBmF#MebBY'
    '_yJqvtcQ{t<{*#x4|+;9TtqtI{EUz8Ro|~~7P~Sh1aq?<6|7Vh1VfSN*$y&3fE#|jXt}1ty)C3NA9ipH-*BGlK|$|DTIMt-U=8$ghNMjheWs|w9sWp0C-xo*'
    'Vw~oDcj!RDVA$@yFIZHy)Eo(rL(Pw)shXsCL2w~t@4pnAG7yp~=de%Ba#C@z9rHvcbg;Jnoh-s`sg9d3LH6Ey_jwPR_Qn%{V3aM|PaYXI(GGgbcanfHnwOCb'
    'Qgnk-q#+Fw@#kpDp9FPu6{fj}D_D3t3VlGT>r})J6$kWm^HUYsR`^lT$_$(l?TllLnP?sGd&B=(8wmtTVm-reIn7~?dlV_+DJA^^`XOUf$@3lfG_S>;C}p%o'
    'cNJ#gb_~%EgQTv}hHu7`YrD@U>P+0aAM7KtTp&}1@<%SW`kyz-cvS00Juhrw-8tcXWD{Jb&)WB~(D-!_Mo~yRD0kr#%EOj+cRcL!&PN{_bUc5>(-H-Jm)Uvy'
    'b3nIx4IGCqN75ngdU#eM=hq6I<a6yn?q1{=OVo2O8a|bk?j8=MuJqhh82>2Alfwc!-m9)EvrW#_P!q;Qjd*ycR!}=CK(9kIJx;!TBW!YM0j28zWT^Jy3coo5'
    'x2F@8S*yQ0EFFhPzN{9V*D-JTjOMk;s5!7^!(g&Vm`#$VRy}LrC#$o_0;~DoVb2j7!5C!m8!)YU>+W1wAY{VoXC%DI9RL1JJ6+bpCncWX1WGx~T4Zm+0g}m3'
    'P`KXk&DL~+%Ek{+!sISSNgVS;8sqk@@LC~$o=r$aEtSltiPvqn2{}AEf#{+*<HA~Ls79O^Y)J*P!kIlz)_OD0cYYcI?#$Z$(3}WzXq!PxYs8SXLib<t5q{ai'
    'dZ$0r@K=_gaz#zIFJ6_Cag@PcYzeH`qWxH+Yk_r{sWAkX*tWQHWp*r!^7bfBFDP$t*uYLmcJSTqy^IqvTNrF<p+$x3?*~sHiJ9YM8K2<&YNXYHO^zS7O+3f^'
    '4t}{+<>D)LCO3lD8tI4=`B1*J;kf<K@PZQ}50BqAv#W~4<XbR57f0+z<(iL;j!&KyfprX{D7GPv7z#ko&J{(?xfC#n6n#ZbW~+x&q(Upn1?nxn2pA6i!ik_%'
    'W4^6vbBVH-cB!Mx_E0s^0hHu?7&C0MQylaC%zR$|4M=>e>(3|GSz;Sukr+ge%yq)3L&oRICLr}H1YTS<X?EgGpxA>6Tg@Txaa`9cW1fY8XMZ~(WhH6BViEjX'
    '6l|W_x=<m0REMW^GiNF%QE)KqYH!PSX;5~P(Ya&^@?NHLr*E9nse?9IYCiMfYz!pv8az$F1JCyz*Dyw_g@SBU!-0n&4>KSEc~mK>0uY84e|XTUjyADrRBi}b'
    ';#tdDJGjSUqt^DC>7&b8<wE5YOB-^25rsRo$lrUU0x=OfU8qX9b#QPvL-R6L>`&k4U-9>jRjHR4wb$6x%8)s-wekjWv!Yn1T5Tu4K(!r&1sD*}qUjg|E)!PW'
    '@Kvh<GFN(MpaP%bSRgcbUb1nYI2B%w{IK_cg8Jm)pv7gH@<FBFR~z@RuVExEZdq4f&XW0>B*m~qq!4pT!b(3QlH#WL05in1-%frhmZl$3=m)zXYQx>EXnIwH'
    'i-zx{{j8sD4EmoW2C;v1>*MJVk+KdD{d*3fa`5(I_v3O{Rnq|R%IyQas6&HX4V#3?AQjvr@0GImg0xKqV6yW5Ri2(|oX7t*Oy>`Kt#b$t@4XoK@=~}{?qA=D'
    '9#*lJQ!2HMa<xsf1)`awJX*qcN=(V$F6+wuDX6(gP|vBzkiHYK@`lXH-EPqW^|UgU8z|+J43faQCO8Q8nynZuA8NU0e~h(=+)kW{onYY02Rkx1Gy|WxrxVyB'
    'g9$>4ksbfIM%<74XSRLC-p3o9E=0qsiblw<s?Dg(#td|lp%J;@g5<JwBr}}8id4#Zxci*Z1N8K@-9N_&SU(lNG41Mpp1&gqjPGCz3q_hS5tyF|GtePumL90^'
    'cX~fT5AazT_+(fP1Z=U_<5KB)n2WQ8i0Xo^G0%EAK|+jUB0AA1$-WcFfv#6uF;|CCfV}7_r&b<(zoF}OFK2*v^k3Eef+Cs&%{}giEX!ep>!g;UF$TQslAnC9'
    '53>)H2mYm?iuBj_^u`&~NyGk<UWwbBZ4@Y67?&hm@7*9TmWnO4oTw^G6YU0z(cuRN*F_|Ms==hrEq{eZ44g|Yw}Xn>znZt8CZ>inBiqW%8C12d@gN)F(fXuH'
    'fv|^{)1Qjvbw`Cv;ovp6SJh-RnXjqR_Zm@VBjq3_9j`ns4|bVfe&jY}iDj+o`Jpi359Ml0a~fl&pLG+rDn7VOg$O4n5oj65PkE!hdhqCKkMa3V@36A5&#E1#'
    'Rki#jRdN&>QKOvJo?{1OOOPtxU}UAp!x|bYEjhGVvxGjr6@qxFQMM*~Z~1~dyK{#cYxhU(Kw&MTPZxMbwHoCw@ZNdc|2h;o$y)0KU&0hv)DjLd{>!qBNjdfM'
    'X!QcW>IMWkbQ3HbO~BN8kiw=f!S*Ts68|md8mN?!P5F`som_>(=j%(WEK9FP?xb7&G|-^$B|;FoP3ypXY!s0_gqe#*neXk~Na?-{ET6x!Be{wPQVD!A=Mpf4'
    'uFSJZnTUFR6;_kx*Hfr8?i&<LR||nm(qE1PY<Ow183BtoSPkp{Wc^7t&s@}90U%BFkg)B>%jAwCg5Vy#!Fv;6LT(#q^#q^n**}ndT<cgyDJxY)G1Ue{9^?vc'
    '>V)l|Z~O+;v_*Ru+YQVMe)^}BXU00^?WT5zHMky^dEUD759(eG7x3I|qOjg)=`iY|#Ff^oosqs9g0*@Q0o4onYYFqLD$2elBUK=MA}VNk%6G={I-GcuOKTK&'
    'Oh@SXVg!h<^OxipBjVfpYPBj!(th72PKjTr%SEqO)7`yit^r0w#P5yH%4ug^b-=t6CnG|$-Q)8q=EjB-vS;Hb$4UA*2^2}1&C%;<>ur286lWbbY4J1zhkfCx'
    'JibPb!MelLOueV}y>|ignD=Lz&i&~shZ^@xCn+_R-zF+EWs(Ps3RsU65FZLyHi16X5WjCNvlh{eJ#pS-o43nOp@m=-iNZf>^E?tCV;P8i$#KvApZ7o#SrM)p'
    'YqLN<n6aPGanYf44CJoSl}3;E#FlEHcOHtqH>flRE*ELeG7gHsBxZ7ta{eX~36z-hV5qVHP~>RN`xfY87+e<vj4nwX;|~qimZco*taglmx2wv<$hb-2n3&7|'
    '@k`ne*_Z1okjpxoBz7BkD1_l=K0e8d^CR1t6gRCT?qP+=*ey0{?yhi*3_yg)ALQwja=>2?uP<c~=YSj<Vj4SD>T4YmpIk{Cx?C@Bh~<lyTNm$~G%FiZO78qP'
    '%k^)|<0~}Y7_%R8F4y~ZER^XX6@8JN?wKqcuBWz&YTtwmx07BnDXvBtb|&^mom~ITj<_lNP@A`F7YU|*&z-FMh3$h_IK(P3>afI2L?af)&o9dzoHAB_v^@q`'
    '<lNUBO8)W=JS80wB?s#xIriUyhjdM!dT!1LCzx+@G#a*Q$6^KGVSlKzQt6GC<RUvvE@K2nK=y5L%4%_v8{(J62$Kr?9iP$t{#KN_iCEL{+aI@+o^8d$7K4is'
    'J63E2UB^sL{qvRtH1`NsR(Dm!NtUP>B8(_Pkv6EsmbJ-aP3f}8nIBoZXl-W@v@{#R@+gq9CwdY5EAOO@pwA$jLc<kJGOL*MTke{cgO5u>xF<f~W%FB=$X1QG'
    '7@qzyT>ygdZ`j2$F3G!ungJTnSF;P*_HR69?%YXF(=NL7JZ{<M%z~M)$TPv?OGLQe^!JBV1)&Igi=euVatg0XqS)XHAxYwfl<j>o2>#Mks<ZqV@KU7AXFj^|'
    'mkn9oJ{VGzGA>uUVqd|fO&EG#W5RTNAh}ew#kEB3G|=>dN>)ZWxYcrsz(Ni<8?cR*_PjHnN#coQ*#ib01hir}^dVZCKmA8-7JZf54J~Dy<F@2{k@9WQi5iJ~'
    'PSRY1CrOI*Ci?zqgX{yzt7|}uThhX4OAQzbeq7W$^GLb)Kil2q9%A(xY*B*FxxY+v5G9x7b>FK%qM^4km|#`g?yzWxLO0p1u1B=}6nSGN*I5*ANfGwM1WuRU'
    'Q|mLu2Yzt6$dDMwW%#JZ#u{`i2P=~!!f||rFZwMB^KUuZ4SxXDC~h&Cr}I2Q^FOq>IHok?K7hPt`U$Quauo(PVf%QwFn!}QpmOa0RnAE-n<<6|O3V{$2>E=^'
    '__!sEu-V2#oVL1)fZCrwFGTEqtaoA5RP8rh_#0SoLV-2O9RDQL-}1K?^2oiyTDqSAgsR{-Vh5BzZ)WG*;@vnUCW1k^?dt&XF9Y<?XL`lz*|bj1f`DUjvzV1Q'
    'N-rL}S(*aH&=!~A*A}t_Q$AV4Ca?b6{Yt8|!D@gNo|63;9m*{7M1fH-$J6;FzH>8CFJ^Z&VQ)EqDLbl)FD@&FD2WvsA0Ipfb>%<;yFrZ-`<>*7YI%|VX7+U4'
    'L0|-#S!_^%3FfE8!8#-JyG8`qhm~<ED%rE#ZhM6k0ly4s^F<j-IVgAHa^%xik@DA#fjFImA%|Agm>Aj76?I|q9eC%ba=`WPESO+#6#RCT$aKZrs-@r#z4-WW'
    'N$hA;Z#V+SC5XmGTMHvG+!ctbCJ;A{qByW6Y$En&%o~$RaO7Liej!g{tlzsKi36-1tn>8sF1E+lx@ITnIB&W;*bnZvqWw<%PUQAsa<YAj%00O2s%2o!q?z`Y'
    'h{0?7t5frP7&mM(DaEeMUU!io{#@7~{jd@z^>>xwoSKcs<WO^|`E*Gu*0M$f3a@yYo1XFN-QhK5^qVt0%*{5*WmDwVo^R%18!8LReJ9O3Juhs{OT@D8d$R|y'
    '&Z&G5fIj4a<TpI#C-5rYz#NZ8fCLHV+SX5?(5b=nuID&KtV>UZoR+iz6c4B5Wzu?FAN{Ga<i55mLfd3pax5|h`eFdktF<FcY&ZcHnP^$e-}(?|H|$R(S0T#d'
    't3v;OMt>Ee06qc~OCvGqci1~BKO^*1xAUAtm_i$yo^J3Tzv7uM=Rcoi8Y$(aFpf+N*Bz|SDAj?!FNpO*3mrrpqxWv6`CHHR0%J;&|Iz$wcXrs6+Fvs=zeIXo'
    '6xXNONSr2kVtaJ)yC<c9TpUE0@QFs04|D$Q2Ka-7Y`0Jnhk*ka7uLyh`F~Nxnr29SrH~1j+gC4M3<YNyx@kS#<+O)zkKIu6hCSSa+Yl_1rBN}1>%7)Ug<8;u'
    'r1iGQn9+QNn><ib(M>cRzp+K;W8_y~Izc5C0(sYFUUNrMh$E8r_`7(DLrm@3wHcHXX06f*E{uKoXumrh%=3v`czZ6-S}mRuoOAv1Ju_xRx7%o||IPZeu!#w&'
    '-YXuVG>%DiXl{_4)rGcwMqxA#|DV7!J>*>l&`aYdD+&??P4R3mf-PLQOv+tHU1m2EMLIn%Xui>ZsJ0^J?;(SbCKC+UgO)7)E{A*xo@9Zb_o&%MsT*<;9REQE'
    'Wk-K&S^z!qH|=}?pk6rrVUda<1VecApkgPzPoZC7|GKF|-iP33=rp8-ny!-DdxNn)2wMJo1Od)eRc3e@6fM-GX{IVHSvSKwk2tc=_cKeY{2__9EDsX0!3$cz'
    'i-{fm6`TVarynvaD-8cfUpG7)8dMN!54i_`@7{`y1I7GPO`yip%H@V(AjGp9U`|cQ@(&+~4DP}0WiHJ(ZFo<v%C>~C2Qa`u%pVluqgk}axesSAL5zNK-P^Y?'
    '>W}iPU|T(1JxP1ZulJBKkxu)wV-?;#fX8~RqDKhX^IxMp=c%!BYx)5HFZh$wtjs&41=_48fqD|?gjz4(Fk7`Ze*y1Kin>$S2lEw>bo_MzYRE_X-s;okuKC&6'
    '*efE3wpDc@guD863T((r>5lNddYZjHN~uM2Oz{bDYi&LD!`kru*VMy}jrd;)#G(Je5#7icLtKRAX_}Wlpbr_q!-1SHn8Q@;NosfLbmwG}GE@0S!U!n$J?4<y'
    '^OWc~iT^atjMO09PZ!GAK?I^PQ+>IkLsxcZgvPB%&e1B|tcG;5nWFO111Fi$QJjLEm;h@c4f}XGW=oEo0*KPS%4MUIdn7FQScEuja0a42-p;(#E$hzQ3~H0L'
    'PC)?GTt{XEY!kt)nvEx=!wwluNbW2mEskz@XHLp=xC~sXyN+@oHo~)UzGUC8BaZxHmjd-eMD7YIs{@Zz>`fks-;>)o65@#h=2`~mj$}3@kR8n{>J#xowa^0j'
    'iVZ{^D(vl2x<qEBx1j8Ckq-)amLei=$F%b%0LdB|G1rLO**wj@J=SFx27W&#7UyK&Z2LA&ZZ=(P|9}qD?Wg;JelDsXMpa+$0P?7yc%e;sWJDkY(plun=1qMP'
    'r=SxB&1~0!uWw|o*eOCaj+x?V1(G5<U(EY(qa(`{Ofu3%5Ujm*nv4L5tqf_*Vx=@E4Ayce2@Sj`H$oPa_%`yqXmo}|_`4NVC6-&XFbXcq0UbCk%8$_@Fl@@;'
    'M4O3VN^SX7^0?ji)TO9-#H5k<$FLWYx8%;W*c0SBb)Th>rJ=K}w&OJLOGE^VzY(!Y4BfOgeVs=ENy@Ti><O{SsF7Z1kNHCSRP9tFtOSIb7*}-bGfWh^{Fiqj'
    '>!6&ngrkk+iM|yrF=<4h-nakgM%#i&MQtB1Z%pfPvr^63Mc~K7WFr<OL6OcLqQUH%UyO>S@T!-*)YEls-;L;0)y@>@^Y^;FIO;O~BSg+t%tKv_?h-u>1fTy@'
    'X@uHVjo|WJz^|^<T?41G49gkaqn%2D4wJB9(O$c(qNv=w@Xw8qOuN|!dO%fxub(66$mPDfptO(G-N5;)HPd3-22MtH!_;;e<nemo>8`SSu=y{(=3!F#IY_V('
    'Ml?__32v{1I}=P(n@;N>@9kd&>WC>~DnA4FmI1{8Vj6dNQ7|RmUVzJWg|=r?`aJDx^dsK{6SYlnGZS3uLLLhwmh~C_oBsLgD``&kETI!x;v$aXtY3mUJe-d6'
    'T<yv@=6o_aeRcHoPAj>T<cJ8B6e-9~ge?d#qJ<}^u-GSwBM>`nM<xofcuqPFbsB1zUyEi#$<z*-EIy@4hO5~tkd0_51tmv;TH`2Iv3O5kFXEf4uIMCAV%!6K'
    '&Ch%<-nZYVM*6k0zDoOah{zm9QDB}^j5xO9FKvpAZ1IQ2na;?L<mp{QUBBOg5`}lMJ81Sp)LvEReZ@)LTMP9!gBo@FDFwt}X`T1i=I4_qMLY&fnwn&UWY&Z0'
    '0#M!D%!H7A>iv~S?$!=Pp_ZkIV&MZQa016yevJf%`PggoS%<vsNZ5HXAv=uyjnTS0q1`Aeh4R?)Z`_Jl|4j!wtId~G!=?}<-0EzMlh3K_RKypRG>LA#Ml5&?'
    'Q%{SckXh(DA`hp6c*Ab!1GRl7O-QH{n1&n9)^I?90irxlH6fwkF}34`3nUTmKeZ$9nsC_;LD=xfUr(!}V;42@;T;!Xb%IH<u@G?jWdV>(cY#*CkYQ&|z}uJO'
    '=h;Jl<}w>+DyR969`@S_tXp&<uMo(*#MnEjN&g^BUC=qe-7jD7_&<^ypSIVMPqbQUO2C#>tBzI~lkL(}f_+Cq{KG6zNA}(?5{{FmTgpIv(;sGZdTzPctWQRN'
    'T~K)pjmFSvGCp#Y`73o5XEVR)Iw8F=Q#zr)Y7v)~NJ>9ioY7#%mPHH>$(gOnZFnE0CH;=d=Dr&nD0+i9d<S93`y}!C0aBJ}lZtlj>oAZXK>y(yS(8QqrkhkJ'
    'dFD#d#wm7V^lG^%1b}uzJaS|b90H=7!uxYh$PNABUs@Kl^LUD@iJL=xg@kT+4ISa_TZ;k*uUK;H5cfRr8S9zf7+w%+^HW;h)yjjp*%!n;PnM!p9%n1%#l}jV'
    't%$I&1n37#$Dvi9%mAO_9)~3|p|FdX+J&l}m<tMmV<`XY(!C`D<3GFGqyhPd?TVPMLAC^DY0yNWwNdEs>Xr#Tg;ww64;H7|l^+C%Axu@4Y05S<1!M`-ToZIU'
    '{#|bipmI05d-ED+tnD?oCfS;4Nr|fhQP&L+*<cD)raPrab{GyExdH9fH05BtNfds=+S+n2zoz8Zey^1}XdmN1*H|zG@{V=(x`LSa%xcmS!rqb2cE<tmI?Ra7'
    '7iX(2MQEyzB7IO)7^56-E?Z<3I|u5YY>%0YJSqagpYl>Hu}gMVj9VCxmwzM(Iolr>_5A2qVnZh?pjMbg>4lvLe2V|8MrKwO<s;Oga-{vi)hw2|P+<Dl@3gcq'
    'PX>Zut07#r4jxlJ-so|E#u3iV^B6<26b`*SbETvTJ1Ha_SKoH}<Si`mXRM}-1{c^Ome(H;5O>g>rM<~Gfeu5Lzz3j>$_pQ`D<ofLX{E18u9Y@b>pSd{V5>N&'
    'eXPE@fRSd3UJ?K}3_98%pPn6~kK>5{*l$r8<@9ZcA1(?pTt7*LD$&P~(Li-`BisN!dHj`oX#9!lof4^HI8*R3<!}s?gnm`g<N^eMCo;S>IM=$(5ItG)O!ou^'
    'K{TKs>RfZ$i)H64Kt~9M9CRUr%t8VXN~6<{S539?ck3#VC2Aae0|XujL|uF?th+a)50`^1g%kUB-y@>Hsv!r|7Ja9qM~X6l4JVT<J=P^)cNZ--u732+P_dmf'
    '?yOfzZ8ab%tB;VcfRqGZ3AZJyDedhY_MI9q*yzEel-E?0S-u{!MtK7Y2cjMvt7i<3Gq5Y9LFsz)xnRqo&nWfP5-;uPHMhlpfpHqGV02wol|cB$Kp3)Tn1%8v'
    'fc2*RRkKrCk0m->yVC$VK{R{!CEW<OyDQ~jqp&S!097Ew!3heN!neADkJDq0*dXT`Y^}xH%}dAO;mm<4AJD+sJ*vHdBfb9Jw!)hF$@-(KEV;tNxA3r??;m)n'
    '-G~ruNsvrTH1&umWma|Dl`@!Mxs@6d;o=W<H;~g2j0gpqvA~A@pfAiqV||3boxa*7BNV7ln2H&BSYilv6lvR2i@zTlhu7YXr47rNS$}VxKmL}&fby$FZS*&B'
    'rk%H2$nkK=pm+qr3MYDa5y7%!0?T`?1{z(GLI$>@>ULJBNEZu)^5^jm8QGVDS4@-msIF6ZT!h>ay^Oc7KzdwTz)WdVnosyKb@VCDS=`vP{pqGC!lkUPnx?sh'
    'L5*??xdF8>%}Dk0lD&Fl-_%(3%)Pt<MDOJM*v3k5%3X!Sn(YU8RMl4{N|h{nm?};v5pO?j;#8WW2P}rh%GSaz<?$Y_v%^7{v}_r3iD$PWtIuzo(;DcV;a^q)'
    'I{0fr(*LdW)IBzKgt8z}q%oBa=dEKV+?zsC6lZI$AOi+Q=E9BKVG@xO8(wi1lZ*BI#k^m1CdQv?bseC?vIq^)K2@BUJ1sWK&+U)VgW^Him2T<tz-nv2_%d~v'
    'hB4tC68}=cLI)mHR0)*U!SFPCyA(ba?fR%C=`W4AsJld{%u{A5YiqP)qE|Wzsx<kt4)vRtU7aMW0XQc!tAj00&h6}1-`{8pIdJ28uCCAIfd?rPk|CWdy@r@N'
    'O7_^@Ny<yG*LYBa^1(OtYIH1yq>~FJ9PXiqgH6tL{*ihQCzFK<ndgS8Tb$A?wtq^1%Oop+s;Q@LZ?NTBX&b{WQT8f)reQVSU&OLZ(w0|?_E)N(p`HT1^o!y5'
    'nBqsh3vJBVIyWY4gP*-W&?c`F%!u{`f5mXg_flP;)W>o9aJ=QK^)iU6K%y@qoEh^?l0o?Mc7)p;-Nq^Q>Y{c)Q5@&%uAyND!ZlFH5za$MN;huYfU^1le8L#}'
    'Ttg~a(cD{^!Np3#!h_(P<UsK(J=`j}L;lN!A`=QLx8iSPVTeba=+g9LS}+AAy|OA7x`?qdz8dc@)5M`yg|Zfw<wI8%q?0yCkY}m{H@wN4$m&nYj;_Qr!=3uT'
    ';#H)r8Bj1Cp1UiYyf|SzilIE&rrFCjR37`-9*#y6rrfjbb>^DBZv6|}tJY8RV4a~u6~|DN4jJaqtqI)-n#GRzFg5ZV=Q1}HIP7Bv&cAiRg>|8*Sm<l-Q2m#_'
    'h^c&kFCJ9*duatpwWGs;>9v3DhB_f%ixaFT1$FQuoVti^TQtkOPtrYbS(n^3Og#Zquo`?SLZsd@KAfssDDj6+?*4qcxvK?pdr@)bya0zx2X&wpvdtu53{P+0'
    'q#_xI5<h3@0AR~KFW<KIi|THOBA~}RQ88@U8<1dD-#qXKuEfC2{#A&;HlOK&#asP$vRC@k6&y2p0^^t0o=?w_1oR3o<*S>R)KbCW3p??M{=NeqV#1eH@<DjH'
    'KtTSoB`4jV#{u^j$yl#*jp}`k+VN2pmhp`Jjs+ICDt_+{uquo;qz>AN#%1Cy9w$buXP^0kIC~px6tl2Ww{gVFS#`EmM-h+}w`SHHtYFLkbN_Q7#FU6iUD%4&'
    'GPHh^K`vBs&$ejiYn5R|*@Ag6QT^_~%=US3GtL5ito<cbOAPF;e1y8;TA$jC57d+a2b3N)M9!@i?LOtgxb$+|nvu=xFwIK|XxbECr{=eT+_N>}ikfl#naG_I'
    'r`<uNDs(Y}n}-Z-rE#=In7xuN`9Go)p|;C>REFhJXmA}^Cc*3+25`$ZB?J9${`|$VfePUa;}s~U((6oyK9fTy@|bK!;32z{GBw%gUQa{4h=qrV?%3ngo*6Ww'
    'yMDYv{=L4&sHO)D7cfm9qa^^j(}F3+70h9}7lETRpiJ}POgIqA*TTv&(Q`MRvGHLp8B|HLH|wc%)uaEq^&Pa;sH6A?)or%8<1&J}9ze`@%8msNhneiF@U`0S'
    '*2X^5h|BffG8(5)+Sh+smmbP;`+CelW5ZGlH3Lj4dS_~h2W%_?RVV<@>6Xyg0%zKy7TcptOMEe91ja-;Dq4nOX5=dNR-PBMqK8hD(1ULhnuxe<cbG2d3fiGE'
    'GQm1`ua|Y)PpCt2V^|8eCf7p6-=^dAW?3}jXapdmW#k8c1;aOMD1#a7FW(J0qqjM}442qY{QZ6c5P&yd_$v(l==`3#Ir)7Bd-S*w@%@)dkVLhZ?0f)eLl}6o'
    '19D_Gf&ym|*mkfGd~ys4t5M_AfFbMh)Nj_dC4%f-@w8b>2(mfDlV{SEkn(IAO0|Sci3lu^w_tckv2xQS7Se5tTyzT4;|d*8cv5PUa;$w3pY;6p>Li@DWkjuk'
    '4wkXIl}fb&dHCF>o<}5ShY^0)(O$Ia0Fq|m&d%QIGhuso5U}VjdHUQdWePFB3Sz#n?$ToYI+u*}87?+qioq3{m3;L#=R5~XF@88COQd3OEo7Ip#$(-(R`N4C'
    '!w9N#sCYn8u;4LR5|L!N#U1&b2QEZsRrC#`TuLAOXM}G?rTB;jt@5QP7oH7!jsf3*?D|L4QcDY>!>_RGM$@5QV2f6&!{XWeV4ehz183;!Cn=9Ox~zMNnJjL('
    '-#8>l2DJg42Y5p&o5CkXSfRei`GeE(&?YLT`E!UDEa@`;BR_;12yD%~@p`g+4f)MwNcnDznbh$5@cZ^8^>&GI2wc3xWKMML?wN{fJG5hv2ccH~egPRxdL!E7'
    'lwU52#@WttDn~}C-CsSw?z_8H<W{f|0h)mA1PdFNKeBqVl^dCRy~COnr7K?1xAlp!PNS@iN8-8}MG@txgBk)oBEySONmakFWIKv~D)mJ13x=qvs0ag67Fc{P'
    '*g*tDGHPIS#uVPi)lHN*04q|V;m-yyO@;KTPi|8S<;T&@)W0NrCIFkUgL+<e0G`qx{phkWSC`1cu`t}T!Lay!FL3+dF>s6O%;wtrVHj!OZw}kmjY~aUwsV;W'
    'OXX~}!UyAjh}nW;gmitS9L&Pt+z+ay<lWv~QlhF31<wdsgB!1Shys{u8v%i`eAvladnR=_`unMId9mc!_JUxeD0CjNsg1%jETTjgtXja!mdCn(RnYJyBIgZT'
    'nX>+b<8Nrg9d+3}f<JxFsbHFT0DaFJ0>m{Pu2D%b&c~oaijvXNzaF`+2}%%U1NK%s!|RSe&ZN6Ntc_{(=wt2d2}a%dw!}jE<LbQ@7z-9$s59+QrTejljd^Cd'
    'N!VPZ&mv5ce7P;`le*6e0<QwG&r`Xf$)!uGC9##Q<4^1D<Pa!%&?M3z>lG-rWi>?r`g2u<e+CXV!8H73k0OphQyT-HU2uv}X>;6$@zr(lq2N(%UvHQpM^@VJ'
    '@d^23b@QjBSwq0o+Pjz%N!w+LS8+*ur#HEbN3s{!YSZ@^+=LIGrKT6}66kz}v$e3a9Tl<;BctY-YnNHPS6;e$REcSt%-o)cew}~ld8XUC%7n!EaO?XH?mKLQ'
    'THf%+hZvPr84}(7Wk&^)`f5D4r48}o0gV2Q*=Uq5{|sa598aUKk_|+B?@TXVT|@QHif!O$J?3Y-$5AYn=U<vLX2=mi*N{KSk&n!c$N*=~4puoPkz5|KNS`;I'
    'V)T!<eS?c{u!_62gJ~*Tf*@p){m<%aJ%jVz)N#!f8pw-r$3sw{v-M8KgPO8e%0iCp-x_?q6Na$Tq|muG0d>GewK}_F4iJ_x2A5={Na#9(sCf$Lt3cRs6pSO$'
    '1#S9om-w#9YcBp3A1W2$5*RKuRcY*2xY%0m|K2n87q+rHG8X1y+GIV+30|XXUj@kuO}<bZ!=c7}iYVPGw68TyYJ^pAu`5n~EHceLZ=*JSzPr$#dnDL8;cxhQ'
    '_myV~tv5_tds<?#wBACFV4p$M23iYoM)nm99u9C-wt%6S?)Zr+>te=O9`%2n|GUOwOVF8<zBn|049nszUpQgIi6!aYJp~Gt5Ro_o4sz$bS_12={pb=>0Jhcs'
    '@`R@&%k_Pk5Hx}kjZ;J`q&@v-3CVS5&mdqN5d3+_+qlAC5V2Nx(A#(z%H-ntU5Xo00>;I>IP^_Y_QYEB3e}@4BNDH<6UY+Q(4Sv#AVFLR8CV8a&PV~uf8U75'
    '+gE|T?jH@d8=1%agAOy@?%@f!s4L70clFE-VD-eFb3s{<mQvxQSTD2{y+BscqRV%WNo*Zrx65$B$=nDj@|nx8lESTo@}x`%4bQUoRFH+ahUO|TKR1%kZwvY%'
    'eRV3&L=rjEO(UbH{Xs)xhH}@8&Vo3P*dGAn^O7{!BMNK5y08)o)OoQP>_Y+$T>BOI_owUSaZ%eZ8P3}!y=T+=rZ5OKCv_p~AP0fOyAvD@Q)~u0f;pR+X9ngz'
    '#I!OFLF!Y;^^I$iDgR?Z!Y|p~Dg=kG5TGl&Y+ZOCQjgWS(k_CCm&!<ZNLC+`^%H6qC4`{Wk678Z#n+%sr2nAli`~fvU`ztIeOXl|+6(%kiZEM#Q-WA4`XJc-'
    '-(b>fLWpG{{LBVbDVc-D31tO=Ge$4RWxLK1U&d3t2BR&!Nhxuw^;aR+KSobCuWy1`*Mw7rs9EjcN31W+>a0gz<KVl3?bmTV{I+Fjb>5JkG51ko+3H*pUkC0H'
    'Y_$E!;F#*Ed_z4^On?U(slw{{HLJO-J#Z2U|A;aHwG*yETomJjnm(Du$qVz~C5pH$JzIN^UE5DANrwx^WNlU!1ZIknGp@CN7s;~swqWi!s}Om$)-xa(p8F-g'
    'Y(0uSsj{KyeY?1JD5S$W$bL}7&+ocNr6Comm2xpq{o)%JKIe>t-Gh<6=3rAcE(qHx@;lkGNM_vADsRRuATmKkLxAe@+Jat;)7vTPdHvqTxdG(bZ2;uz7UHRr'
    'QvB&JwUOa`&O@K^HFwlEAqZT|;;Zh7&2RIYd@VKVr&`&{1)dDTtb4<ATMJcQAx1b0&Qfs1rEN1Rd(IF3Y;pB(D(JBKa~QrN>`(>l7kY8z49{B(Su{icc-TVc'
    '!hU&-THXlqn`iju5^oitl67A8ZxP^m_)t9gMad+v@5uA9h43=J?W&x-1#erYjhjo%qJ8@b@wj~GV*z=7#XGu+FUtaxM?C3Rj3Dbjg$*2WjW;OD#<OVM27X)_'
    ';ZRGLt8to5FM$1A$gN~61IrtRJ&6^qi{l2ezftBJvGYYLql(zJjJT9c?~(LSc>uQ)0FWNk4Ll-_|IoYBjR(n+qj9{-!cEgJbxvOwgXe@9Vo<G*g8c&h(B#WT'
    'fGlgbLNiMY0L8LLv1AyY9OtrY6BG^+P32v%*kgLv6R`vtIVuYgtzQT;&I<c_Q%o1OxY3y;=nU&TfwPq*e~fh`?U<Dnz7HX%$i@1)>8^-Hnz)Pv=a^e|0|foY'
    '#Q5-640`&IH79pe^oVwryxFML=enP3dgwRwSsu<VYO<cewGTieS(^`w``ad7a?RSgKaZ_1^LVw)Rm))g5k=M$O^87_$`CMiadVSqeZQp~B4~B%hxv1>P6aT>'
    'bV$$b*(_=p=Rj+(wUQ`dVeZ#73a7PLnG_0AB4~W8q7``+C|L%*_vGpf?Xe-3p`>E7(t4^KO%WopTvC{*t3V1p<DRP4;i5(7Uj40wOj{*%S>-=UMryg0OZjSi'
    'ok;0^pP8zKCMof$R(TnQ@9mmkEHGr6_DoH|@RdyzI<K@Kh3u*14ZZzW<TV4yrfXV^u8}L~sXF(&{AHM?J6bzB6x`X(h5uj{)j&pWV9BGEjGjMZ7`24H8MmXo'
    '%a4J<p~S>+5;98`_rG}Wu@Tpy$wXAK&c%5VzfC*3T97zI5?8W>B&E7<r3Co7LZY%8^MxDE1pA`>PcXVlwk0z6l8e$U?jfp}9ss9faoM{rER40HuIU+Cf{?r^'
    'lS^U(0r4BT#v_`5TJD6-Ei~mObifhVDyQnnM5@5~*=I_>GI34goS(d2iP7#ichVqwnbKd!(&{;&iGS0*DtnI|8*T~uA4^;jDbysmhA!$Q<Mrd-jA14&Zbv*('
    '4OzhFUZ*P6IOTcbO!8o8oX*0%?6!c88oub3+GJ{2P9?RRs%eAmu3^2W1fFSGiPn~^!GZ@tiOz&0CtPzS*lR)uvuVIl_ZjtL6&<68e|~tA`682B+;G!V0nNq*'
    'LwR*d>B)!cdhi5CU+w6q4Ldg!{FF(HS?1||dhQAb;~5JeQ0a-ISg@}txdO~`3wh1|M5o$Nw_V=~ai2rxB?T3t{%5xaGG#u+T4H`D#TPxNx%Ty%xT!@ypNXDP'
    'Aae)N(vRqq`Eod&b}0gloPD+mJ)yL8QnyJeB){qlHJ6{wiakVQ!jvQuRKIDIqlE)lD$s*Uzz_%{wK(w;_cug5P{#(^=6+;Thw<Ui(WUx0Sl}HVlKj#T$L9el'
    '2LoA{UBDl_wBn;Y?*$B#8elnyjQ^)#)5eadrn{Q(*%-{AsKn@pUFVJHZR}aSn1JC92j|u!KRg&qwte{-XMC1_N8<;xBNrBak=8gxVRg=eNX{=R)?!0YL5c|&'
    'q9^WPifHPULIzYNfDMhp0y6<kO<Cn*NH9?n1FchbLguzLJ}ocf6ULw6`#*u~sS#<|%9n=;nJ!pvK#@!Ie>+84<ynV29qrye<9SQFd3K^K(zu9=WH55*WmEm+'
    'wlpZ)oLmkSBKsUoZ$GGSK&zGOGOFj1pP2t}Wh|x&?-zYRIgM~F+OHV*)RP|MUG5vfK(Jqx=zp(Ej68g&)y`&F`9fD@ui6A8Y-1%ETWnNbN)z^A{V}y}KFZy^'
    'P({Sx(!Em_$AwgdYtUvmU(Qso$!yQOkM_&cd#sPzkEQ%BlodthZ{KM6AXXaA(UPLHBQ!dFUBPh&5#8g<OI`Gj%em6m;l}S}K1~kTYD(a^iWFrc@rb(G$`a0F'
    'gwb2Khp0Z{>v@*FMCBIXWI0KK2uMNcLFw&v>7jE8=0aLdWF^DT?HHU+e@)lsVcoN{y~}wGpJrI*4y=gaC5g#q!B(2FJEk`8=*4Y)LbqmuJNX77e|{p$(|GaJ'
    'zv0;LLhfwTgD6fu=1m7uiaGr-ybp9hfRrHA?_ELx%@CYd;8U&)VqdjzVD<WehddAMr)3qcrNSl4Z>u!lz6wBO-xwZ)CwFE1VNDicRmz9?IvFnuH|CgLfR#mP'
    'k?1UtR9X-+LtriLZ8t4o)n>PCf<Jg8nFPW?1nHF`$pN`EASqZC{mIEa`~3(+dQst(P=*%I%^}UWWbh@)D~ZbtP%Kx{Jc}^ze<FlHOfM9+Tl&e=cThkqM?n?r'
    'XQ)KcO(rdQ>I<IIawU`>Db)ofv3}U+TNB{CihJ)zXST_kzceAHYx^>6_xe1+8^3s)NgFuZgi@4)+ZvLvIVXsP+JYg+v!_bsid)j~E;FjwC9A+Z0sEStJ34xC'
    'jrwKJbb%m%wr$9a30{B#20H;g9L>hchwz*zP_rZN=|UkTk7s3N4vfqd6!)JtSEEPVFsj#fqLPl3r$O}W%h8HewE)FTu7TNDLxs$P+b=C0=b&MW239lEaSwFQ'
    'J!I6<Q*Ujd$NjWL&y<Ajh+)MpP{7FO_%=lA6?|~RSF<r3oo)l)Qx|>{<Kako$qhKSNv`BCw}i4X_1q-!PR^=cx1z%n7#N$e5GggT2xk;!{<{cWIg#=EE{fik'
    'MJCBM^N6{_aSm10_a&?<y+a0k6L)9c^h3neBBU(bIRXFLvC2Wca{s+}=)~Oiq8`>zY>rFe22$=iR*;jWRjZpd?^jNU;)bp@({bUc7vUQ7ODed!Oi6n2Cmt(L'
    'AJHygLZWt5GqM>bo;9qI7{c?c=l8k1ZI;#;1WoBIzjVxA^U!26tu_Pfl8Ncq2PF%^6-t=Y33AgYv)XHlhe^9`P(v0U8Oc@cFYyG|AC+IjHHS1WBSdJCP4j1z'
    '=t9$iHTUBFM#_{8ymg$u%=9VmOUQlJUXTu(cymdMv8%-7^uVO2aDI3{^rZSPNC#{+HRo<7R@>(x-_Mpo8A#{kA3zJz$GeVE_&NQGK98Wm#fQ~!Pg{`OCh`;q'
    '!eVqXl9_-Q<@C2@caos9DTko6e@e{Fh)7=DiDM7IMm>plQBK;_gs&u1Q{F+{FV#zkZ?l27WAXbnb%(_=!*k&$Zstg11}3vf>R#zmRQ1^KAD2aB0CJu{=i(1G'
    'ZM4;i{p!3!moIh1%%)wdS5G%Jk>Uum9p;QHG&EbU0F0UxhFD&Ep>D&Cxtf&Vb1!ve1x5l?Jp}q;%gYAcE7m3|QNqV3453BP!NdQOWoF^qG%3uo@`-f^AThzP'
    '&J7TYtk!5_T;H&fVj1<L0Q`97UY8Bi8^mW?soB*w6VYMZ*zQ<MItsE!pe_gDSy3Q2ADoBokO$|sXS8CD>Oj@+4=zEnU(E2t3QyN^+l7IGY&1Hs$*t|K=urn1'
    'ZirT`7Q21hv+iPbAun&IHxC?(Z)s~ENLvm_CvSL9mZT#7JGR&8o2fwYUaLC_F`-MiOP_i^uzzR>GKFkLW2vv6?GFE8&M%-{b_&Ovf#5h|ZCwg?<xtA3C3x3S'
    'rzWmUU{T$cbuxGWj$4`wM%GQk?K@Bv++k?@AMSF06+@uzR8Ba~L9T->re~Yke_(wC$U<S0jyqFg(cp=OA{&|JhHJjnD?>}BQo=7{O^ZKQsm8vi;x@j{I7U<E'
    '5O1ahA4jbE*C=&MIM#-7m9+XDs#EHCEr;<ylt&BW8zBmOE7tgPRmF%8nw?wgHIO<rUXA76F9q0^5EVerF3u1fCV{<^VN`9>q3ClN1!u-r9Z<L7?OpcBvHtZK'
    'P{_1<o1H^4lT8cSn%zv8M-$&41kW7~+FSL2BB-V|e)hBk$<})X^NX+^8<&AE%ejUnE(hG<Rx@!KYbWNXu38tX5Rq6=3^B0RQZKf_fVlMxdlQ0&uBP6syrs;n'
    'uTeGqLB&?Qz~N%fmxwMxy+aWCT3)x6+994i8te>yd8WP=lujoCwkta>gtB&BOTq2hWzz(WydbEeU1@K26Z?gSWR3#%(?GPe(HhW=`NOw{1jM{zsX-s$!JYP>'
    'jRrz%i)Il|IR!!KnM@Nw0e{wZKN^&~y6d7zb2E^K25!2iDbhve?oKOnr(-l)<pc*g7Ylvi^1!P=&;{H3d#p3;J7ADy^oxD{iGN@fKJYMP&sful4ivO3Tv5C`'
    '8Dg^E(3B|M#dsOZ-^soXGK9#^J{iM!aToqT#NO-#@c0d}>K_R;A|q4}&X^*9bjSChTG#=d?Z{f5l%-ekHDnvzaC0R8UlreXAANLfmvGfQkySNm(0J1__kSK;'
    'o$IrH@W>aKuB`n~UOt^6ih?kh>YFSUE`eJGi|Hz{9y|iabeLL}zSUB>;uVcP`~{jW;-$3A^NS!1hCpYO4{kMNAKGdumwLyKIOV$MIQWkRSw`2f%pHUH{DsVM'
    'B4T)aey6&sa+lR<N1KWeH7kT;^*Jmo{b9B8fLceA;a9;Gww#MV1fK{hF1yoJ+vR)($bN^?BIC7WXn}ESZ@w4^TtFcQzpe>2)Roe_d^;7Bg0MD!&B!(clm=|A'
    'gDd1IR&w#R&f~>=Q-q#M#|lv$jw5|)@zTLSDq&`ahmOrcD6K71wQrp_B@duzL4gA!p}JwzQi)q@gzn<lCty6D;=Yx<QVz`y)#ef)U)cskBGl-tOi!z@K39H{'
    'zdCRY@-5-#ci<o~qAH`k1Gz#yFMx^*{AEdKqdhMnU>lr(?UwqOhkgg&=HOtUxJ=9k;rQ@_#h^cZ0qHIWyjQR!0NAkvS<t(}vjj?91z6=q<CG&Z@HsV_C)zd6'
    'uCN@+%$F+q!!m-;$lRk=ywnWU-g<B*L;9WBQ?Ls-od8(3!3C|9H9TsH`F56yjpJd6;rLlOQ0rR`b-C80#Cf|Z1j5?B(OA8MUQ}lPB4vC%$FP9|G2jAEkw&Qv'
    'a%a`ed-+M?@zc!}`&4^H-o0H6a?+X{;&4V~Ft<b1qN3Ewib>YxUJl2{bD13DyGpf`T85ezyDAY_I<_R~pAl5kc`PkLq{Qx23&exu<C3dJ5KaPkcHo%HkTZy>'
    ')aD(+fo`s7$&_UcMBZKlsfZd|Yz;S%q)M26GB|Sdv>zD3<W1S*<9-)d=DMWzI_hz>3i@4;e@cPhx8m0SUTHyvU)4~9lln4`icqZ$2k?67&{m^sfV2X4wl}0@'
    '8yZV{(11*z^~aeyhvE)$93tm}gw(2oG9U#7qlEX&geE0TO<5f($d;^Ff&bTa+qTzwOcY(ow$4b&VkT=pyGFBWZn3LXvm#TJ?No<$?gf%#P94#b&k=Aed1qrs'
    'yv5ANdUj8;|Lx)sN`$W&M2Y^d%5^WtByKbvQLhmbugg+4-N{QEBg838e0aC%v;WHUVd?U?feAkKjicn)=<b$oD<F6GFc3Okbj}zOdGNSqIcWmnxRko8FAgI!'
    '86qkvt#71maoG@RfgvBgPJbx=UJq#)5QOiP3(#P(c%&zDQ{&|boV+Xu1W&2OH8f=#Dcycsk@Z6!gb{ltQ^YjWtHwJe3E?}*yo&G-iJkbET7e08liq}k;&j|8'
    'F5feIK*gRYg&JZlysUzuV%{~|M(U%kU~Mgdnk~<L&W@U7&bXB?1+gV>C9|heigw4kH-?BI)z4f=ZU)-`$kX<5en(}By#W3MD&e^f`8hXXc@(`L6rswQ4a;E2'
    '>lucMxq2&D`JM?UYa%(H4hFbRoBzeEUoFS(@2e&QMpWsh_Fr>Ht{c?yX-B#l8<d|1Qn}NpZ0pe91LDF8v9_}!+)gc@dE$L6LG?R%x|@KJ{;%C-{JwxHFN>cd'
    'U;7RS&j7`x(^I(+ak;IQb!}U>MuCiC?T%+8O2zW=jW(oawHZC0w)#bGe2o$$8PfCa2beb7^&K)FMYX}mfnNV6*ZAwTVwU|&k?O)zepc1-s3NdHV>&~|xTh3r'
    '4hu6sL)7;;C1YoJ>bD0{AJL%wJE^{^weKUn<7bU&+xHrr4!o%_sS$Bx?aYL@)5UQRDXwtq8gf#q0LO8UTCwx0Y5CIt4`|x51~SoXU<uwK9RO1-#o>l_07x~*'
    'iw_6|3}duVGR2FF1WlE9OsQdn`IKBmNgk)uSK_aBSXt69!#?TZ72sz(ET3stG}W3o6$q}u&{+~A=yr&t)a2@Jb@(My@gt=i5fGS$c{)Qmblntl%Wc<?2`(f<'
    '{KQorJ<F3eIXz!YraEXx3Q4ES>f6lD0SU@YeOVGY2S9a`n0&qc$yN@ry(M;lKcPNL42MpGt!TdNYJ9-6&eIfD54yV=D93`Cz6ko0s7}A99`KT77tEs(!WFBG'
    'C?r%6W!T{1szb>|>JjLAvqGAReHn$8++6C@p+%O@#CKO0_vRzP+ElVkvpa^@$mQ`J$ffofjge48KVx!S6cesklXC|YC^X=w)n%zzWmRpYCPk~Sqly>MM=ju}'
    'xSl|zMkBHXu4t&Wem8$5vWgY$<aG{3HEU)buo;f5WMX()vU$b$#X6XADCq4mZzzEmP^#+Ue+Ph+Iqro&bu?ijv}nEJOz#DF{IA<Qq{b$5QO6A=BTzqQ_*W^a'
    '?UD4-WUeABW4bNsgr3LPhL+g99JEh2;8#P7>uC|fYEtWxqW^yK4p>_(7>{2SZB%B`!TNIvYYjFeOy+RTz4PrXO}ZX*p@qYgN&;2Wj(F0}LWaHhObE8+K!Qu6'
    'C+y#*c5L+Jk}i`^2wH4Ax^T51|3{d_6o(Ap(f{tgolho<e5jmULPBAmG^z95f&>vY0%@2!XD7ou?G_I{3UcA3oAb+a>yL&sj`t>kgeHm7104IZlvD=qJJ74*'
    ';HSdxb&n;3_lTM2Q3@)^(O%e!(Mb15c^qnpez`R-Uc>91&FSnPs0kWb5(idYtc&oYVjHy<46?{)Rel+WuH`b?VJ<)aA?M}qzld(mIn#_$KvSh7943h}d_7Wp'
    'j;(!_zSQ5O=C~IkPgjp3P*!540@t(lOAO%#Bs&vzq>RgbV&LP&>7VVz`L7C<PC0(fH{|QAYCN6hbTyXgS+hkJgu~Y?AW)Z0J=flr6eD|3x43v%Q>Vu}`Eis*'
    'DTbA~EqJI=0t~qUu<5S85hC8@gPUE~sRr|*ic{Jqq5mODX=nzMX;?Txg=9#vU27TBie>;7CC4#z_!GUhd%E}WIy!1#m%6g?E^0eTG6@8=r4EjP0i!5_eUR<('
    'ztk{WyG`NV8r9z`_y!vwD?5LXG!<3kZ1eb0_ycPKz#xnP0YOy5avTTr#)$VC{T~p=Mzl#v5;aTx2<)B@g_SBKTn+^)QYcK<;>N*jPJxk{#I>$70rj}Jm8csk'
    'F^DxkM-vr)Dc=6kfsVNfwe4EeK^)r?1C(`yNkYth#|m=%1I1#cn_7u7r>;)UJ=QaI>L>ytWxx`_a!ge)*ltw6y*}v;w^P|LO(vQ_hV=;|(4l}A!i2SZ-5?Ti'
    '-ju)owEy%`5&Ze~@fuYnXi5~Flm7cxw4kI`W5-U+MuMJEA&_>+b>^R65h<=T(y%%h_Qfa0rDInRUBg%Kqk7jvd7tV%2?Qq83QfuT4e>>Rf%X%veZ(m8dd~`&'
    'ycP$AVRSRczx{Tv{I$NKP*?*EB29FTB6K}O@+Z0-TmxKNSVn}AyR?cP2aid7PGDUKpDxBvB=Oot2SOWovErQizFx3~9j^xMi!jOEOh+O``$}Yl(QHGwv~Fg7'
    'leXT1X%&1LuKktoX-htoQ2pdLNJ5&U$}W4l9__&5@aREN#4cvO)cY@Foqrvtr->AEWQ*PBr+zM8yjC&0PpwApNywY&Ogk1fu{79Vb3fQG;8GB1lW#!LNa&YR'
    'eMi$0OJ9JjM9!xC6qUMyziyxGRBlDvgr9c=TGyw-c}@JI@N)vAy0nj?cR}}T5C&Fac&vYYBC`9-zr0-o)#Y<vwm@F7tw&nCwhMP0gf?H1qB_?;RkeY$0FFBB'
    'V;Gsr(INwNP7i3-EC-_doQsLdnf28UvHCRQ;iDlinXH*OnM62RIEc*WNG7AD)l?B>Ha#>Y3Wn6?=TXT)epOs!^CR?ekk-Ha-EI!<D{z;c*&(?;Zm0eA<Dc&a'
    'Z}27^@cdLjiC8IuDhyQL3xK_+!lr{;aiNC}&dChXsuA<-RU`+DlSoD_pW>B%s=FO<lnB1-<yEDd??tv^dA0x6A2?IgBEK7$QWoR+wYEh9;7n?}s=7uR04i|J'
    'J)bdUEg~%vtlT1J^qJWxnSJ;=;;fu}jXjTzB!OtSJou)p<h>S>{O(%>X1!?7#iF?%uV!*egg+VrwJ6xaLz(aS+Itl<2%lW=7*5x>W+OF^r|q$-E0FhXY=Mbd'
    'lNqzpMb!#Edyxrfz=RVqXL?A&NX*c8Dj}MFk(&uhX5?~1dg|;xIBz1JlIaS-2@A_n09W5T90@2LirHxq1>Hfvybd?DwfB6~Q#*b)mxKNuUcm*tfF4v<VR{e0'
    'M3`2fBg-LY$aO3B>*o^T2wHLR1WQ>JExSS&+TCgX>Z8qOT-DRWhtPfl7|)W<7tSbW8wfo*e6^!NzJ)H1>9qqQ&4pe6W8Y2h!=~%n!oee(s^cIU(?MfkbQJh2'
    '=S_M*t{SfN?gXG6=;wp5Ct87W)HDl<K710Ezw=j%`TM(J_MjdJBYe}!L22#Y>|NU#zTB33Z8@m^6-avVb{UsVs<AM{qw_rM^B5fH;S?GT=H*eAyWFl60s757'
    'uCX@G_HtNc-5<f)$#e1ryV$sLpX7mg(@xnk*i<U6>y_bj!#<xtDsTb-czZZjd0UJZ_AkXV)Wcph##5v%(Jd@qWU^g+*;^d=fS58qVr^?jABmc9+NpjJB5;Dr'
    '>9AKgh$d#_XWUEH&K5nHOYN*!dqo5lc~>`%fic8OGC`$d{nUOb<cgKYqnHwEwV_+rs45Qs<i0#sa~xMpiXKtiw(Y63#WLS#ygJu45@JFQi^131-QGM0d9rA`'
    'cS}0<xk^}~KLoZcCJt<*|MfBQHO=KZB1xC3z8)=W2Ow+_SgWBidw@|*lp;3^k5oq;w3>!n%%5=eBMe;-aVok+WL>p_i2=>sNhrq!sBM197y}vJI?E&`yAyb8'
    'TN04o73?PU$bVV~>5LsB7KtD}$0L|Tzqb!;4Dz&x3+mgN5QjF50t+7<9)>b?xTuC)SJgpCdk^m3V{BZFk5JBn4JgXV@b3CVx}RM4eGhH%0wL+-I(p_`AJ300'
    'Q*#~(M;WKUz1|w7-`D*k7}OcUWOlp$boZ~r7C>Lxd#qA^qO;);w?#`<7}hkD*Z6SRb>ZD&Gtb$XD<Ld8cg$9>m~t6R^QnbwhO4FiX_^!;efp4_*T&jg0=LUu'
    'IF0vlDn&b&%$f@UHFmAXpc)n0+teb4^w;-CHdMNn9IXdot#&6?aOA*^0S)2VW?FEP2(G<U%sms<;L92bQtde^FLFuG;#TMUE<uQ<F!h&TZQSqrK1TMCF=FfO'
    '>wh<Xwp+j0u71<~(A$+L|8UWYu76X(qPjup`T*AcZ{+>4hZrVsKM6t&qyAC0(^oaa3D{ZeA2-FYZTuH33@o`SrAgdF^w<y#_NV5}ZOU67p=m(d2D>&K5T@hv'
    'c49xu(99yfYZ2G%Z>qFoVg7{K#6vM(?m8Bhdl0wgTJzQA3Nq3z5@v6X4Nw+%qO6dr7qeV4NU>+!GfxX}&rqQHgj1&8plP^BcrmF^$K#gPz<CL6C08J`U{KA<'
    '3(f^r@4nl3Fv-jhmGp@WV=h^!2Q}in4F7U1ZD^+B;pZQQnncq;^2>ptBPe;Qa2v0`%al~;su}2vk|v47L6+w8#N_&mhwCH0MRzUb2@YBga3~h_8BFuIE;5>)'
    'S&qo!e`{eAl~57BFQ=leBpCm&>IW&?b^*VC0V+JJ$gAQ6Q>NcH!_*;bLfmwl=Nco2(+QT4G;!2;4_Yei1fh02DO|*tfXMW`e|OwJJ$&T04~NI`-<G_htQE|p'
    '&C?UyQriYVH>X@5U+j6AHHW=hx@U|?6H5s)|El+=Jrqj$WcpE=8Mb}f@};zGD?8D_O~XG!8q`)kWe2F71yCrJ)vh1)Zh-(UnkBA%=>3F`FoMAy`SH|0Kpy{&'
    '+P8*yXoO5W7N7A|gK$90Jr9@*>&hj5%`Np1+{ptSU-j($kmFG=dL{AvM{ZtL8BEF@13PFx+{*xeRd|{w_SsU)_o%o)SZ~F0NUxPDyQ9JrifzU?@O5yWWsVvZ'
    'CT<?D<o3A|opXrqY|(-Q*d*LjpNTMC>Z59Hhfq=Ds!C$j0L$2-cPS~D`Eo&x1DYGufx}k52uOky&mDI#1mV4@R{v%po62_*ydb|I59Y4X*s7q#G@su`pWnB_'
    'OD>*_$S%$n;KGhk%|}~EAgA26AZ?dWGVCe17_?N_Nm(z^@D{PI+K^}~k4h8ry<4uZX|E{YOdJBh;L11R(b0|`>k%L3RP7BDC6x|M?|+NjtovYaB3c4%(b|%)'
    '*~IFPJC`>W7=h?U#)>>*gfG->jctXBTl2W#`L*Ma9296h8L>sGit#5-mq>!6BhSFigC59c-45wvPUEiNxL=FBpoluvuR9XT44wl5mb2^Kge>ma>4C>t#d|AV'
    '=9y7zBg<wdxXJiynVW@8PK<&A8<$_?si-Y&OXu1i>vNT!47bA)`5s_G>vB(C0Kn0OAgCkJB`-_|Ku;%@YO3>ksI39Q^K?@M{%T9Wi4@yQ<8rAcJJK;UlIq)*'
    'ddgiE<(~$UTI%mcl>F1MFEF*iOy3EUJoh$!_I^yJUml_C!cx7u+yYLtrvMV_QtjkmWLn=Xk8gf3ACQ0e>3l`=nwH-ZUijgl9IVRkh1(&<qAOwQ-@fLt*`yV7'
    'VZv+ZCLk5%(=jB`u^KCGhz@#7!oLmetMLn5HBy&EqZ6Nm1ilKT*q)itPi>aw%=Uv`HY*BWz{QmT&8~S6lSeoIeZpOcY@H@Au2qH!K(Ke^uCmg*Noc2&M_J`8'
    'Y4p@H=z(|rrM4+@#S~El?m(AXpO}g!8|4p+_P1vO_oB>LpF<lim3?69Jjkf?ppcmQiN>7CaO%T%VW{$B!e$$pHd*EVy={9s&~DTn2sL}A;%QQWG(#a^q5!O2'
    'V)!2+1>owk)>M+19D>j_uC{G5+D8UI_}!4qNCB77c^IhrjWe>C|Eq0*`<{p+z7Z(^v*E_aNa=4iy9Fjw=FSYfSV*UBAS!MJOoAi@I`t3p0C%In-hqJ7ei^qe'
    'JyPyUY(*!?W2%l^I263McZcqMDbWcUc6b<*2x#!Rh(QK+aqaDrA?cmp^eBZv*_zvqXKcUcK^o~Wr3}4;sERY14rGpz%;4X1*V?*^B8OtcWzNf&6ITl35s{>t'
    'TINTWLhdFf$h}3zSt8J8(j=QLM&5f;x1+|QAw?bE?nX{ptWUlNe*FC)AbBbHzG@i&QB868$j}yaeOve4$j~9@A`@lEb(Y?oyQzrv@glqewH}_V%@n?9YeCN&'
    '!HOAPR_d#?OL*hGv>iz6AZZT0+dS@!B0Q~nV|&*l8sP}Gpa8097@%3WdFdj$9vDku5~^O~1Z{D|rEl9`KRxH%HqUclhU4sj@1`uMn+i<hWa+JqtD^p{#qy`1'
    '`_4MaZ>|UyT}I}<Kg6F`+#dVAo3gdUuL7$n-qsc25<Gw|A&5=Wi{b7ZMwh;MSEyo(Y$OGq2~kZc>XMQ>Mlc^8c39T8DFHS@$n^~FBJ{lec81o!weI%Ww)7%0'
    'o!AA$OV(r8m)D>gH^I{L{)cP0CByBuB4I8p5Gew;t8m@CBt1G4^1@t8@&CNxKW#}@>I#xK9wpv^TiFbxsI!XeBl(V_b;Q6wOfza4GbuzG??bJ$1ht<79}89m'
    '>lb_c3kpcs^a1S#z$W7x8%F6f)OQi55&Tn4P;qyT&&nO_l}%nx5!V#gt$9x0FcqLuL#=f_AS9LU*mQG>V`;-D6sgNf2}w;$!DTCj6V=SE(^@W7l4o?H>Urbb'
    '40_UfyFHNdlC-<Y1$JbMNE!%5Lfm`mejT-%(NbotG@anQ@R!IlbgELcf9n*!QZjW?-U?rPh>ZrJm+C*JxAMB`_aK0fep=99^joj8>%bpcJkGw^{yj%=W{X8J'
    'KH8v=|1IlG{UfXAOX#6EP9>L=FKts00OvF9H``~MlMm!-8z%kzknx_Ay3p_|6OG5FUt1kYtJKG@m<h(GBN)rQHCb*%M6%y~FUORc7m}w1O&>SCdcLJ=-v~s4'
    'GAx<_8B%`NX3}0hOzZakS{6J{wB_SkC&dq{>H3OOMX8TeUVJAD0j9W%vu2t9a`=AN<TYOWgTj43>xkffrH<f$nR214NGc8@Jbzu3b{2E9hG?(AenyU=Z^%K}'
    'czq*8r&=}CXZb>T`9`Q_s*1Bo(XqB7mw~(Vb(rX$vz<f-&w@UfU&9vmd_e!;8_V{PVuy_3jRz;SJL2&g&+khOP-EU2;%{nynRh^fdkstA&X_jim4gev24Cr0'
    '$+7j+iZ(ox1bFr3qlSO-|3q7ea0d%ywxLKfN}3KkCqq3&k{IKDJkyt^k~&;(0tZ(9**(<^IbQIzBg>iHM?qDersa}*cjnPboQZX+t4a(#iGcCd(GucBa`_g)'
    '1ja(5&TFjg^MwURF`>e?Zb#MQkMN^M+KJSE4B1i6UAoqMCvos^Fc_2KU@N}}9>eyTS8tn}GmAd=eL`UW+^Z7&51CUepM3QiQ2j+>6&JzcF;u&KDM7|apUPG2'
    '5yc1oZg)_(8^6Se<oKdV^;@GJ#Q%fsQ(s8*95Q*}13;CR3id7~kdLf~(fF>Wsm<bvk00ei$6FX+hyE^#qNFS*vm=K|DMAblr)B>%8REJ(CNGDXdmUkQ0QNjF'
    'l-YYBtvXbPxv_y5xo9<MuR%IWSGMY&I^Tt~pF_S6Gtr_?g81zd81MEix4OMNsOAo^aVH&E(X+vT!Bdz=Ut4a1U^1fp5-0pkgMnz9Ar0F-PE!OAO89(ul537n'
    '5KG@e0pQk&jAF#lz$Ee3;E_#=Vrs;{LXrY|B~Q6~-HrcjA}IdYZrNvuIx-z`NEPenw&mjXw2e`AqZ*P->dr>U>Op{SFqS6Vze0UYtxQh)saHDjLymFlm$9mz'
    '-;ptSzEHxdy@1+hLs?s!I&K&#`>I{fVz5ieF?m8f=>->f*N*%+{6NKoL3erZ9dWRp6Hn>tvl2HWYEz>giOYjTk@^q^e4dv5GYfB2iE-BC3+A-NvEa?;e67Z*'
    'Thimc)KPg{a@_ljpetCWpNn0j**RRVd1K9AehYF1Tq`!oFq)aLtC^R-9G&!|&}_DJe%YZrqomn&@add3_6;aiS!S_o!08k&LU&Zd;Ziu_+n{RS1R4@kn{FWc'
    '_>Uh8ub&7&>nuy)wQ*M47{n*+=!;g7&tln<Pq$SHRCwV$3Ey>r1~xZ=+(;f8_{zIv`#fz7ex7!YWK_sr!eCRi2b8GRu?w9T405Iux-v$iP)8W|8rby0^T!fi'
    '9#aJFuXl(#{o?y^W^{!t4P2WPtNY~5@xtC1tL>gF#>Ai?RPh@oxL4=&7pK~Tbcz7d#eG=FwW&^ySNx1Z3hTfD$CvJzi@HGtH$s=H=l4+-D?slM>#Z3wW?opL'
    'S=ko~-yivjQM+ET|Hxm*wVB|vSSm#YzAd$WZ3y$L-~UkE`v;!J?TmXvclEPDJXER^H^{S(K+`F9Wn#@Qjq|v*f44N0(^>zJji-5mVvyb<!7*P9?i;S46+0%C'
    'B#5gZWiG$SkvXWH(PazVaJq4Su()UeTZqt?{CO#sK<A}yW2#H(GhK&XJYD-$rkAd%ba-VW(r9Ag>}(TbIkPn^@_*o^t0nmVM@kd<O=PXKkB4;{fTw1@a9FKd'
    'urh}Z6g1s#o3laMVH3fMf5JJga#z4~PS9g5hW0J$XI_n#*0473Z83NRMYAW2z)19RvV`^entxja6J~k6QJ8ktX{|(!V;{5p1KBuavUTcSYuBtbQ9F96+yp}y'
    'nhzvyG=es>dylta96G=E>aa1C!h__htMjO}Y+cy%OhBNDXrfk3q`khfwX0<m_NeM3@q;4ly5%G0`B|ZVwz)tn8VEX3t_K<cZvUc4CS-6fGLBWV7#%?SqJzXA'
    'KOfvaux|;~nBV2#8>PWJ+g#G>s~+Gw`JBNCMR{bYEz(eo+~U$sf1+*{n1ifxa#S1Et5v@pF`U$)k)cx7e7b=RXvd(Fzlamfos;0LR72A{;(St&TXq~qKshrz'
    'Kb2Zr?9BlMf4I)UUBn9X8?`A&diQ_J&s#yhMgJyOYpMJi&$7fi6lwXV#cAK0oufpEg2umfg=?9#Ak;T_ojw1c;r!^F%vwq#LsSx4ZPP%RyU{O0l<I>Y1OH=p'
    'i0Gss`0|*QhK&m8(qt*|#W~vrw%1CK2_)bdk}SsO)i;lh2@U3S5&Z;IyqeF)sPWl=(+Lka&oa^ZcSldi?t<SU7#SY6D~}?ys|G?x5_G9G7q0Nc%{z4x4gm<1'
    'cOp{2I{D8Gn$TwwPG~+4X0gJ2Cs;Bax&SVmZ=%WW`P->HPKIAsPt;c2O%%@|3xW8Ev#*>RzD7GSg^WH=Sg#1W9GzmRzo62!H@s7v@7DW*d4HzcIpXubCODo}'
    'hV;XN8<H{c^hu?&$>s$Dmm50$JK@a;0VlU=L8YIpV?n8uF%_W)RVOBsrBn1X80dwC3jjt11KAzV)e5AQ5w{r0Mh{q0-f<ij+d<UPcP&-ijDlz#9L>_0s0X&J'
    'lw{HxRe#A1tyhtqHzogJ_>|7nR$VdVN0NM{5E$l|*?&^j_B!z#B7AB$oWn0FzKS!KjS_U`&Y<Zu6l_w=Xlw03lK>7(tdgJm3?S&;vb?CpnP#sR_Q#z($B!xk'
    '7J}0=DcsdUT5Bc=AihXcO-MRs0zU=deXYm%B6S_JSO%v$95!>M;g2dIp%h8O=rgPEXmvH9Z{prGNxF}9<9Vx-+45~JK?-s1TRcPDZSa$p#iYf>9?X{mPx89L'
    '6HL_6IV>%x%IT_3OGQ9HfU5RjB%<`%c`mh6T(Ly~mnz;L4w4JAsCQH!&F%J1kNaT2w8|1Nm6H%#J0+KiRT}5uI;yW(=$L*-$<^#yG=Q_&Kx9L5IsS!+MHk8a'
    'T+NLLUDk5qew;XZpz=HM8H>}m{Y5^z6EYumR^ttG?p#v&ME6;hfT7Kqm|Cf|5Id?1*8{1GI4de?x;#Q!i%-}^E&M69rTA|v&<2!Nrx(kg6s;~?ez@nIyAHR;'
    'G#DhgD>jXsV6U^C+Pr=;BqDGRa#$WSn#Vg|<bEFzE|ZuV=J?V_wP=Js{3&E1;jleF(ANO1mU)CTsEC%;rM$Jst4v<HH=?!@|2>Vho1^L)*smro&5jrsj|I=L'
    'AijK>(Nc|`dXR_y#0&4BlU<rY(?d12h~dcpmlG=Ph-n&82m5;jFYRFnqHDxn2*u$z{hj^^?ly!RTa=^fMLYZuEsWzmL4raY;*y@jMh?3#99+w1c%EbmY0Hwo'
    'sQdmbJAWDnzpH`cGWtWkov&2bp?Os{_A5H~!gB+J$qA0A4a~i7vG^Uu%B9sRRs{#rsuuFhK&uJQlhyA&cHE?Le+L!H*rnWIxTTGOK(JG$@%~x1whT3HE<cA6'
    'N~zS0q3ggDEvi5090G)Xv+L%XN<b$KCGBMp1RnF%(qDd|Gad`h_hmbYIGFT>`-eypN+M_T^tC>2ylZ2|`jIg<G$w2v0xdpr?<`hBFl3-Bh`X9)7HMwzmL=d7'
    'vLOQ&CBQ*?ae`T~vS8e5;m<m+LK-pCjk8!9Hsy$eq2i}w#yDa)wB}<Vnf1aDfKr5f?SqSNB4MAd`tVU{I>&eGWZbf(Ke9^2gA?@XAwuyM>W}_nJz}cWtO%ld'
    '{8$FfD<ipxea-%Bg~to{kK3>Adl>I8z)Yg0EX~76*nB=p?tNk%@Zgg{fUH*xUvUhl=@f$8+V2E}dDqvu3tPvk;WDbvT7J`7|8uvlF5c#pWo7z<de5D@HhI+C'
    '8-AvIeBeB~*IwJZ{)<y!A;FjH1mmx=JITw(May~^!x1)r;-oTB$Nv0~y~E+^0tI?TMcZp30bVf;U7m2DS_rXah*?6>sp%Ek)n_URJPplN%u$ZpC5WgmlK<K{'
    'YbqsYGs>XX&hVeH^o;~byyyx94m(<8h<MZq8dNRd)8z02(Ip%9M5tnI46PmC!^+~WXrKe(6)W`rW5Ig)1+M!1qxg9u?=^vZHF$?)j^%3PxNi~gLX29Rpiu$f'
    '$8v(3PKnX`kA@y$Qiu*``3G|#&Yp-Fsjm1m@*q;dQ4*~u)yR2~Qq+DT$WgFjWr#WA!%WlA_zp-SGZ4H%-?!iv?XZOX?AB3=7=OFOl1^GZ!gYi%9QmTQh~MZg'
    '9|tIMKK0{+;q8|{eo53JS?uAJxaGM*<Vt=jx^j&jH3qko6@;jRwNje3KGZ=qFw;KGx#K<xf)-e%kyRi`IoRecrRgV6P_YMr`n7FhrTeDG_d+i=^e3sC`xr=7'
    '>zbSoboiV5$YcqwqWr<QlXEyOZH-nL3>B15(^6lh<h1ZESl0@$a6Vl_W;QLs$31+io}o5Lj~#5628wGO?F_Lv7=Em{&)x9*Jc5Dp7)^su^a(3}N&`^rs-``l'
    '2p%2MocTiu?6mzKyE9!FSX<<H-F#`j1`lNF3g!`DBED>HmbJKMm2wP_#@fIyVJ%Z90u8I0sZ>CB*^j+;M{J9g1u}^#hM?V;lO@z6S!c~R?q&-xI6c?@EXPM~'
    'g8}@wWff?5{ukJ<sX*2oe*#Dvw4Rbmw>}j!g)n=(xqdDM6PmpUaUi%Wj@=@F1Q)tipk&=C+I0q)n$-y_LSRyIiRp&!nh(43LGi<a4*IW|WTwf756*F}9|683'
    ')@U_HDPi3P;c|<=lgCMxBL^(lcopR{7WTD0e$(Ak*2#$mF~5pPp9#!{2CoYR?y@F@S}i-wmi|^R!FjcVlP(-FFS&5qx+_<YA(*vwA8ah5=ZVVlJE0P}94(eZ'
    '{r_KZ$}OqGqL*fGqKNqEL{_=C_s3HTH~ZAcXbU;VDcH=bWTYA03f39<@Xj6ROd~{^qy$-G2y^QE9$*hy-Qg0~m-Ys1v$^(nQ1JOAZj_g(2wX&7-&yw|nT9(-'
    ')I6-hABr`=AsPctyY+@*Ms66sv~UhIvaP}15*uwE%lyNQvOj4Bu<Hn@E`jJL4W>9d+fwMZvHI(184Ncd0EiAB_yk?~I8TKa32+=;AN-Wrj#AClQ_}>F-Sj38'
    'Jogznr7&vhQu|>UJu;zq0l+dkNt)lCFBE4yVU&oSLl;3r+EXMfXxpx)6QRlX3vIemc|mnlmgM3q=3fH-ME+M7DzVQAC)Tj#<y~^kUa9sqrnQE*0iw<H5%L7~'
    'z;!?iu3q}N!seZ(TgylH1s2W$cL!kL_bU42q22`3pQhkXi4a1D%~i?ESW*%Cl64uFAB6a^S42*ckA*lA;ybp|hEj<prKu#%oz3id*wO3k-F*C~Wa|obei_o!'
    '^n!GIw5gzm7UIFJI=xp*JnKJLLz@M`nAUG!asN+0q<sY8Iqik76R~VF6=<U7KJ4F2$TSQ|%N=-)=oD104W&Mw{4zM%$D;(IC`e0VKADGdqp(=a7UafO8xFzF'
    ';St<k46;(53a733J%$!t#wPpD<*}BWf2=2Ev3M)*!;pi*xY;mN`8=34dLMQlahcJfmdQKTYZ>W(*!44Va|>fmJug#5Fn&iI%o|EPU0RioI%=ODJCVrg56CSU'
    ';H$1X(vOZl9L&DwcNx2_Fv;Lc_g=1Q9)>n}>xpSUW$(0mdhO%#&yD7knWDY^sAP&W)sF)~Y_1FIGMPKBw$n||NB5{`^?5jd<B&>pJp5<c6UzfM4fJ{&lJ?=R'
    '>9C!5JUqj!`^${iBL|3?b-3^?px><@0xfC`1(XjSpC93!_|3gxqe<JsZi56XA`DgG-wTB_Z3@y+Np})S*07{o#s`nlgWsbLs;KE8^N!cP$@MOoysI=;s%zA5'
    '1OT>2ecotB{=X?r+Up=CEwg<gpw_6+VB-VnTIu7fDNoKYy5Y4;gp}|+Ecqe!)?w~nHO9auLgF*;Qa*44uQErrvg%8;s2oW2!TK&^(^Z`3@_hEe<7k@LN=tJw'
    '4jhbL=jE~#IvxI?#baH^c=u<GxmqSo@baRH*NGcTBnIRmkca>vA1knf!#V+QI=~}yg6S<(oUE@mt}*8!g?00K?C@vQjaC&1T<VwP9@P`-H0+ywwmNO#enmy>'
    '9h=tmVU7>xJJAkpQx-dci+R~9ke)uty&}%|ZI{0;7f;<bDTl82rN<rA89=oL$P8gw;s`c@iAnUB392HQ<;U#$iAJvzzXkClD_PDjn+5dai&t79bPvUKEsHz='
    'pq)9*lAC6E-D;dFyl92~4=?7!Fp7XDSBT1AcX@<<Nq`Ha<eXz6SyQ&p?!$ty8O0=7)7yTb2e?nKj}R8JiUbG&H{S-3b_$7c_ix+wBR`n`?#qKRwu?m9{F&5K'
    'g?+W*jFTzTw*tyrarxvVb3m^S>kr*Rks&juLgd4h?gZCDpqZu#J(z0ACE>QOpbbkiFU43&^rAKGCc$))MX9f#M~5b)g=A_S7TS=(mi(shTOX)nHW&U@%o4Vs'
    'Crh!O?5&aB9msCNG&f0eC{_r!?0(gO2)hDrzQ}+RXLgBd7EhwMpXsdKoaSOzxGvIsN3{>N5$T}<ow_}a^nENa%5`3dhQy*Unz%?&t|A<)<kCS%cV~r&S8Pp|'
    'WH$g`rU76FpSe#LU6rP=KB?<L-muOnkp#0ZXB&=gS<=^5=7&+fBiU6mCT1R)T0#S&NwGS|eZ+FtZZVSvaeP>%6@Vn|j4J>{V4Oq%(?hjzzGbg{2yMBiDRB#k'
    'oW&Q$c*pk2f)%#b5Q9l4#^TMs=97sO2SFnb$bz6sN(<d5#PC{FkR7pjsV%PGa*;@UDH?L=5?{*w$-&VyY?WG#q4mNZ=GS}vl8<eSJ*)+I;zFx1y;@=T|GFLY'
    'ri4RT$o&L!m`4_`983t_7(wx^y)jOGUYM}<5~7vOgf!s6P#l+ORy)y|z#n--Ffdy=+>Rc9?I+F8kq_wba1C3yJG2hrCi3U>);7oa(j1TX1#@s&(AY*Vu)OtY'
    '5$0BTWn-}b#Ws0k%fAR~)jn}^dA@JBss3f5Gm1d`Jo6beoU<gmYuvt5uaDpUAj-Rfu*{!fF>=E$DwZ&mYmn{TAxM0P5+1#|akqp;N<8*I@XwCTugiA2Meq;Q'
    'VeD+{70gE3kr7CQMA%lrszYj5+;Ca#qn>__DSLTus!;C}G?IhzP4QVo9f)v~=6e;tBd2Z^4xjh-=rwLtFFg?zZy!#jF_)<5$Gu>NvX_9Z6Hn!EGWCq)@*kf@'
    '`Pa0CEzd9GGtT(}0M@f2ViQGEHgDp32mpF~Qi5Nkn~-rL_0zwYr4362#`SqQWvV+<$B!^%@3SevDxm`?A>-`ejjwzQTqMW2L#-;4g*L=#ZBdd;(FZzyfM>IT'
    'Qh)=c<dwLDjAxA8fPkJAS~&ffZa)PZy7`xmw!vj6^1248pIgA9CFPp<N~*%`H37!@lSSM>kyZW>F%r;7Nca#W=D)8uIkb$bM2Uerq;elyeL(-}nX17Ix)=N_'
    'qF%dP5r@SRGx%X8E_(+GW?$B^_!~!s=y>#3I2NKjh`czI*uYZGdlLY&^7$;x1s~Q=FHGYp@tYMijF1&TfvP$&Bl%oi>|<X@el^EXLx5SKAGAd|bS6Yfk#3F0'
    ';_cLh*mN27%FrC&Q>S9|lzhXS30b^;8ePY})Bc&R+?!$6Xg-hr_ljlv8Jw^|sngjQXj>_lS6a>KMm2|7p=IsjFKWm<;j#I}<}52>no9!B=@aP99r8Ft4}$YV'
    'RU%#bh`JuM>}Jpf&Gl2j#~YH@bfOq$YO~I2bKLsH0amH0MBcwdVrcFW-T{Gr+-B=j3z{tC``urU%LSnp{>Q4XzcRe1KT8Em12<6BpB~1Fq|q&#cL|gz)Vbn!'
    'r~r--m}5m}rmT7j&WL`d0D976pt7YtEHKS!45O>jX7Y&gTR%ifav2}#aUTuhmT)xxXpd*36lCNE5Xqr)Yu+2e<rU~%P|g;-LKKW*?_i;pNwXcGOE&mmvwfiT'
    'j$WXx&~@W_e(`Q3ntGma*QLAXUf1V0iiC6g8_(lm-mgF-89>@dzR<DP(K>-2z{P)Z$T^e{V>HO(gcBsXT}|5l#V0A6IDTEPYd*4**<b@-(xVK<h<<9tY4P#Y'
    'TZ_Or(VSuwwrXjq3?j=tjaCu->0sE`Qh*6~e8hs?P|%#&1co(C+chF!#+F5(MkRSyYa$_$hP2k7YEhp65~{{%=}70E$oFt)avd3F=%2!y&=R*a^$vaCgj$uW'
    '1`D|7R&EjG|A)6g*ga3ZscOQ2p*WX8qLF`Yzr7aNnnFA4E{D&`SqTDLX=MD}HPS*o|L@}is?ZPBq-p1Q`ibb@M-h#;Q3|w&_I1FuzpOPDC@E7RWpQ-fp43GN'
    '0A`307iQmM*FpIMS>vf^Ak7bocQO9}<3J2}NtNwNmjin)epjSXQG1g!Yk%pVfpaENi1OwkAp>|-Mm^pq`(Z5jKohK+YNDkVvi#y5kY=t-iDi=V4Ymg^aMH{K'
    '7Zb?D$KZ>OPE8)aDsga&_)~`47Ks><&p0SfEulE!jw||JPc>^~2SZM$EI2{5jfk#Y`z#^+Kga2{>3<HmXL4uBWod+|T*0IQHKT_!^a!#mjkJ;dbOy6IzX$3$'
    'zlUKo)I)%WM?+uAB(u-!OO2YtlmVrZC$B7{+7;CQ>Q`SI2NgPr!JkJH$7;&FXFWo-wZk7~UB&IN+l)N8(6B4VR6Aer@%$_P)G^!jg>EV9HNO8no;UVAd-XGg'
    'F^hZ<Qo)=8{L7BHo<b0KBg+q31+|a$Tdf~IEM8`!UDY-!>5eVL)bmzm7j_ZB62gJ)=M9PCxxORoiMT|oz}S-@A<B)ZX<G0pV)zE1Oq>pq3TeN@)5!NLR39$a'
    'n6i(F@WO0^Kz7lA??0xonq0HNCsZo<hU1g5-5$o{&%_{_YtE$Iri^_<z7>A?Te}^vUB^3g(Vs12ug-A*EAl3Y20;x^L_Oy+%(4Vc_3*zF=d!?~*6_uUg>{!3'
    'ty%Pu`ctUfQO4WTpD{?+KqC1FyS6T3j8%Dc9%tq(i+KvSj-i)-t|E|Pp%(%>yU3BDpLh7yR}npOity-9<Fwqf2Qs)Sf{JnP7cF4But(<L&TS84$d^;%^W37q'
    '-A0MlPH%T_;;-q@-}Ool$FnP*4Ly*L^vgwcWr=U=4GEDF+U8stG7Xm?t&Tsn+!FiZuii`9SChT;+6!+(!-Fh2e`3<|mU1_FO*;}J_4(Q#h+3?kp*~3Mm{#85'
    'sAE5iDkA~An_3`L!N~693}*s&*SOP*gc+{qiF1_!Y>mMhpTbVI8WGK0Q%F$I6Qw9>*j6&2;^y1GAUlOKC_xn~Ws!sab`t3?08jrB^7Illiln6{UmZi6p+f5<'
    'ymTi}fFf+V5uIb|RjV<V>Yj_ZHq^b4kA^^SDDtdB1DurhV?FFubJ1T`tGnR&p7aYh+Y!GarJs&fvN?Q!b|kurA!3RKGv2CFT$$4Rfs#sAdY|vP1%6SUa)EKH'
    'c|@G<cfU5KJDWQg$@20V(4O+yW2yq5$_B+|R^1}9`v)J5u={UDO$NV5B&-XRlx%0FQ$;Eg>(~8bwUWaVw29EpQ&0*ZJf$ux!@LT1uPNO^z_O|QUa#Bvk`8Rv'
    'lwrdS3)lq%MPyZQWeaY+d>Lf<-A!?=QPR!v4p}Aot`iaSSvr0$q)xQ>P&qqssT+#b{)23+SK1_->AQkx<BP~JeFXq_MQD85_YNK2rM`CCuqVcM<zwX5u8wMi'
    '1i1CW)x!Ph?j(_Vw>lS*xbdV$gFj1xYCIS9Up0|blv+}d{=%P*8`g9J-h@k|yLhj^?qz@e`vJuhh-8gaes*2rrCIMTZ-r+AM{*<#o`-_koUXEaOY>68Sr0$W'
    'tB-gL!oTJuK}MBwY@Bk@1f@J59$Zx0kJFt53aNib?1p|xv%FwTC7TG1^y(8Z*EgZMf4NRHjcs-@1wp$GkM`X-g~*rbHi;{l@2h%94%gNWK|E!LtpA>hgZtt$'
    'Fh(loWWjCq5eTphaS{H=<-I9x(Z-`>;{LP%l%A76#gM*3I2ZEVZpd$8eS5|e4TNK4@R31g{gqfF=CJKC&rJ3lCw!%P2dnjre^B+p1Gcr>%XKOL10hNL#unb}'
    'Rvev8*FH&185I3J8Y?oH73ZG(Lk(*>dpEYDC)!!E6ojUl7pM$nl}<U%1hUW&on*9gS*Lg^yBeB~qBkQdjU)*=o#9h-e~svYiO{}Nc)vswG0SY1nb;TmWPcHs'
    '7+#&-6-R$c8|@rXjigV1)mUTb-cMJDq|rNMZxhbEGWVh6L+|od_br`J`tDjyvc<MjKCzb_3Cz?UnZQj0ZC(f(^)9vou|U%Hh2r3>dO4QT$0RsGfy|~dARBCI'
    'ul$co$r99bE0)K|>|nhej++uNmxe_tC0M1PCwY<vB|&g3ZF#&iHtxEkT;@c1!PVQUq5DK62l&fv;T3(_dh84;u<@1L4gEcc)&D1h+Cu_*bsTL-wN<?m|C)l*'
    'E*}BiU>)P_3LkADdFcHx{EB!-<loV7z~h=xclk8)_*Ub%(KQWwAJ|MTdF`q8qx+<Smj#$MmTeqRWuH9H%SxgModrppT>fGH=^JNc*i~!T6(-0soON`h)ASND'
    'yBbF0)G^nML}KPwdq?-U3p$c{xztGwp0<{y9~rKI7{6UUyiG=@M)UYlz!&Z{A}$!QL^bNw2Y381S?|k}x=)~EqfjYtf)tqE(k!RF;_4jvEsa%3&1(JGJ{qoC'
    'rcp4skX%#+WhODw_x%&vfds5g(VPi?1@{^yKC0n3H*sZ2>XU9D4>=-=CD+S^$n-Bzm1b9WL7%;ci=XFL@&^0UKC)DqOlRZ&u@YwAYOYC@Wf9dBzn39fTeNxY'
    '!PjItbaGH7%yUOnIw7Nne>NO_E0^SSg=cI8!cSNZpq?!z&BGv@iXFJZEs<!vMUbw*EX1<(yaiN&u7y{a<W>)9zO$zbG4&kcp6@_kgE%U!3G;jGb6CA>UYmxy'
    'NV1wD_k+`2>Wp%sZwoRolmkq-+bP;I&lj~MJZ|swzZ$=4CcmlB{~(7-1ZFG4ZJ%MAOgyzN{<jkeeI?p6dm^l_AP{@QITj#4pcuTFkm>|va+|z0H{<A$i$6s>'
    '!C4O47QWB;B~)DGbP6nFgR$v$@+vzmf#oovi0~#R+J$d}li^@=x&kP@@7~DFDWoBmE^+ED;oRz(Y>(hLRZ0`(dKuF#0$w{VaeJTNWz7&aMWOdEfD;yI+XFh='
    's$Z0@8boa`2#EIH0jg@l^p4j+%vm?Ryo17*9yvX(MuL$H){8OcxaR8O4@dj?ZdpA}t8iBKq9t`JX=E!;BT^}T<i<kQi<$~jTJE3cairl~l*iT=>W+c=#`Ttx'
    'c5eD7a;fs4^A$F|hoaVyKvLw=2QLop*!$?xe~to&S@xM2!r&yk{v+pBCu!CvC35P5o+iDd$M%5dXaj5qd9gZU);rmfTgwRqEhZ9p;F%>N#AG}cye>?d<vy|('
    '%{A2Nvr64OE+bAOT9>N2x1UYhQHf*(`~~e+Eb`2GlZ$Y`(+GoZa)=8-mfA?pAGZG*91dBP%QCs*;2^mbVKLv;tkj;KS0C8(Dw~ABDfVgpuo>y51R2n?@|kA?'
    '5L6NfokLd<{2i)-iK+^lCW4c5cn{BEwb?nhL83(%NjjIJIb%34SADD=2qRpjxBxa_vvNWc+zT?|HUouQJ4J)j2u$VS+=}R5o}eZ_lo!yZm$=&1gpVhaw?lWR'
    '{z<`n*`BuNZJrYGLW`%w^a{N`5qMn5lQ~{5WlP1?-SA*U64T_$!r0*X)XocQp3uULJq-|#Gpak;jC*6Aw7M}k-fHAyTd}luHRDGxCQ=85Zlm~;C22JZ(i7Hl'
    'd~XVy1Vh!LOdz=>xEK3mBthwUT;?!<h(q)<iItC^ctp>0e*~3)t29RFzQ%9`Lx7k0WpDPe^QDc-OtnS8vf>a$iQcrk$&dO-?`ZfoL(nR5gdoRAS{9%EG0&za'
    'nYXRP7f4E$5-lAr@98mO$j}ml6vUI+Aggj6O@6)CwbU>?R4$$AEi|ABOog_7F1EYpruVn7muMQ?<0<_JeuA68v=3nAv7m9iB-sS5ZbBfU=kbRUNsAPy>Fa3^'
    'KWNG2b0wMC^ImN${v%0M#Mi{*Zj!d=7ukJnIbZg$Q`K)Vz<Ta>@&pPHU0Vo3h5LG;)q+kQ9w}k0%BR9HEf7_?m7wm(SWO4<V)825GLwPCcotcs;Lj8Ne3*vY'
    '>3#t6y(k=1&(v3Nvh07dJu~LB9C{GdmfX_?sC=UeZ@AY*+yRH2lW=(DIKjd-R>$MLTyNs^=*-w<ELLS|*(fBX=IIJ=(c?_?<MkyU)yKN937;{kfRoLvyqGQq'
    'DbIeH9cZKgmveCnnU-b1OB0%)h>@UW+6Q~3E^$6JoIMhdt-xx}GpFlRvt>DSs^VkyT-nAHodHw)btw{<8lEHS)*!v>wXC5Q2&xyASexl}QGxrKyb#qIoLII^'
    '6%VHG=}ng~8^xG$mUG<ifDt(iJ0CBZtQKpCNQvRVw{eG$lRK|s7na=0#sRBfmH@md1}&Q0GG?dyem&_xb7L2DMgkIuuYCo)`!Ud)*cT+zuFt`pOomz<GJ9Uq'
    'Md&ZeY&2_^b)fHcmwV+_%=%D_iku@5N0b;ZjeFdE3EDW_Xr(wMIFi2xk+QjpDx8xg?rF?Bv64(tDJUk~V+abVr7M^)^@xi8D8C@{-oXTuazV9Q%JhoRQ`G1~'
    'vMuv!vkZG(2Cpu%GLVQ)iyx#fvswOO28?AgyQ0XxhnBR$`=fb7@8WwhY7C~H@q7p8J;@p^o`3Q(q^Ts%?{e!uo)TtJ^gYO6i5+BnEf4EisT-=`n8E`Ct2DED'
    '4Xmecz1a5rG(@h_rLTS5K<Sk<SsHX`nO03rBEC$7t2gUY$Bop!jY82uM%NbrXuNwdUFFFymS6K&z1Y&^g6#<l2Pimaf3j1#Yj1gF$kk-RjGVp2$p@+5EAC52'
    'w(AQmO$yo@q8`uuS1x|V@YITaEwEMQ);MUbmMIPE#?2wB*J?;DcJ2QlCaGmst!Yg2QuOVL%&YoS7@<EOnVmU`v0Vy9Uo!hOcWvt_h=x{DI=*N$tJS}%eeYT;'
    'G6j%WJYC9ib!iX;@^Y^Ct>Nm*8dzSW*F_dvQaYLAqWKTUYxYEtZH4K2WfpT&y0P|S3}H?uUI^tkV28G`Nw51VjgL!ZQOYTo?)$sDA4NIltuw*&(6LMnapC5='
    '+~e`j0;J!B`s*^%kl7w414Y=OM6qA&Ifvu=Yk?vCD)F3%0FT24kflhy=75p>3#G=O?mxwRF^$J}gpOl92h&rHY9fvn*XZ?JY*z(y4PnF*E^`Qn|3M|jN`xx;'
    '=?(5K<sssJC4P!0$UIX2SvvLeIWl=U5E-A5l#5x>T}PvZDk6O#9ke~#{bavp>4&SJD_}nv@>5vZet^!teYzU=<zY-#@gL$O7@vKr&@KS;8m}HncTSvnzEs{2'
    'jd0c1v!3H%5^6X-BLz|RA%CmSHPggSAhGs!WLz>s4j#<@^jEUSO*q7=esJsn%&G)$ro%WMkJci;8)By8K6ppqyL6!L2&wvIW2|Up!L0N9{-m)ht?@sT$pEkG'
    '8!>}Sn%Cg);NzPIs7aZFLh%h{z;G}}RWW8de8+g-h*+r({R<lBxds>6$qt%=+Cn0dind(p<Xy%9vkUAfR!UvZ2ebtU;|pq}Q!k^<u$c1j9TtdXebJjoK~2vK'
    '-A>tob^@!R$-QjymWld`-p6x(Kh>aYXef|w=%N;lCi{PJT~yfETC}-(fKK^(sDUFd5fl_l0{6IGtnM3)vebg%1ZdOtG^TDe$^dr3;f4G;Ku(J7@Ct#k&ciwq'
    '5?v3%ADkTjBOHcCzlH#t_$D-55lv0l{Oe)Cb@1W~hI@4W)>_39N6UeGzO=!d#N`r>Cr=l^X30Yd-AEmps(ta|jWdYa8z`=)x(W%}Rxx%y)(KN0A4T*<VCB-K'
    'l&2WXRPk`&Zi|Ow1W;$ha9P$?JiWfuNTP2M7xILgFWp>bq%&40@aE1%l7Z;CgA8Am|E{-asO-XE5t?<v!YbL|pUAR!cAAgHh8fDq>*VhFaK0f_z!$GJ@Y11|'
    'Q#zRZiO)`q_eRb^Uq-4dt{7jsd{|Ol@?`wTB>9TGaI}XU{03zmf&bUE;eDmxW7mDt@@2)Cqf9?#%ETka1nz28&kMiK%1Xcza7QstJr*TwsB)vsy6I&C&B70j'
    'Od$Y18?`i}lK9&CmVYYMgfjk-KtnJ7U98)H{1hbp7q-@VZW*SpNjV=f*#;+vAeNu)k%5{~CVjB_*O{!xJzw(SlXwQLN2VXwhHcA!><`TG*s)eu<7_GjgvSI&'
    'qtji?=fKEy@n<O0gyoQ;PaKX4rGwnij>K3OtUUAj5}Tl@E#I-|Nye2qSy?O5Js7b4GtjrH3F6v}gLa=K1&iO<*Q)$H7l(Fcn8yDeH~nvGT6)c}L&P6U;|i>a'
    '(R@059^{V1C=Vg1XZRBw%e#90`gOz`H0z2@B1#}Q+vyb*7GHmy^fz+CMlRumRqHSzyn1FZl9-LJZqW4Lm@;TN($+^{n-m`;&<Z;8!SNig&W{yn+z^h?Z_|tg'
    'YzV%#G(l-q{$v}jJ&YnVUh_-8s=I-d0^a&A_aPv^?ccoD{c>NagudEaC&pzLLQ;j?Y#tY52q6iiX>uWCYjtkX5@q(w)x+=MT|lu+mmdQf5C`g3l&+#BZJrCp'
    '%M_)v(^Nj8P{0R&o(pxRr}5c_+m3E9q(2!PM18p!T%X(~f8$~I;x4aXoZqq)2hCER=!6Zvxx2bxHhJ27qD#paw%4N(Es51sFJyBq0VIWvo#{gS;A}bd))LdA'
    'KBVllUHQi9!^Dw*6y$+5xhDxOKm|kUNCsMxB<QpPo2S(urc^*3#>y3$;Z)%)HHH8Oho@-*P!A^g?jg>QyIF2bIQ9a3{APw5RGY%Gy>HpPUZd=e?*a57kz-$p'
    'PPTCNffDEBx2D2o)Cz8{u)+;l7m1M;Vc$#TkOCf}j+LQNjJIW+-SkKB@YSk$Sh!ik<zum?S{?idNw<Pl7v8(<O1=V$lY-=1ncOXb*a~E<cF3#|gCq3qX~l<D'
    's4R}~xna|`#X*4>=0;_^vr{1O5)67$I<mdSSB_B?jrNg0bFM8;w3&*<??GXzV?1-#{N^0H+}gY%mGqb^dX$cLV6V(+K#hh|5mz;+KZ9RG1L@VWyp+DcRJ>E}'
    '3sgGIR3V-bRjjy-J9h~`=2;}4krIx%%?!gD**FJpCOoq|v7~$dS7Qk{4^|ufJXqGa!RN*xW*_G*Y8r5+3#Y4c>?{MGTK+3|61l4(j0bq&wL<=m3)vM1JY)83'
    '^(zOv2BG&KF|`6|woxdzz%B>{a)*)6P$N4!jze(PPdU51e8zH*nF#>GiZh}otU@JMuRKdHmF0T+#XQNReKLJ=39NfbxkHCCi&^`?OYj3IHEDlq7KYy?!bwbp'
    'gTf90&R{y=N!;AWtgK$Lh;5tRu#Ki`ZeeRVDmOrQl_n*`EhkmwR>fK@q`Bg*WNBx|I!PA%)x(1>82KQP4rdy42aYIE)6tAaPOYRCRB8t$li1qPj1n=S?p;Zi'
    '6nI=`O)oQ>iJU0Lq^uhHm}loz#xp%(x_?^!ZYL$#53~}d`ack+wyzq82yMCdF5wu{-`e%8v1bgW%_KMgmBXiks`n<wS3!-bOrMtN`66jHqOc=euB!c`$!n~H'
    ')I8m<9{=h@@6705TIu3wek<~QaU>hRhtX}^BsUEaeEN%hHkXh6wVowM8(AUiUK2#S#l8uUepQO5mqg!Ooxomn_jSGi1x?{bF8a|Fx#4;*v!sEJ3JsvKHcrNL'
    '_x?RZZK>^rrbkD~n*&0h@So6$=9?VDTw3})$`tzM=)S101M$TrY(KXHNkf13Yr2vHtQ9B9rKW|yX_lZ70Y)28TFUzto(^)msbbN(bMcROf<HW~U_^&6S{!yW'
    '2symqMIto+S_8Sn1cOYW5T@M5tDQ0+>MccYvalBT;k*5f$)*{+6;bs$PY-^~Y~X%8cHaO8sOxszI>M-N38DgL)8?_2_wtb9FjqQ!0iLwhtRf*iiDxwozev7L'
    'HppG)z{a#0sDz>tb&3WPL9xQC5BAL3PIH0Kx9faj0{>$v#FFwJb|<JCIpuMIzd7Lv`1{pC0-c3Z26w?K>ZI6O@d?1cW^>s=cy;Ef+UBPXp<tthPs{|eVKgxt'
    'cSm@pHLBVCuN~PWN8~;Nm!Gk^lBDgTe81u{LHJt|_L{?XHA?}y=9W0L05~h>f{OaSc=GL4cNsYkIC9x(%-<X?YokGuthYhc2}u3ptcj-3PDITZCLrine1e6Q'
    'ZG{6>yQC&`pgkd~5p!a>{o6_zfrpsuC$!Q^!08s5>5jC38p@p*+OO`S#?Ck+1ce^dzAW9%x+$w9j@Z^E%BWHCV${72>QO=~2&%BBradlN8emQd_$zZdk=(aj'
    'FPaBi2fV9t>^U7|m9W%Vb;C~!2$<>9AA8HPD@?QT1P5nyhF9^IbuGHaSt6Pp6@;i?AA|EH)1;lSK~M!<-5!+*?|WsQZr#DPso)$3__I4#F|HyXEk5LDVyg~S'
    'Ch!0nzi?^Sc=A}lVsCxJBgMJnjva)o@mZ@S{R9oeB0xIB!Z@iTW*$vqund?-Up-$wWG4aOLc-!EDWfKQq4{a-7w+2jC+Z|`5D0<h;$c37{N5SejJ`MUlhu=h'
    'bcsw^1~zyg?C@&p)Q>}a34qY;;UL8Hg|iNzVEVMTGEQ#@<N*CL%hmRq#g64~Y+*n<N7vf)G<krizG~LIttK5P#_@|tWCrCG{X}pv7C~uIO*x}7K)Z<;ZZlOj'
    'Kf5cm2wRAaVLnR19+bko<823={a2?;Q7@b;ji^(|IfC(?EQG5L>y&ya|9o4uLX-ioqepQBaX08bP+0{ebtY(R=GD3<@f!~{=$u+Yv1fmKx8TJQGKNzpx6B-c'
    'o&kFt>nuH6(soYsnLtAM4^mYW)1(1^qa=$6KoqAwU}d_JFwzegg5VzS{s0aF1x7q_nvx~wdz9zp5>^rC!OLIb+_Hf31B~DbYy~cbH$ua89n~${DWz9r4~YsW'
    'PAqu;k3*u7&bvx#S;|xM>9s-<4)GwO!4FsIEB;=n$U6ODZj#9XY5QNBZyfq|h*9z>w|C8@{qV{#ZRxIId=;P<HcV@lcLpAHKT4VnkTTvSxLjdUO=24Mc8S!j'
    'xR|riKzlTjAn}M7Ne=EIA0C*f36(Ih3?*NL)ys!M%B+*}{t=ssWB+h*Ije9&`DP;CthCF_u0L=pDb_Wf2>aYQZwI_yQ?t8z%U7if*wX~#&}6Z%k&V!KzF{`T'
    'OEDy!7yAEaxED6#)S4l?fyUvMdT8r$7Lo7L*FzK?Co--6=eJ*F(NRZ+BmcQwymfIo^R6kZrY~plt*zKdGf`=n$Kz2QFy@}IGC=)@v&V{HhK3SB^JsdRF&AD('
    '45;B}qQ!Vgb-xe9CL9t~lGYdbd{aj>hu+V@c&QL9?S3EbMuv%`O1MJphFFU+WXBDz+LX3VGioE*yU)qf7Gbuzy=e_(1JvNJaA~Ht_9J)9E$8i_1Cns;7kA)X'
    'k#gQKfJyb6i#;`ilrM7xYp;AF1CYX+W&pCY5cNh_lKM^t<y4bxKbA$ek%`>!4(v|p&d$yUu#BCRCC`&MtHVDoFiem%Hef$i!n?6wL6%xknKeaijGLbn4lUcL'
    'OZg)7Ec%-rs&u8G-ye$wyrjmA4~=nRsZ`od4AP0%@pf2_U0ujQ#~u-ck7Ru*Tv>O^rL`N5?HZkfN*Gninp^g3%uXk?sXGd<<t6w$xX}oMVv(U%dLxd*B#W__'
    '6uX{BPW!F|mIkV?c?q*Ab6j4>E-ZJDVRlt+<o0jODm;1N<}5z`fd~&>6o=fZz9?rfiY3VfdG2X-ggl&@gtJCVd&pYNPzU*`ru-;!*c3{dj+4F5FCXo!>GS#&'
    '*6ocF$cpjFw^p1kN-jedPuCT>8X4^Jq+`%3t?~v6L+i#$`=bD_(0ft>>*b}DKcNd^<+o+16kY%=fCI3JKlCo%5D9_X2Ggh8gp?^yyOoXB&lX-mjbYCGP?WhR'
    '(7Rpby|*xy+DM@5Zkw6De=Evfr@34q|D|x^$?DuyI?JXopb@ME`{ogZ>tCQxr@sVEvs@w|l~(2h!|*b<5iHeN1HUX@hLvt|ZxI89O2t_@(9WAWftEJi6{q1C'
    'kHXg~%I9B6qitS}No)xSmTi99Y}dH#FQNz|Sx^<;HTVKVs7A?J;5!|9d8^sx14v%ecwsyZ5ZMkMDk<B?Xd1aBOmf58TRHn*A{_BcArHzX-I%CTtV|8nR6QJY'
    'bfg@7j#?0rcSAOv2P#ULV!EJPNc|_jHLSFB5}q5tK8w${Mwh=5eYV)oek;sfy}%Rf*iq!KHGL!{lRM;073!jm*wr@CFd5!a0+xPfD>=G9#XeZwq`Nj4zFo;;'
    '^_vn5v@yn3961m-E~;HJHIi~FoZPU7qry)>tEv**HIwG{WupkTx9t;DAfKlE&AF-<m8WJZ{%db@iUpi`uhBPlO2)6U1Y_+Zfu-15T1#5l8S385#A7=16cmlT'
    'YB!OH`ZLHEdxLp@A=tACP?KxTf0jy=bCsGp_g;+6O)wgsXNGIEpv|cw0cB|I^SezjsZKfNc^x6sP+%eR$`uqa5c|DH3)$CnZ*OLNs2>loyK`+fVwJ-4dX=7F'
    'gwsDr(wi@6gDLrFM0&x4NLe)wm0#;VqCRX?tArmF5%$b}5ylC_6M~JY7#kfawTu%J{E>$LxPXv~r|41H2n(G2G!pNun-iD&2nV-gK@X<_0I-(wFZulwc>TpU'
    'S;BnSc|NFVb#34aTjs;~`R~@Axe*sBMELY|EKIjtfNjw16wbu+zLb<WNF=-pg7($|Cgp)kJlYKPwj`+EAALq2SPKH@sO!A-*{&iY*}o1N_5H7U%^6Mo4pjF;'
    'hI=@UP^hF^F-4+n?3UrMh%&%*4|gW$`^6Hl;Bl#<KTZf(tl&_fUk#X#>K-=z-2MjQslp#q(qipE|A7=5#}ee=EgLO59;B%z{6T1;lEB9Fzv;D=!>fM8Ts#<v'
    'stsAjB54ZexZwo@BA3x<AQv%y^fVmUnc;1}0T2ewJV&t5jfZ4WR7re0Sy1qoS4gcCknd44;L35I8?4+92(ERAsu`@Go=SMW%;j)r9E+qjKjK(;DNtfkwQtAl'
    'HA}A`D?>!ag=AK^RTm&-(N66%q`@Mm<N<zs{ZqB`I2S81&3q1dF3&zzc@)T2E;Xa|@+YYq)n?;~M0GCl(LOvRhbPfZf1O7t&2wBdNUjaA8ecT^j6oS4v9c!|'
    '4rx1#V-4uOG?`VkdPt~E3yp&Nv1yd7!PQA&I-4g_@GfeQJSwb)UdZ#cn54~$?>+AHVIXCL=&(dyZ<{p#-;sZtHH3|0-jE;r%rx7Bxwk6;C9A?p>uN*fOlmVa'
    '2Ak+D4*B}a=NbJd`>y`_pnAJ6MVD*vgJ^vLfdDHeL@g+)#zpPgJ9S5D@{oE~ESph>F~__i_M;c%I{wde+)3Xy>6_E+CZgeFms0rRnE?C<6!itrBjzr6UxDof'
    'lNP=Pcu*@0erVGLEwr!f(P1dc)pOv3@ontq1Iyhq6EAtKH*qx;1lADb#MxV`@;m=!q~c(CjlQX=6TuZR>hT*4WA1PAQwJ%tZl&~dEvmj(gSRa8GDxmEN`JS{'
    'vNl9eBIAc%(aUVb4iQn~IK8(O%d-X)$ZW$(QJ5*cm|9ctX>lSV7MjxEK>D>SK0$aBE~JxOjh}*X;leZ&Baw#EaeQ~I4($?h&mdAqbBq|OK(1+{9C1s2C1#Lh'
    'mb~Ym<VBOM_{%VafStOjKrm(2Kd)P9AIfb5w~vAy^Y;bmw?1~_?P_fC)Hrilz(lS<t_zu~7wK7Jy3qepU)jAjvF8AT_y2h3N_1}|Dq_YM994A}{@3KTL`RL0'
    'Jx`c>Rf_#24*A2@YdxzCX{y6B_GJly^TTym?s{N4<t!1}#M6YAl>QbgAX2Rfk;>&S9aS+_s6<jYgE97X2JP&X(ae}iO3i*jfM?}0`i>Mg@8NYiKHEu6peA>g'
    'gbW{%^lPsEYC7p%?B*ZCKR>2MKPqG@1{}L7n_`DVTz@ODDj=`w4oFGx->Rnu_{CI@A`kTQq2+0lRSpj&oVHpViL-(M61+&KnoIgMXnb4r|6fzpOg4Wsvq<OV'
    '{VlkVUeH7tGz-u23K<HA_(3oIhy*2Ee>M;vB~x3=g!QQJ8oijn;oq}flwih?om$AsH&u%sZBNsMFtMQWya5C}od|kGkGLA~{`WjD+P3^{_%2Tk-@jokJL1mG'
    'T-Oo6xn=96uH=EKHeI6bnqc`f(=oaSDpL<;!bq^zda}i|{Fn;S<?T>{bZPC#mjp}8fVS6M1PzAOPSI|ptm_IrRdylkobrxHE2Q3*slPBjroW#VUHd9adNQ^A'
    'Phdjj7u}EwB|Tp}*&X*Ap;rs4_JE+J9f76D8CYxAe4RMFTOpIZdsRqIP|~1fD}U>be=-*AUA5Rg=4$;jyK;>@T|hk3q*R~h!;(#)=deBT13d&$QF^7a5g%YJ'
    'D-N8c%}!ke6}La`Qxv$J&sNfluWI*M?(>T<GDbYAjw@9zLrl+9U&xzqG9Wb_^nH^%D+I!$oW(5;@xz$Ztc!3y3dE@F6#r97tt@5~57h~Z6Vl03&lBE7nSOl6'
    'lJh)k|Nl%~HU2YY#kB3Cg?|G|kxkSi``LtwN;zuFyrYwZe`)OX`$@{fFzexNvsf2KBjjU$a`61fEJwU`mEuM=lvpjA?$p%HC5RpX(o@q+)>6W^c7$H%Dg@?;'
    'tn)mw2-Gx>Y9!WIrb(Buj(+oHBWK!DYS!_FY1QJ0?alB3md|HNX=Q(ledj@}k%uU{87Xe!bk3$SWVZg{@jW35`p+}9-!KnrU=GM)W4k=tn<$><`HQ*+qAjp1'
    '=9$zkJSmDTCd1%;BN4>R6q9e&&V?}s3Dkk-QB`UL-DLSZKj2AZNPPz#Qlk^yj`%5F;{hV#v2b(OZ=VS-+a;zYcXhkH6NGcNM^1Zf;@|m5jSm+n<CqBPb4fU`'
    '&{s~hwMtC!E|6%7s{U?|zL}j@I0_yNPI8<wnk8}+J?W7~-`vM$wwKId(T3;%VP@`21(Yp*L^6D{Z3ai&iIkReaMm*xfy*ecck7$Ni7~1IdJ}ua2Uj_}_7FD`'
    'ngZe1XJzYUJhylXcuqlCN1}%pHjZx?H74gHJF2F2>S-tV8AW5AzXg3ZH9_=A02<SxGb2n}!?1|>%MfON!1}-3>3%EV4;JujC#-g|26R#_j^EyAcq}9Njt7vB'
    'I$gN@nF-Uv3+5zp=_}+X_mJPS)Q$qSQxN|ID0>7VFvj4&VVWaLMT@WAfo~PtCT2SNnp6tU)9U93JTEfxwWu|yQ1e5eG&Ofyisz_=RUDJ+>9Xbcnvd?HkU$d`'
    '(-&hK#n<6n*BId-O{Caje~`}3R2>$6Vf@yny|~SyAm&8rAz<a`yf+-UGDaa!<DGnBy-g5it5w|9Pv>|9_BzBs>umAdTw=kXIZh>oq*WEJDZ@O%^>-Bd0;HV~'
    '#j&>tIlSzT;+{r{6^vC~;>TdYy*;;L`bGcIF-KJpM@4bb|GOQsn2j#i?vEYK`MaU`u}Z#Eql5?eJ}@7_M|!*Z8p=ocHsiACTyQ}Qdq5de-Vk-S9OdVtpU^3R'
    'Ri<*=J~P(9qZQnT-I@s^SwQsbA8kN0MAvdy&-HOklX<BZ__k}&z8kB)qG+mTd*v$zBPZ@36lW(-H(s9}*el(hJj9b-WdI$twvHs@Z|~d(V=Xo=B-r@dtPmZI'
    '6^5KqYCv~?M_3rJ8`FRFhWL+ib&l6on8whSZLa+nfY8b(AcCtA=o0@gf6-yi*8&fN=ztR79bdG##o(4!QGM_99rS0m`2pN0YCh&Z>Z%m=gQ`u}Z@d$-!muHB'
    'H{Kza^%AL4P*g=X^BdCexPu8;3uPAiV9P5L%Ded`+otgcP)*qhTAf}z%M5JikL$!;T-+OjR=imvxlR6C3ccJ;PX>RiyW`#3xAqdz4%4No(8D!VQ;L~RK#SHK'
    'v@F_*Vo<LvWdG`apMt239NsHTtAa<h6*(($ewJ6o?yE{Bs^aYFaDe7zl3KHW<(h)S^YFoJ>C<&bcLglw78Nm8lJvj58SD<DFvD&~$*${Dx=Ri#AiNU=enILX'
    'Kusk}z^CRrsp+3oz#OmZfez0&xmboc-^};-5D2*4Do0)i8#3>R{JRx`z8nTi1jWn5N32II3dw_ktz<!E>DgBHl0>%dE<eib6Q}UNOC8Gbx2@yIIfe$F2i0E+'
    'ns_&%419pI&W~1+-65$8mGD>%M+uP%{thRZ*vV_tdG%{Io3*o_e%M11VVitJqyo$(m-G^q;X-hmGKpG|mVPUE^F}8}%0}DsXsB@CWRvNdZ9cXUlx8pPONBV`'
    'K}V)Uf!e>tv*M+yQ<3};lGQ6>^^d|b3HmiYKdae&<2UxxMQP5>LL)1HSN_CJz|?9!b{h{EI@aIu{ghCdPCukg88tw9%x|<BpTvrO+c=-R@2hQHYu{EK_R~c4'
    '1~ET7s@HfUYykwxP3z#{NayaCe-c&dx_@N|imhXTH|rAqAf5XxTT%HunZUT8a`n&(v7?0~g<^INnm!?=N}eUM7ga(}Fu&W<5mW`q%l#xJOMFZCO*|I={%VSG'
    '_2W`YX^B99h~Cbb79hOfPv9U%aAewCr!;#haf9~o9CzGv;%moI4e;USE)%{?^gZY18;9sc?0&QM(AMl1AMk$!7$JKwK|)ZhxC%DtHd4R9RqGC}M-`fG`P{i='
    '%E8`!9AyeP<C6)<yE)V^=R>7ffsbY5+c?lmfpU|&n#Q7Abp!MQ2a&_AemN{g68{%0lEO8t3~2?d-HLYp#YO{-{+D!;iO_~0sob1tJx0_Nk1@wo^zu<dB%$@A'
    '?2I_-<%(U(Cc9?xb=sUmj6HX==$FJ$|E@(MAa!>7W~f&a$h+C*t_z<4f0*2Q`|y}yTYJ{e?ees2X5A|oOl!8kJZ#sAY4mW3yqNVCnbKiJCsF<CPTkaIug@tu'
    'HUFkWl>=yxLu}Y0F^u9hG(Y+>IMTj#8`ARIXg-0ek;8n$g!3dt9$)Fv`lE~6tF7;tM4@r6T9`0|bn1!H!vV}FpIN`XoE#_d=<(fWdNZCb!S_5<Vyxyl;+<bp'
    '!X#79SHJ&56Gb+{Ft}Xw#C=`Zgda-SI_k3^rBi>Ht6r9M{wr4$yu;lkh~XW_49~7momI}&H;WnNX=^U3Faflrd!~0IR&(yP#Yg05V|`|;qI1&X^)@plNvAg='
    '(m0rxGmWIh>dkgyBA`;WxoZE@715rg8^>WC{@H9;#)`1<f90hUD-%GG5Wx&y(*f=tengqH=*&<?GFDiH?rlU(6ZCD*OK2;iaZEN?w%yRZG~mHxwjtF})axnk'
    'mhN~KdJysL^hHTOe<?2D<D7zZl$+;C8$2AIudZwh9=Hrtu1;dtm20B>o4Y|?c}9+Ru;?fp&W9OGq)~UX&M({ly+02(xuz6p;^<|PanSE!zaJ7`o?ANI%(>1M'
    '1kVfkZQLsf*YfaV=H>{ty1Agx7#MdXr<7kMmWGJC;!bLeI@Og}UVUGKBN5OC{f?QLfjvoSfA4mkXhpjyzP_$x_^cFSh-8RSPttQ#0VcUy7{hJ}{7(&bJ8o$j'
    'uX}c1a+9BelkSv3tVe1mruX!D+qrctZb^g-<g;wbmNJ(GB9j(~t=D{plw7|FQ6VL@rT)(C>hKV@Rz<G{0zD%B6Ri}Kw0MDB2Z&y}^_UzpW}irGcM0~{?8+4n'
    'V^y6l`zBStb??yOz`L)v6IAB*9H*b#GHmYnPZ@fLn9>felK{~@d@kB<F~az1By88u=8numh;U*!e127lYmsn0Nk)&p!_Ny=arK$eY`RHpy;kNa8W8k2Ya8?1'
    '4BB33ZLiJ1$^)Bd1O}Z-mtK|tE6oJGck9ouJ#6uSK*I<!{~3BEX+}KHTx?1Zz&dIbhYQ>1U=@%r8`tGV0Sx<;2v$L6Hm)87bAAMvxYwJ4al#Brg2M-W_33(*'
    ';zp>jE%gI67eDJ!9+`JZNaAE~8~}#6(XdC#c;UxUdapCh%dc2_DjFOUP77SZ9!z?;i9#4?*v1w|w(b`G%1HRk?<e+iyAW4IYa}M(Wny(k^>9oij%v&3if%c%'
    'wHzNDV-$Ty?Xkg~4rR4k^9iniRn_=0J)hU5cWDL-Qn1ISK@m)*{8^M@Ko=Q}REgwLJ9iLq!FOWhgTs~D+XSr*Ah7@59i4%IJZ1~k763&w3etT(YpI3xO39lI'
    '*x|PNRDqquP=r&7RBO>gvX+NhH)`!2RPV&RbjRgWAm=lNEP;$OPgVSsVM~Zk*<|&#vBv7cBeuh3j5!(ThN}K4J>CpaHh5KkFt~bh#V>@?fHlwCa<_Q&clBC?'
    ')6W=l)-qI1Q&;B%SJiHi{{OS!1cXLlca?3AmrT9c0@W3NOOl)(Y73naXg&fW2`Jo}Ljj#K8%Wus_(<!_z+{vKNo=z;jv-ONX`053{+zqpxyw_-_fR7}IhI2v'
    '&v_5A9+DJRm;^Lllp|0w>T}seF_IG0&NN20P5PH(@Yhwie(F-3z*1L?M+YJr+BLU^3vSAn>#;WTH~|lF(RZd{%=apueO3;sKfHG*N&PACjCW1G*R-$UZ~8|i'
    '5Rw~QtaF>(t<D7r(Ca}!*=0NGQ_KQ)LAG<%e|6A>g`hnEvf&V0jWk%GvverzBw(klLW8;C#r;7*Fv{kIyl=v4`gi~3Wo{Bor;IgHsO9X4C@bCJw$JKT+nwQD'
    '%g0wiolXfusP_rOVE1xbX4Wh~%gy~w?}vtv6t;;&t(Ft`CUx#t&7Eyo$GL*RIT&*pf`6p*!8>I{&xd%dMYx}K8M)FLFD|3!2Cy#+>&(85(I8PR4X~vh^1c^S'
    '-g{-aSTs45YYN3~l>5H^@es~#xelCqdb>ki@{x~4^(hD~feHXWMpsWa7Z6R+#BY^TI37{pCE>k~#ou>qt|WPF6r4*WFZC&`yU+W)T79Uwav~trQez&E0FPB+'
    'P>aHsK*jQcnTk%k;UBkpLHeS5O-vP-%`0Q1q0y{mj9H~5Tj{e--vbClUplQ*Xm;tTT4}S2I-;cg?)NG%EI582Y<weS<E*Em;ES=fjS<t=%9g2p@kB1@-yvb>'
    't9iQU!^bl<7|w>~#`7!_J6)Pn*51fB7gT?_a!+E^1q3#@<9kXm-JpNGy_iW|5fc^X43PHaP(qQKq9ySCg`l35jHN?RQ7#C}bz^Gv;}ilvxoKyo!Utur?4rLG'
    '%vg@|?6ykTM^dtKQQ)OdA#~K7<<2@Dki~_zM8Xe*K3N1cECT`X&yAKA83b38*oB;cROrCuB!FVpVZ`f#NyrR}wr0;U4rJ=Yf+uGyA7k6K-<J2;GqX?66Pkjt'
    '*yyK7ioS;-IrJ=go~-var(lpb`Lf;V@CpY96V&J^BG*WV9U^K4G=KY#zCY#UMOEA)owT`3kbJ7zVfS|-!VUja7ZQurmuD3IQ}O-FQ6Sq(;Qh$rqRN=5Al}B8'
    '>tzz|uXMz{H=;QRF5pG;?wh4}f9Lt21iYw}z>!VE1=iT^VTOpcd>7xGt)A_WQD_P>%0HKSVVCMIBzlt4$)oT*tE*yyKpWh5L>G`LFc#2z$u%#_z>oo=>ASx_'
    '`DQilF*DHwBo?0D+#6pb?`|t7cmRwQCs@B9#FDa0JZ8H;Ua1PF0vcWa%ZHrPv*UqVl}>lGum%HNb4DWh2e*DlnrIW|U4XSvT({y-WA;C@U>2X1U#Gh!9xP2V'
    '!&J=9geW&zw|27s&d5|VH6{drdmjVZk#j#p8Ew6!QHw4ZH(D|lBuui_VJ-7;ZR)QosI8YE0BVGr?R@;0J##Hl0M01i;~TrshKDr;V{O1`Xj9{Rwe%e;vwmXD'
    'qT|9Z{cGs_S6vK}4)graZSl`ct=nBd^zgg2Cb-xN@_|$^3<T$4NCeTd)#mu6M1g|rjw^`SJ%fhzjH0@XUvVWYkCz4!ZEeWma2_H42zXIhMYb}?gOHmBX`G!y'
    '?|(3yWxOw=@Ccq(9>Xb!wY-1~F=wGTp-K1cs*qXhZC57iRliexlz(J147^xRmnTT-!aQ1!D><}QsFONA=c7*yz$~ohe}|$Fy|-*b)@qd${-BqiCJ`k-B^Z|M'
    'q|pNV0{tPkjvll9{r)xAz)=fT8|2s!zEJU5-r{9MYUgt$X^~1$ZN@81Sdecd&C)l#%OC^PG*v)?9f42t_>;?Fe|SvpgWYejhx+0nF^c?hv*}WTMN~`_O$V4&'
    'C{YpDeHofIenlE!u>Dh-?wb12l#8JYI@foM^;?~lN&hf*$c46D#^IZoG*?4Igd)<cCcL6^F(Vvpq3No&4Wx^Ha{|rULdsh~hS|!NZq)<0lggUO0*_`tg=*Nw'
    'M1_qwWz%>Al4&KxMnYeFtyQ$GjD3j@GT6)-|F}n$b4m-3P6+uAB>iOx1&3Z3_%Gy)-Smr2<;zzCMeaCCw`iA^Q)RJ4im8&_qa2I^^wCOze(u=PHyd0Z?Y+1O'
    'gpllVk0vggFN2KO<>SnA-M8msSS27>9bNICKE{|y<jx&KqWm@D|LKsz)(ato9a;bW`5cZvcYHP{PBfC6i7a_1xB~ub^ec4K^PHqrk8ba=j7HjIeel1=O(=Ru'
    '@yi^bU$iYW(b-0h_0f`lb%@XJ{V&hYAo4y?Pf5_Sw?BggI8-`E4u1_zhg*X}$_}}uvAwe7AYnV>P$tsM*W4FpNv5)0IRCeZ%?+a@9A4Q8o>25@xS>?(IYA@y'
    'Wq19mQf(>-4${9}^yqFQM$07O*v;SW?6Px{da%~fc+N??ymxi%BF9a&_F8gBT4$N~m}Z91og!U)VB@frd2=Q2N!jN^Ucbi=7SOVA%soadyX++gBc&J0erwO('
    '*1*>ComUZTb8_Y^zk8b#5&9hFk4==bc4lfY5(=?pGyoU97Y*{%rE3Yp&xYsmy;>*TS(@?4V84&l)F}ph{K#1gA75tQ*AerMM}<Bnpp`VoB{QW5G)dEV!8{UQ'
    'XO3Ep8mCy$(Nm4V9y^VDei2b;LkqAP<5RUvS@QQ5H^cPOS_kVlJX5E9*Dz^Ux9CM=F2hnWHsrwUX%Hcc5ukN!-w6xGk1VU`ar^bx>YO{{sE~oW>G(vB;tyH@'
    '0fW59XaAR;s4?&C+(hyNA8yXmTfoQdHtlPu%L;+iUN|ujTYTA8viXuWv)q~fPRQ-7rBdA$EwP%s6#?7YH-Q<ZBxh`>u=NG1cpL(nuuvrC{A#A@TC;=^!14|;'
    'Oy)fVi)2i5JoImR6i~s*TnQ4m&{ZdR$DQ0z<JV*dDpQ}eB2SZnr;%w$<~|Klvk>`AA5BEpP}nO)bx$d|tK8;S-|WVr<)zFOwDv|xb959KJrkewns6uHmH`yN'
    'Y8}WZH}`fjs-L9_v%u-k=7RTh^ZUKw*Or2x+vO^V*!41&H*^-#s=<Bx^=@qS&&LZcoPwc=Qi{L7Te<Ka?s)i6!2pwd<&fSZGVm*L+e?!N9Q(v-6YU6GUj}H2'
    'nFR=G4^ilPdpf{Y&jLo)vU2YI#zm$s&FLE7nJUj+j;+X8CUNgaSB~>{$@3H$E|eL)9+v>jDc?@-HA`<`KJabcY6GU`dSGKx_n=~Q%SH?|4ZBso6Cmj_(JqMD'
    '$-B5B+r=OPjpkl;5a?K;$VX^>Zgkzz!3*E6JlJrL>e3$Z>~$&(97j5B&QGjUWpBX6Rax~@HE+iH_LRJGTL*WA4;g_si9p>Vm(xz`h^CTD7H71thQ87buID2a'
    'Ag=5x4OFT$(gX{JW~Ld@_IBq{g-3Jj_5l?upXI(%9QLFzr8ARE3|P}PJA4-{p6fVAjyx{`8IK%oyX`8ogAbJ;$Byaulm6Wa=NpaUG?w{t-7cd<MUK1p(7#un'
    'uuO2MtaY}7k6VC$v#0die+`*)RI5g?#BN1MT1qvIy|%%sTS)RvA$HXBTw!deiFc_3StmS!-=s-#ng51>FzXm#0^!V~>ggo)f{NBLg@11&Qr(i>8uwMYotZ(X'
    '!9U0XM^x8occyPTTLv|1iOEJ+ZL3yubYagU@(upJtyjGVbYW*liR=5WKY4ptxl`~+&+i$H=4N8i_erVpZ`#u^$TqEz$;dmSY>gotn;F;M`@%Ndd6%w@?<vgz'
    'S!PVGG@S2JJRabJ633#_Kw*Q6b;kvkGnd14FhSu-n5@sI(%Zt+e3mnE?`K`@SrDnm|2%)cE@Qke>0;mkwfPCi(q%1F!*Jd{(V74yX=a}0^m&?=iz6_Oli{iq'
    '>seG0>og<)Lc!<{sj!+@Q0L)=RL3SRxBdzh<Awb3_X;o~Np?RY<=DI;SowJb9^*EbUTxZL4_oC6-b!Vi<Y)K#kivR+RD|hj3#~eL+R#7miGXlhmo{Ll_r-cP'
    '-sP?vR}Sl`5CA5iNT7&)0_wuaWq-i8AjRm4!_-1f8V}n&bc$UkG!+oc7n3=ZAF?K~>@~@L2JoA(lVH-Qn>#cNaj^&ujwH=hj`R|GkRZ|!9NS)VlzC!^K@A1V'
    'v$kSdQL>rCe}KFVpxlhW5|}K;liwU;D!*;Jk$U3Qyk2&KHt9LIG$R70S8*aTSZ)<6zJO8s;GJq|Jd`(qsQXR7`^wcuV53h(ERLP$?*J!FnROmaw+P1Z8cp{U'
    'cAgQB@+e|-gC&VtlLa$6#DXxmv19#}n4|0i-@>DLH8WfWa!|cPpbE;~@MD8(tZ@pEde<D4=g+OC0my^fwwT4Hwf~4PQ;I5H2RoUO6Ak_(ZsJ*2N3<rz`K~G='
    'LrEyVbG&9_vdNgI?wuku%z;Dkc=CxG75m*G$W~JEMD3&GHQDuk*K~H09Dw^!9>fZ+?9?;A*C<W8bY?h)Z=mEKJYwR)V{bGKmU`>7y74n6LjS>?NtLibM`cN('
    '3puIeTh+<+Mh1HJ3z{CC<w=A~)tXV@FHS*c{9b25yYD<zd^7#PsnKQf`;%#_cBxeqcMlc-=pLKc6#W%qW|C0v4Zl?X+u-t$rf|4bA@=LHJt-;oJ#7EhNpqTq'
    '-LGU?3r*QOjRFNaBi0v?{s2ig8XCt`@y&VHMAbsOjg1ZZ$4EK7pg7t)eQc?BQt$+wa^Md0+?G!RkE*iR_vic^JP6B%RNGx=xYq(rRB7LpHjo^}(_@4B1gf-4'
    'ToJbMrW`Ae4a?%#8GckT{L14YF_2aT>cKxLArivNIqlkZxS)X(sOtmu?tnURB$Fr%suh(wDg5={r3{uM(Xo(<=TTZ5j)Z&@xD99tqve%SF)4qlPo64>1#Urt'
    '2vLIC$>dmW>jyMTsJJgHu)M~uyHC&Tt@^t5fF)X^q1{c?)#QM+A!H}e+`uZf!q1q}<g8l5BM+m#Uoo2*E+pZuc_mmA7BizKwc*eWkIT-!OtlMzKSXR-fYgU2'
    '&6=3)J+iKE<k;HfH;NC+0PQ%=(meG;2OIiV02}_il3R$7kAgnX;=fMhg=^S`P&|NS*NT$tX3ImPzhcbXBhH#pW|afgMMd|@iUiA8L;J)5FAK&cDcn5YB0z%s'
    'R78jjptJ;V+v%y0Zz_=qt%Ay9U$Q6kxy~1jMWFj|$Mb@pyPTl<Cpn6(4eQznbF!O0!FZ{}_h*SzytCefrBYkEubETxt=zLGSr3E!;thuBg|l)1aKCG~6dl;x'
    'OM)CO-lsr*c&@oXPoo)EG*(-tYPJ;2pcpN0G^pd@$XY=oOdj-jsO1vuwslY)rbD(Ms{)8dtS@KRIXLKlpHRrjC|tL}5T!V@{^&4Y?tLjPNLozUgfWy!SP1{m'
    'Ej@5B&(T=0qLj5p6C^@h!oD@D>^_XQ*YjtidLUnc!WDDijK*M!KIOdIBYJN%to#@+e5fjQ7c~?eAaF2<;Fs6+lwZ|bq%K}eVB?&bvcn#+iZPv=w?!GQMdhdW'
    '_G==gnai=Y*4MTmc?@NOP-?l>$@IG;Kni||s&Ytk2VOyFEtI?6^Z0@VkenomF?(k>tqfy$t6A~~B)D5Eszfd$h#pK0U!|T%wO>v;UWSpOpad}ET<`^RftW3^'
    'xKV@$l+$&ZdB=h9_p$WE*4+_Ks}I}sXbi$0x<2&&dB<`Lw!ErEnLr{Jnjwymc1-0nc2-Lv)U3viAd(rUb%ultBCP<Ce(SR+!2rx+S^8VkbjVsHyRq?-MCeCc'
    'eT_lA3mkY=0kw8EC{v2WzpAA$!(c8Xw~&i*!Re1gW&cwmwy>QgWAn$?)N5v;G!YwCnRKpWijE3-3Dxl24ZN%yQ<#Gg7@HOX;63y(PO@|CM!-^D3#>82xz#%}'
    'a%@hoZE3y+i!&(k*v620h7%GF=|s(#O5gG~a7ea(Tk2GT2h5_yk!<OnXQ*@FYsQ!C2imX7ttC7^GM?_aZvh`qNfR5XOZ8z*Swm}P%nR=O(mwl5;ke1b6jPTu'
    '&7pm13B~Ucl@OA^-7EUP@h8&C!k8G^-XPhF=*8XkSK`r0Yy_O8Pmo7OS*8>~@am(iI|q{Je3goVMsR_IwrK8`>8c7@R_Y|UuxIh;@-#9Qmzy|0d19Jx+1Ce0'
    'vM*~YyP=a2ZT%Yl1&`NP*?P|kgUl%3r5(IWE3#9eBG$1E%BdPOwcyY|X_ORu(IW~xW;iIcYDi(qt;pj``1DRkx;wRADfj<K@}vn_z?pA_6+)CE)%hJ_Agit)'
    'FOeJiXG){Ji#?p@Xz+&hSv#jHjpTR~vjy|5q`GF84hQ|I;TNJYJ>tbD4H$4>H_HF<?7;8zRyrjruwF#`u9=M0f79tDj3D^x)E`RX)ufBcI9M`mWtLR3jXYtb'
    '*QbXWX0liU41&C)H<`dqt6=Q1U+xJ|SP<=FaOLh2kp2Tp`;5hVd15_3v}J?)8_;w5G*cZwYg_baMsvKbfngN~tzE3X(YmgK!#ai2*FVD(pU{EGH5!^JMr=(('
    'gLc$FUG;lOU(y+mNKe&zheovB`#7*+JdHqAJcKqMBXKlL7fAsy%|+5HsPa0pL~-$j(#oth2wi#T+O^^?se;dLrOaLsvjW%P<Y%sK!QgFV50SdPOCw%B=1Rb^'
    '1e_Wl+bl4sux`aG;=nzmg|~AxHNF@9fLl6eGhWWUS}GdT=tLFff?T?xR%+dZcB<Z@G#^jC*MDX3I>*S>$}nYLR|kXu3m3E1zWEJhKCUIk3!^fkyLp3Es*ll9'
    'I#q|z@PTCWQRJ7Y%ReDm_lMy-1={VbLu3V6<gIdgP2|L-v>OP2IQcz`RHao8y2+Z@&(owM)LL%OzRH62WFD9{2G~(*%Glf8XuwX7*Mf-MoBmqzO7Xvyzl`FY'
    'fde@p7E>^t`SIS}Gj%@*rl?Hb^(`GI@SJClpYYk50+M`^pubF=ya71z(1$a|FJ9@@FZ&&W7FW&53{ax0YEoM^qvtL4wwDFc{B7772lFqeWRyuhX_rvcWUoaN'
    'q36Ef*+_QN76aZ$9tDq_!c|z!%iPbosuapXv1>j9#_a*bC*=Yz0dk7IB}5z2p!TqP6mYb&D0369ZLfVfFsX-w>yq4iYQ^o2Od0G#*jQs_0tr+UB_~O#2kP{G'
    'Gql~#!F@|%etxciB6ZoUUH{yo8h1}u$tlb|gCRJ(9GtwBO&f#k(}~RdsQh44471Pk*M)j0V8H*PEyBLjDHuiubX7Beun&sGZJy~{Db#L$!QiD0Mc7qU0=>!a'
    '=}O-{vVCcX0}L!^BNeAX0#qc}ii{Fgu=@({l(rU4f!H`hs=C^IVoiLXB_)Wo;6I%YZ;Y)*68>zLHA^v0<jAN&u*D(58a`yScRy@OwuUl>wv5zPOAAl(71GY8'
    'QH8Ep9QqZP7m2f5Olnt0C58-a_Y~^Z0-q0&!`$=PYR~vqGyP%T7_(x8N14<*&ly}?fI2)1`%!o_UjMsR5K!q4Iz+N(|1hgS#>BtGRD+M%6<wJ%$L1hvE7Gr+'
    '<J6dbOlQA`DH=O}Q20uWtj;#O6roSFBIWF_6b8=Dzy<h;P28dZ$7e5<hve^RWH_E7QL5x1@OW72hB|{!i-is0gpt#|s+`U_bf0&4f35g}3jW881{`%OA)C~5'
    ')T6)dgH-w8nG!{(*$C0N|K9vqTcu#meloCewUk&H8Soc=Gjj4)am4Bs_CMjKz_eB~8gAS1Wm&j(Wh`q}Blsu!=r4A?dyZluRZ$8Eb|Q3AdX-OnjDQ@5)D^Xk'
    '7Er^(WII%udVGF378{jjX5|mB`0&f#L3QZ~Hisx8NsyXV&#=@D!@N_eV3hF(?*sF}jj<gPXE^WP&$z!HHy#O5bOj<x@52HQKn?A&?N^}T4IUBY_tP&-iLmCE'
    '%*at=dvQjWXrjD9)Yazv83V=CgDYvyzD>t@2YPGv34(_`_jT7oh4Lh@t<$+(cU{Ejv-U-ewBpU7M<ClIjw9?4AkqD8lxeVj_+(0x6|gh_lOKiUIWiOW4#J?q'
    't7CPc@GiNvD2UOfV|%)py43$bcLj?ynN_<xbiynx&+3xYV<X1t?Nif~S677m%8x_4XA;eIf7zxJ+&>?-HF9hqe7`0Xce~En{8jTQD(gJ4V=Mb^C&J)`i*kRG'
    'G^MjR9Esu1ag$|=t)|!uPlt;|7%*v>g-|iBm;m}-XCW>MIwc9Ml&*5=n35uR;5+GbZ6f#}4#(Znz}*g?6eoIjgKMP~IWD0#>=dBn90soipKwMwh)*@?QC7h_'
    'oSXr_nTc1Xx<{9in~p{ca2CDASf&X+j{z$&dz`U?LO3r-Wvws9SN}fW1|*z?@>cntcn1G}1;?=E{86fM=Kq0)st*8|IbskaZ6s~bOxV|$)E^B!@JVWQ)Rn!v'
    'bhM%SKmSHSz*0}#Cr(Wk+NuI3LM8a)UP;?8Q^;ue(fYqV4SEcW=qlpQ%*M8uE4uVBjBQgq^kcVly2Ibh(Gm5;z6`4w?`Qk4^}%&T(t^#OR0_XFKlm~&LD5CD'
    '4Ae3Qb$gA+6>Cul-0&1I$sef*SS}X`ucTH}jFaqMV@-(8o~E^&TbkB5{A$h>aJI$9m<3jSAtDTi8-*u;LJgj06DXHpd8fYrc+D#Qb_+0X0{d_=PX&!$V4Z0_'
    '5ZumPrra9f)WG;SR*tEKK9My7nm!+Tt5v^OF&4nxuuEvM=6txWgrlYnRIsSapVQB+OSZUj9N=I~9TR2>P3^`fj=>|Mc|wT5vUgCC1K>M3@1Mkxs=A2yfR!K0'
    'FBm=_CPeketZAb}m|mSUabrzh9M`BUfCt}Zd5FD7$jnfSI9IHkF0*PYYi7$qq&p>CEfmC*Tn>@;ph_|jo*$46z~Gj?funt@t`&okB3%LV1k2v1;s#{Pu8dX^'
    'K$9WM|3tDQXV>XaDnxPe`i&wbFV`MPMbIzS>adl>?z?Fd8;c<vwsP=+aklCAyr{`#HDC2F2Te@l#gm2ZJH8O}M|X=y_xbs|8z;p3bIGH^(bq<cIu4mr0-aHP'
    '`{cH2GWJ{>nBu6oo7uU33?dwLk^`W4e`IQM5zl~N3LEMe4=kQGjNP4E7h1iOaC&I0M*EmhOs%bGF<Y)X7GW^ZCWlDJQS+rmAjQ8zRHL`uFf(smz!sT>M@o16'
    'rwm_P_obUoF2t0+2LJsw{<me>4=2-ch}3^YI4(zkgB3X`Zr*;rKC1{3zyq?;&THOvvum<KD^n($d~c5t^G@qMYztmlX;KHAbC>IU_XsF|-lz`JlUd0$WI9uh'
    '2crt@`XQ`DP#H9{HLq{Vl1)x`9-GYyoO(`>5t|1I4~$j`j*Z?Xw%miYpWmzzaU~;Sdw4AT6G_<lf`@K$b@9oUy)?1>S`m`))T21*z*WccLp*nt@5AgHbNq_h'
    '>xD#y_CxtBM>=9fRI$tcc+fC^f{QORqK<)DrGgw@3OtWh`hXTSCsAR7@Z-a+qxHJpz{Setcj4+oJ>~xY>IyOYl($sG(?wTe<-`V{eN*J2;YA6LYMjxq011!h'
    'tM!rDbeLN9-{1r;DwGdctyXc)@9+Oe+-6AS3VbbxlRpcm8W(BXyb`D6<7&LpQ|HXGyCb%`cI!&oHtEp7)2$7Ng7(<ob#gx)QYEDdHH>^=F7+sbXOS*klq>p8'
    'wX5)pduguuup;q;FN3~5^0AdsMvs)3JQ6c_L;N>UUGn??v0*BHquGtQso53{6a9%@pVA^@@TrF2pvBP~^3*3(MUu9XR<p``ngH1!c(S;C2QqS9-5@$q&Z(Gu'
    'o?zeo+Gm>Q$L=QU1f;6K%RQC6=PH+1s)wQx8H`7O_!l}!M87dez}XWFU{9{(u4CIWNe8>z9Oc?#XHqt5aZvs^=`*^YuA4mgAW`rKcqD|%Wmb~hy`4)hH$f+3'
    '>W&(kvJp`wo5K>9$ndb<YCWUnT6h%4V9J0dj5qqU1iMSlR1)A(vZU7jSLstFfy7<r<jRr`XO5X?b3XeJ{0=(?KAS1)SD$F4Iy6Z>0O}~$woKe`+uu;LDxG&*'
    'aJ0WD*DzuTcjPI&R9sa%YQ1J_$F1>K8!6xr5zS(SHkF_ZbmM~SUq7nvV}$<{r!|AviA-S79|YNVX)Ko^?-@DYaRi+7&v`&r;88j3%jAE-5<M6qw69rgJ+Q69'
    'jTk@NTRe5JiTIJ>vTM>n3Jf~7#z4%K2|1BbD8ZOGC!<nmGyBdZB!-q;^#|9-BbrSbT1a+saBtx2UE!REXXjx0t_|#l9f33Wv&gaFWaVoRy5jfKyiZ6`Rq)u!'
    'awhAk97wXQBJueEzR~NY^?g>}@bFPZv`xLY$xtIOB~p}-1Lo!|G8-Qy#S(4WRD1447@TNww)2=(Gc>LccG-vh8F6&QX}q0@TPi5L%Sx55=<-Toozf>?$6wo;'
    '{x^diC_u{A(49gRnw%V`rJbS2llguS$?buixTZ>>D#W7JA{uE2u5r3ndIW?dzymDC+sDuDfx9y0&r6bViv*t>>yFKI@gc)5Pd$*II_WY5lwKuY()3<dx>7?&'
    'u@O4IzJ&d;(L6o)H~T{xPh#^*D_G|$A`^pBw!X*(=M%hKc~jo5aZX!>8J#AfwI6gHslke`#bvI~ALQZjk{wfdEoG96H++Vrq2AB9yoh&<Huy2l(jM<8ka}JC'
    'dpsBVZ@oj&Q>V*ndW~{*U0e~0E!Rt<IVk*=7cNHD0x4j$KkT_HyfbFQqb#;9|HzRiqsUMFN3Dq@EBq&&E}PjT@K6XNqrYePIHd)3sY*LzB%qa+j>z-yTA%35'
    'k$%gGXQGAy+ZIkLQ@00gN1ZuwMDBoreq6Ks_|`lY)?~6F#|nzEg|T*S)h2K+dYX=<aclU^mU$<NcEyJ`lh%YbZp8Yl?zt`M+Nqgn3CYjuoD(7xQKkuos`5H6'
    't6^AC4gc&AIbzR=9-Z2gKZfua-YsOWQ=m`~sgX}ER5dFPE|02O;XX1ng4jh+(ZBNpItIZ&Ocel(@3pJ^aP@2LjfG_X7}XiHJyklH7W&B`NkJjnBl}VgQML%;'
    'j;oPa=H_v~v@Oxv45A!NYe?~3qlBZ4ER5BZAD(-r`11M*EKkdyJ6aQUj=t2fValbUmlWbwlZn?)${Wu=h)W%*KGv@>bP-(~RAeBQtN2CtxOL3&1>VBhh&4b;'
    '6Li2Ac|aagPX$i9r!tDEGZvh4Awy4k!gE8YGfadE<wR)*TS`-xpFjmo+U^0}`gNk!*v(#pf~NRU+-jqSEIXFCqvks3+bbx={GH4bNa%G0j|$me%4$dm&GSR#'
    '$d2Ij-(dTpX2DyPDs;&xzlHfWj?%>A4;X4F*r<A85sYa}H7+}`%h8rZ#DaGW<${B_;0%UfIaP;!qykdO0o4*pxBXI{gjO+ZphTkk!a}X`9Z*5tz_zIS>3uU)'
    'ol1Tnbv1~3>5CjKz;I~g@|>cm7-o4oX1dcTLAJIWW6#61oX_~0%`ngFmKRCygW=kZa4F}v^3XdX=zZBSE@(^r(;{w?`;#}{-5kPr3Bb>Ro;VHcXG=qbx!y5u'
    'P$ol5H*>+0`G3)rn@LPj*paVD)@<+n3a8jMSyI09W8iavG~KL*nP_eEJs$1*b3&r~J;mQ^dFJ3asl-wytX6r_-`?kNguQVh!iX1(I36pP=C<B#(}a)^B?2$4'
    '#aH^*hMPfrAF8iaZ3g#>_sup`JftOiAUi`z!EJT=$0pa0;!V~6AEbU^9o*DF=4Y=_bwv*!W8m^|*arv_W1s;B={<p+cW+y71nBT^J2t^VjT&ub7&VWLVCC+O'
    '(e^lfz$U~~0$@ZG%BpZfRAlLP7QA>&>E(fDnwfE`%2C=smgQ1eMPNL5NAM~;`GGKyLrDB$ThGAXg?bE!*YY?TFJ7%Uj=ICC!=~6?l=>~uD{md~nXLcl`%1oN'
    'oh=2_gu82hOg*#bebBfDQh{eCMH0kC#qEPROz^L9%UvZF^Sn_i=;lGnDP9m{8kBP9MgRWZT)#4?eyS`TVRzkj&#Fapsns0YEe%A@?K8HVQyU5D;M>aWWlgLc'
    'ZW&{~OdUZ9R3Sx;COynic=DD`QFOJ>@b@Xw;Q8JgR{h&^@#@cSCo-5_90R_%sQz?0B%sHxd(nr40=Z8hP9Jy{T`!&jju44{C`vHzG-JOFVyAU1iLeQGBxVP}'
    'R)(BReWl1NWYLy=uJ>HwJ$A346R(d!&rUe8z*}%wWiu{`e&cHNL=IdueG<u~frfZeUf6oj=c%mThmq}UQU#$F=>ve@md*H<KKNc4zZ%i4NE-qWN)ZFYd(o@V'
    '^8yVyPnJU|OBwMQ(|d3!&{agmRg-OG_v}UMU!Z_gbF3~53esj|JfGa#fl8clOoD9{1aqsDy6ye+6AiiiM~zePMdiQ(VC!S0^mfor1&G#2l&vW?q-)mB8Ouoc'
    'dDb3+U8~<Ivtci?UHjb+rAhg2w62g*+jJ!~0>y8VU`TY+5@y-1tJekCTuAOy!%65rP=59+`dLUJwrKCr7Yw(ji@oNBV%@BE>%MDaT_3<geqHKG>Ync~nLO~%'
    'biBpbGq1~i_}Pi|CnuFaip(k?8m(q~<fsZ&NT!j6(iHG+PZR2#L5;DgX&v(Oe0Q(WS_!G>WFT1$rh}L;$EF0JN}>6kH*<F>F|&Ors-1+W9`B<V)Y)M6)2BL#'
    'ps7D2#Nf21%eU*72@%5L#Wbu*4I+N4b#A&yO+(}@I2LeX*6d0rABoq^-XC^wvHxrKgdvce0^uI}uo8b$RRbg1$F=3I?&QZU^Bu<>(0rs2<i#|uqFV4YgkbB4'
    'zN@BIt>g2^P@?;szLktra1+|gTitkpW$0M2SJdb^d?)+rElMt)G*65?d^x=&l`Q0MmbKUeG{@f-1n2@ve+A?}>aq;Dog#(Y#21`BG)0Mq(`3~XoiQX7qmp|T'
    'l+Q<Y`C#Nsp@d&G+5vGfx#bdLu#=S^zXH&l?#7PWU*nj}+8DqRt+=5odIDM|6m+dx+d!K!v&aNlvVG`x|1#ty<)4`?M;C8Z(5X==gtth$Xm6oU-D#-V<?W4r'
    'F#czW##u=aIa$$Bnrd9IrgL-7LYli)T_S$c(m!MIjfzHf@Zf*DNtx0mr~uU>{?LS}%5YoYC8Fk~3L`Xzto7+YM7wY>O>cbOUtkYh@JBWJR5AnZlflozmcsQ$'
    'gY@jhKA6aGshh#Ov=GPdY8i9WD4J*^WzhwOhi5l?or$@g)hrVrjJyGl@?0VW`!He84RM+9r$Qp*ovu&Uc!vwU&d}(<ra@Oc<wp>Zdt?Cp4!>PS2L`;Im89Gb'
    '#v0QFyiQ0xJ}ReqVFW1S!#0B=i_a!7>wMg|QI`Zwz-jwSIpSy8(6|WMw9Is+Pk%zsFh5tV15CLopN=X5=|h!>5QtZgH!3CydHR{@7!QH#OS(SBcH@LJovD(T'
    '4d!Yc*th1$v<j4u)*RqSs$<n*6<<vJ&a$(0#YX%Of&RfVk|0?-6-S(iE5-=M<Qb9nfXS}cIO%kw<_A^V8NOrWFvMk5OBOoqAC7NQ)0T`rnM%)zNV=*u6nDrI'
    '%w~D(;T+d9>MAc^C!x)TuBL_>QLPAO2}l99J3z(16*O0h0mxf+U074&j;Ket)dQe)darU;%^z^$Kz?LvfXH!JUoe(elhKi*C@`tAZ%zQaq}dKFG(9LCsh^R-'
    'e3Xgti83|lYR^i9MBVEo&tKh*fp&2{$S7-@)z#bsR`hY?{pAjeBuSV39L7ncKWLi=<c%==!&SYbS15k2vZMi?>UE8c4~@S8ehg(Wx93xvDLLVfW8$2>P8ywd'
    '(FQpkO5aIaL~t1yQ>IW|&0u=N@tWn%V8=;iJLfTF^%W?QmxbyHv$c&^SAMJznI%BYiPdRX0Q@%u$3leJtSUIg_D*u4oj&)!fL<7&pXS6h3{-TPTI4Xjb@d1O'
    'e~fDO#-%X6u(U|9O3o&o9#>Wi*u5qnon%btf=4LWKtqAhqw=ss1&IwlWRFJgduU#x29Q&QU8Fc*|GRU#Z^FQo(5}u`(~BF=lL_m%k2q=8wWTqL5?mvab(NU`'
    't^hj9j7M&mE0{f9GL@fJzaQ}fg~~LiumQ`r`EK!FLi+~P+R$tLkDV+QHA4|~P2}$w{NK?e4chqcU*MH92Z0I&LubWKQ7Z#c&sb%VEk>A4>f^8OXgM3>roQa%'
    '>f_R|`D$;B6_X*p@eo)&sik1)`a72o4&t2Tr%3(MFhe~W#uvw~CJ)3Nix0`5q$5Q&yz{l<W3qx$z(Lkg02%_K$rLH9#~&>GTi0KDx6CFQ5mHyj>#5Lq-fn1~'
    'W%Y{>HOgSO$RbpZmbq9bYpD01{9ndxBCxQZLwsSn)6;-$g|agLfd=}~ode7-U$aL+Hd%`Y@uP{~j}!qnU*07SxDgSY0|r*j9{Nq;_LUTa3qvG>@@kV@j2X(t'
    'v2Y~BW}!t=y05#Al%t1g1nL0|=8W)6<iM}pKFK$#J6SCeSiMV0%Gr#hA5S@)uk}~|q9ZF+kL!7R(f{Y|42eshHH;~w`b4KOwX)H|Y|nZY_EE6BO(wIN8)cnw'
    'Z8uCTZ<;<nnI+3KgHgNs4ytqqyEH(pY3OUiu#usJzwe9VPPdPL`7HAr4$6650`O|6Ca0|{24C83@Vr=SUes|6^c7E3CP45vh=;giV0^t^=!T6QPf+m`fy6r>'
    'YYYyb(1`gLjt{^*s~K*6ol|}K-}sNhJDD4=GR7dluDjK$WC^NGEq{xrN21c?agdkrC+<w_e-`jlR4a7s7siTH0H$ToA{H=DjzSyZbGt<e`~$R<x@i*9q^2W+'
    'BO$AD7;jm+R>3ewB1Zb#Pe-)yk7hsWOERw_s^uNn{yx+Rr`lC%B3&U7y+JgwzO(**Wa~7c8;AVAsr;AUR+87|+3;YdwHRHdgK;Z(9V#{sw!IjzET4`Zh39SU'
    'JPf<F(_VMX(SyQEwV&w`2Rjz{^galwxGfao3{3LFKM<B>r%t<BveXU3EYo=qrK)KJQi|=%&^+EWFH|s9qy=1({nH}|N8u`|S`N+N(ExK7e_49Ksx_Zc*G5w$'
    '9mIoW3tT&tUlLeh{rRZ`N#pL@D>&D7&(Nh0G{KAEQmTu&WibK`Rs~B#eXn&7Xvj>tR16JBeK0p$oCR!f`zQ?xDK$a7NK=(gWE)u0o~S#wU8U|4R2M3~?jReq'
    'G-)Se{1ZV?Q&^@7ORt=;Z!ql`reF&*iS^=UHUrk~B?ha^HS2$T^-OBAnArwy{80#?Fa80JOmp~@v|xse7;tY(E<R`d@2bFp{)5r|6CPJAaT|Rap^@O+tlG;I'
    '{6n4x!KU6spc@BKCHW4-P|zO1_Lf`w>4+G?@ScK|xH;1IOLsQH=`?UwPp5>VMr}g(!+-aTF0*<v+xg?AsP`6LwdV?%Oi{lPSjR8qd{Y1&P<0(S*re<dJ{ONO'
    '#a<qwy_v^~x*aT@7!2G9^+0nm9Nx#2L08T1(^(Xa)4B`&rR;`qeFQmmftZToRFGyUyy)xMuL`1-rfwXytf5*D&7<!O+^#~4Ng${%x5_+?4<I`F*+p*=4uEK7'
    'Zn@)}`q5p^h`S6ND-io{A<UW%Nag2kBh$*PYu$A+Bu?RXUpw(Sd7StTY*^p!u-om-fpRk_<UILf!Cje;ArgkoZg~j;>w~SLL?Jq>2OR|=Xzyri1p68Mj4CJ1'
    'K;6?ty3O36c(tl!*gxoZ*6N3c*04fbj}fgBqC0ka#ObWot_aq5{)+eQs;S=nazk#K5d+3Pc=gA)$hnT6$<$f4c^K}DxR7yJM+Y9Bd)?c10UlVy?cgOP6yH8O'
    'qD&n^R?F-5G&h)WTb;S+@YP>3h6&T1`bh*o!`S#|sF)*G!j5oPL#cIKleGE-TD-kNxP-T2(WJyV>o0#NRchUwad1eEW8vGzBa02DhyUnfx58X^b)>flRia0}'
    '8?(Loni>g#zV^jl$h~%#?A&|e#}{AG7#P`N_zF)UflvKfkpJ<9{3n<*3ZP5o{37-FW(sr;o4#(vy)j73Y;QbYdi$5R?OGyW=jl%L#~V0lc#ccYeMq;Xaok70'
    ')4(FGptw*SoxJp*a@|e5$&i&@OvNaA^EN@q*Xd1s^>-wXJGOiy7|1Z=Tf1`YtEkbV-`VjM$(sCfV^|GtCJ+3nF#Dza#mGiHf0H!b1gec?S5;}wr*1vF;T)rN'
    'v3hu`cCz_-`fX2FBIj_Q#-W$g4S3@lzQ^9|B8V7g6w&;Iy<?R7{$QsuZ?q~KKxTL7SE0t+Q#SDWsO@4(>yxO8T><S<ANa14<_~>+H5lGV__cM>l)q|P!Se*Y'
    'ejbgI1u)XPmfM>4=+}ldQjlhqQ7|)SR=ca9HdUC+>Q)5?WAoxeue?s+_NdTRL)4>IyNH0dT4g&ckiKRosHb@*<-bCT51^^WRE=s*y+(=7Cv(&$xdCwPoo5lK'
    'bgFG=x?PC&Yk?RU(eG5I#?{0uoosA>4JhYl#+>Q5_T=7-TeTb$L@UDm<&*pufQTec6!Q@9{+X&urOzzZ5F!xVj1?`hV-x%&Eq=R8y69wqQbc)z)0{rk5FRyS'
    ')h=5raJ+1obP>a#!QJgD94pl*x_2mWF6du*pL!Gl7p7}02}6on=A97m3kRLEJ8ArC1JBv+>Jf?MNSecP>;QT67!r1vYcvWcvQ-2m4LxjM{?BZh8GLt3LCH&d'
    '42z>^t+LRIA6~A|1_4P=GAk-ctj&}>w(n=`TKiW~0Y&?DTowM;2@n`$#dm*w_n-vTp&0JpJ9DrydrXp=gNVZkU#g!>-PTh-tc*$v{lDRkByziJkVB+wnMxGe'
    'Ny@u~q@4ZBJX_$&(=h|>e-$#5mS-(Ci&$1AR?9)XL+f_|Noio4i`r2oTX|6B=EF^gT%S$Pl~;Sb%Z~I?PjFgDt{hOUz#UN);8^lM7eg_Ah|87=c2pK6;0<Va'
    '2A^9{G7erDcK#^-iMhyR_KXyit8NmH9y}&<<Q?xO>~>Z1%N>1^a(1_>le&!ek|x4^4U9!F+%0~xu$`1rv+#>UT;0hJk7G$b!>K+_c-nq*f16>7i_{9Xvn&_)'
    'umjUxSTpfbJqXyUj2;=mRlbx8E7%7rZkLi_JlrI*o5JPy`<84Evh{d)y1prWwNniPW>i|=D7UsptKAa{V6bw#a~2=xF;h?`e!}d60EoJl({h~RUrrU6&H=c*'
    '-9x2EUo0B>w|AQ;KPn9gJTCC|632Zqdx1sk_Dr3!;BHxRr_YD|={Z~8e$sFu2q}u{7<aY(ZZQ_&6X3hBjS|s-eS#9{HW#53R=WDv_1vraR3)I}!Rt6d1IZLz'
    '97OaN_W{QwQvyD*HH>kPoKD+sZxxUKf$oIjBw{sIpB4f6*5^l-KIU$!z(clsgR?jg`6#wTOG}lVQ%>At^$Du^#tGRVKMEb{hc6;tZj`(s6mbtihs{Js=~*!5'
    'f6MR!2ud2Jcy|iB|GUI3p-b7Ujp=0Y>5QRmxdRGP$u?uXp&jk8S*Krok&d%4>CK@3K+=$#N(`_}e?oFIuhlHCCG6%em$$YoM=mBK6U2?BGl=<SG#*g*XS_Z8'
    'yUlkit!NF#oLjF@gy9@29KJFS`73G#jZI68r>XkMJ80R1UZh5dA)nh)uf0Lew#u^B^A#1LR|WVrhBI*)mAg`zTwxn~XDw2HDx=o*&k&iO8?-@uw94F-Bnzs)'
    ')`^Rhix`2SA8Y8e0U-nmXUX?J-EDyTFD`c1D1Zu#XVy4)B?#11g7A!xf8GbCQ%S<AzY~N4rKGUv4#iyg!8X!HS%}RQxcDOW*}BjpJg5f9$#`e(&gM+DL&{*q'
    'A1JmeM`aS6bNItHL&dYhP<{}n#DWgkFh-q~$PbY=M%HNz3W@AS`Jr;%a1S}!Id1GqIB%sRE<2yD*!rAR_F=L|YuG_AibKNIzY0O8hHOc-&>M0i+b76Mfp!sM'
    '%{Dr`vR&YJzoMK55vzbg1^2%BMl@f80!1sMPjU3UjczyjPyKqxzk|O|^`mn7f1aaTnCcyo4UJOJx<bC-vadXdp5L**svXP_!9%ZUL}khjl0YoRjJW#x+HXnZ'
    'W5h?i)N!yYEXa;hA95i1|HnU;FBr0xTu-^f*A}BRgY;}w)R_@eV+tP#f0gS!uK5-XZluMvkAsYu>*{?k`sLiXG2ie2Z|NT}ozid`(fw3Ox<pQfjQ-?=bU;vS'
    'Nga!~xIk>1-5nYvOufmx-(Lzu`1^I_0;5GfojX#^GI~=#vUMyH=!k;JU;EaX;wp=kafif2TgXn<!yyN)oM0jBOMwY4&aPJNqOZRyS*3iVFw``aWwS?$+7Smx'
    '3^}wft$Vaeg#QKwz$S#v27fM_I-Fkqi4bZ=;ut+G)3JD$@bf5TX7GxnBHwUh3~5>N>+lNvawz>Ni(A}u%65P|hu05qFHFJA%2;CaOgiln{tWgp5A8~W8H%tH'
    'XgVrWHKh1HD(_D4n3MjzvA40>dOy++UY)2jd@qo)xnm8yTsr~CK4%J)CH8kb3!f%$#1yZhzsTWy7qe|AtO(L|o@S(7OYt-~5-jzXe9{#3f)<p17nPOTRcBDb'
    ';FRn1&JtmjN7B{t=iC4RXq%@<`iesP6pHasute^eXmgC}9)Fb`RSDwnbhu*Gjf%?Vg;Qmj84i$FTe!`8Eln`gWOfg_sG7S`sW*1;?3{P}NcZ9`z=-qwhOGw@'
    'dqUq~^fP#M0~866?AEn-wcwgX(N75El);4RAEb|dz)AvXfI?lMl-B{O%nHio&xF%=!YZFVvyQfu?ijD&uS7Rv5<>NloTxiodqwbg>z3*l&@+&bs)r*wdlvU#'
    'xMZD546wBH&kJOu>vx6IP3@um$PcK{`4Z~<fo+X0pzdp-b@BQKtqjErC>9HZ8hBL#$9vWv{0PeXmK;XabBi5!?05bP2NobZ9zvA)CLB+mMBLnsXL~IL%DeH}'
    'rs;v!{M&~vRk}=S!id6k#94^>9F`wSW!w}5wtb({YUJNOvI~JQ7s)gj&Ush5;2-_Y?xrj@)xi@GaSZ=^JAyZ<o3$wuC%SR*EIJ=bDI}~avP`7Q!><^ol)^bJ'
    'sA*yGkP0cDs9bUnr1ZAcGOMpzQfls$Xh0K&?M>V9g%;&ZMe&u)`6Xl#nQ3<Usj!WaF&Y`f#PPhhTG!ns!eU?;8~$MI4>EAPGuO`SWm#F!E}DEuzofQ;YD#aV'
    'fFl-+xsKemm8j%o9qDx_BG9C+NXREdr#k+r)whbj3_V1kq`y_mNh$w_8Q`ov;5WX9uz%w=?Xy{Ww26_-ly5l;HzskhVLNDEvD7%DqEy$pl^6urYX7x4AKnIY'
    '4-E<9x7n4v|EJ-z|5Czy9{0LkcC(Z+ot_T8an<~QqJ*}eU8j~r!*gzGTc9kqB;KdDjm?_5p_>EoqS{Q{5E^r69f#V4dBIP>i;1C&x-`#}@m!V!%#zRU_D#z5'
    '_yfimbMA>Dsa%5b&>k(q(+Y7C0}o3V%y<nDr?yK9xfC$_yX(7I@~RWg0Pin5TrQ2?ib91Jtws3lKTjq%eN(^DL*0CVm*_(1-r4riVv=`}5d(QjLGS%~UQf_3'
    'Y;fTONTbd#w>Ua#7(l_OPxuus!Kr|y2u;`QhQBf^-(xCt^MVS2Wfe4y9l7W_^iK0J)nKX2?)C_8leTCF0sRn;ezq|q5Nk*aR-u_+9g<D?8=sH7`)C5#0Xu9&'
    '$=|`}X#K2RiAdI@by34XP=y1jz%<2Z-5x+>>~?);^^Oe{!O>+c2VW)`973vn-Sg<S*EJLj2L`@e3)F4t+6vlz?4?O#c2CL6k6h?jhe`A=(noW3B9<E;;%qGW'
    '2)r`CCQOE(qaCh&9?zvA1<YhX2ShiV>JjF6OiN+j568v~o3L>pJ?#={W`o4-EH49l_9&dNm%SvVkcP)H8Sx{4p3DHzi?jzI3H2KF=<J>iG{%Z;5%PP$cnzGm'
    'cMZpN9v|o0>CEBd-4S5$lt)P!!>$T4G#%NghX`4owaA^vU$NWAO~jb?M*@)&Qk0$fL_*0HzJirf#iq#DKHOcIgXh^c4|c^OFhV31a*~Qs0!P-_Wz+0q0?iUW'
    'TKE1SAuOy)5ZV>z_EQvQ|L;5!ZdpmYxvBG}VcJd;Nfr=2bH-J~3f3gHMH=9<;&Z{7s_vO=L)s0*CoBkwPC+$WQ$t8!0X3JQTZLS>k-&z|{=h3?pcDd;I+7w^'
    'Wb9RI<1z=>(%z|QD1T2ATdzKgfM}?wpm7vvAh))6PKQM(0+YcCSb2u55?SSq{#Hy*GA-l=rTKJJ!t=>jtYXezTfLc2STRF0)qVBNL^K0TeTZ;H&oFZbm)t;{'
    'QAMnO;*ougv)~Y`&JkHdH`}mUlzilJ%K3WPDQ<qcGNVKb8<HlXXL1=CA$_E;ZfB{wp5v_mR^$){3^*_lPklKDCOkcEQUNW?raimq+z*PU=KZ&jF>1gF4Vls5'
    'a`nL$H;W<Na8?Ze(8*oZyht)@?*w_i>|)G=GA{R)C0<WRWPcDk#%Y-`68xlMdaxxP%8eq!jrDs;N?J?v66}#km3TQp6ZF3<d0LT?4!i)6GpGXUf3)hP*&H=Y'
    'U;jQ>iFxey!S%V&eOs&@kV&;9X!^SVmYwkKDe<x1c7s{-8M&H6x;xl3A0tt{gukH(h1u|X3m}DPZ%ACPWbwy`CS)u&dxu87Z7b17gXW^{tN^9@;Ju$mNkJs*'
    'LC7%;Z5)6qZ=wFSrC9&{e>q1Q0~po}C{KddAP&>d>#<F1Xs#(=`#fDa$5?|uOj8>HM5M`2^r{>BHXEhvC%z(q#0hymGBysQK)EYs>h?7Nv0j=@`p!_xP8_oq'
    'yogaC)elxz#D89whuVti(j<4<%LvKM#Q_l-5YgpejUPbh3%UG$2$dJUOULC0aKrEeM==l4uKo+&h(;dfO;Wa#G-y^d<lv+7Q$EZ>vtwAMkJe>#G<OohWb2Jw'
    'Do51zP+p?~Smb=QB17$P6=zTc+0`4rCWhha!W{bE36Fi*WYUtR)bR&uc+0o+DA1B<pP{eosB&3zOF=dZ%Ns#048EL{%!YdHL&@iFrvy$+VBQ#>>yB52YC)*A'
    'wL@D1r958tquPbvb8Kzdi&&&+1K(I#-qRTPg%@uX@{oZrr~3HPQMWc_*t=s_CL-4I)29_fdEaHH0&z1E%{0VUOV=hf#)6~^ze+O(9_KlM7mfJ9t<4TkQ(r4j'
    'H<n8vSi-8~oJqSpO%xQud3UgEsE-2n**{KQVNs#+Z~h61TcpUZ?BsNqV2XP^x1zmk2qSEn3R9CRj&b<RJAEe!F_Dd6Tu|{MqgyJ`5qm%HbL0{_E4#+lT6v>W'
    'Q02&wcx+w8(eOf2HNR<)>KUlC91iY~<mCk?SzHKkX~R|5nPx*jBp3+rz;GW3J1h%e<M#k+gZ;k+1H-~`gzqOXOdtN4t4xl`Jx}bM&)49Klf+(NDx7{6t@_sG'
    'qIHL*TPBJi6!Ry@F3ntpG5dsVuhmH;4O99HptLIoq^ngp?RAz0tBF4_F5eGOeKk#!{Kzx@w{g{(X&b_>?uKSU-EYMpIs<(%7bNqnXEydJfnVm8osca4!PZ%_'
    'c>}<1pUam)lUSPWuA6R6cu)f&(LNk_1N|_8r$3^Ii2ITBN#p#lK-2&TQpS!VNLtL3u!f;erac~8Fu^$b@YJ+}x<5thg5&zPOJU|vB9G<wd=GiAC4ArbKq)F`'
    'ZP#)7JpI3Zmr>Wo-+5;YCQO|GQAlFsMk}?8bN)CJJBOaOu7D*5uP=26x1m?xbWh;z*S?lrI|wG_57J$NleMS~re9H#{dT%Qi4w>ddp)@A{5Z!&PYb}89pC)%'
    'E?I_#RF_-EEuV#MGP1ZKWfM#}s4odQHE3ozQA86fHC`5dmFL1zV`opfk)d7dAam3#mQ3PCsUz58)H`<;)JwZzIZU#H+E||mq(t%s9Z_K(i;Z9B3Lg_1@N0be'
    '6Xt%zS|{n&BF(7f2VtLW1Qkc=XR&>!aFH6t+C{qmYlsCaaSSO?{!9NATR3aL%8QZ#!~Q#ioLKz$EO+<=ukkf0r;{Yr_E@F4MS&b*j(?0@Q`<=-GH%Tu0rxM+'
    'PNv#i_5Pod#m82rTFix?)t$lq7y1ML$xRmIXl2ib;n`T<ka+gq!{wTm!(?;WAzz8v6aVv(MMDv>-<p7+Cx=c-%x2kQWJg?{*Mb*7zCM`UT*Ma?$(Qwfh_gj2'
    '(z<k88b5eJsh8UH=AyJsjR};pU0%_a4BFjQIskR_`%z6cyNQ7>nIh5m_E`Mj5^DtRIxl^AlioTt9?;)g5!d~y8Z9TwQEp82DD$<(llAuFDUFNRT0g0gQ*UQD'
    '%j%kOM1TB$YbSvN_H)DIHcC)`#Ig0vlC`gOxhkvNoXe7UDs}58b09Y%O3AgTl-mQ=obps^JPw4aDKN&w8ES@QqiEfu8?}Ha_?c>#<TX)k@GE(MwTtiLBOwed'
    '@TfKxMzo%th#M-Sll0zs1auAJWZ&*{f~4+KEz)^yp<&ROIn%Kca(qdjCb5R!;zuU7m0N^%24+czm!~mxmtY0`BNo!w|I!-=dAj;%A{fNH^!969k;JZg`nuR7'
    'Ak8hM%ox#~Xa4v`;0aN}g&5lX_LWOsLY*ZhVRIoq>zY!UPAs^zWalRs{&eZdJZu_=a2!3I_N9x@a>%X1Ju{K@1rjj{=B-HS0w#oN^>*T_H;;MD^*jaY3<x^A'
    'cn63kIWQCHyp&(S2(ZvNX>}W5FeIWljlvI-lm~^j+!*_T3&O~ViuCfL6^{gxa<L|;3FBOr-=?J*{%+;4op((v1<x|2Z;1-3<%D_nk85*)b;<F^GMHX+K3W1P'
    'RdDm2Dzyq+mX=gAuE_$9;&s$S8T<_6mU2UF4ZxPJlzlu|#!Ay*xw+BPF=-K0m}Wg-=3#C2s?Chp<(x`JR^!DVE@~eL10EkpWQJk+WlDZW?o$v`#U5fiFxZwh'
    'S?KZi_sY65t!k!+x@{57V%aNos!yz5NGswJJxfzV3R@y3hzs-v;N$}F-eIip8#qS6A1HI<-fy40qq0C@H7}t2S@KBB75PcvDd**{!?Q>yzO9dU0+n?%CMP;V'
    ')8h1qf3bKj3%S)cj}rTxO6_6Qmy-xuq<87YV3tK6KyfYpz)Tk?2oyC#Nq=-R8fzVUd%ZZgR6be!EndsG;U<T01dJ@LhbXeJ!*?>}Or?wdPx2s2|F7RZ$TrR3'
    'z)w}aI#B_2_0K{fyGP0YSefROgXoPrVXqWrWTZM#1hho!vU969e{965y)J&=dEZH)oE~EmA4N?S)j%kZv5XT~uT}J27{b`!Z4l~52Jl($(Pn+cDH*iRn2^`!'
    '+1I1SyhFmxYMF?!r{hWjA7_+Hh)EfxUi3f%NGK#qLXt`sC679HCd(l~og}kzRi4M1HRr-<SSh_Ka0~#g#<E-Ssl8<OOxo*=_Cz4_kZnBBEuDwiu=|#;D<=|y'
    '1Sub^iAWF9N+M2s#fZ_uB%e5t*#MgfdLkqUV$}Uu_o+UHAUUu=1n8ajt*Sooqp=D$a-1c59ue<W{2fdWJKyje!G&&HWQa`$`Q?OVE^?zg#b`8>1MgZ--b&(g'
    'rHCJuVbta(i+atUuwG3$^x#+I8qfStV)!5Fr10Cd^k@JxvS;&2k=teiK51ItGBDNC-ZPsf;n(W6RnlI&=9)CI9IT-X%^2B&1Y+dh+3xjwM$0!1Ly-(Dq@_JZ'
    'Yk4V{BOn};MT);Cn5DmDl#|YJ^rX}&hnxKg5YBF$aQ1xH!WQ7$hgSxSrbwd&3eAl6p~FxQ5=%_HY#jBAC>sbVWbot6<=rKJ#%|##-NT`rLyhyk@xkw|TQ}0K'
    '$gX)8tz$}W5ZA?{Uuu9P5D7a489nhm^Wlpu%ON(3KqHr#4Hk@me@Ol<_qi{w?~!862`hAOI0-Jn&s8OLgQr>znQ|etkhjx*r47~Gqr*GK)D63-R@Zy++msiQ'
    'Y)5lR>>>5-CZUV-5l1Inop8~^v|`SWFR=wSfZ2+T)>oW~>+Jtn!n@R)k7Y^Bsg=a&e+kN9Ls1K$gdj^+QP@3VI{NZbC_5J`9A~$4#oB%#Zrp)5(O|d$Jsm~a'
    'Jy6O3AIUq`k0Y=J&7Zeauak1knZ2Eckx@YLWl;lNzJfMKe)fJ@Le-Pw%j5RG-|*?Ij5drrAQYD;M<@;Q1w=E=sr?BF?eoYKH^rL`F~YOgm7l*0TjJ>)2==4Y'
    'Xh@4Z0tIf75~BS_um(R2%N160zG+yL(=L#vngENSBzO+dJMl<E^iL~i!k_=v>jlZ~%SDUoS12KRib!7J5MBcRk?Pjg*pvAIoJ1okfI>xjNAK|=jRoZ`Qb&0U'
    'M4Txz*72t00}NiO0TS%b!&Rq2Fc3%cAN*e7=iKJ3P{|Qe-z(fkzHr1LZqW_tPpz%Jr1mtmRGTY((J;h;pmfQe4fG60^1qz0$vCe>1F$hZ95cF^l&CbfIBJhY'
    'X!#LZ4mT9za=C@N6y5uPd=u1s{K&VP&qaxY^falx<Ak=m2LQrj)}tPV&iYerwKHl8HGhCaXjMP*z+FUi`mnxqWCvWn$9by9qXaq7m-2iGs#>iA8R$=8DeDRq'
    'G3Wv1cbDm0_&Htikr+?-^z^0UzDE=u!G`_Wks6>;4L~Cg<3V6z$#oZ_#ZyxrZ(ErJ$u@jvK~6<Ms-E?9$xEOX11}h&>O<x8#AseV|FotM6<I6uR(`?SdTsLM'
    'D<VNl?{FGV3ad&^H|_%V?k8GBtC^3aMBt`~9J+_N$UIh7U>R(?c>~Cg$8_y5Xe+Q%Bj<fsep~y3+sz`myuq;NeNI@$KsrX|A>285ibmAKrAzixfMmA+_k$qW'
    'CBWA6bz_!BU*TGeqq}e67hZVj=+0NHc_F}_GM@mxaoTv=gJNkN*sJ{L9EEQ1JwH-6F2fd@t-p6o>Uq=g+1+6e>Vxy<$DMT4NSsIRG}ULyk}%jec*!y@!Eh!i'
    '3Rkm@c?bYJ%O@`1b8Q?x$>lFtaj>?rm?V`9yab$rjWqb8JEOj{@b4-Jp5IT*d!+hXymK99f(Z3IlR%@{a?0S?c*v*VdQRCy+8(qp#E1$k{t|*`1Ys|!7Kdj8'
    'yr}}{ITL6*s_INJp;^{ZH5~JN(^p(l_9FT<evyN%Qrq0F0w~<ERMDVM6{PginbFiv@6{kJZ|^~|I8YVkXHR^^sL0dGiRS8D(M7~)kHqS-n&io)Sq<<}z_q0L'
    '0!N|1(c!Hx1qyZBIJ16Z=!!Bu%-1;97)FccR~zg_P6Jmj?~5jR1}AV_Y|+g!8$-QLeDKsVlohQML-snPC7-5@c7Qs;Mz+7;rX^CiWk~<SqSf&bL+Db)dUrON'
    '<h|N`J1KArzG^x;T4%%C3H&<hPXG;O$ZQ2mHr9J;06e5Qmm7a%nGJR_K{%SYDs=;Lr1)^sVz_$(?5Yt4V4fIk!Baf{i)3oOZHN2!z+Ao4kuOWPXl;#e%@q)='
    'EIJg)wJ)X>+B&Lcn|OsLHam*;r3>6E`i7vx0hA-n#=&(^#(FjWor$?+R2Kn;)>Up&O+P)~z0p9FB8K)MQ~_ckvqj!50}}YAe?|*YNj&R=OIu`N#1pr(Y1JI='
    'Vt^XN(+x6))bL^AAVxqUO)@j3oc^Hqvuq``UkhPwQ~|H>Bt8aw9q)4zq3Ii?=;Am3TuU9Wt*_|ES>$z+*t)5>{P-aG>O?J`0n?pr3X5*FtIh_I30T5+YOEZn'
    'v#1YsAdSNhl)qj5<B;&k{3{eu50?mpsTX(#)OE(q-D$Kz9N%kImih&HtwwQtLv~d+VjxwEX8u^oDP=O8vT^u!Q@J#UQ6E)#`$0rJlN-^j7{(E)lh>-as2neY'
    'zrzV?V8)1=RF#R`xbI5lR)`%GJOi$FhGHTv)o8&Wo>8laEEB`wX`UjD#I0+mj*?<#ig3%<*OK3er?$3HU7#5f!YzJz?NviCQoVSR%V^@RHhkI{pV<K)k>r=s'
    'zEnVU#Lh^ZCwd2pdT>%DPL%G=%{kQ=tKGImGh}R~eV;v0m*jC}1KF9`VpBn#rmg~8xd7f<P^MQu+F{>hi|5!e>5@7R^9-l*Qyqqc`!t%qw_xQsb6RvHiCsl4'
    '422*sRr(nCk4RVL*Kn#eU!WvH#AE^)@pt{RcH7pK>fSV`1abUGhhA6-!snj4r)B@>I$268v~LjyJ?elJ+4O1D<ggc2O^4-V0$)*59W(L3&Kpfpg{B0$MZ&s|'
    '7s(53HNsskJE_$RoY@9IqWi)8jHW;b)x+UHr<I5ly-GkwNjQ^Sp&eSZ9E{#)0~3@6Eb%7SzpcFMoc!w|>0e#tkoV1<U7=_ynaF#@BARkws(ul>Qexm<kz^^-'
    '`Vce|3sFS{!H|B`Z5bHcYiW;hHq;VN-s9nm2Y$BcSF=0o>6Z?@Fn~DZz^e!|$%y_DSs8mJ_f2}^=uS>@Hn9`R)E@`H`FLHt#hG41CMjCM?nXiDxG2tuIS&z^'
    'F`OU1i)!Z(Tk(cq{Rdt)de9{=1nl<Q;%MOg^#@vl<o*coV;8SX{y$*c_=?Jr>UK5<#dwwwB}-3Cz5Qm_6{Y*FpedkOR<ogmPZCG%6B(ro{cCc^eAb4{drS#7'
    '*}`PxkN)c3jL%HAd6+BF(>KhRtZJj9lCcIRR`6ozn>5GDe1OPl7<H@egTCYuAT)c-x`jVr1J~c?L>0?D59CU;*n)>`yY3IAr`|ha-GbKO8utm#)}%sj4e%W('
    'R08kTw7Nu%w*k%nAL|1(q&2S>sol!$*Jzggtr(MVE-~bl5TOS%ejC<3l$Dmpg|C-IEv==|a6QS=UmueTBKSmXc5ivhZcc8`t*>V0Fsr5Ff@zyO=Mv9RZ}Cxa'
    '2>Y<<Il-jv#)spUjXo}T_uV}9d8g`t6{yya<W0Hq#_`^X<Y;uNUEbLPh3qrr1gb2eDmHkDvzYFdm<q$@6?f;~Inx}4d22s(fL=}ST^dt-cAb#o<OLw)u4~SW'
    '`N+}$2|~T_WHB^rrHimM$0hiNSa8Qex}mt*f)egCcmajbz**!Cfej)Z)4bGh4m$zKG%Mz5^Z(Xl`a#dVhQ9p0J*>jy!%9+Q7xoU#D1W_O)Kr`ggAO$r+rz!5'
    'gBgt)H#h`g5FF#Ei^1Tf^l9}vh6M_i-+c0Rfm<C>tZ;2K|C;=vZrhYy%~&K21!V9QZmf#sZJ%@njYTydm-%&iaB5~5xpWh<-)Sb}rII9J|JRK}^j?vt3|{^A'
    '`>{v?my2Zs<+zQTn@;UXyI}o-RpC~}4p%OSrX7q0NZa^fFP{rtOL&iD>;I2$5O`SPc_-8%*#-@sJWd`eZktX#36=fuJIpY&FO*QsyIkuHaNxiUY{JB_a5e~m'
    'D-v4A9=YPm4@J=aEkwoY;6i9RqE<07ylgPtd02;%k{(9eN5lu{#rs~C;o4mPQ!PQmP82cWY7O9gyu=xnr)^e7WG8v4))RBMKv_Co%z?tHUJ&(;dQWEw-kVq6'
    '_`|#=dJeR1o(8EbAj7==%>Y_mcst>KqP8k?3of?cFi0oKd>7z>bd}v$Xk6GCef_kimua)2%@c5!)|?nwh4sx-X16_-+KBBY(2V}?qxvoAvQf;1tK<1biTr}n'
    '=T&-CZQY>xl;2^(yTk%XK17cI?XIxyQ4<<vEvDcBHnd{`^?1dG&3+~|V?L$kZGP;OB(UXCrXgFFs?lvsT%_#vz(P;5@Ehha8}0kw3|5ftI3g7Y-AU8Zb{+-A'
    'YJ)gD2*De|T*jpY#68cA%m?u)#ZcqJ#AeFoDWmQB@sC1D6+EW8eo*0VWnm`6e@A2iA+`QlVXB^Tz}d)gUrMkQiab4kRwKPFD!C-?-;^8~^2&mIU#OmIolxLj'
    '+DA-de!kn!{SS-~zHoH9N?w)uNe>PhB3M9{9Q#AmJZ!t&OUZc51_{gr*~4t7*!)Djh<`xfd*L^4iOC2RG44vt^m8g+hj({YT>b8>7PL96j4jEv5to7!7tAaB'
    'ncRbUPZCj>U2{w#i56D%q)9FEG9whq%XZOaRhS5eZK%eWH5qBblxT4QRd7FGP|ON}KQL=^I<*Q3TRhs$u;)keb<>=Re#|fx)5c%$`R>i`-Ow}uPElpVeq>e#'
    'GETQv34`%?H!uITBEP#bN$z;&`=Y4%aN?BTjq~ulL3Y{CA+|8MFh$F)jQ{d%^s5XoMA7ab(P}nyQ0?8Wb*K6^$&8xh`YGp-4dY2ou3?J1ybzfE^}3OgO>dBU'
    '`VVzJRZ$%NZfhDO<4VIZm$v9((ucn!&uZDY)u`2-L4V|;!oTj*q2A@cHXZHsk=x<RecaQV%Ul$`3Kn|;o&rq-*^ccn{)162m*?;ymbny0%5i#XWoF>|7<k)2'
    'b6aMjh350;q>3TlQ^LI3u(y<MUzs$09KKLlQ;77<y;iP7Y}W>!aD1Nd?HHr3(pUI>C|wP$4qQu}w(>^YZ`*oW$*zH!7dS5HbEhF4F7wod<7l@OAoMt=gwX68'
    '&roW=MrVv#xYA%)%|_XU`{vypKU=WqQo$kDck@Y}UZi)>Fs^Rj-X=6Rvu{cn)9h%54F4XRQVymKNa!EGFUI(Dr>DQQ*_nWy7r=G|Rf)~3kpii1n0J7(h@Mc5'
    'pw*R!yWTHN?Jpzq*v~g;25pK982l5v5;qvePm3}XODFyg0hvFuYGzKhDBMVfhNi=<ipMk2lH8^76jPqxN%x*-^XInqr9rwzVcQR2^(n>%-H1>sh8AWb$hXTG'
    'r3v;l&Q03<vVD1+Z_Wfq0ktwdZ3v*BKI&H!P7F=AVdFWZ60PiX*1xK;C6On{z+J?8B(KBtreqvJBo~*2Wma-_6cU~;Kh7LP#Yh0fUMfSo$TAq*M<u_mga<<q'
    '4Yg&IGgP@U+g(dKk09v){QpO$6ThpuI7T(@_k*4pmUdiy0P$z{{n3>-5!A@Z^V+*Bf>kJ32@(bnkSdkd>cWSM)AQu~;RYl`<F8;_9yn<p<^O2M?bnfKO+Q`{'
    '0sNl0ox%~6$`X%PrhF}=%@BUu+JVME^wy%(HX74DUU3t?N?CHM?#*#qwd~)LhuNNSB&Y;33ZOMG1dzQVk%;>>+rbv|Eh2($j?}fobo(05Rs3U;_=LmDyaJkK'
    '$;uUJ9|Q9+{7!V~b?&&fNVpFNrX0RIYihtcB}{LeMgeA%WFBsg^Iv}G8~j-dbst`=@KG9ZK|+hM;pk{npO=h&IW2rra+MsqM@~L-Lms*d!5V#_@m#oaGu@E!'
    ';lsw>mo-#*FgU^ZQOgbEA7~d*(!bUNa4G5Mh?9=fAz5H?m|Oi5?pu8l3+ty))@XvRqY6H%6j`Q|HczV+2c+!;x3*Bwi<ZAiGBU*GqMe#Qe+vx98$-THQCkGV'
    '>IbK~ry8P4G=1!95{+8dcG;&4kJPe-L1u`uRPiV+=pX=i0#DkQf(q9m4@irYNcj+~UUE$Hyk5~zXj9QLTR`NzcTB=}AZte6?k}?Xem$@uviB0;i*@tALF+wY'
    'okd-(f<_UYixLLsQ{^acYP_N1kO|KQi5Vk;76fc<nTZsqn&3N7m3+PAYKgD4<UKMFm3lFev{Q16&#~wqB5sHX&`TGDV;Iym#AgeOkuA*!&*)k^EhK;8W!1y6'
    'NpC;AR7A*vZ`4Yo!62zXQU&dj<P;N3Z-7lhEA&J-irw0<H6Xh-c1~(m7AbF4osS_%`#G?e3rg{~Y}9%(1eh^@<uwG5ucedKs$59;7!HA4FBaP<6wqQuVErR^'
    '-BA2fR~2pVSUPif!(xORMs-h^Z;h3BH_L|isFj}0ZEay;QhgB6793NB&2wd3=3b~Zi@NHX#e;tS<(7#YNGb7~+oxq}v=_5bx+q<<Y45e|djHn^N>72OBAdv^'
    'u__++f7xU2-GEdCTNb5mmaEyBa!ddaybn=tB_^)Qxxb<_Hh)0yFWEs@?eI%tJ!FQ^@T&wXj%M_VuwbEHRgVASW%-X<jxPo-IpsWyRp3k}y^OQvvNqVU${rm&'
    '62ZmMHt+?LO4BfhqEsB_dK;Ul(Q6io&DvMTLNi)q1Dv`v#|~)s&hD%coKy0=#_)fyT+Krqi8S>ImJ8b=CYOn`WWG_PKcH{JC@`Dy?5E~f<f-mJfe>mx;|n6f'
    'Jf)j_tOeL*u~a3*n6Ox~Fn<w^u`1gp6CELHa~urTN2QW9SZMS<%j>JQ&u*njOE@4D2o(IfGcY+qALC?NLXA~{H2@y5@UO0@p&}=^mu4|JK~XbOUh__ywH}O>'
    'U*&bElf07};|--EHMhF%&xB<e5)nnf>xgtbAgr4u>t7lt0I^gm#!T&OZA*bK1C!HmCqN55U+(b4n60B`LSh1k-&~L*qH-Kl01frmO+VC<xI%o1hP)$OEOK^Q'
    'Lc{h7IkRkKc2?-AB6X$V$LqufdaUK$x;%F1v$Y@iVJAm%$xChCam9P-&sDiFjAIH6aE!O>*#vw#<C>3i$U0MSb^tlF+cf;1F}ebC5>rgRC;k8=g;G&Jc`$MX'
    'WMz&q87RK@$#0Q@YkqU4c5&(8=7Su;$5(6AO=4V{$50bPgdfb2X%5aH@rnr#1%=(m0|Mb7nN4Cmz-ap#6CK!FneGI$iFf~VTNGPJ(!bXgOGv^D`!w5#JU9*='
    '&@_mO*S{OXy+$Wt_Ia^2mRhezU1vY^v1Q36+Dz9+VY2P~3bwME??NUx`RazBRF4K?d}0Mw9SIJ;J<rvr9Ah}x5aB@$<;2Q4a}sbDZk;Z+!-ioxRoY4|GMDqD'
    'iW;-OHgM~YGBL6Qi@@d0Diw3l`sh@*3Sc0BwkeOhPNO*eIgiU=vJPC3-J#eAaHXjT(cfG0cu(3SxRS%-%Zz%H;Wx+oDgLV0)YW=9r$!K=K%H8uNgmFB-Z`}|'
    'E1|l5ctgPAALIQgHq!&(r8jh{7DcX0LA>6a8qy(kYK*Xk^lV}_nTCHQBc{xOSfpi^Oi7v~DTe;ZV3c|-CHfN4PH(OayDYT|XPYRVdF)AV*npiL(+46B<vcR_'
    'J26iho@Ybf=U1@kFQTfzt=MC}lqF~36LN~8z6FFvCT`h6GN$+j@<1$ooA&$*5TfWvFb^F^ql%EwQswV6pz?0urw;^z9D<O|SmG<=%DWr3mC@6sBW<(TodL+;'
    'M%-o|^fIYWpU$)-acV*1)koNGsXN&T^rlwaj!Du6dW`eUQTS37@J+|j0p;14BIM2?0_ef(d7F{zlIZJmJ9s7_0xUsa>w9-|<)ti+z(V*;;^MGQfBnM5nrN#('
    '=)89Mt6Cc=IV%S)ynpstmH9V^*wV6aw{>jYRl_PO9VnbzRb{1N26sy~Dr&UKRZd*ZdIvtS!AERnu?peKyi&aAA$nt_ohaRCneQr9d??^|+o>XnTJy70LeUHG'
    'P-jVU{9qrpHDm@;!Lzi1qpVmg-Kkv}w+j$&s+fKa7krI~AS*|-Y!zbTI;qo&u!&gGBuOIb!duxmS@}u&^KhQD0cSCcRBt-!*}X;2?)%FPKyMhPDtXw+e2>@h'
    '#nGMe(veoB2}ixX>rTbn47P7h*VECa(DOx<V1ua4@gjB&&r39lx_Q~}RA%<3QWaD~isU>M`O5DQWFT;yx<ff&#a2D1&7*^rvSF$CWFKr?V{mc?P<-zL8I}if'
    '_(Q$1q4<z1D~%g7tApV~qbCe@(0Bu+`IsF|iQyQ4gos!d5vE3S1o7W5`p7$L%HEi!jAGyx_?ZtU^$EU7G4UdWai5qt@eS~@k~}L!AdkVnc(XQ@L8~xblOJt*'
    'f_`PKpW(29!1!`cf$4`Yc!n4z#=9ZoR=I^P7qUYx<gw1vUDm{Lq39mJbDzWFRE(;q`flvsX820LG8D)VrFJYYFZ&`1V9sGrY%s_G%Pzowqm}XMq7Hb4kZD&N'
    'K!?MH@K|@fRjjlJT7+R2CslIsJZe&j2pNetdouoEUm}Iy7Un(ePdfFB4r|(F-Jq?9hZ)|m)EaA$8aGY3T^dPuSO8vGI7S{nLy+s+NQNi|oE&CshfCD!&AU|F'
    '-14)P1NiDy3@~5BYKkZGV}0pD+9WGMD4`807dYS}a$$u!gMaOH3WQMLzl3x$7njVSvxmfamW?hzJ0@u=A1v#slo+L>OR=nu?pwy)^oWQyY@&2U<Y{LW!t)u<'
    'j5?%3XBpzT>4uOn;&@;Me)u+m&zK%d_V!y@VOUBkl;Enng$4MPIaP?R&j2%s#mRST&*&<H!tWU=L%*R^{I3&#3P9wvos1|g5?m$CBP<-%Nq@kReucy77}2)&'
    'BuSU~JlI?cG_n#ILfFGE?64)-yB0M6&S(2*i0|Gk|CgZ@{T;i!%&%KM!EXgEReQm>%lznv8Zg`}gVCU7`45S0@mvuYx9}0ZJukZTE-3#tiXzDuZD{y+QLWM$'
    '=QuTvR`-L?B&cxVlMK#L4N%5ZD0AmaIl%Qrqd!(1ILbGS7)NoCQ5bw`71g>L=W3CJKm=U8?(gMz44>8#k1{0U^V-VaHpw#CiY1-{2ZjNI6$=AF@iMuIMecD6'
    'zmHyH>k6q?YAN!z@YT5>A^GL$WH(NHe#BY><>FPg#oL+4Wb-HEJ?aDt?QO-niP;TZ1QSX7fF11_+<ubfit#o1uD|{nzgDt7;pJ(~8ud|{D)fL!r;?QHQ7arW'
    'izXM&7kl*)GYIH|UHu4)mE!8aawT})2LiZo;_B-l?}_W-6d3J77b=5Qp(l32r;7thsE2b-n)QQUQ#C?)MEn4I_qi5qimy6pB2jJ?4xT(sA*qzS8iCQ(cR%QS'
    ';q#rdoM)~pf6XL{>fK%Zmi^N;9A2Q;0Wj0#Owv}8$H1~GD<>&wf~MmO-;QFHCrKSHR9{fTB=`vh@?z_r^Hy{Q)GFHdPXAael5qkL`^UBN<`|owebUG=KWA5$'
    'mS*eLQon4Q8X}us`&<oY9)WbC)uoG8ie~D>zAW1Pc3TqC=>T5i_p@IwlxSGm>m{k+c@mmTn9t^GHF&4Z_+w|VSMWT9dJciaSzhc$Rj8+WkANLy2()haxPax*'
    'XEpRa-%aFDxO;w9Y6#BPuB8ZaA42A{C7ZP|neSuryD!%a<YS2OU7yRha+)G5ZqXbE!CF)GqmAE!J4i>~<Dm<%_hUSWV}&5fhA7AqbgjQF@ReRI!Pe0)%tEDE'
    'nki}a$TiLx8KuI*_>zh$J^VzbwlpiI!0b<E5&+)oUD1e{1PBiGKIRh0;qt5na9pgk-n;`Ob8hw|S_ulL2hWPWLyQE|r0*H%3v8tJCogiO#ov2n2z`~8?bz|-'
    '3~&P#LK-J}yF^ESn6<B7V>!?tzb#0?y&zjMC1R6T+<W{5At5!jxnDNKTl;UUmCw(y$RNJWAP6Wbs2kgT`%M6ACs{@#*f~skxyoPo?NX`G?uuUK56C)zzC+;6'
    'v2)L-f<(Yo8i$ZNWt##Tk6^viA%rgt=IUo#XW}lS-TgbYQ%!vCI7f7qLpA%4qPT&p+zF?_GP-M#zQp`<#jF_02H|0KZ=PA%N-Y%OwRyRg6F9J^P2q+z?GM;('
    'm%@(c)X`(ILs1_;<_Z?GV>(T)2`ssya;Q^D-w<VK{{l+78Lid6HL}4xeGW)_gpZ{XrFCoRJRw?+_tkN3C;2vZf|%Rs6}_tH0@*%o#5H#HJmzN%EPO<z@C*LK'
    'SzRSWEB71IoCt6Mnj(Cc-1@pMI7s~Y3x~MQCgT;JCM7q|4ICY2H+`KCG8h!`a%W@+KF0RzADT9yM^81LMRcVMa#`y%X@3k}kzQlp?Or@7-5LC?&*x89p!+#?'
    'Oo>){@+4@0q%#EY?*UD<Ljao8oO={CF@PHU9=bfpIcP3|>2C{RF=+WDcyr`KUL26UVkz4P2hu`v73m{HHTR?sZxjq!Qw0?N*7lLqQP4>F!aS2?3YX=lzC8MH'
    '*|pTdMyc(|ZIl}eL(-J<?RXwOuHIIB^tUwFMbn@jsJyq<;iG)q>S!$?TD6hLXJF;GvSH>sEQdUUmZG3#U^HINAD%w&79ZwL-$@8YzhaC&b7MUPRo8)-7}2^9'
    '6ZYwrzYTYtI1(0qj7cQ#?;-?`a??!4ckOR)j558`Iy~ikO)WD{TD1&<S^dDzzyULlO1wEgeP680%rIjpTV2_b$?sP8BrwQfeYdLG=<s0PUrllfg_OR_7-RIp'
    '|DQ-V<TGWbG7;8xnWI>wM*UnmW^SmXl%m%VcI5H2jpkk~77sUTb5vmkP$;%@<6iRS`W<jQZ*%5vxROWr9L55dpwzz+ko`{d6xYx>2+*u5(%a6c3yp7Y*(86c'
    's5I9?{narG@*GvUL&DQjH33Nh%s#Y$h>6$g8Q5>f3sv?T-|)$k3)~S~c`s4+Q-shdjT!AZ>O}uNuts+YAAzZ5#h@knsp$xFHnT#*x!s=8SbLN|xyY->PIyay'
    'l^vAFyM-#gdsQ(&Kzp<_|3|FAXcS2tH=z9-YErQDUtZ4bF>sst7R!k20u5+c6?Hl2JIMU#)ERjKslV#hxHdH<PD~PGM7q<quxq~Jfr(`F!AT*{lLXx2x0}w4'
    'kUt(rLGZXpV`&@+mK1XaHy(&zs~YmUg`lgb*eLg^YkyCetrN(I_2f(|i((k%Kpb1U0ONu}ui=89ezcVZUJpE2^_-a$WTlTBZfIuWN}k9Qe0<bKgSbWs{85c@'
    'tc!~96o?L2JWn~xLL=8)=WIGAEuWkB|Dj7Ey~-j(^{b$akih6CxeSrutwl>#+m|h+Sgo>xjITAVR_NZ^RXF$Gn1XXC8zOsuE%9D|QR6nb$}PdJt+U}DM91M3'
    '0?Q3hnE<+#;dAus)P8w{gV%HouEhfe(M;d(g4|}EpWeQwy47^jzfHv8jlZB%QUlSHM>__<Y>zrpd&P7J6j5nC%ijI1=QeK&-l$u*kr2zrfUB<xR;oAxxY}x#'
    'p08hwAlO;`#PntiQ9TRy=izOy7g@kgya{iaD!+~zG1*%N!TYV4LWU`n0E_s_i!y{Pg^{PitosdtSDRm;SXdo^>Fm+%Qwia1l7kDF-}u8BEI@L--BfhP3oR&j'
    'Q!bIF|1lL}SY|8h;--&NX2)&)H-b_8o!T}kqDj;`6}fUmPlu6&Azfr%we|N%9yq8JW;*guc3Y!KasSu6f!b%l#x{PEW5ZI-Al*JIy#N&OB8U6=A6J`|pz-Mb'
    '_mKUllsAu->?rUqyN)uON}wFl=H#jC6W`gHU8ld@ysZ;s%f|1h>ExC}8lf8=79$pagZD#Zjp;&RkR5ooP=0g>#&Kv`Q+0P9VJH-T!Mm}1!fTz&oEAP@OW6Hn'
    'Ce?(r;a17Uw;S&2p=3)we;2Gp*cLC8umN00jiEWgdR?n0M0aWG>^w^PHi<gblRoF)+8!dy-dUG<VWBm(;pNAUEN=JT!cuK3@m(g`DXe(Etw`7Q0UYCtQj!;$'
    '{r?20@BER1P@r*9^%4~$#`Zd24!29+Znkr7Bbmz-gh@A>J*FB`f^@~}T!pA=o6Nsk^$*B6#a=GPk3YJ5R$dR`(dg3pppa3BV@RGjke!ca2*Bs;)(ega8{gnF'
    '0`Fa%XSl^(D{+>41lwAnI)%!ZL`$@4TmmET&vBQ$;3Lds$v!E<7|VMo#YeA4qRz}VR6OaTLTbzayy$n0A^|BVIXb!Ay4pJEle((A5rjQPPxxxB{8(%cny5;Q'
    '7}hROv-fzXj92F1u4Kf{f$~f_0OiLs_r{?qREPGUU6+*!hzA|(;v^DT$k*}?tzLhFVv)R!V)5YU@@6Z>Cbx{Z>uQSWFDKeUr4BVP*nws%YaXCR>>9eT9-gaf'
    '@%ph7Jv*DVlsjcp0=g&msI;$=C5D!eon{(si&%vs7r-Xp`HSlFZMKy8gn+9Rq<3+IS6WvkkPD*@J0xg<ZLYrBK?VDqb@To)8u5mCqx!#bs$h1;M<@r~4EHqR'
    'o4Yo{A-2}D5axq<7ZC^jQ^bod77ULWjBl*W4<~A`bvU4sBpDH3W(5IYB$I5$jyhLz*wA^%G4eA%B66N>+Q$WIx}fHJHh)a~PI9t*#5Lp`<3EEv@g?O;M8A%q'
    '8*Yz)mDyBcip{(O<vYh=*qKBdN{2dO?ab2A+g!H+)_wmxHJtRwhUMiFJfGqRAh3?O|5F`j%tzQ~P&tsrG~kwb7thj5B^fw4*VRhLq`&(x1#Ldg(u+W0z_C9Z'
    'Z9os*-DZe}HTuM-a1oxMEda%Hp7cuEQ|8Gf78ot?Z>tG2L;nBNV%`T6+m{!|CkkwtFjYwNw$Ob~#c+wyMWZgjTv!@(bb?RdQS85doN~@cnIaGRbF`)o%QkHE'
    'VRmN>j2?3FdRswnqVkRJ@wr%e*jlye7S*BisNJ_*qzaPI{?L+e;~gt3%?NL!S=bka{&krl0a*iuX3nJ`N{nmetVC`V;S?Fkk5VM_$i54&Ux)7Ei)y=twWrc~'
    'PNiYo7#vY<e8en8X&Nlsi{Z}kar+&OvQS1Il#>$m?&-X|1vPr@jZy}-`VhXyP}WM6uWpRcP~8Ev)sJUHU3rqFg9zKtt=0)4)+>LO6wY|y-xBmNUNT&2T~<(y'
    'vvtvYd}3HyrD+3uls;i}GsOiKI248UV9oY8yWvb$dRrVPdQU7&b@{U=B*?0Y7^Pt9IV>AsjY2Mp`%=CNlq8ime)wJog)wKaxN|f0j_@G`xQ3}_CJ1LQ0+aEB'
    'gIxM@QB3}LE@T_*!K2Rut)s4URui!Sh;{JLBL58NMfZTY!7!*cn<w*ya0gDa)8VzYfhc06S+z9Q4<+oL;OfS78LUeN7W?`X$fmzLd=}6ar{jKsa!LDOzr@eV'
    'oK1dzi@d2bD$5%$`lE`yEz5tm*Z{dNB4)i`Dm$kQodGL3<JTBq<N`-{{f8KV$NN>pvT#60BZ-qvkJ@4fHqS`I-F`c$Hr6@U9NE;%{sIx7=D!(CPC16lhN@lm'
    '6Nr;?3s7UZHma+|o^&h8q<@9VAmcW>vX1oq$DEDMjrxJlyY?M%bg0vekkuu<6epQ&2>TGIVMG8owBCqXt}BvrNc2{n1Eb9{M@~KIx%m+SjM{(q48t_wc%Gi1'
    'sjtSL3?OyrwQGN*p_-u~GLFe?&7M>LX1A!uJjAkxP?_t}430c(JL+n!LvD&BQyM0?w|M25kuhRjf4P3yaYy>r$~F(VPisox008Jj)q<E_#V*gX1&QF0FG=a$'
    '(~AkXC4s+3!EG;2ruia3?g3AdT9@~!b2$HiRE))t10*o_eC5W;+I&PtG@#4CBBY?>;e0ul@LiB*FCOW+dZ16U9uXr2zf~Mem6Taab;z)B3u^8?^<Y%&UJ6de'
    'xMcKo2(PdN1!w0~{>K-z@1lZ0Ho_N1)j4tyx2S>}s_eK{i^!>1es&VAy6}Gb8<6_|*0ov~b#`{jMtiHe4y-vvxk~fmt}Gtg^2KGDFTsl4f#|8PPPsE%M$i58'
    'OA6x&iW}U>`DlrosHj~Om`-Oa3$Vo^Bqz1i<(D@;ko8(8IhaP5Q9h0xeUBTAyl8nDf+Pz`Cg`Ep+bV7I2ATqhhUa)A`T(bx7YAVJGn*@CIwCcutC-cV6v)U$'
    '#$p}o9Y$4blR@(B2-(K$_4BBNH82|uBC=C`rC)ZY{JpOmv)}}63pDaFe_V2SnhBhSQ9iTAR`y?Z8`&HLmyg=2lD3ngD2rZr%<<@a_?B1}H#m;x)Qp(<%7uGT'
    '$iVj+Ig>&muw}O*N$0O)^R9P96SI>Yx6>=h_;(@L2qNV*V+@QFL6-tR0bZ2k6VO&myh3|R>FYMPi?CYaF#2Rysrm~pO!E?lNK*Bh7v<#^{?$>m>UA>jO%m2N'
    'a>_9^%#vLZNhd3I6|D3sQ}>q-_v{qBnhZHbwQ>qm&J^o@CEKLy2^YjYVQ1h{8Lf#wDV3YKl&^t%V%NlpJx%Mq(*5!S#8|p9nkS}wYYEmi+{x44nPrUKmv$7n'
    '%S~$pZgR&%jpsCUtW5Vyx<;ex2NW@`_qYjoHMBUxvbNK9)a-*kGFM4mDS=2ZdlU+90)Z2{r?smM(KmgENIb=)n7<&SUYIEfT|x1}p$$xP^7N5NCRrz0TVU#!'
    '-w=l3aKTgSXB~~bR$f?U7qzWf#P4oq0EwLR=H1h&AX<7+)F8_wjMo>Kagu+0iD;$!`}8DYX^Ix`<~eb$I}=VD6#@PCw|#|;Vc66|c}h@rAvQRUMZEGdUL8zL'
    'f>({=SF{LCJeK)j_Ym_fP|YTAqxrv_cA<6pzHKTtYvC7O>4ty45^d(*=4hD`njSO)=|!?zWY&vE+dK^DID3~a^&V-sk(-16RZ(tZ>%tlQ&^Y#vbxJql+ENjc'
    'hWyU*f92MaK&X&x|BamK!nVrIw}55`XnD+VTo86sUwnpT%rj0YaqR}vuo>iHsL~hYmaKT|DW~{9yc!e_7C+F(ey(p=0LG_;mXOgDX1UDthhmMz=}?6bn=iRG'
    '9T7NP>*BFAkz45P*$c?cqdmX4O(dgkJN}?;8(+}l7>jpHjaLp;D#zHgdLs@~Ze*)g(?v(7JwW=A{&2tfZeGS1m(J6*E)THg5DfakK+{&7>HC>KG%#)ttCFI%'
    'fkhAHde+rkhvL}}Bl!PEHxd8;lnUtARhtRAas-2h1b08Tt9iiy@L$ltDSIb*+3Q>B8}6Oy&cI4j6Tcj^<v6m}HSjfIkbx$jqH{w_9gUV%`5Btm+-f4<%T_Dl'
    ';kWJ7(m3Q43J3jyC`+Im^sj+Ndf}~eRH4s_`PQaVjG85es}fkG@%iP9AuhQD(Va5~AFsqq(U{p*A9nEavvB}t5}bKIb?$~ZhI^>dnBfSoA)}x7sVQM%I=l!='
    '^8Wdw+wrwuE;b?~m(PE`v6kPCDumfx0%T^DP%kbeY6$4LV5dgs73+U3zdjT@V1D}EgFgR+HB4_fj4nD<D3K&hWIRwL77wS;5I7fvCtO{WBN1s3E43#o7+J28'
    'I7|utZ&voY?XBw*TK&BWvPV>K4vPaj%$;<l&ZB>x0MG)Q-rR^Ssj;BH;vd#wzA9BfUjk5C0eNGPh1vB1{w%HzEn_xV?qS#iFgqgwG-ZOb<JbnX4EdO7;Tqgd'
    'zT04&s7%-kfbeOO!;pMh7h)$X{e|P^pOdY07WovAuEH;h>eQw@ivzduLaO<1hfW4JWA^ipA8BO?y`Pk#US&HZN|)EWXL$2NNLLWv$})a=os)>yZ@=o*KFBKn'
    'gHdp1(;}iWn>!EiCPXYpvuhWoVrs5|nt4m(sVh+ttdW$B^V$=3t&O?2wkQ(l?U|~Yu1%BZpfH}{_T7^AY!~b**gkPZZt<1Mpz5S`|Dp1&3P}<?Zm24Byas(w'
    'L7%U(_L%gMJ@5Q@)ClqvQ5Eg7XRAO?Tf}a~Z^shMmuhQyv7#i_emL-X(jCm(ei2@Npftn>Bi*~f$p#;{0MrA@0kTC;^tbpea&TLIg~W&0l8En0s_KfVhn_Ji'
    'P;YX$>rpsa{=GvAK~72ZyqpYhxatc3%DAsi6hdc=2B1&c+Pw^t3jYuAF>Ru5JsVCMxf$;9KF-ru`fVN~L!uN5AGS7djrtnQEiPgpD|Os5zltGOu#UNO1RjMH'
    'QRMn1x8i4;+ww-p>fPLvG5B(KF+C&G_#@%rl@PSym}y@j3Jxm#`Yi%8XUqUmJ_maQ+b<N5nhPf#dm~TWs^2sWTYiQusIG$f`KME~_U1N$Jc71Y6|vJ+G^SrE'
    'axUH2m@D;zNY~_dQQXam4~Z$R9p?_sNzdx=@oqIZaq!qcFa?NpApbA2{LlRY2NDF7(VKF2ER+#t`y6s`JmxwIumj<lYX1s$hoh7iU<pd~YLqH=?G=6ts&kkL'
    'DPT=4NlivykEMK0?s#Esk$Wx-P{Cs|o7?fMjy60;uG9wgbiuzqQUgl-U3`?sT;4lH*i=jJ_oFZ;MJ?5?H&iyUsO>th)A>MMCOY!bW84rD1im;|tQT&Z?^8He'
    'g`lk|8sNqQ^xn?cory!0>?t5m_m6Ig=yjqGg?s{+SbOMY>ji&y1+V=3Y4<*)r+Q8+<h0@(#Kd2{1UW^)9uqM&H@S1?JH5EE6Rn+xjQ66I1#F>*>orCBrV_qh'
    '<}nx1*&vS6-)*g}aX|ET+-;GF2y1m)(gvxWQ)&TxOQg4*m~7x+FAV$mSBMbdh=CZ_!qJ>8aosFtWDbvj^o3c(_*Z*r7?WYTXWZJg@Se9cbUNn^XgBK$Sr+Wc'
    '*oDr#DR%8Lpb53JiG}rK;_fq-AHSsXW_$~w;tXX%N?&oaFQE+m!p!{i7W84!WNF7&s7#6lJQf3S#I7p>CFs?m!Xl!`Aw!ZOY<wg$HQP)EC@d4wq1E4#C5!h^'
    '-7+>b`ALk3Sni3DrthSTbb`+ux}5nfi#lF#6bU-+AgpK&dt&>a>K?(y*A5+feD8Zf1_zRefJj7^AWqjJjVQg}Dh_z#4!E4hTd{Dccjr>@vizIMqyRN2kqwzv'
    'Y}Rsn-dt>A#@N~KK*x%Y5VJq#7+Edz#)Oj=J3$WZ6_JZ)HWJhYEYR$yNwu;qX|j$@)pxQi5+h#&pItWY%3Qg9qP#m4S;SDs+@{OSlhjD>I}JEAcS;8gd`Z8f'
    'H?u1c#5H?*dm1>K4pKQFRL4yU1IPCrvfQ4ssrK!NHq!ZcWmQh8;s5vEa}tlDd6qb%$;|JLwKU=K4H8CNd<P@iPMt--S#}xv?r6x+l83|hSPo|4YEnzGc;iiw'
    '`5%sAVCJ6`J+&%GK6P5!rh$JNy5hdQYzEDdRb_odr9kERj9@j!$Fk3)J%S@EWdVlpSrUjLO^nYC0+OHRLd&P!ztb7l8dB=W!HGL3UDslNLLLv%GB2s))f*hG'
    'l9H<)3R^?A!O3L9@YNfd2s4vh>?Jw0XsQnZ{OVHAOGc;hS43x6znbDx{VoDtTjkU)N6EF~I1Pch63(#oyJ|>Tr7>~Ejtz{9dbhpTE7F3JMz+r({9)yZzr*J-'
    'pwxm8t(hr8G+Er9|7)y=y~7r9Q_BXz3-a{<{9+~7z#iW_-4)cYSph1Xh%J~k#f&ciFHP4IWtr^F{}j*Ivy0e$uzl*WJG*$URd0{1*t0V7y5>}%%R-?k@NVp|'
    'ptKK_RR-dSiiY5rqRKWNNe+KKQ@pIM6G-j!a0wEmrrHpGBTgO^fq~UtuC}|8pJ=;LbM+p;DpK(77ZrHki*9!nBNNTW=yaiEDlo+t@wxZQ{W>B2D{$Je&S`YF'
    '2E(?n^CM}!$oToRT}rUH9dZrYI589RD<fLis*~?>3)N}to{DwhDu&uC?+P|pk`o#srOx_q-X~Ok2O0`orMLF^IhCeRh-QHeSupcA=@($~e&MyYo!H0YCVIPx'
    '-XO!uv~wpQzol%Hu$?gDdnz!Aj1*CEn7s8sH{x%Oci_j_P}o<3ZfM74+$hG2@{0Mq4VP@d2o~<W*GFpQd*_;7*e$d5XPAMah7)81Xgi;}mhaUx+>H($t#)~3'
    '=C8;fUbzQO0L@+mZUAYLLj*m2r^LvWuH;y%B<pv-UAL<0hklT#=jXv^BQT<_7zuehr?qU_%TtcexB2#Sw^l3q)?SCcU`xQ{WOSaPQVQ|Rh9BYLO(a0%XVu40'
    'TwAoAsEHrFYm~bl1D-Zh!a04|+PHpdxc}#`we$$@(<WpL32U|8y3E)zQAN7eZd{|Ob)YT$$1KwnGZfg3ipBgnmow5&`;Btu3OjA*u>P&-Ixf13!LuB4Iy9Tt'
    'unGJ^gACX>V@#!`6fMJS=k4UQpX0Vs9l<TN1wpn4mhIWpxEb-!g?QG4tqV~TOuNTt28&%oI7a=&T9<vVQRwrnXed0i(Xi>>8XhKa)i{3hl0ONxO|Odq`v8MG'
    'ELu0pKNL*<_EzVPu+<#7Fr6!7KJe3X&tOVK^p4_?5L-k3P<1h{1U(^e07C3ksvjg&7`_{OiU3Y4OEQ9<nSlFpev|R7UnJMK_{QAS54)XmWxJzdu&Z<ms9n(+'
    '!~T~5Z`##3g3<;n{-jlYd)7%ZFPr2JzYsQ*GZ9e!9zAL|vW6z@MGrS1GmJu3j+tm4ZpHRaXYrq(l)b+o0p*hwUSRk5EUrB}2o=5J_kP5~IrgdyU44!C1O`yq'
    'Vmm$xY~JR8b)7v-!g40uOZ#%iy*vc?7?+|fQ|c8fH@lG7c*%jP^p{D^3JSWG+{uBf2}{i86&_-IQf6!90)Dw2i!mgS>d~eG9yzW|pjxQ2%<qO{hFNWyk|Wp>'
    '!yqtxX2wk(?{qHdfFp$GVXtD3)^!w@0JCywpjEhg6do%+#5Mj(DN$H;C8SLP9&G;ew6m{{sPhcHBH<bXp8N_8g0_ho){CM&b^Wxxc|eJ(hiHsd*0`vxA%K=@'
    '1AUZ8*4@-c@W00?v$@oeQ)oG&VhbhzY!v%IECbrZWpy`S1r6^!xhSlD7fqV&&wiW+cng!cuT<a`QT(MIVJOplEI%JP+|UJ3%LfHVSK-{W9NNF4sWYH`AhTQB'
    'M_}sa;lkFxbAuxm=G0rSMAKoJn?wFo!5n3jcsKu3f~_8&V_;T7tbTIs8qqQJYQBS~jvO~Je;~G3j5n!lZ3A<~UC?}x2g}9C{qt8(%%Z9EZr>Yp?b;IrFUW<M'
    'U5}30A^)=$yFM^msF2dPQdBA4N7h^Si~!Au0y`+$=HDcS+-~Y3taS1UClPEFD0wPP64oa2_j(k%#{!t1#?=8T``mDbl{C(9|5<zM^sA!m^mEJ^W}dd>IxmfI'
    '07f>&#UVr+$ugH~()hMa;j$2p>5vJuxkC=%AAo|%FTSI(?T3*{+Y^w+&l^@`m(7lMm*+5;#GWTs70J&3d13QL$AUf@!n2>_P&#LdC%am`rd`><QnJ%{b7_0('
    '!W{;{Aoey{L+7}4>3)i!=o4sl=k7Np%b6&e6J8$5!D(`B9h57yy!fgYMU4d@yGycN3BrZh7HuToI<*v4pY4bWxmuqMP7vdT>AVJ=WIti4)FnvPvDyHROnWk('
    '?wD^kvr#<vAwT~R{O?KR@BuZpHkz#b_S$Pnf{Ux(e0-Kwc`ilxP?&OQTBGJZ;&rap_Z1T?{^7(!3h@s8MRH4Ux!z+G`uwKy{3rr3#<wRf9t9Yd7VwLWMA7@w'
    'Ui?lB`UJz!bCFZ8Qyotb_v1zJFSb{N_Aexy&A@3dpd)5tr{A7ZMqyFBYS~JmQHz{jzXIue%LLzp{3Kiz$W(x!!&84+Lwb0>7+5%IAjJ4ygF!*V{j9rcektH^'
    'G@lC$wXOl7@s>Y<OQ$zkY`D$YR1m7=S|@gXk99Cw+TDPK&I!m@wml#a;y{W}iPlwTDPo4Q8}=G)b1R}%(v>px_nQjz7OAt!?_FD>$j-;=BP2ZT^e=Vsb!d(v'
    '$rT*h;j^CT0y~#h>+!;YO=ri8=CY*fn4`S?72uB!m0R%r{l27;5dm18bfq4M=U?_{5=T5;17SMsV$@w~^m(}?`xpJ3n-@1ma^nWYKuc$2y$GCAn+tp<7x-kS'
    '5vhom8|&@t+W^WA2>E1LS|tqc!0yye+#>=>2$!*DG612;FT|l#d-d|c2q`V6`{y%u5hpzgFN24*Tk%J~=ir-W=1%2yd_{M3IDcYV$#f5U@WZL;$(v>)C6xn)'
    'D}mC$&Dorw!<TXRy>giMF}bQfl6g<T#PYqOZ0)Zigu%TR3_z+gBath>6Q{|4wKun~WY1?c=(Z_R9W}F%Y%|-><Hg$k|Cf-3e@9A1Bfluk^C-~gvi2n*+8@yP'
    'r9i?8CNrd5NMrWA`X3s5l`L<Lq}KC)E`=73uYFw}C?%C`xP3>8T%A4dXc--(9%ZWRzjiqR^QsK4#CnIBpToty+}r2bIy6kJ4hlh@+@~&TG|3EizUBKD&||77'
    'oZPjMAb-POTlmpDlwW#m<cQT{dh_;^Vap!4Jp1y>KK07#N)pU{*y#E=Yk}8|*=3b}H_?zI!Lr|QVeY!|+|CO=x-CF4=pd;I?AJUzP;=Y&;Tk|~K0uLU2t5mB'
    '7|K^wy7i&?%jgPeBw)uw4s10Q|Fq<p=U!UAcK!E56KA<a_`aQiohB*x_&=b=clL0;pA4#aD?u+Z4l-lES<L^oxB1PTZ~nde;_9#HAnnRT=&>02%Bgdf^PVXJ'
    '>_w|>f`230UIk-=qPn)A*>W7&nuQE~KlC~(M9%%?@>5`<ttkN294a};HFp8|yCUq+E$AP`-%Vj?BupmIwp*#-zyFT5e{g|Epz%;frrFQOkg_u#T$>(v5!blK'
    'g9Xov8EGI@YHe(qvRtYsKh!~dFUKc_DL##f2F0AU=eg#g(aDep3bLT3(6CZ?s7G1WzwSEeU)8+Odjp|c=)_yjcE9-;ep={cDtNVZWUE>od>y1@i;?K1rA!S*'
    '^BCUKe1waVwDyeDNpK{utzGJN6UqDzfVS`_RMT1;WLkRTaDUyiOGORHsr>g4HMd2;Bx0AnQ5am);00OdsYE>~K<qyqElbDQaV#vulc<1`Q>JZUsZC+341B#F'
    '?;!d#Eq-?`rywg+R16hUGB@+|@};<lZ2Dxc$A||VMxrq8_@@Z^xh<9yCjZ@5fa_?0J#Y*_wX`zZ55eab200;<6h(6=s7?cIl@K;meWXsr5OVRl&AN36H{Id@'
    'LtR&0PG32*$N$vV)y=_lm|2T`)zu`1(8HVzxbAzk(A>05$i};EN1QzQx(n?u7Ea+RXl7&!OaWv7F>nybQo22i#&h{@z?qgezwLv+h+AB<xMkJb)h9pb**Vj$'
    'F*&akfXRGtdy11RwRl-}db&D^D-UV{tv56?D)QBhQ=YNzrwyjSpvb=qqDqj?kiV+ABz<*J`8vF;SsbW4gF1rn<8XT*yK*svBlpdjrWGx=F#(`V=EypZnHa|X'
    'vX)wI>aWu0n$^5MCxqvG8Rx}pATD%6^74~EUrOQ*5KAtlP&3R5+ksk6bfuIFrB|?KU8Pjk8W{Uo=l(X<sC(T2VFrtr*uQEkm3q)L>WMLsdvY#FQVRn?NaT&)'
    'P=y`Tx{jsg+DWKFh#>5w@T9!l&pN|Bx9AuyjV-=gHVpwj5H$G>BvFAI==J-+3GAs^fLcy&fx8a5lv}Q}R@vVX2SqRKz~$HK`^I98$Ov)ViMh6V7F{M)uy>oT'
    'NdSqS)lc{+m|sZAOjKdV4qTb+aJ8AGdfyS)y&nL@ZRQLeBh{Jk*`1*cE$${0fVWcb{nc7ZNnF~2@p&!9Cw_}bo{as37>;t-ZN8E@X<m$@j5;|b01@8@zd?at'
    '&1)}QTVaNRBzPq9)4{ei8~&WD%BywOt0}|tg%ov1$)9F}@EA&wNoSxQ*9#(mdXzKL!`kbE<swhEMazKC@{3&x4p58xz}8Acqd`1ah$!p3NCqX~Ya3=G+MKbn'
    'FQ$=#yA;t3gRWq{sTu<7J6}OLAfhvNom_S7Eeg<wmf;ssH+0tvJls3G7<)xTMk=F_xJj7YaA44^%t_XNs`Iq?EABJ7es^%G6sMUY7%`{HyDGVhy$7}pg;fwx'
    'yzMK}7@!<TcP2Qq6{PnV89_u&Z*piUL6PCpQSmyBux(O_X#_<z8w2L4d)@#_Bwvkc+^yTf1I3593cg*(Qvk^V5+?PMvMf=iV&=P=jAFU4S>%7XBh^b#)Et4R'
    '7omCF+lPNgS^Sl088jAQzX@4e=1WJZiAD>Km*|1O=BxLeyegb4trPc}8W%_w6EoirT6px@x3P0zLIv;}1cOjtf>l)i$@uk30D&ZvTR6wODRn!)YQt0FroV|u'
    'QhBAj9hx|)w5KxIlReq~o&EPiicfTJ_rw-mli^&6Xm}q1bQAn%vNQ^U#uhro#t~Y@*Fcyl7>`LPfG!u~@VQz85Dgu<W{szEMTw+YOF2G{0(l_zn^Q!<MGkT|'
    'hNk3!J-GXjp6GTs&F+(JSaX4Ux9Y_LqZ-#I>D4>txS$HPWJ!_>>dvW(W{yiaD;Gx6lwSHpQ>pbqA6BjYH7lpVkN84VF0NlOuxv0s4=$px$O)oWUW9k1AM>M9'
    'onlzqE&7v;Hi>1=#CcOf{wVKBbfNz=z=o7VB|dSX;sQHe9I(SU&(3RU@3=o1^?;BX{2o>3xI0pO&&!+!03Jrl=E%agb@=E)|MWNOmF}?*HK<)~hhWpqC3Lg)'
    '`Ti+R;U-j_+auAWIQoM^{*O&-WFPK4R5Sz2{=ptzT~U<j;i#iI#|YN>TP|&_8r?uP!tj(#js`n!52qC?ZbYYaCCAB5ScogfwtO{^zA1eZ0-QBxQ#57(@{a?C'
    'x<+XBEU^zXFFp_oKs`DxCcV5+LVvYya<>^rOe|wIf9fH^e85Uj)wxpv#mb2%x~<N^7+GTBedO<&eE5H^chM}KL3n~FF7zI<<ac|d+>tuk%)TlIFrOjJ;GHX^'
    'a~{N`nsnQeSo9DmRvXtCf4MJ@-_;-2HX(R-V$!msx|5!GwevE~iwF;KReefF?^6en+F!pW1YKFol1eC`x^C?bqpzh=I=Zi6>#lCu1og~kJHD{JAzZ-Wu~8&Q'
    '63Sm&<73zz`1aOqpv>1l{^h=@Ui&`pnP-BHO3xnVVCWXFUd(Ku-DOGOv+QBwcRbT$I~>4dqsI0WpCWET2mKQ{ei#iJqpMb!D{tlUBp(xS%Ht9~wlP}(vwpvv'
    '=nShsS`lVV@CbH_zQ8e<4)Ba5d++U>a0261bcpO~53-Jmpqn!->27-?Fi;VE-lN}JKlE#--oKO$BSdPqE3f)#QbQqj82my_5;`qo#C5$0{VT8l239Sxt{o(J'
    ';>PW4<u^1>H%eJq*LO~CO&ha1#dzY>uls&XP{mC<?&Y0#t(CIhZ>0+w?Ap+4F=1o{z^LD+Jh!y$k_!p{g`-(S6$6mg;wgJ8<+;#-?^fu#x_&j1s>ED0Tp>;U'
    'IdNm6;BK8*u<u87W{M&H8|_^1IL_TFkc>~<6pZk(6Og)e>GRbVCXGG*4GBMmT8+Bb$K*jI_9s#$tJs<(IQIL)3%*b!GZ)Gh+yc(p3{%s7{Pe@ON*UGx&BN3;'
    'a^6j$L>EbZ48Jf|IqUzqtxbt(q*3<EWd#zlIf3(DI*mq1Fv&)aL>Fx82BXqPK?AoLMF783LYd5Sx3VXaehLGQMlzg7K8v7-%q?^tcZ-3|m$c{(RMy@qhjX@W'
    'GK+VSJX@pYc7-aY5&XGm+1^DUoycyCG~X!~YJccjc(uYqia%6_uT>YlsnON#4CMfW^nLyt-oW_)!JF?^I79d4K5J<EnCDyY>qV&!Vt*gltfwE*OCTX!;%U^x'
    '?gpR=`}+vp`O1tHzF(crwhM4DG-$?S?@t6VJmU&GsKr`69<9Nk^gr3suOwCY@ClFBhdbyF2>^>1*TS9&(i;4fRY`NBTe7O>PzRhF@&fSmGQYtRuX_r+Tw4V('
    '3&Z-@$B<*&`nBhA<Hy6WtiNsp97+FKI+}%x_cR0TgEgY@pOzGyOoii857k+RqnK-qc=^;Ag~6F*w5g^m-ZbPJU3X6^Ufe~~(Q5Me+wre$M`BKJydsaMtayaS'
    '%#B>dSX(Pc37glOCHbhb+#5wncAY2rDo?ZQ;l?`mh9*HD#!~0UU*}amMLbC8IQB8@YYliN2WZpxD~opWjcZR9chtDnQsgI6_)!)DF~vvK*J$AZqh9bFU#Rj~'
    '9W}_E8*In@_}96!r+4+b%rR(LVl%aNlLURghBtgo^L|qg{X}ZcP9k1^ns0H!Gj&J5*Mh7=MFbXe9G2m1p&x<~>;F|-KF7y8zs51K#fagJ$>|nC!oi?WP(Ni5'
    'mVMJ@VoYm}^HNN_l6#Lhi0WaBafU%XZ1DZwT?rFWH90S{)Hl3<LBxtbO`v;A$L&xHI#AGIq(gsd(=}t2@#Hlkp;B&|Um(rozM}|@ILx=G6X;6d&mFjtQaB_{'
    '2&v7~dW<&OoS26jV(lCfg6XySZ5~^-9o1l~9wt4AHb3_T9Gsh&uuqy1O1oNy*)Uf3^(i&*=Pk(d)(`cWu3KszHM_&K!kfpLW3vHmT@iNp)r;Fv%^&EuK0py{'
    'P&fs@vM0Q>XOezIsh@{coQ1ZnRB?Ege{_~Om84tCP+ECdw5#@dP1P~fqD;P{?XB73PtKY%T8``Lr292x(*Yyek%k{Kg><R@bVjA?K9xksUaveyvWbjVMY0SI'
    'aq9f-^hPXJ8Od?!o*EJUfpwo{P$ZfGK3X$z>d-AW_ii+RejWyFPn8{^y~{xj(k&cwoqio+!_zf%Z0I*be@A%#HdRm*<Uo8wy4m*gctpnM=93(bwDtGDQ_7QB'
    'nlNJ~nmV=N-6a`ab&rO;Sz_Eqr5V@*QYe(dEh;19{`O*KPa5C|<<^UQV;gB#xzx5l_Owtg*3zXD{@FY-<!U5fxNVcHI<l5h<X;B%rMPS)gZ<bwp!WYx2yMG>'
    'X{BINPTuz`pj}AGJH<nLef{}&t7}B!LUInS27knY)52)>ceZg6eO&HTiP`6{Fg)8}yI#-P?N$uS`}^Gn?B@QeR|UU%tR~LCI24yXn1(FSRHRq-4@|p|vhQLG'
    '6v-6@nef|DVbzD(kcZW$CMFWzM2kayCPo1XfqLFLmi6&E#rnI?PkilL&G;B4osep1Xny8xB@Ae)jn!n=pUR+*xmHe#r<?620XPHU31a-pmjAA|nMZc_W>YI6'
    '72JExh}yN*<#AHK4j$mda4kuT6K`H2SF`49@ub?n*%f|waGWe%Xc?8A4Mks@DO}bdvoan$!)<fBpw`1wr)*O;l&4O|wPOCNV^dtfyVNGzftSY_@QHjZ_q^N$'
    '7{_NHb9@RpcH?FBOKk`tu<7Jdi}EUqu)feiT-Y)XIw8b_+6x60`NHLxu=;1CH9+#WZtTv4MyHavV@&5P>kL797*7c}-e7GR*0m=vCN&xuSIdGMYL<zGYwupF'
    'B2ozWZUhv`EEvPEMbEA*&sd*7c17~}uu_jH#V1h3xK9s*lK)0GlOL_lN5&c+0gy<pD?#BP)K-JJ566gv1!r(Q=ncS%HOtFq))StXz=2ehWZ94nt*M(5oG-6;'
    'A_0q_)wy=&gYj_5*1$`kU%pmBfn8=bZdXxnymzS#EO+@}+9tw3GI~8x6eAfSt-!ss*BM*uyrzU((bnPatoG|3guqbpN9t@ixQ-&eT||$>br~|1?8|uk3X0~g'
    'iQa$%zM<=Y#^#XTcapf@3q!d7X{b%z>Oh(@C>fZB8@dS_p^FzLLbqlto}FLe!x%(rTvI>AiOw${O^FG^XAeX+X;O~H<+nd^304*KDn4W^8OAL9G5LNI!MH6<'
    '?D#gjI2cE_fWCv5dGzE~i^-X45aja*W&}Oz!KYxtpKj&B>2FdiG40MiTya<Z3Ad+ZTv@tcS&>6^Z##x*AG<sayIyq)I}GHn0l%29uMB19IBQ<8aXRke2k%oS'
    'M4V8^vy%p468^)1=MIyAvA6vKrZxTTmBRKz)f0NMo2a_r6TzKkIuC399x_SJ*fe%njwS)4e<Hf3@WD8x#BBvudp(xS%BU-I`}5v#mYT8@glUCcT3{Jt*^%nQ'
    '1H4@iBzJWFJIZ3qx-~J=XunpRJ|@Op%BAw~zuJ=*;^k9V;{_RBDU@5N@*b+c@5h#)W6y56ZxbO%639Qel>3ejnC=tzWTv7QKWbZyrpA{6w@k#FaDTth{Oj7J'
    'LO)StQ?hH)2;m+MHKo40=O^Fcj#)u34!ZNLA=_)!v>5)%Ul}NBx{*#qRSHc7SXS^I12{(YWSB~2s+99>PCj_)p|&d<J!;8&{|DGm61@>(1uua35*%}OJl%p('
    'xLyY(iS~VekRGY*hdz+SfhEh-FZ+PED-~NxQgdl7Sd9wZnE_0sbTQ;!`9*14FLc|i2p6$#JcpAipC8m4ce(o22{W{`p_TWjkFx!;G0SZTo+T?7$MvO<l>L^f'
    'uE_$lCiB){f#&N7+>jS-96FtH6M63<XM+Fd+3%<kkqOfn4$7iX!)XTsJ0~we1z*NX)pq(qe&@ayJ{ZF?f?e9VucKX#;5(o00AE3N{v#4_2RejJ3v>8IwVX>6'
    '@+?^EdHmFe)VTWzg!-v^0^+T!4xH*QRY6-T+Ve>Svn^Ykc~XzM-|MtNhWuW9?dsF1f8!9ZElam8csqE?M=oB(owD@3p@A>+WlgzVJCao(m*1MpgL3dCls;fw'
    '{9#+zD+mQ<f<uLl|Be%5pF<qu?8!Js<qJaC+j!yi&FXvk$}>k9jP5%r8kgooC*H1Jurz%EI;+Bxn!Ks52I>GUFi}gGfRZ4Nl(3pa)gH_sGCil+u>zQda{#fM'
    'gmIDp^vMT=`4KZkW=lh!9IbCNm*G<#8TqNTs>;B{y_H)J6fLfrzYKz8k6M@-W}N5p`n?U$$b{jzoGR#ct8~La@#3LtT7wYC;HW)*XLWMK=i|SG4HbIfKj}Bm'
    'zUVQ0<u8S=7J)A$2-*U&_BI2<1uw7~E$tlswY+-5kU8zD1Zq{UMdAq{;_(WPgdf25ohRw~)8Ao{vbnf1N(`aUnnT6`;c<?81V3-mz@XHtUDYiV{Y3!(4@`6P'
    '7gx+IB3|^?OZq$SZDSPpQGeLw3qhiEE@DXGWq0L2b{Y0QGojBOE}hU?U;|3iOa>-~bvrjR5+2qaPz2uTzVtF@C70;wfbtjID&mA)^IIZ8|22(kK1_+$kbdvG'
    'u4X9Gd)W&0_enev5~?Q==&_Z~`|%WmmWt(hb{hVjpJ^9mGqCW{4$yk$@ohuuw5jQ>NW*66O*YAh2zY!BOZQLWOX*W1p@D~{a9ubx65$a5w5U>YM399gGQS);'
    '1aH(pxK2(D20^N0O5MIE`AZw7C>WEbDk64J)LLhg1CsieGUkl+KHZke;91A5$e5tVC3(LTwp$<t%402bB32Jl+@0@qnS~4sUfX6hW~Tw0*BN{i*d`#qM71{n'
    'eC+l_V5aPEG(QC|OI8{lBF|yw5F?TtP2thYheN&-rP~|;<1jEq$y_tTZqOLg3(ezE@F<h7K>E!Rtmr%{%fU=*X79;-h+vulA3)spU{GSH=XSPY0DTk@A8P|q'
    'p3#`bA@LL@h{sKj;en>0+nrSKn6=lh`ItO+bp)bKV!R81MxL*6f*HFOYMjI6iU}gD6r8j?&a~p=xHD1IaC=rFE3kJP>lV#;xOLH-$mwTmOnK|rnYUEk;tl^F'
    't|GUgWTGI4sS#e3=veYlS}kkjPl&oTB`MH3Clcfbk8ed-;dYI9w0D=|5SAyj%$Z$q!<qRt^rD))^+p~TTzB~}Xwm<Z(<I3n(jo;s@W`w@J4%mc;*;j0d+Peu'
    '>6NioFW2t7Kps;;z~Z8P{JR0=tY`%bw@BM-A7AaW93=_S{KI_>{_9t#|I2)E{=NvkcK^V+_u^l^%SBp*d-PAP6DVUE+lB9)$Rz{OB=XI511!}pH=cR3XzPF;'
    'RIOZwyLu|pn<Nxm_2d#>c`Swu?lWNk=2l;FN8J}9@d!9_)<D8B)_)vwf(K<$>Bj8u=h8&NGC@+8&fzKDm14LXVb(jy-_d;x0oT?i)e)F>*X0-!dv5dOin}oH'
    '1b;B$!m<V=1#_#p>Du{6;D^t9unYf_4XM}j;$MYDXrmqRVY@h7jwl<p{ouN&xLvS@TfJdfC6do(^1jce_ZLlP){L+nA0Vv_e9ODOP^(w-gJE%&E7*I~8I4~1'
    'k3c$U#^c)i2{~poIvb;~ka8L9lCOv%kYp?(W46jb%TC-#ihf!sp!m9ORkF_xBYj$@apu#bp}y#Q!LrW>D8gUvPVS1ZCyK$q(W;3@n%30Mn~lpkVYllCkldbA'
    '7%!Nifa@&zIV!2vR0ejmD@R47wa)ZOl_gU;qO4s4J{prKesS?jkRiAJ!}6Ji8uqV<UElIWw*%yb7`xq){2xWlILgba^NyAJxlWs#qg#D#M!ghpBy4Xu*j=fB'
    '1vnPIiGuPUS*bE;BUL*a<UP;vTf|rsZgliJFJ4CBvr#r;c_yVU{bg~1yCL*r?Xscq`={HcTv6$<(CpFN6uh80W3o63ppL2IfbX48T^C%FOD3GbGkwUVOhXce'
    'AqAh$UJFq~advp_b;A%VUhLn$ytr@|YPac-swG7Z22OI3o^~PD&u5{litd|N@|j+Kn`xHD`OdBV;+S2QNyZOyEyZ#^Yeif`Zw%#-_7_HN>{kLFGB!ziHTy(v'
    'baDe>2eSa;1{DWw2(@DbBzC?s^qngOcosMJsa~|O%veq)L|Lm{y4Tq8lK=4o<bIEMk_w1q+T5FVTn=YW0Km(|4md1kX!xGgip3Ck&y;0l46MC+0=dO<=oq{Z'
    '>1-3`IuH+UmHnhfoj-hXI-2Beuu50!zCqK-g5-pn8B^C;f6h+gak-aw`AkSyCG3}^=hw{*UdtZUgc3+={lv(Lp0`~G_sTt3epTiLXur8EKBk+QGO<6yaZyV>'
    '@4#7B17ZY!=2a7j&_uQb$_u#8)WuR?IDC2HSxn@~=J3K>v8~FlTAKDX1E(g;iJG9M9$hS4{Zt`#8ImhA=hDxlC07pSAm<lB&mS>EvS(Y_63UuZj4^0vj~x|Q'
    'Z-ju+$8dS{_3d+R(n|8eu|Oj0Pf&-#U1;WC_{Lb@L@vwC;tD4;0Q<rLM>uAgkMYZLUvNOQ2s%j=nc>GX%I-mR1j9#+yr-a(kvir*){9lIY@k#_D5A%Z+K*z8'
    '?wRi+bx>LRMr;zZ3UF4Z04n7!@HQAa#6@Ztjhr7#(NPJ2vq$hZSo!&cloF7hHb7YZL&%qI&h#N+K?CXQ=v6a2C*|IXjCORIV)dWA@7aBdFDUBhP+_$SY}v+h'
    'zQ<U&EjV+ALp{6cusl~}c5H&I3&w<!25utb@tU*7^q{vs?x|HX)n1=-oi_|dZNN*+i$9*E-lp_TQ#&^$o2yu0HB^~lvl_H2co*`jc?MokoOZP&V|rqu{WcUr'
    '+NApA=I3H0PswAb4AT_#hd=U-nfH>`cJycXrm^#!D<H-&p232TXA!W&0V&VG5MU}-4<C==z(CEI9phl%HCh|@|1`41(&O1xF@#~&CBz+{zD#sQSZk+hq)mYF'
    '#qTr0j>ziLAoUrf1f_<B(6>SaO#~_z#V|z)_{YKEo#y84!ME&VHIMt`HkTtzYfNZ@S4_$xD#UYh?>9ywnM4VBE^CTmWX&EmS9Q<8*@0BdHv5ikZeWY~ql+L('
    'BfZRlQ$B5KI5Xhm=qbgcc8iIy??14vt1~;gBarMJ7`$9JYqo;D<I?Y2jjNg!hcjJzs)?1)iSy*Mc_eV85&g`6mlmg%A8q}Col|E9NPL%z$z>Y-^a49*D#+5N'
    'K9vH26REab1jjekDd5##hPE&+`<_iL*zNF81xQwJxC)m}QR#WgCQoJUmfP#A*}>vh3^^I`+i$tg3G7iv0q+~I@7YihzpcMSV|%8;$ZdTIBIFT)G|37Q)9&DZ'
    'lgFhB$9QpYc2rK6{t_SX#tdlzZbO0GrEu{0Uv0B}3w69c4Vzo1v3ruy&yVyIH@+C|L2<7=YsM3`$Nwi4vs9n*f6;Q=Kwo-M6cI5JeziEUmT;=6pD5A5&|Kuw'
    'en~o~2Evo%6ywjR3G|^7IDc8Agvf^%@=wWNF}@zzah%;w?zn~T84)5VSN1Ck*l6dnAjB<`Q)UWV&nb6Zdp^y$GEbd!1s-rP#1n=H)t?$Il`JWW%{F`)R6x~j'
    '#&(v!yLKL-ACQB0fllDKpLm~^MyFZ#A&<sfHpy8D5^LMIN6YU#wKrPdlS9IeYIpT_W=Re_!pIT%#sjC8*!l@Q!&KSIs0_K7QH>1}5or4%AY{i6DybN_g724y'
    'i*PvHt4lv2+Lu!Fl1qGs`7mQqHb(ksYt1yY;~;C{bw|Mt6ZidAvsLDoM>`a71cFFt%+e)&P#;vI0=d&G#{av<o{bdW^+gn^?@DtPoC53vq1KeS0D(mmt#CW_'
    '>r@27gGv8mH9+4ks}Z?qZYJ`U=#_1@>&S;E-ltNy=gG!lZccs*QFBJZ8FlTT+?ELf@*(^QhSH^1?t@O(0he?DZZ5{Vs4s~Ae+<()P#-4)_yPOj?q+mMtmYTB'
    'FPkC0HQkM#)`Fm)V&n2IoGOH6|2*dmw%9L=gGZ^lO&v;D#`_g~|NInJtZO@Z-w#Z!$o5g!y%QB!t44VpPcNW;Biu#s2+7x)XzhPnc)PQHqsa~J==}8AHrN$P'
    '@aRe;6(J7)1|0ru-9k#qJcPa*#bn_y|E2K7s(1akkDI0yWf&3#a+M9>)>-s+tzHmo&m<5#_NyLula0Bp!Z}*TvC5x?Pqvt&#`#;DBq9eu0t!P2<OM$!k^hf%'
    'YOIr5f?SXdi`CIoC%|hi*GUWKB?+X`aX#`U@<g;UZ@YAFddZ%Snu>Z=?0RpFZ{>c_g!YTVG)a!av#q5KQ0GEAfCd|MfBk8$Ibp}=A;43X{Lt3Tk25V3^~VNM'
    'qxFi-aDHaoVD~Lm5GV98i5uD$M5JnL#njIAvjTkDzS)sw1Rc0&Q<9eY-5#5znp=(v%#f}lVodm&5ZP9fXD_?ffmklh9|SBO)8;~UpLW2FtPeP*SRMW!7n{@7'
    's5al!xB>o0Nx?{|FDnzx@$q$hfz+Hs24tG&*^wdiF300Uc`G<(TehJST<;krn3IuLJ19p=)CAYj3V8Xg|2jZ%UG2Py1=Y8FTAe(@WBJz|w-9s5^GmBU(hn8j'
    '31y=5tArWpVb;O0hl4%M!PFO+y3{wC+b4<ObZBq;rtX4@DJ7Czv$x(@g(0r8TF*CP-T!;ASEFkV(`(}owh7^?!1o1ZiuCDIK7mm=rU2#;_bB$^8#bj_bjA<U'
    '7Py5uC(^%%`G;{$j?zhRl*9)Q(&#_`nF;!c|JaMjtv<i`B<c^F(X#o5pm%=P-2z}&c!qB|_Q5|yi$J=5vP0pXD%zA10x*B_2fMe!!A1*tv;w0~V1GC#iV>4n'
    'U>Y$hhmfx&i{OH!TndU4C~K)af-<+}GL;sg6wz~Q+`FPo8s~Ml#6Z_kNw!1hX<gN;D!UU@_`XueEdyytv8D6MzQ-L-J|Yeui8gA=rnD3OQ#;uOBxeBn!>Wt4'
    '`3R%3DTCiql!><yaVM3t`W;TKR~1?PoGvM=!K*sMenU;$!_bukY0{dN<Az0)Te$3nbY||7sGS+EA&?)7n*=5!FcvSpjBbK;#^ppR(mY~Sz(r5Dv^eijOCRx%'
    't>y}fzA}tKLs;RI5`nmtjGKX8cw@gD=|C+mnZ;zg=iGeifFwlEh&pSCE`SA7iz^4g384pAH{7~+O&lr;*npsOq8!5;RyFu)1X9+#(zN23-@Bo*yEiUrFyZ=&'
    'RR`7|>*D+5OFC4{a$KpwtEM4}V#Uj>1sETWMUCd?mtc-wdZnc_x&<mj$UE}c8>4Z-x%kZ8!UPs(hz{kxCtNu+;O$Rov$LP@UT`6OVES?1h^R`g3LHe`!H`0%'
    'eugiSHwSy!eI6rWItFHrl3K1Kp=NvAZ~ibTNKBW&;YG^}fCJA#fMOjNJ?uEtkkggFG#|GPkhxNWp3x8#Us4)h#gu(IC+v3_z8`gz{6KyjLCs{04UL85_Dx3x'
    '%YoZ<i!be#W;Bt@eoU|*2LC7xS>)%y{lV{yUS(MmsC0%FC-<E4rK;rJed9^i%bzAvxDGx0EQb3Vu>fkHX@S^`jDSy-i%y!F(tQLm#>39C)-XuSLdW~w=XYS-'
    '2of9S>b9ZKPb?IRNG~3k4j>hl$V~8){bYX!ex81ftV%tCyT%LQoMXpKaU{HB_Cl<h;k%n^pDzTy>MiKlIa?MaG$QtQL-^|zPHb^BuW)r@jzu8FYVj#~g*o`b'
    'V{v7otylCBh@=UyT{k3{vE~D_lFb<6o(?8!O?f*uo|gP>glYecrZU=Pxzg3#edumeBBQc{u1{*-?62OxXf#|;?il>?y`_<&ckx;N9H#9^Qo3+w*RlBP8ymun'
    'TqDG{hz)|Uiy0k1hcaz+yOAtFo1le?$iEvcYcKYg&61H)5A7}*KY&aOUz>I}`)Y3tNf1xS?z1yrgm@wRmdukv_v}J4=P)M3ws$7qJV0%mM_w5}_#B;9xqiDf'
    ';JFPM2~r%NdVRaAM~_VMWh|HC@7zi9JJc$ILRZA~J(<tLlfIJ;#zyXhXL_h}PxK!#*ERb3?Y?J36_Bf&A!guPPV=d93djM%ajZa`tH$r4Ja!|^(|}h?=oYQ5'
    '&fm6XHk1KRmPj7rq3IT*(l6{qu7}haPZTFnZ)G0Rxw62?HbSzBxJqMcG>aqtMc!>t-lsw7CywNbL|@&hT=_;bkDv0f((_ZLK!Y9kX8REeN=GDf==flwW(g$C'
    'aIYdlui~qc-7N26V|3%aqvDV(Km7AFmwHN+!kur&tNzx&mgLxyBmq@yfn3=l-9F5SgRjLj2SPnxCP#YLykf`XJKXTG1u{}AP`pOFl)(BQ`*v{;G77WTFGKTg'
    '+F$};4~m^sYsm7v4t#PinUD3ntYcNu$4dET$UFJN1z;C>ei%G7yvsIC_^??aW*iv2ox?#p(^Gz6gQ&977J4YazGe6#K$Ws8ne%x9aaFoKlIfkr_oHD$I0k2|'
    'JSF-zuiNGazO!TAL2-<s0LzXz>2t5aZYJLa%<IW%(9*BG&>Y@~@R+1sM^0VO6`7!DRMz?6h66^sS|-F=GEtFJI&mK1<<$+F6*fA!==T1kH>~kZNac<r=@N5U'
    'qUV!r1ArH|UK?IVM;l{GX+^S{s;rxt+IF+RlClxSqh^3QC0I=X(iD^*KVlJ9Tkj_GNh=}`gNO1!C&0V;1Sna8o<BaOuvY{xPBmX<Zd4ct&AHv7_g^;N^6-1O'
    '2spB-twpkeU(35wCpqmW9+C47P8<WOwuB{V-L;h5`E6KSd<54t{l$Z3mYah0FJu(I*Aej9!)_E_9U3`|df2hXcv%}hva`S{BG!&A4f5!UoyRc}NRFPv46Wf?'
    'W*|aWI#||*Om>`gcW$t9&=dfILQ{oX2`*tbB6_n9u5NNPZ*wsm85p5lKhyfNla61w>xUylyb9dAk@n%0{{@AOpTa=-)N7EChQAL^JPLL7BXeobCI{{$Kq8h!'
    '18!wyUr`(L3fx8mct>?>wamsHNxBe_3{i$7B+P_ep)xBb-`bSZxz+mM(kB&EfC(^j?QzjulAzOi=i%;`tXB+<rlr8D>Ai>ZS}c%&kT%CyDMti1Qi}?wj+9JL'
    '^EyL^e#bGDSQ6|-cL(Lc(4w!JiYO;zwMr0%f`U9q*{{|!WG1P_6ih0PKY)ScK&Xp1GXi@H*7^H*GRmvhNIZnoB3mB=N1<ja=F#aNq0tTA8|}ml$-0^Vod8o7'
    'NT47it7ESo>cY@G)yliC(`WsJyIL0~h0LD<%F<~uV;nkIWnfL?+j)l8+er^95=muxYwV_b_aJjA1Tg~q=0E4j)c*QX;Xpgom99+^$Ye9CKc81B;U7Y8djD)*'
    'JGG=uM_W4oHw|+DKL^W@R_AjA#E%S4%A}&(Yyng!;H4b?)0ib^f|_zKY$|{Pe{I|pylbK!N?vas@5EoR5yDUwl`+2u8=d>S8!<viM%4Z5y`m+7)Drh{cF$1k'
    'c4d*wN==&v%EQiaghvKFgpYqpJKJ&~f^UT(A`@oJj~9ySJI9DasaPgS+@SCvpU87$Pvc%5Z0=O4d2DFJ{k5aSk0Ag%Z}2w~1?MKmjZe<9IV>mpu6k!`o?xS?'
    '&9U5b6uZjZL3S4-s$zaI4M5HrYtiE(;1`uqfO%V}4#*`QnACpj(%0iQ0B)O9M$cCqkmpK>E}^9^#%{ke=x0lpHUklQY|3LmQxxs;E9T*<;8sV(F;D!CS+4QN'
    'p$}-VEjR}`>%I#uE#s6p&P*mA0%a)&YKi+KwION388RqQp{TxGTqKuJapHqNfG!$6FYjjW)nQ;Bmi=o8^I!GwY_<2#%65%}kEfIMRrEp-y6k7Kq4Nx&<|B$#'
    'P?||_#1<Rj4S^j#TV(<Mr1nKrCQgs1{Hurhv9tQ%g4TV->wI$UCu&^^5NRSIK_85tQK>SN=-l8V-5ig}(ALxzMz_}Ll(%t9h?r|WKh@K^5rYxE**Ko91q{ev'
    '(A)hBNl+CHFqsX@qg+m~$Qlyo7qP~>r0h3$7xF*IGs`$V%3g^WUF2ZWt7JvLwe0Q+lZ^5?mxb;BHU-v6+TY)pX5aasLFuZ;y<T8`ZlQP)oMu<lLb(R4V^vi%'
    '=Mc7!AN6Ef+g6rQse3WAKuA<5Gu8zs<7R>LrDmZwcY+RHI7GYfXQSE}BPjyOZH4TS(}_d5GQVMxT4CqJd@$fao8>yd%w^rOFx)ECRDK*dy9^!6McUT}yb23r'
    '52LX``k!4@#a0)W;4HE^7Oky9PRbgcxDB9kfvrnbs%TS>O?sZ<)#G92hBWRcNhlUQX=4>zw1T@v^*0W5(I=JKjW6ffF*P24Bp$H~%a6wqrdO|^F6S2i>k|<R'
    'e^A<W1@04<q7aNSSklB7=K8#%{`#wD+y`-K%r~%_l`PRNfB7HfXaK4redacReg!VU3eCl+aoF}yhN;OXe2JLvU%YWoAJh{D^u@0`l`jTaOf0h56{D|S6_C`#'
    'tDYqDj0W{?=B`?pq{C8D9u0BRbKOW+y5cyLMJbJYdH-u5BIrP505LANp%_mAy1U4Z-pFgwNvg6ER+?P}*}RIf3ZlM>?DpBt@aET@d8T3#Z9M7Dw&sk;Q!5N5'
    '$m3RBaFuNkJ{(Sh4OYyTG4Xdi2rCUDEC=7%n(2zf9m4r+l6y|Kupcn85=<A#c_zmyUXkmRRJRw2mf6d~HK&_f9Tw*?2|w_*4+zp#JM_j=Q9FwhS>qNOz%L-T'
    'oX$;X(GqOuE@N4q5GgEva+ryaI4y&?TQs{nJk7i%>Y*AJY6JpF7v<u&ZDW9fo454)y6DRTizC<qst{qUvA6t-fwUJm_CXLTJdWq<9>O+TQfPLwvKe##LKvEZ'
    '>*17<AkV|<revExuVewqg}nmrl2_FT4ezCb+jc;^<6*^3%L2?Ccg+T9;wRQv^hz1NSgc|r28x=hiTb)d-2HH{r*vj|rM>uV0DOAIX7ZbPrD9T8L~5SDMjgV`'
    'Ld?`6c50%89hG%5RgauBgjKL{SOacjf{;ZV^b(-*9JfMBGNn}?h=oZ~V6%CrcDN+9SWlOg$_g+4m}cK2hK&%Mnj8E-#v@1?156tMS{`zBf46^MN-IZ6ek0DB'
    'B_N6<CrP$<E;bjeC;?7I>L%cnLaqhT5%l3>EQEZEG!K@MAHCQ(Kfkt@Fr`{P9Vqg!`ckgdXtwL(I*XeRtr>XHU^o3#D_)$;rU9~{cF~^^9E+A4?CkV#%gd{&'
    's=6iw55?($+}R5s1f+;Wus%aO3x?GejPc*=Zv(5k9_x`*Xd{(h`m1^%fc09v8@V7m6v3pm?eXCCPi%3GIj>;&7Vgu80`(_C=;$=x;vzU}J7vHNUPrc&|DGYz'
    'fCj~FjOd2ea`@SeNZ(qZ@&vzfOq9sL?g*O)-<s>EYr*g%ob)1u=<2+Fy{5{Iykn%An2=kL2l>H4RkaAkAAxREsP9sir}Ryi+yUM^j)uReqY$v_O4EPz#vDJr'
    'hIZl;q#s4)oz{Pa51Y)5bPF_j37@OVLzCMFRzjpFMS-v^yk4l@MX-8B2Yi9L^J;bfgYZkLx3{XTO8MH+j`~P<1Ur!n8qXR5ccdw7v+8`JaJ#<7t|swNBtF1i'
    '_^}pzd0`Tgvym8E06)xuWRK>aU?w(ps`fk}>7sv|b1iy#IdSnVBxB|4T!Q1JdkHA;{JkVFjb{WQ-5w1M%1zj?ABvWyQo3thamG=J#Yb|6?mwfoVe<pbfgi-n'
    'iiB15HtmHO0q>eN%59;FDV^YArj%{0fxK{Kz15gD$6ToG`~u@~I4v=E{&qmxG#RjDspKSHpz!bmDb_H^x2<$fx87j>9&OtOr*e(}y*WbX3JwTkDTl5`7kH;`'
    '?y>Ji(D;_2Pg5^w54-nRVyp7sKL5+-8L*n?W}4d0TIrCzqe8b+!@`=rD+~JYP)44POL@WJ>Pl@i({<bPu;>|>39^_2olC=pHATa|32k%L+q>w2tqV(e((fcC'
    '4!>1lll&uNl3@V`WSy>DPK&$c&;fu&_$=%7iS&R$7&4Ja=0zC`NKIQvO+s1mT)4~y@@(*Ed+mY>`l==#5AQX+r8=Lu1k_-{JhY}DJNABta^d)B0Y+v-7GZ>!'
    'n<A2C>y-G1A|mS87X;7r29`SfN|O^MYU~zb5_QeU{9&V1cg-vIT!?%>TuJ4d`1q|Hi@dSI@BvrM16_d<>6H~?fO66lSiE$)mw#Acux@>v{!9$laiGlqITQF{'
    'IqS4hE4YUn2M`0ZJ0@J~vNEF)?2#wj<AavBjmheAEs2PRObP``{@61Z?J%#2s!U6n&@xWS!axWT9}&vlcX>L0DXDuJSVW+=G&i8X;tv%(vy;?+s)|5}_c2mR'
    '8Af^M;tL6)#+dDgmqL(aaXgF7lXX+Zit^B<u%LoCbOpF@z6IN;9F6J}pNUJyxC#TO_wj{MQFYS|IsB{;8+u)?;}b5Wa27wM?nH8NpgTzxEID&`WxbvP!N5l='
    '(u@*U^qIHJkUqiRLd7g(&$THZQqM+zK81K?0M5pDNV7fI#DprX6FVi6cghg|<?RJ?XR+L7Wp#h*ikX|i;WcDN69etCe8#_*A*flSFRL(Eg@zYOr~(v)CQH}O'
    'S(+nd4jyb@HW5Mf@8FUTQ|0eE??gv!56NW--du_gTuREO`1gsf4oq8FBU{f*_)bPT;DmWf`#k6&QEBj<K~-v-x8lUIJKdA?*3)8Yk_x1d^$wqzK=HI)J46KO'
    'RH2Wq5fBc0UjtcsR7>7{_rj+3gSQ+tXWRAxpcF|VF>fEr&}({J*SRFeh}RXt$}+hcK$x*0K658xtXhDeI0i@Wgl13=sOE4bAs7lMVa4x4I%}dbS~>>j>s-4D'
    '(O3TwVU9nET~RLqq%9v*46bdzoe6xh8UH9W0sd7mfv=@Rdo{v%#0P9gZbb8wpC@6H2JMo*?*{Pnw+@8JaO@t)*4%`SE$bQ-CE&SW7s)YM=ww99=I_sfn0=v!'
    '(p6~9a&(7Y5Zdzxp_Q%?DUxyLBcjuqcuD5@b&5=8KG3-)1hn%li(PrH$qm3;$ZuCoyQkqxl3OO3W;$R18vC5onASU~Wq%=f!tmZR<InHY18hX{8L=L)*y|H+'
    'X>TB7BUWV?NqM(Omf4u-7C^9k(rE!u28gzZNJUQ3d3*S^k>;hoW}v#!%7~8ttFOOdh{JDS=B{44iH-(Q24ue5hla=?Mr!Di@v$UEaG%a>Y$^p}#P)-D8~r9I'
    'PPk>kZD*+***|y_U^)_3<@(M~QI^^~wvy?A{<+j8Xy*TwvUlRv_gmg?WD+L7)g%bzT+x0vBZl;3b%_IB=`;X>a=uBtI(v2C>UCGtBD`08Rc0(YS^sl&R*5Og'
    '(ieTDDm#wjbeml2OVy(&@XW$oD=D2aZqE^Bgy^8vZ=;&{>7kY6!(cj05p~!$m@rAwI)947rD~@HPhbY%6|_t*Z{pOR_g8;g`C{wV=&*jkw^I`K?DFWqN`_n<'
    '>12c&t6Q=;Pb^LAG&0Gv=U!jJK%xS27X|ozF3iqeF0@ZxVU9tVnnFwN6kY7c$YZvtV#s5X%rXwUO(B2ayx7_Iw$PwF*K;}DzJI8t&sHH-a4+?cu+hi76Dr9b'
    '0Ii3)6t@97dHhU`su65SY|b3b?EpsFaqvJ!DPb**4J>JqQHiAawqT3g;{;31<c3~-M|#eo4><5uC500o1QnJ({K+f$)2qL7u;fz%%|v&h8U5pfJtOcpXZvl-'
    '1_h*8;mc_M<PR+YA0}=-2j1}_^Eyo{oV!@2uO>+u+p}=gW<Oja&`-Bc7ID?x=wU@Fuo|lbw<e=IWrb&7+EJ?#?8d(3dv@|UXK04qw}Hacwm@QlYuCkO96+P;'
    'V+PBsmrE<1$R)I2L9L8S=SxMaUS^fvz8IPX2_6bU+fnLN5xsKL9Kjy{pOCZ)*Oc5Ov%q)`T=5_Zn0=%nKKwRS;V^}qi)BlnZNtb57=v)cw}E)Gtg?)cDLKUv'
    '!1o;p-J&N=48B}N6ESTKc_}id8OAb9ZoJ-$CVw3wEm|dq-<HfCzBgO>Oo0`luj%+c#m>c#Mbic-ll+V$x0{2D?QS*6&srIWd|~%>K2(O>zhG(rOh@h82fqg#'
    'xzww9E<lgLvGOXob2XNAKjR_hj|FJi4B>~(R9f#bqHFmll}PYoUDg@K89ewgV7nx8Y!_Vkdd;Mjavbev598^TM@vPCSW|$SOD#Qi4Hk)N>?jy_g+YcF7mdnO'
    'ex7HBnBgBjq5*00mzgx%s(rYLiLMowIQLH@MO^RIub^*jzYsoSksuaJ1Eza`3#&_jX3gzzjq&tmuj&Q&qk1%gc6MQ#35^W_&=&H9UIX5<e<O1}5IDqnA*YlY'
    'GDa05O7bV4!N49K3HlnMPTol}O;@cs2z;CalRLvOUo8j+4^x`m$JEeV8wQ!Hz#NaF1;(>-*X%!d?sSwSutSq$NhB(Jx6^@|<ImV`It(u{K0ryw17Z^2I38-K'
    'H7Y-H-U}pRRvEXgjh^f1JWIv_(tVkw-nv=Q%;ME751bNrR2|LPtfc(v24b#&fpuJ5cmWnvoRQa(;YfqwqjakP7DIepyxA68@W(~#*Yll2P@9o1(Jlen=&q!S'
    'y9jl4eyj{5hq-EvF>T2RocYiE-nv}p+-w!SF`L+|hdLPCVxb%S1La@XlUT?X{gQErtghj$H03z4T~ctT?q^9<9Ygf=Qn^YeSLVBD+UQ*}jrQ<HKaHz~=<%a!'
    'rI{tfnQ)f!tPJAq`*G`PYdj7y_UT48l~(@1*yYW)O`NpLB~?zKU01_0IV&()s@=s|EH}8zoAyc9=wn!rbP@viaV4m$ki$!j1v*lo>dSLEv8iQFf<VfON)R3t'
    'hfN0oo<up9a^o0*MqX(hdp@W4s|xMF?pZ+A)}4^L7#lf%ve)>gRTb&(;P%RwZ#Wk)KK<kPa_&bDyg1@4gUYyraSb`Rmo%y#x8pN3*~XDC#6DE;rBb63>fnB6'
    'uc@q`#1>fCAn*8m$WUb$vmw(4zt|r4RN8v$<4VQ(c)SbEOQEn&;>jXpgj@7`T(&jZ?vJQ}O7BpD$2~k{;Ip(3E|ID@b(M!#(%&SI@|SjxD6vHi<(Swv=LveW'
    'NNyt>Lqc9TakuD8@+^cm&*LqIOu#ns6c|3-(7?44VLfym=*;O<;dB4;yJ?vR^#;6A@??~v=Pm^8nroPyjpsKAF9I~bHHi9xx1T+7429=hl)Qvom5GS^8jd(L'
    '(bW#xm$Z+#p%Wh`?{kUhI+CM^DUaTL;8MiEllm?Zkhc9GJ(`ZyOh;QL3@!O(hf-{nOGp7+j-)-+7Dq1iiVRVlvHgoQD~_uz^=j=^m2iY(iN#R$G@tU_z%X7H'
    '4e%H2mq@=QO?}Kp`QI{eT=Cu1B}}{ptjkVSL>86;B!O9o>K*vEmLG7N4%!by!b#vO3bMffu!Azb&Q~)Ir_xikz%or4@$zK{3<buZ^sS`t^3uMN<;L&E*ns&I'
    '=qI-%%7alM{%sePV!I-_%aN4fyE#ZE+Ixtw*~E9F>=<!f#^PxXJ)K?oV62(i%d4h(D7VmH;zM!$O|TD%*#WnT{M)yHE}i@ZT+{cTxw8k(jMd^GoI0c9@AZk*'
    'UC(q+Ms8|uQaIUGh`s?ARA3BK-L!FMJSkf&^az8WE>wFOO<&<mKv-ABguT0ZC4!iEXD#E+8Wh35<jQ>_&Z;OBMJtKaQd7XmKj21UF{nP`e?@Ckg6LS2Dl>PO'
    '2ODLvMnf^ag!JJCnT~xgKaJd(*dxj8w#c@ZR=Y&;AESPRQsPgE`Gd?g{}|!P!a~8rh;}5cY%eV~$7f*gNQ8^#%YrrC=Y37a8Vq>0Yjom=#i4sx{e+M&L<N_t'
    '9r>`=ysnlhU@>n}M3?>o#_S|=&K!I<3O04<ynFCCZA%-$JK4*5Yk`hy+AFVhLFHcq*ud=7uT+u7RQxCMdiEs1LUvn#y3>%qS1#FYWxGA~iQ+ewM$E3vNhfxx'
    '^PL+5$%7xC6mV*`!a7qwms@6DgGx#X@fD%@zdFk!>K<6Nj^FmmrsIQDhi%H=w$xDMBbd}j$NKxg5s6VoHDi^`=4dJo6%5PA5-Fi6^?OE<rkEQkr*p7s8{t?G'
    'Rra?X3%V>u3^vnnwsFmd(GHAMr=T4Cr`eb@yc9T?P3O9-!IUb1_G<*b3>Ema%`0%QI?QejPN$Fv0M@9DAyH*HEiRd6>s%jR)ytA`Sy?$evo4<dd!2q&42N4}'
    'tVzFW>Q+=wvj}nqck0rQGZLs8v%3Gy?2|SWlgICq^RV~P0*J1;e`z7UMrF+<NB!!LAIWpYtqtdP<40Hhq<(?VQ|n%RCN|h+8?4_QJ4h?>&MH5TIZP{|N~aaM'
    '4mAwGt$_}c)iN?}+UFn2ckriXzLEBDy+;?cpSJu?c^kQ1R@`|WHJ6mf&CDt|dK>KZk6SIa0?HEK?yrX&4+84KIzg(6f^+E8qE!x#^zi>QzuM#W{!bbGy{jU#'
    'zz8QG!_r6Eq1){B<fVZD;SOgzd+SI->6*)C`wOQ;o=pfrZ~ea3yBAZ=^GdFi9{ft_1@f~9&h{klwjggX8DsJ@Av!`FIbRH#!?+)E50O%K-Cr~nAI#_bvzK&a'
    '(daTD<mzM!YP74qXb??!%dY_RYRd7X#;q_-hg;5Va?4St31fI*2$0=s;uK-G(}Vr)Vi>W`&}X)5mU&&ocG6H*9k&*0GryD@w@5K>?}zJ|J}20+i@LvFhW~)1'
    'FYyHrPzT1zX>LB8Cdxi8Um+q3ip1wRK`{K_OG_D9at-lfm(-ScCz45B9EvbAOxmaV{`5B}ulyF*?}j$vE2H4D&l;hL;sVe|JOn7;5L!NJixA^4<L(rnHr^{<'
    'hI(m=5++=;6;YC-qOAvrau+!IOTFEU@tY%Ihrg~4*TzDgX&2J)Q31?^Vr{LLMg;LPWEOqvuQ8;)F$5m<aoMs%+-%fd_mD+_#>EJ3?r|Oaaft~Q-0WYmEwp59'
    'Wz4^wl-N-F`fER9^tvJe_zj%O!V}&TnZc$MONAR;i!8n$$$nj69$gZs@i?Z6VBXzIeDVd-7%h%$y2cN}>{oY2pod&~5tXCQgFg%M*p?Zn&F4zB%P>EgSu5Ff'
    'Lcr8a($?0PGo|78Oxm)Z)3zmQVOAV!uTC~tR2b4%DQv44GB`uU!92OWOH-!6>+1*>g%GjgFX>MF&&~hOJ%GWUFK$A(bTsk<rEoLZU0Snn2KmEXU-)!@1eStM'
    'l-JE%rJD;3GDRjX6XyqpHPJb<*7<C3#Y;myJiq@id)@BCOC+TGET2uf+*GxXL5w01lDNK=sEFo*Uy3@1lDK)Cakfi}Odlauuf~88&>lCtwciwM7pmC+&mqBQ'
    'iF1p3ZBn2F3P~UdVWS~TdJ4(S{8!_vsIDS$%wQUq)USMgwYRwis1H1id)zxB>c%n^(*{P(VeP6(jx6fRg@amVgnq^yyhkuoWY{gN&=vC0<Ky#3ky$jZVy|ai'
    'L9i*P1jHG{`S(HaKdQ=CWd9!A#b3Bq<*Nb5OD%^k3-9e|^9@uZt*CnZA$&V4CKd*{xz3N_7j2zhA{)|Oi)Lto@9x}hzApxYivr(l**&#?y`kKA{qQWCUirj3'
    'q-68iCO3#dXCH>AbC&;#2(CZBBIo!S*=;9Y&m}r|C?2)%P3>kFg*v*3XMrxJ2+kn-l2*f;Z=xEyD(C?*mPkJ6*Cz0ydQFT4-}<*+pt<(Qs*ewq<%<0p2pGPc'
    'ZU@fMJ8>UKjD9dPfF&k2Qyu{m1bODZsEKB=s4=ccXTD8{R2ZN;F2@qP2&cf^c;brjo$Zkkk7IHy0Wc-b!9{ssT7<&X8&><{MEP$ma3c%L+q}6sGfz#3@m}t6'
    '`=qrXgzU>4&VHWG73Sl+uwiA9<9?i9`s4u~pv&`~I_l$lb{5Nf;ICkhArzKe#t4cdZGSY2flhLa)*GA?dt6j`3C=Q=<$WnclV&-XlW*OM^@CO`a7KeWd-qf?'
    '1p8b`<sXE$v)>SW*_Rsy<nR1A4C0!oLL(qTy{yy*%w)~xq>4nvmM;BJQ5s*%DA|oJzWQX2?c?8{axl;LKBzaKBCm^XrVED<33io|9MXS{*XJ;kIrB2Lb8<z1'
    'WB4V%uae+jhS&Y5;_BN^_E{=WXhzRy`6UVj)tDm_0T+eCPRx`tz_Z{HLyVwjtrwi-IbkpRXaQH`)m`p>C-ZJ783?|&`wz4dT95~zljmD_EK=7kkdnFSGYqH^'
    '4BlKu3Qi*}kUgQlQZZPcN$`rhl(~G2n0l?ZhQ&Hu?w^Ff7?H<oX+F_?xllM4ioNbK>Yno(dpv(xul8nxLw=7;Wwtub?tLE+4cbAfzoI*sqFLXT6jE6SS%hyW'
    'UOhV6|Je>qh_j|L@VT~}o9!N^YaStbjg=5-NWQ!W9y^>oj8A?N+pYhHI2Z!lm<kIu<M=I_{z+OUqm_Jh7KHkrqlr8p*}Z@ZYbVm^G>&Kw)b~@;(MQwiuPO@!'
    '9Uc6S5rQ(5F!H7fD4lzByU*fgVVa6BHyj44_U_sidUS;OBIrSGab@y<&Y2>ju$FbG*<QIfnxS02egjOp*hubzauXK~qMv6Z9z2%D+T<}UE4G$#$T~bP;1ki*'
    'ht_;E^Ec7e1k4WYu2%+_qUgy!Kg8ca5Iz2qC&r+pci#ZHYu8ePGhE@cWdgmV=H5D`m|p~08A2~MAFIak;Nl`h<%Bi1?weezSQyG-DfV@YVBnsvmS1|V$p8s*'
    '__6D19FSE8*wfu&<DSQKJVy>C9r8Z0C@iVjxn3RI_7Wh~oR$>?*59;;p1T$M!XjB=D;PhuT+v?&kW>S?qlAkak?P<jW=dQ``xGTQ=i2JMLdx5l5^%2;-+s+q'
    'yQTqNoBzNuK*$V#ys95TW<lp|aSS4+yg+(`tE;j9p^F#-T(3c$d8zIiy|GE~4C%g!|8}k6t<Rn?L5SewYZ;(FYf^aP0s{s^{RN;0b=YfizuvGmJ@^b9dN>9W'
    '_>0%h?X|_Y_qVUyZo|bHXj|wJ32N_FEv(s*t|}`dHXW#P90c=&;~qd&^oPbVS#?2OL854*M^~gv{2^7kp%{r(@|nEZegw|dp2VZTV7iZVQD*xj_d3k@0x~e_'
    'x+XF8K0r*P#6#DnZLgNHGtPu5YoTgiN?lyQEC}5{-OfZ7g={yg3WSm*DxSi`9JNno2HMy@em;a_|4XnmN|26({txD`y$AfTII)IAkekcLSunnNEtKxq8m*KR'
    '2NEocNI-~raRrTU#)n2fx%!xY368u+)2-b0Jpst8#b`g|4_Q(;Y`y$dHa)Yh-5>m=k;%JzY#$8Fs~E@Q<FTauuZP#)ly@bH7GEm$)~Ei4Yyr+zOA)+H7Vd*t'
    '1wh3V_C*M}3Rd_cO1{KE4Yf+Cy0mG`HSbC2?rk(+<ISIOZYfp>63}w+(cS{R5Wd08p-cG=*~D~y@%tN7@8#)8%KH-lmr!8)jD??ZAby<(3xUKYLVBdRUi<8L'
    'xQJ4r8vq-I5tcc0Jf~krtY%p(Sw|h<g~fkffxoLvjiJtfpd-fZdsg_=WzDxWlAsE=D}cnph&|mK1a2%a0?CTjYDF?2fyO-|U2eodN;{zZovT~YO4n52qS#<J'
    'rr6aIvecR%O|32|k%j{{v;tCd2HS!Z%;rR}Xl_BX|DL^aGcb&X1tZ{geNS7}I|11AyUlDoa>|)RC4P@J0|X!A`p#L*Lf9YRrZCe)f-l#{ujYd*g29r|gt9!#'
    'igdG+i0=FA4kw-r?##YEWwo|b@y1?}9)Jdrqf|2?P6WC!j!%DqRvir75of!<P{E=Ji-wI*D}<*0@-kUPrU^YVn)f3L@Pof;w7^F`z3nfW0l0R`UMFSAg=@|r'
    'f%=;d@w23cNYc&M))SZRMdDOhOaSe75)|`?D=_*9zzjkbOT47G#Pq#0#*$ETQoJTw*7%h{E#^D6KmCr*eEXJ=@;-9$)5U6?PWD^z)KpQ+wwbX)O%KoXaXAb)'
    '+b1!zXa<h#3cIe-)#9l-DOSUX)b_E++j$2YF_08PYMDyVz<&4(R3Y+y!KW~I@ByTL`Kl1+nn$#rO=hr~ZI81)bilMIEV`|tvAli=>#B9Hy&6x5@G%-0BHgI('
    '@FI916O(M}Udmrg3!%>)%5zpQZ*i-G{85|q^r3!K&8u;ATN-%jN*-n}4&CuMpj-57r6Ix?T{a$o2ssYhx-cktpb$3fj=^Ml!_B;khY%5?1fcw}A_GP^_a>01'
    'O*OMCO@1p8v3Rp?*5>jIg@KN5QR@88l`!D9+Bvof+T4r@FQ~ni3guI4^3hj#=6?}z-2#+O6{6kSI9cvKLRgi?wFPz6?kvLXoVE<4D*swoE<YbkSe;M2J0!^u'
    'L1;8ASC(MnkVc~x1B$){s$r6t&IJa=+i@UkhuevG)e6%0^ob!M`n_Iu<%Dd@N9{uj`ZQln>pN&Ce#QV5nQ#To%b<3`BZ{xDRm+*+-OFu&(htie;T*r-yC8)s'
    ';#991V2Z}CHh@(Jn2IXH5_Y5y-vGDU5)$UwKsyw`;luu(ah~$Zfr`Hyd<qW-2Z}W!P?H<%6$n?Pk~3NBqaoS*P!dUVzG1igegr_<*r5PS9^*<)NM(DHbP>mM'
    'gZ^>ax(1d{O;*g@W&u#!%hzOy#?LG%pD9bxc|!KH){+nA_T7GvpI1Cn<=V9c?tG37b?UH&Wzxs<&j2vxcVy#Gia0-tW`|p**<s1g-tygxM=oT`PYG_yE~tCb'
    '-tF>)_ccbRxsAAQgYDaY>3crsg8jeOxIE&L(nX(Y!}r)<PcoqjyuYYq(%E7@FMW<$R;Ua#86cRXE%yUqRD|ECzAGzGLgNv)!J2+PbAG>fb+luVUl3q~)aIO('
    'PHfZ66}=bwwcU3$01Gfpz)>2^Mh1>73&xHy5l%<|B-DdgSMX<mHwU*{GGnq!s0&XJVi-_M1xmBsZg;KOr9l3A9uKDwr*u4|%?7VNy^fy-XNVzIdu2X=TEfCm'
    '<6%s@5Xz=8&T8lR#t>z?q6bc;H{Su;Tg^y|E+-LACj9g(vx=a}zQCS6JBTGTpz;aRbpz$~CEVl(DMf{985S0l>9vk?+?jAIu)e<Vy<>7i;y>9g`+RRO={bvf'
    'wV`^cf3;I<ItWciFfHpO5?4?R36*h>NN_R%Gp0S{K!l4k(qzc6N0h)y1H5held#l8B7N=!B}II_=~_S&7)JBt5na>qa$EF8sm9I=XLQ4QWrN)#lelhnr&H&9'
    'X8;@G3ZD1in$Utg<h#>F@e6D6Vg1HpIsdT>3M`)6`XX}?tVz8tx8t0w-?hL);hmX{DUGl#9Hp`VZqW{>n6hc1HbdBQ?;I!F`+*Nf3E+_6fj3kfGN<uf1#W08'
    'v#~PTKJz?Fp96NU+5U|W4ogBjr#$-Ol)*HHt#h9XsKj#q{?5PSFQ}jZ>eC<Vx4dNyXIO7Ja*=05YcLG>(Vn&!EGQ^yHq{azcsJwF`(k|stWmrc$1!)(^FCRD'
    'Xs5{;AuoWo-}Zex_KLAJbI{I0GKhpkcH)Xqsg(p>L&4b4kXRGEn<BcQ;@1u*I0d_(=Q8!9a9WO&=FRx&Kaw&O&oVHS$S@`c6g+feHwzed3V05+mZJDa0N31W'
    'nf5sR2Lb&WvbL0~)%pn{@qen??L3=Jhsu9q+n6b(#{NwhH&K}Qsw8g7WejXOn=ca^n0;jM@{;T#x_MOzi4QJ${!gtjF*Q+_jPcLAXdOViZRfeEq}iyO0Jmkv'
    'NIdWFoO$#etgi*nlKwAa=4}S0?&yQeA^?d&+r)kFRYa}eqJB~MZT{E6b)&JbiDZ%$>elms^)aM*M;SBMQ0Y%(O)eLdpa}j<YaYV>Q$}-RDZZ2YVZ!JZRUWa{'
    'C^usFr^q;&tSk*~`gL`P<T9^LanhxcgG%|l9r8ZA1_WE{=G>O0lF!F|l4@d#Eo4N^_zTm1N+96Q9{@NmCNK{nRTq3fg`UF`)qzHd1&bA`1lFP=<Z0F%Ln!~c'
    'Qixhzk)wnnH=e)hvj`d?1ZM9`d8!nfWt@>8;W@GqXvqcO5Y@WkC_w_n(BCvCRN|tN{|%7h?X0=H9z`)oOFgi<J|4GEI^RTlH4Vqw*ynZSOS?LwJULD7tKeMt'
    'Awq}^F+W>Vq)6W+;zszt<ijXzdB}6P^ma{PZ?%($QjD1aMYXsfjmUMT?@>@Q&%22hqf2JsjTG0sWI12pW9f;wj$NxZ=}8UZ<|xcEy2Yl;lKBvlQyia>+w3W~'
    'dLNp&)}L%_H%Dr^P!+g2A}%L3$((gb0<elwD6znx5gn?`@lQ7(OxH9Be{-<F#S>G3Xu!%mz|qItM*)}|GX7vZHa9l<wKs3LkrJPp=<HPI2d5_7KkLBc+gE<!'
    'hIivEBypU*>wIUr;!)S#g`@1(VTZS*!(Eg}5vo#91vm;AaZl5FNHng)HzlG4Dsp>9noHJD0N>I#UBJhGeP7A*3R#}sErF|N`=)rW8MIuJq*7zfa83mLI?c-a'
    'LDjydGl`Y^?5eH9pYbjSbH%IxVVGK2@piaN98rGUQ03Ty-*iR#SgXXSZgsi(x8-$G-qQLpPD4BH?S&l}35AWb!^~yTlqRO0T10(89RzZu+i9opPP;45fd*aE'
    'J<PY=Oy`L&xX#mDrKmh48zlfj{w~HT5GIO*3!`{&eDb`mHLh~afq)>CrPg|&s`J^9<niO=qY-L&o8Yk=N*JbsVT*zG8BZaLrH4jyhYY}!N2!Pg+)~Z4)Jand'
    'csUs;Kd?Gu;9s4X9*;25V7+_{w`*M|YF!eQ<soJDg_9+DN^ANitmRbdi#u*!)Q@GAb2K5!pItAq((O_8P%T$o2V4Tn)ZPK&4Cq%%VY`qL$Mt8E@8`<fCra`C'
    '5mM7h-Ppdx(A66yK0zeHJaPfUAT>CT+I6@v-z85?ug#D0T;dj`SsYKS40{psyy{prK%@ATr9|n=W|N6CHh-i0ywu{;k2M@z9bA)){p-WyT$8$>d%{r!(#~l='
    'WRjlGc}`ekAh}y$Jg41ZL0(hj!n^9H^a?E4iEs3lQ0sE&e7O;=XF_EXO=*kLUmwYk&6<rHoqtSVBkI61QD$!=s{7n1JaCz(t(wlvO+{KEdg|fu<eVgiUp%II'
    '-bQU#bpDx0tl#-^LH_e0dV_Pg;zJA(w;65=THvO(VgJiA1}SQO9Hqjjc0oCv*Oxr+QyX#lF2W||;*{QZoBf5)@>rqM3O2ehj@nn7Ob@^^$VkdCIRbL{JDDHk'
    'BPcBpUKbFGnDd^F&+p}ajL_pk1nB^cy4G%|h?~80&%_#rSCtYWOYhylM5IQD`QOVO1WlN^9^t}ox72!DUblTgpD8gmeyN2#0G|jpWa6Seds%B%9NyXqE0c>M'
    'nv?amwp~fRKG_Qtg5*ai0*Cc_LR=Phk@7rzj4&v@XuXOHhkDx(N~|2g)$gPKmWp-i@P@;yz8qG`!M}ckaC<nZ`8G*a7`=%2Zh(|0oIIEV%v`#hxt&ywRh047'
    'ozhS8&xGJ$XFF~)tIPu@wNuP&86^hR*TTrNhz&`Pc&53J51g*j%!LcmKzx=16vjcyYM#?Bi{bK!DuM17b4jWNy{6jEr*IJ{Jj9Ap=snNKUpt3xEOs8oN?9p`'
    '<m)$~5p(n5(*tf%Q*})3yP*GF!VTBhSKaYRM-O|}mM1}e{(EofU0dy5K0!9*QV1ed921K&M)-5$mFRS{7m}f1Rby36go&(nro=v_YLXc44N$|gTpm=DKQ5Jp'
    'zCp#-6o=qHAi5bhu*WqmGU<@{8X{Yjc*uzAOhc&ciBAR{l(}dSA@uXFHshobMMd-zltQAXPtgF|&JW+Ft~I0Bk=%m=3$RdUai&6X4;TH~l@GeJjmSM>q${qS'
    'KNRDaY*!}{mwg^9e&}skI!XE;L-)qgbgi|9-rylesi|Vw#tI+L{l9pqt($+qFg0k3xiy-z>PWQv`4X|*(px|@LFYSl%I~oSD9QNdiCDjL$%0EQ#@+|0df>M@'
    '2!RG(uRJ{H2XN(DuZ218fAceZevRs+e5b8;6~7P1GGa*tNR0PdL~Coa0;?vM((D0*TEL!NDBf}$r*Sr^pl#xL(q&CW&z}f_a;c-+OWq~da9&z))MzXwT-`M5'
    'hNaz~xBoPO9RA3#<hJWLtM!cX-AGXm+z^j1x?gjEL475aZJ^2j6O&20;SO@Fb=dm1;^}T1kLFatDnxaW7~IibbuQVvTwf%}k9AaY@1v-zriyJ^4itniTHi(T'
    'o&JkER1pL9Y>um1=9ScMvMle6*Vw>2I-*(SIh-pVqJC9{N-*&$>*?}f!rr6&(v8eM`AVo!G<cc~awG*N6qQmD5yZh+%MLEVfB~-eL1^P7MIX5SBYoy|twV8^'
    'SZ-M_S6=41+U)kL(S-OGbQXFQQdw;+U1v^tFuDBhJj4WwO7;hJ@G3#%v)smNzX=F8Kr^|<Yl1PbF8I{EwaUQJHnSDXRi&w6lX!X%%wNbf$rw#JP6eSils7S_'
    ';m&&|h^Ic+78g3GSHl!(ZovkZksJ(UWnSLdX)Pm)b`rM^qxG>-;m5*-z_WW=wWjRxwF7We?GBwsJtq@yJUUQoU2_{H|Le>SstWybR38Hs`Hi3}%GCJ<uqqya'
    '_vlmHunQ{@?$m~gOLL<qz6`cB8~uPODR^2jx6PxRB3`r*2U+%+%$Rr!RFZWu#FH2LnalFUvit)}Yi|$^?JI`kvZtZkSF;Hq0m}x>_~0TJGfDNlu%$r=N#1|I'
    'FV^Y-87k2zB8;DleAyA`vNkz?o@G?iysGrg&>B<&Vi&IFI0kdP=~~tRg5M7B{{R~M^poqg8Q`bu4Gg`UX^KjkT_}D@w*b<^FF!_qR#@s4Bn15>gu>KZy~%)N'
    'iFyFH@-CY20t{TO1a(!@n+JFRO;SJ60kd#YY_ZqmIcd6=v63A*pJrEHC~TFm7ZZdQd8Nt9Xj~JRNM^usnzLJktRr*I?<u~f%6zW9ie=#5=g)E5&Tt${7b0hD'
    '&P$i_DjHDoeq~CrA*79-uCjlgfllIsz~UM;S>>32X~#YeCI#$F0!nUn-^MR`LT|E?gI;ycRq+xu*tst-Y&`BJ98rDVy5vGRXqGf`_?Z2Iw;AG|r6qwU3bajJ'
    'yL!k*ycY}%uoCFr$bU;!WUeog`aan4D5@x=jq9Q%yp9<b5H*h34ks!5nT!?Znr3&}X#)H7m>uaOM%_IZ4(66#QQjYEfpOz=E@jKaz!206Dmp4_)L!eOe<SL@'
    '{C~Z=szsZ6T^9OtMZtFQ&`YffMoyKq3Al?ScJtxvaNN3U8Nz#0dE@uQ;<iP!J-sQj3f5Ir^O)oC@<{DyW-QO|0m}NhpWZoMyt=1%Fe7P@%)KTD@*wq3?PLsS'
    'q*3wfF!WSc211ce!;Y$1?)Xj0P8Hacm?XW}H=vItCHRYl<PDzSWn}wW7IbzNz17$0QPlezGvo_Q6aC5ZdZj=2J4FcH(rZ4m4kbF7#KR%@bZbRI(Nf5F1V`&H'
    'c&~04p@*lU|L+q$OU{JQuCofdAlI|NvYmV$66iT#7Lp;xfAh>+dXi~#v?YBefm|D7UlI#FaEvx6x2kB)xAf&l86j2?n_->V#fzdxT_Q&GI#g%B6NQ6I?QJ?1'
    '{~LN(=!E|QT>r_%7#>hdM`x>DMIUFJTmmOJXEY?QpPY4cuZ^i&$Z6jpo}kvf^41H&4bauM4Mqx@tcbejhQy$9NC?PtxWbbC<`K-wu~+>3L_T`-beKlf>-iM;'
    'Dg_?>xT$=qx`Pps+Od(L{0?E^Gv%T8!+$kBou+pZO}mEAJiP_~CnN<Q<5{u&C)IANq;BVGcfU&m5ho$m663Ouq<8GDLvW?+cbqvl^ku+*zxQQ*YX4c#lN<jQ'
    '>+@&o6#d<-gSW(l^<I)BjkyP`k%+7Y*txjh)_18YUGhxZea8jt?CCRI>F{VyDf6Pb4mdDSOSa`7qRPhWjOe=$KHVFNYaP3QvNa0fK4OU1Qk*YdL8<}Uiq$8='
    'G87Fp>zD4SEU2d}WhrTj2uq)M_7%vh)EGPCgAL@~1VwQ$_Ss79UfAEijL(CURIRvuD*h8XkpVcKD8h0opw{8~>^?EJV$r~n2?%8_8R-;hxo|r)kJ#h@sMclP'
    '`KQ*)XywKz2wek!mtqW80KzWuysRh&O>HFhtpfH;hY`B_I%!K`iR5Yu|K}UOS5!DYmV?n-5uj7C!-YqU6PtlS_p9t`ZyECuGXy=FWA-NJ9AL@?BRur7e}r5Z'
    'weX@%f7q!dJz86r&GS?<)H-(BS@xE!Dh1@_d>`FR);QYP5zrriU8>n|Ozey!k6Ox;Hlk+OgSDHsQcf|(-r1ru=k`dJcJ!lUW9e^*zbq<0$>vY;P(Uz|r1e}>'
    'hZ=80Z)N@hAK^{}&Qz{-En|+$Rzyw<kN|vxr~PEJ2a-xg$tdsk0~QKC(iVp&m5CQ!D*j3f)#eTjRhRwD)CoanfF3IQbe8qf;V<DeZeNO&7*TmgET2n9<z;B+'
    'Co+}#1w#7J3)cQtfYKZW=r4LAhpZNcKfy$3WEsJ*1wNVfN*iXb#X5pGqNsS-Xa&GRF2w#O=9)4Xbgm0^4v+KGJJN!{k5<H=?IQ0q<!44gNW~X4%N(cqUDB<u'
    'co4h`YfB!-=*bx%6E{!PKg0$t1*kxklD?);ttE=&9d}~0KD6~zt*(sMa|J0|X7<m!>lrbRfjzJs2qE=hKnNh#(V$T!N4Xgelgd=bV0weG&&>+I_3-9SN#Ib}'
    'A)XUkhkG_p>Jt+46t!3zLwZ@I(*fjGqPIy+!w?tR>OV5ZvE|6U;~bQmES=1n-3WiU2ftP<o@}~IE?IuV4pX@c_6y8DIE8%uir#6Rm>D-Uh~?elY`Km12$Apo'
    'Ux~2Dm6UhykDqx{>9xH|2X@6P^}Q~$)rq<gAOf7#bL*R~BiZApLSgO03q8n}kT$B1(D?Z!c_q0Y3$sNz2S_QJ=1;5Yxx*DdbkaMO15>3h`~^)A6@>{)l*Q_@'
    'R-=KnD?*vy*?ELV%c}H7QU-*;Q&^GX%F6Q!Lz)Abx>YJoIIf+R2-(kOY4&*tl_a(YRTehu=6c@wl+OOz{Gh>Fy#o`>r1nVk81Y5S6$X2n#AiZ2n{x9<)S#c)'
    '6+9{VoIB9;wC?(fB{U7_6LV7Tf_wYIhi-O-!ZOObZIHt{jL<9P<`S=A5W>D6a+&<{7`-Ro=lTzLW&sY{G=Q~k&>LFnL5IBIdHSVQOv%Q-IWCh%VG8sr0+OsE'
    '=?^`A-Is19upTA>maAi9iMRepWXE4rJZ8YWG`T4mf&mQ`Ro51YP*(7=EtzS=ezBm=^G`#`b)Rt%`6t<Fj4YB>_Ks*gW;d5&5pYF@dKk(e#2l6;{m>56uiTN?'
    'nOp|-&D(TW1nirWP~w`+U5l&03g0J7rp7edPYL|6Xdbz*r7CtLrSe_AqfjYyC!aJddf_i)f)#9<av7$<E&Gh5|HxKokXYbG(9fn~3d$7vJy=Xe_PpBrBmOvq'
    '^fxYj$Qf#(dusOWS!9-epLO?ScwSMm;8?MC`_qm0qRJ0nN!gT;7i8$~`qzY%D=<s0AIf#-2~EfkbbP9%lly~xhod0!SARcV4IN43HXk%D#tC=4aA(W5oUt(N'
    'ejcd(CdIyn#W1O6flB7w{-uoIX68eIy)RyjrXTXyX3CY`t07Qx>V7~(nQR@AGg_$PkpyG4vrH_D$~7t<SNp7=kdCgJftL(FpaF1WoQF^VTjb<VXv;-{NT#EY'
    'la4pOmNvKDX_f8Vlgp70T=DUTrGMVr#m)f%oFOlYyd@1kz+)CWUI5`Hlox=s#9Gf<t2qvB|8$ejd4tAI;ZqB9Ya147mc_3<6rP0%B#Ggf$h+as6;ej9Ag2;0'
    'Jd~|sVjjaBXxo&h!n6nGUN__;`i(f%3(lQ0rN@F@b)!QO{Gt`S+o$~n@5ZoZU93uqLew3o%WFu1A&?BDqMwYdmR$5nSyMJ*%3J-IQ#z4v#K@~oq?<s?1Z)uU'
    'LH0KCn&)J06z8YqU>7HsE>|`*^a_7C9FI4*0+k(5U&Wk$Bg8#we5SRdSEFTS=(JTn^ES1|^rT9NJsO}R>Sb0xHmK`7^_Jk<{3r&Ur0~TwYrCQmGt?whyEro}'
    'p9!PBWE3nCM+ZSh8strQiIlch{J!X}#^%4x($~R~I{x{%P&R3iqVcKyc!D9NKQ{B<(-y1|$*9eImZbSqxYKAcgUG*0S@9&<Z6ON7!<zRQYw?n4<?AO~>Cg4h'
    '!tcQ}!u<o`On^t&i+(VG8c!tER<htVMo$45XOZGoN%9Zx@+i1Zh2ex-?rr8HwwwdcM>VJDmNf`Xz>{TZ=JIZ($+gJ?kZ@W3d3@7xDGf{+OZgS~dOs_0HhQ4T'
    '8O&^Up^t*?@Ky*Ik8Zn8zpNBrQ6LA~paj@Y8?=02CbFQgV%%=mdBjF0-EGVmQ*!SBiyC8{n*(Be2JynryhYNC?TiR|DF&VF(6^sDpkF!a%Y%V&T?9MiI7_1j'
    'hyM6K<u2#Oli^UQShR!lmD)zpzFYkLV8;89xFWCcuI7qTxe5*>U%h=fbzQO%MbVR?)<Xukmgq(2_5xFdb!Q=2b_&$>2DI!;Y>twqa(-}R$vwzE_Raa)aFi|v'
    'gAfD~E;k;M(R*Fo9B;@171^8C!tKo?o;ehGCkik2@WZ8NF666`mAWilfh{!oq{JCTR>+>6Yi3*l^*X7*4#9Wx#u$G8ETh?RuEfMZAe8{T0oUm_x&D6Ry@8wS'
    'myI4hnnh5*mV`er6*932T`9+2uDRYvtN))$a+b-N9$Fnhx{UpLurY*;HX737B1*mqwlX3X8|U6}Dh>HU4K5RkNltv_L(K<5+>2H`n_#TSI+V!P{@f7HebUq*'
    'ea>K?e&*^%@^<~FQZvHeGq8;{f<8%Y_5cnLu7%I_sUzSqsbWEMWtiuxsIi#2qvTE_7fza-te}^FJIp(QG?3z<_CS;M(W!i;xbBlse?dD?umdC*YOLS+3WQ*?'
    '#KHyRRnW}wecO%yiPxYUMj=frz_#B{+DwUo7~;MuRVf(eUd{+IkOO|UQ)+R#gEqwEZcChqGt+qtQ(fv~f{Ds&GP*$Qb%)08W1uS3Lx@KLRd9|{7eHAKPYbjY'
    'mu$jt<Na(2q&`rAZTEv<v4kV@#YrDM!M6gLHWQD<A@U_jQG^CC_Qm0)F-0Ir3_A`a4Z6%J!8v}hI`iv`T=l!aM2kP+2fDprQ+}Bml{Pn_Ty*tu)m@~kCc~yS'
    '0<pH1Ue25Bs+jAh=ETzM$py)0>oj(TQ`|<R6;1s;gg^ZI&gA&>f`t7{5XoaW0U_5+I#<bCxC3a-f-V!TTC)@Zse8a?8S|8Rf+HNoBv?CAWf49Px}HDGfM{By'
    'O<{~C<Q4LwahYdgOPIP_oHxkP8~+yW0RW`=FY7IIpjq_Kcp=%eb)U=06$%DfkZV}-c1pWI`W_w;L;+QvZb;V@RWuRNEx04tf7@pVaZ9C#(%wNA6u(zbC1n+N'
    'Z0WKWO!WW(em~Nj)V-JXtiq50a#8*)jKO2)BHEBp;NPHBU5n{2ci)=&r<@6|K#eYKh@TYv(@Tzqp7)ImVD?v$We=ak;9KVQSPrqyV2-Fup^QokbA7JCYJDw#'
    '-E@f6xGGDO{|C{){!I_}rnfoZ`0A@;a}A*Wma3k6!tR*|Y6vU>7WvX`zCUxfH2aZAZ(g}|Iqcz2oLbIq6wXQT*kc8@2xDK<Y3=#6t%I?;tvN~H*DZURg%HmZ'
    '$WauSse=zC!y!@&0X5lARzGp)s?!!#Y*-$>_3dc>Dyz`;q7p_)%I$gCU`OhwSxgcWy8q5EB0XESY0O3HlF;nLX2Ff^@<-7Sjz6@J<=pGB35^*X-G0gAfbggs'
    'oO29jLEm_};?rYc1A@SK|LL{MtO8zj@or3?4kiT7@u)*ho{${K;DiQ!@H?lUslOX|ogXxdY?1|g!4QI{W?r_kfgk%zZzDRm`|IZ9VkOrShRDsCRb8Funfb&6'
    '`#ggvOho%tjdeqf|53gf*w5u&P?+0f_)mNX$CfUbXB@$icI|D_1~@en`EMcF=B6R<FOJxyvoH|^Ev&kqo+88PhFFs3%}z8}QM-tn4L;w|iPw{q5MRG{Oh?bL'
    '5Q|2Ik?G!Gm<K!a#7Wyo^H%1j`9bsPOzM&_rzqPrfe1}C{nC-PZBYUva>QnA;MVLnaxTi#zZ=wv#$g=?33oikUoVF*wA9`#!Ex+_AXFUYumQ8KFNQ3Unh;<$'
    't{h4=^K7PIjJAzW(8C2^OpKlxA*l<;MG`u)B_I7Lhx9$BUjixrRl}KuaQzL7WX2k6IlIoB5uHkV4}{=g+`S=^8nKqTcgB(hG*^cy6$-j1t9SD(i724hh8i_|'
    'Z;d(T<0ejq`E2*Br}&a;9w!|QePa~3_ecS4^^!oMPrt2#Z|(2Qz-N|BwsC<-XbD9Y2-k?y#_~bmv>p%o5Vgge)!fjQw*P%tBNCOg_vw0%40m!*Z_iS)i~rsO'
    'b1{dMNv8Tz+hVs?u_M!}%%oh3!@0t22o8_CbobYxg0-aS*W?*-lCB>lF#BOO*~ZJYi==k8q@~m!ssJ>UTy{lPMYw0XWn<2(=Yy~F(2^E%V3ZP~kNzVQyuc{q'
    '3Hyw0OUxj?WsEjk=r1CyAFSsxtkL>of&*;<IOi96e6BLETzt?Fv%h|)Wuo7SS6t^)C1rrpUd3SDb%1yxYZrBdz@32B%(2dBQNK7@j~RreDWJlqeL?I%Hg3SP'
    'kGksgK`D1i>yn9>Gi3wWzt>jm3>_GSB3PnSa@smc#zI&CiF9Q<z%RgmUabV*M75^CS1p0jO?||Y8jY7mdQXBh-gIJvZPWxQKsRm0YrhT~mj?_2(0I)=19oJo'
    'Cgx7t`*NwyO4r#XFA3F8lV=U1TMYN48VT=pJT+XRxzoi!kXL=Ud)RY-;L1S)cju;r1QHwiqT5&bq)yc|ptHAO@wtQ6XK48Gwv=LjL~9fEnD;DYwLeax!d|09'
    'Sqb$L6U@+}vbhqKHBrE~H?SLRHe*#0(;DWDAz+jXvsxjUCFGJAC%X+JC_cyU&MBs4Qk17+8I{N0^AYOaC;r8&x5%SGI!q%yeyur3A6jI_I3_<{o}vb)d%Ws5'
    '$aE}AcrKUH@!D%8Qey+*LXCY$cKOm^?8IGkerBu=(_NmjJ=zcx9a${UX!+{~D{tpdk|!vZ9KzCC?>i*PCc4E%@;(!xEb@q$nuLgVva*zrPwbUm=WG5pg0lsy'
    '>n6ac*9I0@og>Xb6heW#nH5QH18F6wh%;{|=Jpd?%AM_f`1Eeu9@KT-b~@GYbT>*F&&?6a*h!Lg==v{_)5|E%Ino757M%fza1X1m9Jymu4kQTzVZ3LWmxhO)'
    'BAo)L30W|vSYhIyA%O3vfGe!$PyLp{(>%IchL3hV*gqh?iWbE<GpV-?Nuv-<figgaoD8_ULj}bT53E1j>13|81fW26?{;r2wygEFhG!EjFv!mi=!}ep1H`Mp'
    'M;CP3rv?3Oc84CSBOl$)$4sa98||dOr~4Vb<34*A-=VMdklDXs-K&36Pf{tay8QGY$nn~ksJwZHav#>IUCKbEA~ZjnVc8r^Wtth!O4_2It8(3lnr0_sq9y~?'
    'krue#j<UjM+v!rC-}?$6Ak~)QtNs}n0zqc^@0+%`FU-ViKtNKq6)LhsG~&A7><>1GNe}*ttBDc6lFDw`NW-&=f&|>(D>JKr!6V{Z8%`$h*(SelXFxqiGl-S4'
    'k$JDSSM&Ld2d@7emB_|P*GU`CaCS2rS<IH*MP0nt9}W0K64Fo1J&{alA%4O*XO(BXT}OKC>8S}#<u4&AH_WHI0M+^*r4-ETF29l*7Owdu)b}o;;x2DN-|7$O'
    'xnlM3&i-qDcaLr0OC8$!-x+t?ZYj1LnXjiYBf@=!yOpeoXFhRra}O)zMG)!Rz3~R`1yp*>6^S!zx9YefIG9}!a=Ps-*a-kK^RFiVQwex264v<}aJ-#YYKx0d'
    'UE4?Nn-<P38S)=WM=Xg@Q4r>cnr{%n<;CBYVFe(u;q}kU-uEK{ywtPQ0*UcZKKPlLs9`{=9P7u2Qc6*5Dl#1!N-2flCWdB)M+c9M6@HZ?xD(BI^|j&}(_-s;'
    '3YAx*`)E{ADePL12T#)#+=0a6Kh@80gNlLSnPl&7Oo;77vXycUEun0Dzf$T5m7eG0YTI}}-L9ZAu56-b$=yDDu*JMDH6|%VaYoxl8P&)On>Y=vT5#p+M7sWL'
    '0;YL?*Iwf!V9W3WYa18ZcJct?y{W5Ox~Md43g^r_ylD^BUOEX0O=FpWl-^b4J-zjtL{8qL8h3%c&eH%tus4L&=V%k6oR^PdX0G5Bbd1Yk!MeVLBAU{eO+IS`'
    'Ei35~8)~n+=PlpkwNNJr(9ZEYX4oNcS|22qI_Jvp?^>=iEb4alsZ75KOq~|S8MmVQ0s8ctEO>P;sjk^D6yZh7gk){^>A_ymS`pGLR3=pl8eaeNgZdMcvg|FA'
    'r_re1;T)@aZ<gTgdfvo@nQwZ|p0`k1M^tMFqqf-IJv#kZK4P*$Yhu9w;AB7(4$xbO<F#M>vGTUFfl7@>`nyv#qUme<Zt$|iSAMl(o8dsu!qoh@B|+}bVG#Dj'
    '@0V=?av-&5Kl#~QA!KtO#>T~({+)u`ff+xl$!Fpj*J(@pqH1mO>a}I{=`aun%KnC(@8}gt?^G5B3GatKxCtV!G%t?TY%Mxu$?M7j@3L}4mICt!`o=5Orv9rk'
    'B2vr(*tV_H*Vu`-6J#&Lk{hh@2r=l#KS6L^Yrn&8@3qYyapss)4G&!YmZiwOq=`e2O7>AQ;S}1rVa?^AptmCr8Y^-k_*=i~EBTi29)t4f`{^d2yBmVU!eQ{k'
    '&(X|WWfy$Vu=Z*pGs!NwG}oOvOWcr>*K+#141D*_fi-`tmOpLxe{pTv{!i5ux~o!Ut23jn72I*4rlS2g4c~wv5AES$+3U7tsA?(f;QB=XTXJ^L6aO}%G)enH'
    '4-Kz=i*zZ>uJEgW8Sd)Qun;IJGjB_%O3Xw*b%54YgS}@^ISQWcLE?1>#k0KJhzJ+c&e3!$LVG>}^5LVzPh?9Ms=~64Y~z_nVUWr+Wf+$06v%b{ijoFW>${_G'
    'oOhP#?Gw-WZ1H?+Jr=Rio7ZhSDwdF<(E>%Mzo!}JqBO~Mx=ReYa$;Hcv}AE^Q${uH{f$>lij(c1DrNs(Kdl)1b3!#biHN*C0MbDy=rBky)87Ua+aeoX&KTL$'
    '!Q@-QmmIw!A-q2N^W=;^d@|oG3RKF${%dU5F{mD&GldmI%LbT+;$!FS%pz5gV%y~5{0k+NEAB7)YGLewY|0y>2Yd=#YogET=L*moo_tHJaI2c<%}#K9#RCF@'
    'Jc%umEpYXdKrT1HQK&*vw9)<`ign9j80PuXs;FEhka!Gtb}UuY`0Y6lVmSM0r1j+vv;nguCm-i1T>eK(;CrFS9yA&{#L?ORZ;h?a5_GN%M~+Gy#<t~$ZhI_7'
    '!`i%FKu(?o$>lrX(H?_y#BrCBx(6{+&{!~C$1h=}-j#$}AYvu^@&h07x7aufnn@#`ZB@|YM86cBy}}hWE>`{^i0z*q=>*(d!CvmF=vq><-QEc=m;CwRJN)`9'
    'zCl&6KtW9|tF2L7P$U>>_Alc4HyyzQmTWfyt{y9G>al{iRP5wGMI030tDP=!Z6ULgO1EwxyebvxFPXujAw*JtU+MYD-?r};K6MV%i@~wY4;GgL0-b7zS3Gw;'
    '%zF_&_L|&zc@1Q*Ju@2h>b71h5XcF{LX$)=k|G234X!9?6%xK<A22qj0|)>3^9wsMwg<wln>mnkOL?x8fa>>PkX-0z*&H(k?)yysclD!V{RZIXR5TT3IlI|i'
    'UE=A5H0v&yIstoONypEyhrmg?Pl~}GCfWc*k7rUput}a4+EUig%f*p#5J<(}S0s?T@^rO^Rf-128sBhB1#hQ25G<!jqp>4>WtQvo70ey2yB9g0=@Oh1vvi^9'
    '330q>3V0Y~VLHbT8#IGmY;Cqa#0%8NefpPws#{}OBHL{k&#hkCP9$ES>oP?P_I<uj+D+NZgm@}GH9|<172*d5@mhb%PfqCxQ@zP^OM|{<(c=iusuiM>xO}}E'
    '*A27DCZ-JiX*JZ;;HPD%7$vtM?wIyDx}oGF$;myE#r1({J?mK`p&D4*4Wh1n69tMc_bm{|8yiw}pf7<=CRQ&U*EVtfht;gq*@!-ga@7vY#?t$D{D<=w`!K9F'
    '-P`SFFR&~vv4|o3?IN~)#Bl@2gla1BL6O)M=|Fo@=dxl8q03diSD+n9lmYl=9!-3GkLn<sdBE?F*m%*a7c~7*wCx&k(CG<Fvsy?)=4i<V-|k>ebmXjs*HQa_'
    'hqmss0$<m@MjjDvJyrfy6ql;Xss$F@=iau=$qo!Z`ouQM$?)I}3H`~y@S+46jbK;ID2)E8jaN#qTp%!u{yjuk+Z>|IcJoQ2+B|55@E3XlVwB;1HAJ}&Gue|O'
    'Q9@N_?eZh=cdnaQEg~1R7GGscQ*@!@|Cu%|e<J?xe{e7gv~_#qX@7?`XSqI@d1?KSD5Yn3Lg6-}^bSO-kXF(XJNiB;vC)YS+l$;B!+n2@;<TMHcKDK3PQn(!'
    'e-Q()P91AbwuyS<R$FjfC6})57diQXhGWM}wt$F$uFS0Ffw8pzingu5hqh1w?bzf_no_`S=@y+XxPb4JQ+p<4nIT}HXWR3P(Y96`_95v*`<Jn!MV((e5G=iY'
    'rSq-U4K&WZ1pSpG%XBK3edC&Yo@dSBh(S+WU!qP76=R?8L{L1fK8`Kq8#PtO)u!~GE^;@Da6@0uUj>`~CN^2sS!drrT_pBA{wGvQBUZQU98M+9iWF`p>+S%%'
    'Wr)9pXs*{vw`kguahUKRbyBW@Ejmw8v<K#O4ywBfhLKc4d^`4EqxbrqQ7CB4-jFWI>C@{Gyv?~cQ*s8xMBAwVWejE4k&?JE3@h-k+JlJ<tOtXMiR>i|n5>%;'
    '-ToL%?$y5uEO?7*42BRd+2~ohrp-K(jC%@>i4YR=u<u!MN{2towfiJG<wz-)qtj2yB0M*SP0$$fHTE$G(ykym(Y&AJsE_JOQvMYJLfSE_=t3l3tI91%)aoVx'
    'X_-$6KjR46j1zYM7XtkFf38?&m>-#-M)IPWkh{<`$+1$9O+ly3m0YY*$Z^*|JZ$ChxvSKq88BUJsnIt#dVHg`Jpn)Zga(v|j6sQ@O_atC-E3|MC=|&wE=mN4'
    'r=PcF+07zKK(OjxUS?rTUj!GOw$(}w=-AZ$WHt$%Me+NS^W~eIF3Zzr=9ulPq^q;wt06n(KhU^*{&t#^30&YEK<(*^$Br;A;?4=-!4?qqt}aV%M9|!GFF%NC'
    '3A#<WS<btViJ$`YRKsQ>l;*p(pq9qvk~Lqu9mc4hI><H#d1CM)uL~WpLG19q_}=_pB0@^j;sR~|qoT4K^>kYQJuzkDpybE%KsqvxX=T`)(HZB;6;X^{W?!Bi'
    '@6qn9>WY?LKiVxxJZ6LkqHsd!cc*nsCqr+1?Upfrw01V*O3B)R^!hXax?1UQ(Ph$uQh)yY^C2Jd4HKP)81Tl_q~S=^X6?KuE!Uj5)xURc`0MPC%CVw5QjxMp'
    'Su?W2Eqy`zVDTx$Soyo#Ah}CmHR*jsl0)H4<>&;tV3p&t53N5E4hrpLn<8-)d~i1_Gn^<K&&HM}2Qo4Wqu_?dI8RPpx|(7Q9a#u&G}i`cQQCVD=}F<PNFQSl'
    '+*=-QhCt^<zWJ2`ntCS#`KuZyOa7v5tWk(6UbGB^(!+h${Vr$(YZ#m|#N_<>=J3$OT+^$_pH2LawE;F=LqLRZxP(O&nCz@=p=L?om`9a4FRZmhK#BfXsh4jY'
    'e776yoJ!IHDm`)6oFGO4LeI74^F5!3EJ?d9|0CENrHUQ22z?|J)EUa8ogj-iN!zIPe_f{oNgLg6Nx~lr?1k}}o(GECnpFC^mEq)PFf4Zme5m?^KE&l{Q=583'
    'ABR*>v4|sXHwJ11E3?LKj~$lz^#39EN4fjmF{N!EloQ$Pv*?p0+=tm5d)0c&N2tRj=AfV)AgWA5$on~Xm~4=Dw;-Gl!Diz;Li<>awjh#_{>}^w<Hhz^G6xj{'
    '!tUA8Z`LQ7bx?y0o*7t<G<<d9DC;s#O4aM3%=A?vfyi1Vdt1y33cDp&oXMr6H)MdbWdk8I7~=Wl-&E^c1+b}7Cgv!#<eYRVXwg!g;$DvdAe^YyJ<xZro&Ha9'
    'aXZ89ALcLUqeVjj<aMs@bm!;Xf~6p_NL^<}sf5!t-95vWF&%LO{hskyRBb3glbG-wXysgh-~5vECTkZK5UnQGtqK8cun(USY*+mCYhK^GeG9h~P*<^dwu?{s'
    'B6CDBT^5&Z(@Xhj1R!@G)(utp4oOeo&!#VfqlX+!5pCaoxRurJWu0yJ6jb@b^2H2V+!3|y#sz~kfS|qAL(erL#qEs0pGhGuK#&cqV~+(o;=)CFnz87+>0~PU'
    'NbxakQkC`d!mS>0TQLh=OWj`uwf_43%pU|C9WI`1J|jzqRuuU)NNQNT(VoFA(-A$b|4VY_nd8JF?>-5mmwlF2`cFF=fz6-tQ8$NF?F~dk-V08w5b_Uw#NEdb'
    'k2UL3{?_HzHCev?nw!h`a%ZlECxi<5?%y}i?&(GJMo>7d?JD`g6U$lKiy0e1jZZ&(j5h+o>&8v?M-H&Uz7jrWuePbm68G#xo{?_uixSHBUU#IGRN^Jb{b0K<'
    ';>~z-_NlFyf5m=)%~vG$pzdo}F+CSi%cE-9B~hX$gC>F0?+OsOsV|_yNZ#60K-OM9dqq#Ve26gF>nd1>BTh0-qjII`m+r)(yvgUW2GuEW&}NL21yBems)_tx'
    '7Edh#Wk*eiBdRK52wHI{LNZc{&VUa+?ATdEG9y(C?ML>P?Sfp4m39|Ow4NtBC2d%<zokVCuEw-F!Hp?r%AYS(&>d1_=TEYzoL+JUmhf?rT`X`JdbMEqt+Q{='
    'wEjwYJSt?r8NO!x*ABfr5i&~5>xhF6<m9zt%W7DyKBmLCTg}`%Y!og*OtXUWF?2<(wNGn<`X0rpmOlIdS`pis{JKX$j>R-8fHD{c>BmLJB2R&Oj)p$3r|Wn<'
    '6{l(CN4_|ee1clzJ<kOEEE4IRY2WUw;5ZuATSUK?U@fsKX|0?ax3&gv>|}dS!NC$*&V2wL<vGOt6sA1zoe$_mi3{gM#mJ7J^7s3|8LbEy7a`+SRSy+lF|R|R'
    'Lxows7DDBsD7hJN>SVs8bPi3JHCK?Gz7Y+rUjmp1)r{tIAW8#$B$NfKdHYnkBm!zS2+vaEvep!UMNeM}wCr}f0|rvD!XH<MihdCC4p{$t1-2$3V2`TxBJ+d{'
    'dongT;lCyvYC;=d4zJo85LrBpE~sdVTs{98;D6o|&iNm+Uv0lrKYl7&;0)fu3PAK`@}d!Ih!~GXIzsZ$C9KNvZ>!*-y*Fk+`~-3Y$j_hjcuhWohzCShr54Es'
    'xTN<9!vYK{Hwd{V{fxHeZ#BM)j3;7R{q0=b^~D^*8xvz~eet176h8w#v_3uAAyAq#SN|XJ<{NCT2ixPI&;<s6SuH;34?9K${~i!o^@!b;V74;AVK2^Z5nh#g'
    'Sn`f6c6woU-hz<uQJPs#JE#Um1Aj>}x3{qc1lYxS6c%zT9&2XZTF;Oka45{2xb^9_ZkGYCe_dZwyDc?=(rqzsoy-%=Eacug;ex1-c+xyDu>D;Ljo<h;k#sYq'
    'eHMr5e4q)hQxfUJV`cTo2GO&Om}Y8RdklU=ia?4*Oy)~n1wV&K1*fN+d0ewcl;P3YWO}*bYf41R1DQ%5errUrC)TkoAnbD{HZFO;r0r3C@yui)o_9ch%3E=b'
    'wnNUl0A+}Z6i**PjJaHa*AJWladGsjAp{;FCX8kTb*c$8O5j~@0{W?2<T3utI6_~6dChQHXo1{Ug%Hxgh#Q8}MP(__3*9+iKe(Kp#&F2xl^aLQO*S33<kkDU'
    '=HL_yNLA*S(5W3587n75ln)vhX47!_G^Y=p2Dvmdo0#n~@5*=131Hwm^9k~N7Ul$aoWqqzH0Y3CMOfpw$$4_~8iGBpz{IK--xbjcK?)*Zd;_rw*YYp5CvXAz'
    'r(GPK4ha-sP~)D7k|C_?^#JHD*$L8|0#2%Qx7u5+TFLuyaEI=-YlIMT-CKuRG%eX%R-w(GDAw6n4j?KuI{Rl|8iHBZL6S--w+df~Q64R}+6{l_lVsA3si0t~'
    'u7ndLmRF0*DortwkR$b6t66r6@#k$_uS}SiL1-z8=>+9^o8IK#DHt6`m!`5SRU<r--WMH0xvn1KJLV~WuOlYQ1RanHIz==qYpLIp88{kYq{rU($L2zGoNN*C'
    '_%-UT?<i|Zkq1WLLr&e@E(uUSxP?OFVfehzjUN8D*N6XJWFReqHF<lo++)G_(kmr#N^8H}@qjQ1@5`TEnmvo6V?^vjCCs|E(`JWXLAD2<uyKqT!;R(GQU|Wd'
    'N{bU5ZN`}OgDtd=WKWcmM-MYTk&-Uwq~44@KPgFEg8&q!-}|{KFO}a+o7)A31)DcrV58g>c}y3@voT(POp})mI|%$3TK#dyzIGa?qh(GMo_%e-3XA-;LTC=~'
    '^)ma#juabbU3crQWYl)rtEnfMfQ}y#MOd#tWAv`Rh>*3-pa|n;p?gz#vuRUt?DGDlC49|!>?2mH&_GQeieb8W&V*-mda*brpthXHg|=}NL4-#4pDkt^^{1vh'
    '9-4FG6ixTp5}vd{%MzY3)-Y0n<Xry1(8>{ll!=~<;LBb8{`wtjK+w+As2!+JuuG*SqpLf3t4#TAvrkpyP&UPQE~;?eYHRE3KitY`%2aA8A5C5_{GISB{8Pc}'
    'KwBW30yifTL)!*iXXK!$5;dRpN*L(2u`@vMAStsYI2YL%k6>aVL3_pTL(Y@zVU42F=cKpR684r8Lz6MKwoO)*7O0;JGe$g0<t7uas9AN9G0`0!E!_xPVFFE}'
    'Zlf0@ZYpyNkgkiy1^uHo?ODm2IrRH{#zD>DWeKvIsJd$c!U(%eQ=}@Hs-G_{)^p*)m7yeE%+g(1|Fq%wo*iRs$V)kh(|;z<8->S1^{Z;9CeFNiyBi9)T)49;'
    'gpHmh`5#S57=J;GTq+_><f7W32vzOKys)5g)8yA}d06CIo&niAH2{sO=744jUXlu+#G1KiUvWevQzSDNdY95cjrUKyqCah>VWih;6PI)4K~d%d{VAga((PM-'
    '$VlE&Sp<^S5?JKM`MSj(LFpdw#<)RQBr5nNsF?N`I1H>$h=i@cgiSK8Rwy78^EzU+BJaYi!yNC>y6|~*mk4;L;MJEdR&!y>ZfLdE##*Y>1^bAW>aOq=So2b<'
    '$2W;B#|?Kx91*98(2>mn^a^}xeoJ<~P{!_>DbzbjO5pa}sC^NwB&+LGUT7#}86zdV<C5WFV@8N3-B=T~tW@N|bO>Rp>fFaEO9aDE=gYU*t)(YoSIZA)&J|e)'
    '8hC09IZH^zk3EIw;@XZCy%OQD2Trm^D~lZore-Erest?|JNG}T@$k`5#jTWy5Mt;Ev66i6+kfQPm@?7Y;UtQsO$@jNnk5gs5k&vLvC?k{&-|Q4Gi2@UB!r+k'
    'Bju~f?y^Xb+rv|6>jq_bhEvtZ_L7!GXxiOVM2zuDH9}jyR}dy9xL_z88`w%RyLXjedbElq)ghH_kz+9pfS9)wY|@G#e`BodF}J`CH|$TM5<--mD46CD4HFgW'
    'cB;GbP8j1D4k5U%I;P#N7J>aNmJw0RnB^GB!V|s<=BiY_Q`=Z|((jeCw<VY@NV5Z*!x0PNF#ST-on4R0<sh51dJ1oC6nf?kfljo%mDd~Q16Ip~p)sR@9g8gp'
    'HG+@`hgrUtI4ouo)$h*@Buj4^_l-_FWu)d;b||4cy0<vW>XS|$jZ~R5m)I*T1i?#WX?ddm{b`gJgY69pu2&}@0it*qj_RrxZ~T-fYrgj_-9MfYoN(nLXP(me'
    '1Cd922~U-VpK_Q4LTWG$?SP8=?-<kSTV9)Jm;)brhGK35)^zCrb_wLIHS~Jow^PPoU!m<-hOAv*L>Cqwz^Kw6M4ZBg+o;9EwJ5;33?IlO4RDb6Di%vru$WAt'
    '7KO0DCb}MP)?})W;29&eQmb!JJlmILgV6jr_<i<BCBhwkCjJ$({Dmubv_>cAys2Mvs;SM+0!I<{2uUL>060vEgC|A}HnN-J^;lszfF{g8HxS*GcOfn2FD*`;'
    'LL<-X(+eaV_DW462Ox)U_np@{|2-9?f%EF-#6X!>`J~;#^f)IcFW1v+&r`ty0`12Dk6le$DA*MY9d6BKc6P(4*E5JmJt<X9VNn8VhQ&Iqs}L#PmId5g3kh^e'
    ')Ljw5O+{EO7)++_hDBQe*u`+EREfv6GnQlbDXV~mz-c+MHtU^PnQL3*4qM=IB4+b13acI<okmVU^S*FZ&DwF>3qIGNQtp|6vWWPa$yR_HDH;o(!_2$2wXsoj'
    'U{{A~>CLu|K`-FvUnq|hH$>JfWj*oY=}rfJSAlr5lJMSN*^FWurARMk582vH>vzLhLQqH1Zjx{d2eq&gfOF{KG$Cj_8f8oV&U14;U^Re=MN{1Sa5xTbxz9e)'
    'AyRxe6gw5ViL~Fo;tbgm%UYdf5pU;~fqwvhZ|ttg9%+MH40M<`+RFLuLlI25Kjo;}$9t?_4g*BD?i+#IZmgb_)S1ZjV6C-QrUf`m%_|!YVWC~B7<dljdZHqF'
    'D&6!k8EKY2ZifP{y4U&Quu~cH&t#SAb&++u@ExrT6Sw>hDV(+YrhFyyYoj=#-8xFRH&iQwofxz!`la!Z=_X;xjv3DBrJlZ15{l=FK4{2{5{|Q`9gnFBBko16'
    '@wNGth(V~1kocY!^YIq+UK7Ju3PqWey`ehICfh|v)<iGYPN&o`{6{b|=gTdt{6E(DpV4&9R+A~7q-EXSsn33#f|y7MyNIN*MTip8kw4?9#%)v|FOuYl#EbkN'
    'ue^5l+`<HaZ)%Y|h&?kwo?(ruT?YBCbMiRFYICAk)@L#sfrOu?aXQ@~1aY^_!A0EWgt=s}X{M<`8lbU|5#zrMt3FXuT*w8VS7tXO&Tq#zhsDc$$~%NBIxUqS'
    'ZqRem=kqUPYdU}I=6$-ek&yeCmFRl)>78$0-Gn1!uXw6qmI~$rC#di;bgTv#s|>MZ9*u9*7v1|560@j(n!JlV3XXOdC~V(%IKCxNOj1B_*t<ZW@|W==BtyLd'
    '-q9G{4)zcmRs=#tOclKq@npFfSoo|&z5jYGs<{4uFj<f=6HCls8xp6R<ov0Q+B^p#e)ByfeM!O``_=f7PX#Fa8|=Q<bCE}!6i_&fAEEfjm#?b|A7SJUx{;Sx'
    'oPtjt9$o=Q1D8;3Uyqwv5<(vE+AW{b{pTP6+}gW6(*TPPVm~(Jw5Bx#A|{$)D@C5rk0Narj_G~$>g_lH3)q_95!?djGS116$bY>ap7YACu%?^cEL7;`N0Qoo'
    'Q_t(i40st*l2=Sa&(A0cCL}(GVp=k+g(`8aNSrU0exM6Owa{`^vcpxp#^r&Ik?EVxpTEb(PzSKojf)x1D+yc1lOfs{O@AotbnvAyFtyNT6nZ<v>#(sCx>f@e'
    'l;gfs&K9yGn2&)D?0Gtoog?udtnhk=@qu{es^aLCM4m>*7Sq%qD;GkN&!ZwdIUHsY6<h^(4}QZk;!RJJ0kjBSfW$j9m^Ztk%~MKeE+5aEi_YaLQpDs0%i|p_'
    'OgdW9t^d`<s643Fk+h+4s69;4vGMhAg*}s8X(Q)D*jV}wwq}y@gWcCYZaIx_g}6-$(5ol(j;KT;11?`4ZQV~BmiMpULRaUr#XFHBP<7MiuCrg<V&>HjPpm3J'
    'v%HfB!G?!kJ_4{aTkHmFDN$O;UhG*9Y|;LD<N8aRhU|E{2yQy&n#PKN2m*;NjKdTlO5%ChI)bT+AC)byxCp5z`+_AAN)5MCl_wwC=YCDkBGMcG@TQL@R^1y2'
    'u~f9(4>}8-qa{aepNRouZs4U}w(HxwAtt(i=tBRpE#Z+w#MeBsLd#!)QKgx^{FC!+Qn+`2K*EHcmB%_dMUB(2S!kE)G*@mn1WF2;h|GPv#Wmx^gRL_$at{sz'
    'bvovI@KZ9A*KLgWmJOQluiQ$(N<2IyPMY=&;@%qoH&Y-yd2NZ+s=saQ2BDo>3d}XAx)%+muEFx(v}nJ?i+3`7yzrT#!#w+E|9%S{wLOn%cXOwn_|rR@i7LY#'
    'Qf<+%T^z#4h%^*ytpvSmM!YwWf^PaSAc(2lprsv$Z8%r_mF8%%kY|fpD=6%R6>R~`C0TX_zA(nNA}1C#h++*-o<5!vkVk(UV8R)=l$9z9jiq(*`<}q7j|-Bp'
    '1ViY7NCA^CJhdB%HHwiC+4$Qv1dJM#(>g9pA^18;5vSi@n8(+%z34E=@YoEU852S+A|BHCfCmVP*I8APJXuS~8E%R{l_fIG2^{x^74QHAxlWcpjDn~|doNnp'
    '%Xh1rf7udm;o5ujRH4fgO&q}&F;P0lbjEbX$I&#O);O$Z+BnnfzM@R!6O?xOz)Zi>mIy)ts!5YqoL1l`yuXkgdu;t<;GM$RgylNW-i?CYIssEj-r5@n==WS6'
    'd;QKsrXgGpO2}k%p1(lXV~E>HUvptyd68!su~?upUF+DjlXRd8#-8E49o7#*s2fLeKBb9$I(I~Cu3+$QeZicXnpST1CX0#ohT>;`>nd6qB$z~mW*H;H?W$TR'
    'VghW;+dOPGp^w()X^<Hpq~{v1=WwHUZpNhLVM`Ff)poINy3@@?Ub>LS^2ygfIHa2T9_Of(=b_4Oo>~GDDZNScvqr^N>$J#PQ&5W=iPtna-y?G*jZYjzr!NI5'
    'OS<v6@}5J`pBB!9{84Nn%4X{8RAHU^r6u}7<!Gv%(jiftJ^*rT?1CxYy(c703N)Q;aq=xhZNO98d7joOi9otxq8q#HU+_0X6^&&R)G^-q>ACqX7@`fR@K3dH'
    'q?;x$$aWRH%VF)7pY@iQEMgdAu5_QTxNF<*-17x}LNea7gZM5bo&k^MH)v)wQRbyJ5#})yU<NkzFJ`h*wh%JT(qU6LZsdK1Pr9W|%TPGRnNM)+Q9j5SWoLQJ'
    ';Yet9AYt)~OTi5fchGuWHo|4mCN|l63ylJr%L9UlKoSCj`u|QWhe>Gr`B+%oy{YE${|?hy*-i2s7a>LvzgQbQTkzSe%b`hNpUIOr6H_6ATqrB5ac3v*Pb*SF'
    'M!FVJwF*)`8yOv^&aPfdvy>S#)#Tq2azly9l6p2XUSmO%#f#`WOugjcPb{^N4|)x?UlY)u@y*Ci(!(S45Q@~TavKL1Akd)ISwmhMCB{811AhKDH7)lOh+IQM'
    'v{m22E2g_*gPD(P_z=HTIA<r~z-eH6)&ukf@yeA6qcup=*&$UtXR1J<cZ;@uIJFmysv!tu@7zTKNLJKFIC-Ly18Y1pYDnxc^1_g5Xlh+^_qsSAin*>(_TG#5'
    'WdjW;8m>ipRFk0g@v$hoqng;JZNWVyv{6gZwtu-!n+M*BK4)TmkWU1kgkwgcaZ2-po$WQMSF46Z|62Q40RU}wcLSOEcYWgkZiG9*cfU#K*>RFDXLXr_aRkQf'
    'p-={L+9*Dn1HmR?KSNzEET8e-l7Y^i0{gwxucxL>E|Z2@1(V!<Y`1mimv?&TfeW!sJ+97JN#kjQr!HEUee)q$&5;)3^_!;EOtb#&*V<+zDs>NDtgxu?ZyC1F'
    '5blnxuHBbr;+2_M^l&;r8V_`<l`^((YyFCKy|TfP>!&=RBHDK&ZD8e?_^~{<Vz_x!H{Rc-s=FYa2}z@{o&Q}r*7i1?V}tW93P)`P70eDXUA~gOiS^v!yYi4&'
    '+_<LcT}n@DYC|BUm%3RN{N5vzA6ToNS+W<ZI>x0tJRt2)`gepozMWr*=87)~gFk?=m?MGSOxZWi_|^UoTkj!`)k6ie?ny1x_g)M2I|J<2o@=NdnoT%Il0JCT'
    'cxWlx|Co~)-{>xtqLR}a&Rt8jhK~omaeYyV-)5NnOEL>wnXL+@rWtcLOij@o#51z6o^*=iAKmw)q?Q9LXM_trQfA)`iHXiSKs)86!?$KQhh}G4o=y#l9cO*D'
    '+75ixCV<VOy>Pl^&9ODEG{HO4NUEoF8iz1>p5$}PBLsVq*<}=tP>-R%P~ZKmzoq!UXJr%__Z=D}gGR2j(|EA7=Au=S_f4~sy6RH0HFT%+%gs2khtE*@B$c^@'
    '5MGQ+@Zu=f)|8<~nL}IFKyD08<sb`q3bB@g{HiYapWwY22(x`JYg*+$R5^g;kpaD`tv&Qv+2m=OPcYHHth-iKYX*lJtwo<^q#5v?4!&ww=msu#vciO3684GX'
    'OL)@m)WnY|WklhCTd>xxQmN(v6so(VJl5mJP)gpn6<V(<#K5g1oX9L}&ZMHvXuDsxb(OLCOMs)?TjEfi7^WQfsJ1|Zg9EGxrA;A6_ZB7O@?m-9b*dEO1tz{?'
    'y^tZ0SeC`?d2~EcCCz}lL3GU?d0c)S5WYE9bp^wY&L<sM(a3Y@!sF=-UnZMlhy5p*DN?|0xX2ia|6@Lb2{Ro77OaiR^R{L9$NR7?)uGU4gcua}oi@c$fUJso'
    'H<+hDcE2|!?Q=+Ahzp21DVnP{6d+GFn2`wNCUzGHTZMJ$DRR9sZKirgzRyjCqfo~Ejn~a$Bsar<&EL`w)VFh5{$je`=Q_O1{tqL{`a$hl+-8-Y&%Tx&_dY|_'
    '(vRH}&Fo<vF3=w~5C)p*grem~m#`+6ZB!rl&!kNHWfXY^s#!7cI+zjf2iKr9wcsH#_={x;KB|3$W7Y$t6kmlAhQIPu6`Kjr-Xcd%tC1!FMyGeVO4J;}zjvCc'
    '*&|;&knDwA|H;K3s2xRH6DSWeWDnT-NshMn^yS8Nfgeh^BFtIlp4Z|?>?I<)#Uecd&qrxGjg;^kd1cWYS=PUM6^v?htX)cFt8FOz6+~L*W5LpbJXM->2_V^p'
    'KJ;L{mre5vYO+8GCpKY(_Nf`KL6ox*N%5$>hf+=v>%P%%qpZlEoJSa6u`-BTEJ%ld$-|3_#dgN<FxzopAUBB8OFV2HMqYu-z=Mg$@V+i9hOkBvk~maoh?Ym3'
    '^CfGMEt!Bs&BfFT$_o^c1|!am3ic|=76{^>aXRgDKC5`~+3f=RPwJ-K%g#an)a$QL87(ToWx<2}d)UjE%Q?t#KiTwZjLVj=><uz+iEuoKL%)}=?>HtF8g}6*'
    'eSuW6veHtpw_k>%bLd#V1hT+6Y@yGbuhF#x0Fsi!{t$Q{=MsphK2{v>m()3p`3&>lxW|lSA<&a1R=TK<OyKYQE^I1lm{CNFH`q+dTJP$g)%^gK_xZ|#6%<m)'
    '69RY_7Y|Am9Zw(#CP$d6HK_c|zySSs$m{*g__=9h{{{o$ao03}T<%MmsP=7sG6;2o@qO+ahW)<q9pbv6BK3>auyWN*Jt<mzb;8Ct4~6Jo-vRg=X%xFa%dkCa'
    'B?OrTG?dpqKyms1L!G<Zn>niuGvG7e&Hr`u?b+FGyEVR#cEQduStgWqw`DzSD^|`~j}S`eS#7+EJT$+{$!Rg^;xgL}Zh(fDu(+fXH^^$jb(tGI=D!@sa96@E'
    '1cvuoxEOpu%{=k*pnNZM)FV9d+<oDU!kUoQ-p{%{PVe#8B$x@z_t_5hvN^pqvv4Z0*^UClN8qtLx|Hdl%=qt`uAkoFyr~}2jFqkEjEP56|FayT@TD1h9*+;q'
    'pGL}ebKJ?xx<?CWLloB9i~5-@*SuC`@6o`jcs%zg{qCyH+=KYhYJ)mY=7U}5cLn_KJmWhIl(<N=I|@?(-flfj9XIVl)%~-<?GhXIqgZ_pHsJXe5C!>RCr}wt'
    'Gyc>*f29QSv9wL`PdrdQw?waZKzv#W>Ovp7Wj$$RJlG_@=8FLM<cQCq1+!+ch0xv8DSZUFS;+dQlGv;@%f8*OdN+>!R+?q0fbyEv+-u_qLrRa6K01cklg++n'
    ')l%Ia<q!VLvp;QU^PgLG%pQXL56f%yhOt|`Gs)c0an5E_c-(s5)g6NjeX1?n!1M$X$k|$y+!NYHt@;p%LijCg%7D_DL%1si4fMB)6|dGY3#J(?8_Ms`J|XP('
    'I!FfKkl~%<zxN+4<d~E*{M3_;=xPA?y{Ohj0Xc#2&uF6aOD~zlnMIfUsKD|cEw#GpB(k>8?8nah0sPwTBw8?-EziU!Nh{q8nLvr{;Ul$jeJkl}4kuZ`as|TV'
    'Lx#3*#k6s|YmHgRDJ-Xp1`mLQi1(uR-~78P_ZjMQ8^)JSN7VoCNaA8{O9;x60PyI{pE!`x#$Z24%D=P37o95<4^^iJX%SFX-ys!2Wh6~(3^6IztlvUL-ji@i'
    'zH`rLE!AOk-8C$a0A5F;OkYTe19zmUhi6C{H`HXj^R8^p(Hei}`*xXpMX}8g*X2TXg1<n(H|x8Y1W$_)TyioPQIcSJGemx%=k66&AOu_K;HZoF2hX9Sf>KL8'
    'Ov66i*lC&lEg5)Y!FdjElDUCNIqc-&p#8h^aO2q^Qf9QTcY{!Vq<rMa^2#XZ)ZLs-O8B1v2Zt58swV4EUq0Hu?~>>Go47Fu{*|pEF*gBzjcKT|tkE+<+w<Z3'
    'a6lS7W_vhS+u)Gn#}Iix76?<{dOFb~+>__R-Xl*IIX|XytNwNM-wsqQ0p%E7;8bo(^r|n@dF1w>D`@=gWR9mPa=p~71`?iliwO=Ik(+0Uk7{9R(7(zWlQpXn'
    'SOc4+6mE5AH}~379azIBbw&okkOP;tt)pwL?A`-9>|q*;JFCfUuantzPF$adDQGz^e%wx6EduRinbvK4q(ESX%H;G8NMytb?S>BH$?v{aQ>SSeyk|TPh6<iL'
    'VS}Gjew(7>IFN%j6mXszNuKa{0j5R-rVJj2)|zIwo{W|fAG)N@xL5v2vD~}?_%AU%wQF9!xTY^h!eA1guAZF37yiL%5Egu4P1T3F!ZQb3p^jZri{=7tb{|J9'
    'YJjY;HHpYpw)cSBGI*E}X+RQ7lUeiU#TQK79?t<4zY%4+yBfNsM~<3}DYD0JuZ)>sgw^~C`xL8<DTG+n7oN9`V<+k&tFDUt<3D|0*u3*4VaL0)L|T2d>(;~T'
    '=|dZ)dhSCk!XSehq8}`vw&b4*CZ~9uKbW+3*5NQ)dfhH_@+M`FHEUOb60eod40h>{F|a}q7Es%0V}__KI~kgvTnTykX0TwcIRtCf8c<D~ZF2XcIu6ihw)_Ro'
    'ahCadp)W2qq4tVC{(8zij)QPqN6#$(UvAM5-fFah(&dL%MU2widcuZ&8K?=_+;<CT51ejeh-o3l)S8Z(20;1G)yjoIYKBZjWMuEiH`c`~g*Mc2PX}Axf0gSm'
    ')_@9c<+3ylxTVb%>?+vHde_M7k6^i@iORpn?&?4PWP+kq%NLL2>yXInRHrrbd^ov1+}q!5D%Nh%wzXd(4jWOxFs^Ea&D)a*9>>K=kyEFb`6itTK=}laFjNU8'
    '0|@t|=m|ZM&MVNj*@aV{oQ|e--IW26iA%~3;~W_=+$PIW-beT&?1KQ2eLwb-N+2V_7G<1Onp<Di`VjCy#?l1|u8kOX_&8W*E@~HI*kq<A|BUA5m}m+BB1mki'
    '7z8BjR*LOIX>!QkfsXNuQi=|6QwpX}{(79(_{>WInm3&MjT(#G(C^#A^?uJ;KrY(=6@dAis{L>N=AYa<90qoY_cA-$Bt5}RxQo9e6fShd?}Dj^f(<m<dlK}M'
    'T+gKn*5$=QZK0>nK(WPy8{ugJH|y9eKMS+ZUr%2kDp~OAzY}bpo(W%t97(WVx4i+PIY{wi5AcnWjR&k_s$|mG-m2Y?hsf*0`9t|>AXOa^lSVAtJ3Jo#zW^91'
    'n;g@`Zj3b5;&v7YybzT8RL$>b{#zS>o9@Fk@hIJA9o#L>c}y6=P#QymBt=<bg_HCG3usf=L;VTwo3`r6^~KfAYSyylH`a2vK%Jc$I<#Vga$;0&iYL|!&`*@w'
    '<Diqgr{t%%RN$P#k-zn?B6Y8?D=eLP^(Rr@0AD^N$O-g0hG?<>VyM3%7I!dtD&%hD=SqrZ;3;oe9lKahUg?_0Z2bfb`eTzas=<Gw&0DevDt*lqBQoXhVQ+q4'
    '&TB0<q>6iHrR;U9thgT0cM;H?jx`wfM?C_q`=ai<tAPZI0eAk*&CgtDfO|B)l726JHg@cT1O(A%GIfzo%*NA?<Hm@wNQtPYs@AsZyf5~i+?R)AI`<HA++Fze'
    '3y+CZ(MzfmY)k>=cXeUrNNE2BbG#O1C$p#H>vtdQycN((VNjp)0w?U>h(}^#3%jt3BgjB_fxsOvQG>QeT5v4n%hOZsLEJ%^$5`N4iG!qUOZKF_DI{NAM(QY*'
    'I~H@&5q1%7Td7UeIvhsOW7cudf<?#6&w-@y2QIRkY_6j>XyxLUi=oHe3Fa`|6qiCcayJM|h}}CQj^%S)vjz6+H^t|vB9>R6=4l-W1|mDn>r$(XXh8)_OEklV'
    'Cv|8B3c!4^{8Cn<9_g07OY<nYw_b?c@ea_NQ(4~Ypuue{c@ENf)^@1GjG<;dcQ=ov2qG+<oxjkP*kwiK5V4w8@|tBMW2#bBo(L$EFUPrypytYfNdCK_t@GBI'
    'sbiIMJT6`kXsCkkc}=Pjj{XCEQCvR?ws`^|gNZh_4qOUtMvPvlyS0S@7f3!E)tsJHm1M(rXEtcpmHONwzcm(5{dmMjZWBpCPtJEm6+=A<{Y=D+>q~_5Oq&8I'
    '`yQ#Jv_t`ZB`o=@xA=o-2dqFki)g#<y>>*7UK+b3PC|iZJT11Hcmx~8je7VDCV_K1TJX1Hc<9`%zidGkfUnm@3dE{qqbvC+qp#BdM1BrNfVa}?21#xz&k@}O'
    'ZzRl#UJrMsnGH<3$-yalW3Zn$ShTrn?^=+flUH!zlb(KYJXg$;syzKUorxAh6fA*yLsZZg4Gp5{r=AYDZ$)~qq|&MVC<f0kAK7+xTY3t{y@u@I3T_-(yM1wc'
    'pP#F|3{7k+gDq~pdx!0A>bv%5FeJBe>a3I0fq6(cyMMD~JEQOVa0BAmq%75%y`ag)4rTA<O4mpfSqXt(+sVs~kTf#`joY=5D8ZKnz8{>}F>D6sxQ{St6m;_g'
    '&2>I9!aWtkNJL=QPDY_jx_e|9E;PRqZGEn1B52$X1;kPt8;k18wirc)H0kRsN!c;ZVR+-bNDug=iqqTqoU{0ka3(9zQJd1g$c1X^6Km7w*Ed%K{SxPf<%Z|1'
    'MA>OnI5Cyl6?JXFM0<wu_%Bl_su^d-^@2O;bl9hb&i$FskRhK9G^->R)Ce!kr8h+ev}%R9Pk?j<-Vl7vBG1Th%2D!<@U*qaK#Ff{D|y!sa+ygdlLK)WRf{%@'
    'wtslM2pfb7!2~t`E>yT{p*~zCO(EdM`8}Bd<#vHW7+FTR>WxV|HodkTT%O=9;Lq%qpj@(ob{^3hmEG6NBg>5QJ%1kgo{g`Qa)prNcor=g+hJA59i+0z2sH*E'
    'N(UGqtOPos6|XHKWb)luAP{iu1|gNiZa3A(0i1Wx5VYas1#l9!vs~!bfs0A{GX91}s3hdPsr2p`^SwO<{$VA;!If8^NZ=gV`D?+pg}-tQgv^;_jdA}Ib@4~&'
    'mAHv?wYJKb($0Fhz^BST*$n(Pz(Mh)Nc_Dt7(&ENFe2n{4aUcqwwbn4A6H$Vv<x)q@4VbM<{~=59$Qun?lEydi7hu^iNNSCh!O3>um@H}V4R9q2#0YXsx+fa'
    'D#Ayp6hyYJ{9fIj+HCNbP0J+bC6;I3Y1E?7C+_fnFZ(EoFN$ln_ruziOga3)M_g0`$y&T_1*^TKtj&!(zk5#H0N|dap9T<9E<1PkviQfs+OLF(Li$>D?G*}j'
    'f<fmq!<8i|{>Sp@vJ4_6D%mw>1hZ+Ub}z%iY_b@MBH1Ua@rw!Xzz=Zv%z*{&+CL86{P)Gd&^0qywt_VIHhKaak|<XTb6pV<ZczrD3!Pj)Yl5B=1)S87L6M79'
    'Vo6}Ih73Le_1!`e`t%tn7!2|A9jQ8eQ41g7fAc#wZ%NLbD>EyObvStP`vI!(yv00#doD)2=7uF2l85@edspt?fT1~Ovi>Z+K|&0;0%?!!Qs|lN9zgq^AT4V$'
    '<vKRmN|^U;+1Eq%>u{EutojB0rz1=#@vm)Vh0$JPY{s3D4qTLkV!<pkf_wPW?0qtf3_JJ@bWSr>S%B!K;%i34<Ji{o>glt4pZ0iLBo<(E97Fmv?gGBd&afXc'
    ';kwF5>r`BCK7lcx<C4sS@oHcl<R_7|^};naXx6z&7L9MAw)F>@fDscz)Y>v_fIIayb<zk{Yj8o4O_m_G<(0J3I+h&Y(>F|7MoPs#j8Jw7d2YCS{TFFwvSe*7'
    'w69|_?M@bDr;9uR=0fi#T&dLDeweGuB2o8B<AqzRh7jxU)S=eluu1T*g|4k)y;%}K5*A*lc_6e*@jbeM4beqlqkD2@PR4?Ua?E9+P>*nd!tH6HJM5nHt*6^j'
    '7OTt+L0lT9loPIOw{hI?)W)|T3hsc$ddnqcU^xs1DRoDvpr?M)xLb=J>V8H}5eux72d~SxQzJDeD_of>3f2DQ3>BZ_>8kK!Hhm;7`ab9<$WHJDwLsV~^B3;G'
    'kBe*d7uWy*ySDd{E>wST>7H#SbK+Rg9<nSNg}*bxg(8Yr0^nb5C@04!_wx)w`+)zr8WZH2h;62=p?&0_oKV?<p({iC9s?!r{-3UXdv+3*RNTh>?20Ar=!U0Z'
    'Pr!&w%k&m{=&t}2thyxwZ`E=mFB#<OoxL4f`63+*&o+S;eB>lS9U{viAEwUNXT<~NiiETF?BUJCN`3lUtldO_Rig8(4?0^9`yVn!WP&}I;Yqj@G-4xCF1xqr'
    '5dV^Du*eO*l=O>q@7{K1K+SEZq$-iq-N8z*`Mv7XmG#`4_6++MGMP)x&f6DwuzTOBYa8jLmZAZE8lN{Ez5es{EV3vEV8`JWC<^O~)6irl>P#AH<`j{yu?k-+'
    'xJE8VduAg@;Y4g4FE<%{+4gt_p$tX688}Tb=+*1D6H2;tM~xQPW6;E?A_I?N_~##2|6E!sBoB4|HrccOeiaK%?%&_RUTHJf9X0CbrU}hh@yNW$U!_xC{0X_E'
    '8r0RpD5rMJxgWqfg}DDJI9&{oY!b7ryjqu5VyYg`g(aLV(-Fz5+CiAFCne2^e1#ZA;nrCblMwu&c+rl(=`L2qp5uHx?_xT9nr>mT*^%nkMbjAxfTS6IF4}MD'
    'K(?0Rz_y$gbuK?iXu71#s6McR`-Qy{>{kY&jA`8ZjMTi61L@x#FrP#9tmXAG&NP3MwK}!!JHxFcnJW`yn6hy2<&Tw5b@mzjR}BUyo7DPMwOAlZ0_=%7e9he6'
    'P*w4D6<9y5Md#5t4+XV(b%2uJv%jS6*Ji4#P_1t59&T)GRAX>R)lWJZ#ZN)ZS@sM-x>Zvhm5{=IOpXwb^77QANRDi8q-fz$7R%RsCrMD)$hz_>0`c(HiIvup'
    'JD{^u;u`Qv;cg&o!0oUF08_ew24G4ck?Hb))-7zJq)WnNmcFOQabdrb$g=3rV9gEe59rcwIYfKH4FB`Xsri#km8f#K7ZY+MHq=7bGG1;&`^P2o!_vETNyE#$'
    '>4LgmSoo#o`Wj`l$|#i!am?tOvuMcO`{~NCJ+&6_0p*W46SLI@D3i%E*e+X6^LD7&%a~-qb4J!0n5m?aj6;6!L2O4DwOTiLG|vx3eC-F9BDb@N&%z#xk#N^D'
    'qhyfTt*wCH2nk=k$>Y85d5qFB?%Z3XU6+g$%FFh>fXk`*Np6|76}m>{%>7XBm^5f1D8E;L4*jdbWI7q~dlXg?@?Y6ZA)=_UNLk?Xgc^6U-k`PUB54dn4gIMy'
    'mkU2!H-`L}nsmINwkniMi2b}DId|t+fnc$&;v+5bFiZC|(Vu$zTz;FXCIpw;$FQi+z>dd+7!c9j7-PI=)wwwY*vJAr5)Xkj3<uaqg;QUo8a&+d0o=<5h_>I9'
    '_FDlphbYN9sHu`kEwG;JKx_%VkZYdPiEarqg?$OeQUpt*OROs*mpS#t!XZJgi!8{a4#Zl^vd>^g{@Q}v8plyvS$sS%<{CrmE^or)1U!CGkSQu^=+pU+DqhD('
    '|4A40O8cFG3tkV1gBWoGiGG`dc>^w^_17N&MTOSl(1>(9A3?g~c=JP>g_HEk4JoJxfk@i}qD7Cn1xra(H2UTIk-KYK6Ni(yaNZ4<hbd%nk&t=PrqA1j4CooD'
    '!qmPdB^MM)qym_k4O`cerht0<PTtwv!L?IBb4qEidQRrgMz=%1-j|Y0UCiJdSv^WkVD%XevSWKrmKp;c_<a4ej6avo7e`U)_SjW)&$^##P!s?6l7Bs`*H}J5'
    '?Vt~<ONs>LE_H`Xhh&JebzHMD*ezETgJKR9?;x6V1tn4V=!!!6OqZoN6UfNVkJEFV%L!i5hx`^MS>@&7(n|4E2Z)>I6W?`t{oKNy3<<SSN|656lRbyk6}<4+'
    'q8-1vTV1}zxj!?+P?i8fn{CB&TCUjbw66<d(*LC>zkN65b#AYV*>}fAV3&pX35MnHZ=mY{r%`D=pH=NU*2+2O{9lJG%^Ibv;W2e~^yG}}-U>v2cb_gul*sJv'
    'YEjAe==`e51M(?Xo#5$DLw@f%2?9vDXY67wNL&)+R@H;di?mAV8#uMyS7+~hY-zb63wQAZaSbat>rOvPnCqD0xk1S#>1v1Z(OiYp(QrqM8f!c0V{(v>o6$pK'
    't?fE${Zy3sKY(l{%gY{wil_6o@mGD;28zx4vMAP~ceDb>#FSp~WMAg8Je0ZA7RWd6M*LeW4<?W$>Nw?&Ze@@}9pV!?O9uKZw`t%?u4|{PstjFl5#7&pa~UME'
    '9^ODsso9W+$x!9Ajr!@L69?66CP+D}G7xz`;xXLxuBADB*Kx5mWL)_YoIZR@!8S3xX=+K_pcrzd{dg+w88onC687WZ<&9xlM15myMboP1z{HgIo}Sq0ilhSo'
    'TNlR?SwQZc$E~bJNHlR=7JFObagdo-F%v@P4IOQL`+OYjEGFrqYr(wfVBSt{3);lxqYA&R|58L9r7wUKDqVo9Lh`uV8guPbCfOK;)6zWC^!32@jXk3OdKBw2'
    'q@|nf=?UV{{AugMPFm*;FQ^)OPMWU>4D{cT4r^-N4JQc)lhqlpOPG)`=%Z+!z{q?myrs&wKKfm+I&ZocG?6*il{)YD&*z*kCo>&%$@ozg7uUx}A#;?#%adls'
    'OnB0v>r}}jA)Cbv@`ZF+<@{R=8&`RKelpvAd4gK`lqiVzNM;K(`$q=W2%{vae)1a-uUk=JZV~Kwg+JZEWm|&+70&nrSmQcjk2?&xt+?Xg9pFn4=m_=gS$7DX'
    'qZPE~qy!6f?mIFMmG+{>g0efs^8wYDq6^!_hDR)dL6C+Y*4HUfem7882qqvpWHgX`$Z#1rQ~p8V6PgaH_J3o|Gqbx>4hs9rdy++owKCbzEHL0V!#S8ZukaqV'
    'Bp|YRoJf8TE`cspKS}_>f&k8#)N5tPf}RIs(0n-k;x&p~ZOsE~p2(Tg-KFfaSwZ?N6xb=5WOym#&~&UHNwwR7x7{muS$|ztsiMYux0+dwqRiTfGkUFS5thIl'
    '!%8;#?WHIVI(~<n7)&g?LSanmr$23X*v@IrN!fq)wTUM!-S$<U_$9JU@yGPF3iZ&<tlLhN(jE1n2;8jF?r?v>!&OZ!CrNmC7pnl>LpBmgdNUX&rcGD@QV|w-'
    'Y-Lzdqk1HpJ8D^+BJhP~3lge?g3y*B8J@f4qOv~k8Z5f&#0|ebElzWW4kz}r@+mJ}(Gd5n<6P9TXAujhBvxXz&i92+=ZIvwsfHKhtcSy-@kdvZrDS#*2t24a'
    'H~swv^?P8H4PJo|{*9;;NRQP**;|gA!hh*D4Z{1AOHFbb-oS<Non4&1MM*As*l>uLTz^l`a|={3$T`ehc1vL&{|TB2I$ClH0ept}PrMf?uP%Bte)gRs=7frb'
    'ZrRIiWp9QI?QwRTGZ+{BQ+#G(FX%5hgGBTBz!4wQQ^o?N7fsTQ-#;5_r@(bqWujD21gyYaode6kR~29Yi0jwM8d4*EEr|whNseXvttr2Vv+s-8+7$-i-u63j'
    'gBz>`qV@f6kL|`)n&QfUjJVZ^NYDRyhjCCL;jG-KJSm}y1_&JsN*$%Ko0!wz(46^liLIORt2`Pzn$EgXbumpIS#si9WW#IZ*<?Ie#JM?pDXk{Rkd}(wys#+#'
    'TOFqO4LP3jtm+}Z{jIe;RfAdDuZ3MP1*98d`v-6-=`#OXm~e=0m8?L1`4WsGN)a1_GlX<v&Dh$ReVOY5*p+0kl#t=gDI>+Hd+&X;(-4WvSsauGeTx&voHUa5'
    'kB93BRj4^&@1jEg{5;(AuO8<|@F_CmTRnLR7vMQ|jNeTM0*mR1(2fKDidIvi;;F~_{uIkt9RVEBLXdGI>fs(k%X|}oR2~Z^D?*xh-WY|W9p||Vk}2r)y`M?X'
    'l{rJae!w9v=w~}%E98sz>CJsA`0|!K^ANhxMX8g}Dwp2B7cX+Xw!qDsBe0=MParU1YgoCnw)+8-jOF{G925hJ^~+$@Fk4B_b)ua}N0uJ!K~~yR&K}#OOGPX%'
    'JX73etbfvW^KPvJndVW4t@D8>x=F8e8_bM0C)BF-^0D|)=T?KXs`cFnuq|`WX(Q5?)SpiYF1oe3!?my!AG*^-pc6uCvHQ|lY>g#hq;M;PxGV!&hxy%{){M5!'
    '>3m(G)v2rj1$f2tfNom7945t~2~fx**z0Q5)_V15`jLLKrd**#AJ+C6WmnP9-q>dHO%5&q?z7K$6cOZVtkfF4EMeW)vl(@%E@%QeOl2BOp$7CGI9$Q0h;#g)'
    'Ss&uFxH`AXEdAu?T@D%GXBU$CcLBA)7&#E1rk!unzAzX5+bEhmdF)-$Ibm;IF?QgauaXgOzouPtVfwqZr&J&LW+9c9F!3j;?#yr&c&S$Z5CBp<xkhNBP4BuP'
    'nH$lJ$AzrgC1=sTKsStW7J7@reOE{`SqqrBusA4(8_qrE@jD$#b~l*g%(4)}z-wOp>}rWY_W$bBZYEoD2xCP5BzgCYu=O;-e7B4ucQpqeXKbiap=hGu4dscT'
    'ffs22uBmwJz>&GhWzn2e)Z=!K`tO!?E7AH|n9MvR_*eD)aptLX4S#+g2SLI?y{n;A5mu498e|;Dyjc;1v3T-E7KGtODI_uMd8jN_qf~Z_HU=u8$QPa|M|@ve'
    '%&=?@L0T(t(s}D}6YBEx+Y-Dv62-d}+wL84B@#BbK_5vTC%7Sbx4U#yhX|=On6@Tu3xKZ7w<JeymeFraFswF@QGL2u0NFT};;=12i&K0g?7PwMVX3>bgO@?v'
    'j;P`0OWb^yW-i$Ym^$sO#P?a$Dc*_Im8}KjE|O67$Ec5wH&yF~mLS^;!ZTGSt2#|D6wPmXc+Rhp@79}#8brqa>g;K#5KTDt8iD6gRyc2dTD<m29^IrT#0k)7'
    'XFcNy*e~GSFUXleYyCA~Hw^#mURf1SBH~O0oyKl&#|Q>)DFvn>8zGjpv?=5(Gs`s7wQ@!A50UZ_WueTP+Rqg-SU0!2QN8=D;5Z#73P)CbPX#0cXHt?m0Y!(m'
    'O;7q_VQSH8R2`~d<=6==uQd0JYME^MB2=>c@qHzdx7SbYl*gtO4^*<|s?X_VT+<NP-|DYv{KYQ@w4HUQGRu&Kz)bPMW{n=UsptN&e{?=fl0t|#GJeUOz38AG'
    's_4UJqDh{|Ezclqz6@Ks7GTlZd(Iq^CqwzDj{8;Dc4irv^wV?wCyR`Cr4I{X{xG*Pb-S>7M_CcWFsCTrgek*8X@IhdXmIUULHNY1AXe$mC0!H&D0rBa3w02q'
    'VzY^FR43r{&wgS%58^&xT`nA^C1HjLrCDkIpSzH~Wem<;O?unEFjl6vU?<w<zvAG;vwt%kcUKF})dggAsC>}=KiF@xUM5A@oFni46B>uJ62n3%!l4#DVkOz%'
    'wzk`vZa7)s4bSTmlb+N$f3i$8>Sf8`GKKnT*6I5OuN5b~y`gE~$<m3r0TJIoTlR-T9t|8S0N5i}H!{kriJl1a0>X1q;^o!uOQEHb;HoezXJO}<Yn7g8Vw>bk'
    'shYc?Kw#nAtqCX`L_r?jW_i(xZ9gq(z_A%by$ofh|8eM35jTOFQCCWxa1u$tEjpBw3MmF87TPWXW5M|#u$^`CjjP7hiYVX-_>2k3%i(J5Vdp^05RC+iOeA8B'
    'xHE|lh@e21e~%GJVuG*1NRcw37A%q4-41REj%rig-!8e0G29*U*D)v<sep5;<WzI@2&0&zM7I#q_;XRx@1=-OI;!nA7ZL*Ui4)1V8y*>a&?0mOjN*B%!53D)'
    '11hOc0$pc4ANsRWUl)KEFQ-fG`gyIca`V!|0%~FQHn3N9$i7`x+;%NA!00tW589njv6Y$a<9KP^RO6Q2o*{Ur;p65Ct}50Rc?_!n-{I?E+!qrzjoFj}PL5Uk'
    'qkS|~LBtryc<3MFR1I{>0nW#7PLrFY;v*+J;_bfBTSZR%IY8Z{KN~p8WNd%82iFC^IL+{Pe;bwBv1#9zZFk>4#W||eWW!b@O(AD+jzLp$Kan*k+dvj`mhf02'
    'S9<MkKL5oSNA|j}fe(*-tZhgp6cr7GW5oHzhZ@kN2vtCla<V7UuhmLbGY)0z*QAd9%*izYSEZsQ|5HVh+gszE<>KG&ISAj4Dk_7Rc%F&j*1I4xOpm-av^wDb'
    'z)FawUS2K&Ax5XXFMX*3fGwue^kM%CxDP8h*DNCyVo0f@PGR|!S%dVfol^4J+OZN|bKeT{JTHpl2A6Ga(lk3Hew%3aXG_#0`U&slQ-GpIUI50&$jsLq;G72w'
    '{T4Um<@U=GP(&PB!!zS3%$u0tF3<--Yd9z)t|b&*d%7*zQ9IJF=VTDO=nVLurG0J+#y<1JUqy`JUonZFlI`cym#qEZmq#EJkD%_{oX!{Xw`eU`ZPOj)UA-%('
    '%NU4AlFUEr_Rh=C?OsemM=$~&L<Sr|@QM^xHp7F*O@kp#_EgyZKF!}5jLG-7T>mc*xF>fsp~QGS=3+4>?Sw$ZmS5`@HKE8EmSa#4wje>>obHuy9R+(R2X*Xk'
    '>ndz6-OAj@B6E#IP<MQF2CUW*c<+}$6VW}^AZDi;Nof$M{(!#R$86?PmxQ2jO%3?oCn~{7>cNN;_2P7U2AzJ|w2jrs_?eWAP?O^hl@O@6#eA^0POZ1oXV4QO'
    'MIqz{jMvK%w{%rVFbKG7<iJ}rJ9A-xnDCR6uh#v4K4h<rjC?XeUFSW8tkD5QO(l1DisjYPyOyiF-ZvZEg#6Zw0M|dQRvZ`Dl9i>)rx+7DDp~;JA8h5B+V&l5'
    '^ZPkjYXL2P)c};&#PJD<&Ea2mrn?C`QD3IoYXv}K+8$0U73;uQmW8^HA1#rIoYEo(Mi@P?@M&4KzVH$Jt2?ZuhmGtKsak0QKE(N$PM9@;?2eu9&}WmAZM0+d'
    'mEg0b22JfT#|x9fl&y@~eVXx9=N9kK#?iFNBj4_yT$LKt8(d%}7z;n)>C_7%9Se(;`$w|n@mM#_R|wv#$1j0t&g`<m7CsG;la5vj1%8*Ode}___D$QpFFFow'
    '|I3eZYAeOztiOF5vuyK?*E_Yv=2J)Ewf$E&%xjv05A0;5?|><mW#&lsFWlXr_)_#DD}aPQdT04Li0dvYmam|<9j~i1=)a=8y`lFo(WKvrZ&Y`Jr~!wZ?H!)|'
    '<qxv68?E7#0jq71vMBq_xU0~Z+2$?P<Wj|?31%Z1PI0^#_fT-DT3mA!>m6PUaLMa_Ux6&hj0PSzxp(n_)^A9b{Zz`=C^sKb9|4%BmtVs8Yo#gVN*xOLd`gFo'
    'AidG^#8|Nf7#hKD#k0;`S5@@iq+I`_q!@BlT<lmtLRQodBL5o_WD>F9>8XuzfTAuQjJTYz>97ZFk0$SNjk!S~aj2mHRJ}6d+5>DLl73@Gn$2$})yoK=!F+p|'
    '#PfKc=VE{1l3M+zRebr(t4o0IIi_!U0BfwwI~|82o<;pLU1Awrx}AiM%szvk?n7{N;}Xy7PfP&=Fm0l6kXChEhsk)5c4OIgajUWkxXV?W=P$mC@!137A$bD-'
    '?R82m(0-ncpu5#%*u>J{Xe+!Lw4OZIbG}p%Pv$Jlr@pd3k3*4B21V|$fN%557sf-Yu_oIVd6`K1Vecuy>{Hg>Zsu#eA~l(}tjbNL9}wW8lvbF&Ll)}gG13+K'
    '?0vQ-mtcYl6rBgOosu%OO-eMCtAe7eYuu61^JO=kk6aG*^Lo@SCfX+<ESt?hvJ^G^W6$=P`5bqXk%FoDD@=t70xJ!(0MMLgqYr@f0@P(Oaz8_>Z0O)O{|wcw'
    '2DwW&?n%X61l|SH5-hQ}jC3ZsG>$LE%T_3APa`#9XxdTZaSpeU8|;;aqLJw~CGG*EClD#`M`>eL2OIOfi~+|*5(Ma5gs%5z#BrJ6%SFpgS0KoM(xW{cHK|>8'
    'MJ9vdwzAAbp|?@NYu%m^MIq~DfpLIGL7DV(BLPK%UgfN`m)E=-3g=gxg6<YJEls!kVTkl=7iFvcLeeI4JCW;I_8j(`e&!19lJ6SW+RtcjVS{TviKG;ar<ydM'
    '#IYy01kxSFg>v0zx~hkn3I)lEDMqs(N)g70IyybNn0qGsQEd5y0yXN-;hJ(Ov9UKCUa`a2*Dc{-4OiD*^7orBF5f!aWIO<xwcm>-faJ>#w!e&uMJL$?W@0(E'
    'SRu%B_cXTov6*Q(x>9%t3!8^pc*orZwnZUffw~QySg0W>b8<&2MDZGp+HjU3>w=tP?@gLAn>_4Sdai@G2*@9>HD1I+fAwkB(S+a#lB9bS+hiUL$n_m42L4yw'
    'h7RVOP8-|2{-L9&f{aC)Aw<Oz1HJZEF`Zu0(BDpT*So&zbSqfmU$B_l*RDU@R`?-t)WYtkYM3^bmUv$GtZ0)NM1mmf?m-qbxxKj7j+P7`i@8yZh2ID#<KvBD'
    '4(A{sp_H`w3~@k3eH?a#;PnArOkB(;K?vrtOu&98O-o|cP!F9O+!jXL_C|+dx^ZU=FMyYjgy;Rln5dk;7U6vZV)r_6>n<L3^Fg=3#m&DB8YDwhIOuSqbLoh;'
    '3(^=bUYtskcr&Xd>U+@=F|GqH?#97h>K_P0maZhKA~AsNH^rJ0ikbeJcKMX?J^ooFDjF|SrNz)_MPfav;ZL66!U{wxhzUUQK_(*{+)SDBb)k0&o~np56OHx+'
    '>A{tXBUga=PGbtmcAPcmwniXu+g|I&g$(}V*(VkIgp69s|8>@jHFQCh8x#dzBRFs2gv&>g4{sMIQ}>?*N#6$Bt<p&qQiBT3JuM4NXO>bV9<Q`{Dgz%em$vMh'
    'umix1+Q{04<l{M5+l-<uEkC(5YXs6HP|A?5UCxeWmEwp(wX7+4(8uz$fA1!S)-eZ3?AHde+D1a(RTbTXN>pr6VVS|62{rktptqv1IRQ)0Th?yZ-|~lb`abhi'
    'b^@09?Fz$rb16;`WvccZFo=hhGR$)N#P)k}MyciK0AggGG(P!4mf3V33+6D>z&ApJ(qO+_`!NFso`R}dYY_oQm-sIrKYUYD|Ld?Vk#pL$be-k8Rp--}+H&mp'
    '4PzZH>^-~NyCXcsDn+8-@+;o9yS_-GAmE6lqqgm4P3#iJM8#CiTrNd$oMopEOU$ND-Ki64XVF9(qUl|G5ihkR|D$lRGD{SH)yTC1n{gW`$nPS}fWkOvcK%8;'
    '!F(6<RRh+OK;PTz5J9sT143|qq5)~5nGie6E_vF&aJIl3-t>5PQc|HHwo-7{M(ew-D6Fc~_`8!`2}pjU+7EP(hFGNfzp=_NW@Pl*2-T*rJnF4m70r+~vTS?{'
    'K@vKcfci%53aiiGukK(oD3YCPDb6xIUaWS06(hEY61x@DcD^Foo!F^-sUvBtMM-#FVB?W+gkb%H^(`0}F>FEJ?Te;#A>}q#kvwWJ1@-#&9PcUMXUpCeDeZG3'
    'fR0YPtFB87#Rmda9tTY?rL!0`F8p)uzTtdG&^l^r$0Jet;oQ1CvMND~-D=W@-N-Qj$+9%J9@3CjTN8}!879~3(=4x%^e$@aPAh>oNeaQR*qzl4eO3?964@mC'
    'UcVOSebUHbr?hZf?ynTc12cM&K|^Z(YYM`goCnXW3tlDBLSmb)(it`2Q}q5X7<{yA^}1cuH*Iqm{|xN>cQj)8QGtbQ>!-dDn<qOKCms~g2tM`4?fBvU9<9!)'
    'l1~%ZwGc^)s<l_<zj?ci67Jl@GTakMBIp4GgCL<cC?~_Q;ubMQf4WK-rMx4<VU^d2Ln68mCR7RW!jp|(-}3o3D9ZaoEG8>xO5qhsf{#I}w3Sh5ZjIPM;c?Rh'
    'D}p&$PFOR(wm&}8SBwMEhtZnkV=f{`bJ|0M;|RVYKrTv2OUfNZbl&26OH_FXIRJFWgUI4N{&BqI8<W$6-74}p-j}@GcmT7s?BMdA7<T@!8mN)0Gke`xdJCVF'
    '563I%S|<uX9jFj_ed_mVT>gvQ{geR*e-2Xz9gGi3+Hf+n7PZxhf<Jh9+7%v#^st^S>K&_;A<=^gy9Uo^`lCZ#)`wnxLn>ecU9ytg5aXvlMfFhiL1&2?<oMc8'
    'kl83(={~<#EB6VTe#kLqgX~&+FQX68`;;RKYNqGW+~_LAE;u7y$t}ZTtsoX6f$J57OC2;v5W*PSHFMBSGVZK|9!gX_h(F_x6Gyc+^OWYjgNXG4?a6;BMN_Dk'
    'Qt<}W6M*kZJ?~V_0g*{fTZe<LrlxWIkzW_w(bpIF`tvHCNsz=xsc=k3;IYE^t{Ew`N{^^!Ss&Qwf&H%*Y5l?LlQq>4LQJ2RPG7nmv_c5-I?qapk1U08P6B)R'
    'BEf=zVR2<*eS|Q$ND;d8J78fC^__<C`X%K-uI4?e91L4vHO~LF6M*EjUE0lY{5U;-j2xO2F-9T4qLY)`C;Q6rPaX%n5O(RZ>dK0z(#VBy3u$DD_7$X+u2?$F'
    '(hD;~T`T;)PcC^I=YzzTfIu*4AyEr`FF_LndV`4V3~JhB-iAdT?t}z7X_P?e>^gfcsErfdYnnEbD#3CB1A3pf<+oqaeG5VJYV94SNG$?b$x(X;z?g;A=3dDg'
    '>erV*g9lm-%V@h2Q-+Fj+2D7>Ie82bax;+mZChJ+?(Q}7$O-3wxvGBQC2}hfI?lo&vZZvzVyavvF!Y7Ixi_=263ZI(sT|&kZ6?XADsY5>5?F^_|8KwBT!Ho>'
    '_hFppg=fQ-<nD{)ue-U951QwoR9ZRxk_z*5`69Qmxl9=#q-_g%{(`va;;5`P(d>@80kuMUUlNFoF2L@RzxDJ~+6PSzFLZ0~@Zke2tB-+hEk94^y1Kn){@&R*'
    'Y+WIu+55DHIHPeFGD*zsj(=SEIaDfHjCHb((JPbbf7P^mh~f=HA+(d4Fte0+j;M!r7OiwqzxWT<vv7h;PP^N;<wC{wPFo&mBUZC(&AT6oS)Ho{N=^nbHuCjA'
    'f3K=q9E=7-i4^#G@(BG94^l8&ESr_B2t=>;NKZK{*7VmdoK4v#J5Ek8B(my?V4~+9uQWVlbQ0fVGZ{gj&BuzTz03PkXB_&LCSMx-BghASS<rzZ+omZ6c^Fj1'
    '_E+-1hfL^sdwZ|T#|$dvyv`Kfu$R7?3a3Lr{DGOJ=B*xJZE0QfjT`=3D(jDNE0x-Cy5Kka-kx%*ET6TilzvXwa*ftJD&pnqXq<>1KNr>JPMbRs99pov`>=x('
    '%)5(Pdvt+TbY{#P#c7OkQ6Eg3#Mk1eB4f8R=MNJiLw1-ZJ@ozA7dByDjhO@qs4<C7>zj<ewWJ`J=qtK8+bTB0N!J}w=7!0?g7pem3_HiGutwg>^Mb#$Y}l^4'
    '!FD0tS^c<eg)y(#kSHHXBOE|i6h;+S-5~KuMt*HW?n#@_mntIRvp>`JgP8%uyzO22$!Ar9Y84*%CdQOM!3ApDUFe>DFu$seDN}VF5}ud2MVST)253sPK}vH$'
    '=sK;f4{Z9jl5v4jD+&fq^J{>hu7=YEik#FC>HkwiIw3@2dqFr#1?$Bf2p%mWkvR{AQ3a7v?H5PQx(+07!?XX;cbp;*A(+0r_nOq+f2@vdMCq&kGBbcC881|C'
    'I85+O#@o)ebW$`6je|)Rx7<20Fp)4v|1y4q_$kMXt@1kl3L|EBOYTkO+dgH4hc;tELOAB&aT+M-ou^M#%J@!8B}L?PV?oLk0yQ%3a80BFh(KJZ8ZQE7)Se=$'
    'Q_j(r1PL*DV*K;aSOxsg>mghJ%=2RKAqzC<)Q1X{H2xqT{iW;p-kW1@=!&_h*Icbr7j=yN8~pL5JSuQA$#@Z5_hBuxz|$peuU53)kZrrYHmw^;WeM`sZba?l'
    'JK-^xFdn<u_Qaq&OJE{Ff{vVj`Eb=`T+kNS8$_?+X12r1a#cXqE*`6l>80TJ&)n)6Mvo~~0;k9|loIPM3tT-YmRX@`R<lf&q&J-`95a<_5S`2J&s4;ZJ$Kk%'
    '{^~W?Q^~Qo7d03}4d7~)iG`|>#Tl~{N_FpO6cv)m1YUd*>DVOz6Epm5F|nxe8MY1#rfv1fCqyv^6rGRv%>&fEM4kLXoTvrOGUh0`LQrLqSeZaijbBb}bOT5V'
    'IgljA#{@DtEWdS3O*o{*0T^m|ruHizHCJw*QzBS@@DBZghqJ;z9uyXWc*^Ik?d|a@S((otaxLsRSl5;Yj!G(O{#asvLN5KD2vsG*7Uh_s8TeRS59v0uqcO+l'
    'Nn(pu&FQoU5m9gU6&Z~1@mLH>UPTI~s>Hn2Bbh8y$P%LWQ+(61Z;i%u_@>dLN;U3)4AB^JR)ntb-xsOlxaaSbvsB9YyoQi_HPT*)5`FqLfyIzo5WC?q7kZ%T'
    'Eyz(ARY-F}3tx;2PoAXQ8|ii>G+XU^Np^s4w_(bD?j$}-CW!3{N6^vBUS$&D8ddFxfvXpRgx+D}w?}(4bXGiz1$y84Z@Vsc;y+D5GbCn<TM^Ei)$me{1#2RM'
    'QSL8<*#8;^=Z*u^m>4L?Uk4+7bQQN60bZK5o(uKamg8Dn;pVS>$vHnAak=i?wJhF1<p2hGK4$}r1;rTU^r&GG-02?ayd~WigT<x?T<<~DDK@HuK_8Y=1^r0h'
    'X#$V_5oXyA%dFv(Z_mdTE_jJ;NNB317|%y%+Hvde-kzfKV{Q?7dX_UXGEh@DvQ<^du)entQS^$@cs^glN(O9XAH`bY7~&EHg7j!L(zM+2O|Q=lHC{!JVD|=U'
    'XKsF+5$mA4Q}@5OnB%x{z=e9|lujBMz|i=ff;uj=5!0R36{&aHJjt4!dsLyEeP(D%HRI{4fj`#9%0gI>rzQ&**W9?T#XtZX;B$V)_M6k#@<1TJ>`uawV>eys'
    'M1b>d(I1-haZt<8#k&4b<c!Zxb-VCG6%Fmq<<lg(oFuhoYmZ5qud?LkG>d(^0i|kVlQY2qRwW%})oOi)>VB4Sr$mwP0~|>gr!ZhY?P<&*;uh3#Z==Z9+$sCG'
    'x;)F+Qw(63mdTl0(0%XJ&ejzFuJW0&P+%Hqnpqms!MIFgnkpO^RDGI=wb~QvAH9#+Rxj<0XU@F}5n&jtEqS{yAV9DyUcd-ibQdeJ3C>r-N<*qIcD<<j-2b9c'
    'Ap*=;uI4FdZAg(qGh=Y3`}<@DjRuNHDH^-@A$>Ko2058_wRn~e!{^2~ix)P_<)W7#KXWF8#0fp8i&U__1I+ah5sRDjw$JLh$(rJ#d;8<f-!hm0D%FE&cPt{x'
    '3}fHD7vj8NEfN{KdcVLm9*?*h_9I@iM9y!_k?4OE_3+1{RC@EAvyUgfe}kov&#IjTdjHS-)V)%10Nm=xyD_z;vAI?Mb7&qdT<KEVzNGb))u#UB>Yt@Io6g0q'
    'bD8$S<2iIIBS!MyN>Kl^lKbOK2^m>7$Ufz)1B)jC@vhUreP!0rLfPBBK$-$Lb|7u)&su97y-t)&?VBF1qbs}74xDsc2sjC2&cy@ENR|4E-d5jZOG~oJFcZ1Z'
    'Dghvq6GXZ_x>ebPk0~iQ^yE0K*UOD|R;D<5AD&Z^D+`yEGoHykamLc5Z(B&}4KRm=bys+?KIHI(y1pVEVAvINb2%t8IK}Q@&$MAIq<II*%pRq9@Drb#z%Zm$'
    'm=WgPao*t%vVHqn98T<IS&1jdd#`wq%9~SzirhFnZv=*eijdXPGSz9||95;p-*cga<;-f@vCt6{Ni_`R)2gtE5H}CicA4-LN0?1VO!`P)_E@a2JC#8zJi+OF'
    '{SG0aBWdT~>zX#I2S!8^CZcSSE6;sCIvq+Ms#m?LJ+l6eE&=W?FxZnZXvZob#(n}2hK`)XQI?)3K)nLy3!Sa|h0OrlxJ;|U;3N*BLH=ivf@brDqwq2|h_YTL'
    'tyTMpR$$qy=&bJ=#Fg3K@p}v6xxaS5{(t*W)f1Q7?uyW9Fy#vc24M6fKweD+7DksH1QIA4u%w6-xipP18FPuE4ujEez!Zb=vThWacVT<~+uVbT%`9P9oV5;n'
    'roVrJp5OLjxzQe4NP(hg*QZZ;xX^}cYKAUD1${QwacFzgv8P|A#Z+wFsQ>K2R^FsIT}+C7v)wXSatAV$izq({m>&MB3SxsDv911gn+X6~eF*1!l5nqJsR42|'
    'SM3nred&&ZqsJqI`nE)OE~f9_sP9%G*(3rvtR(w1^?*OJ9W`8DEP3k{Q8!&0vaV|6*bfzh;f*Mby2~1<=*1jSJt=4E9bJuek<H7R_!rTez8T6Zfy)&4^S?bx'
    '_gTaCwM5lh*W8jPOB6uLJu48R4^NP}k1~?dS1Anu8B$i+C>wzf7Cy0&7)y9Gki$DA0WS((KRpD9qn|q;p7Fq&yHUBxjkk6tAcz06;mY)_Yc$bxG2V&xE@+HP'
    'mFq??dC-3kCx0@~#(AZk)Yh;37IBh!Hy^-@htbrst;p8~*Id#uf_?;$Pct=Ec!!BfhrwmQ%)&-5X5Z86??(0rm@I3Es9%|I*W1yh&C$!?wu)4ao?T3zCchD!'
    'h8!;y@q?<!U^+M@W<w#e#3yoK6!`J?<!X<NG?evbt>mxRTV*svfGA)my{J%$h^sCRUWaUu)gwT_s;f1x+t`MKB`T;B1t+x<ET6kh;-yDPE}I?WG>ZNOn9s0n'
    'qgRJF)L)W?D7Z$QyYIBl=zT>7!^@;c)IdAr%AAd|#BDsLIYJ3x>_jaP80FLv26H^Q!W4AP@TAxOV~Croiz>@dM*%^;;s2yy>D^SNrQ{4~^SX#|Aw2m#lx3`%'
    '7i%wS(ad?c7IP}cBDndj&M9=x4iHyxw}{_4Rbrd2(&l-6T2eJzgsOg6)d<{Ptv%FG7t^a@i>jl#OEnglDFJhkSj|9<i?w5uo}>~nRqlg(rS;TR)`vU<E{l?&'
    't|LcYLzujFSOOFC>)5hAQ>>{37C#2*>5Y5K4mK^^vR}(L-|frNwiX$jU81G*g}_Q-E!JKar`hwfjW;j$_$6b%8j@(K&XEveJk+3>$%<INA7{@M9mWa~ektHa'
    'rLK*Y5`^~N`HKQZ|LJ3h$PC0fr^cP<ns>~NzaBmrQ;{Q><nu$gpZBBdX$USp6KigyeZUi0Qp+F*yrL#dC|i4g95f8qb9M%}a4%Sj`b5(+ChXuj#~SOjMT>U&'
    'I=C2*m<l_MPepPGq!s~`Eci=djHTZTJ<ATR-d#=C>GMJ^P8}lImodl5b4o=0nZlDU<$lNb*YprcY}005mnmyuq-ZdhDM?a%rF2-}7SSoVn2tBT4W$vGZyXSn'
    'NxB3F$w}+;$93~-!m+mVF>mT{T^YP|;4m0m4>>UV8>DW{hHR0B)R?AlA>(Tfa{W4hkT&J&#{Q2}F^t2#5-p~k28v!n`y+uyD@2VYh=o%>N-lY8Q@amgd><Ob'
    '>{Yes&(IV`Dz`k;bFh;b!)-HxOvzW6zUFm;_3Ahe-r5p)A)Hhzf7(=hMaiG^+qj(P3nTKsWxRKzFBeOecom!XXQJ$w<^ni<AJVl?+=f>fQ3?dc9$O5}i{#b!'
    'jYAhr#hxm9E-eSm-UNrpxsmlQOkI~~kl4ka%p9ku%=5Jds;P~nq9Q4}+Y-7<OT>zwJ<fCLq)oLBP^(^VKNVWh^Q(2BTOhv`DxxSJxv;kw!w?p0iRRa(dej?;'
    'Ok-3@^0NhMj*|4}B(Tx@G0b3{2znT^<vl|3+0%z2-A?%UWG?a)rY?-#ZHB;=dkwA@FyA?OUh>YJ61(HU)}P4*cM?Ak&@lKTkX5B>z!4lbi|lSYZrGjSBHl)9'
    '<ou!<%hlXzhC%uz6_2(p6yLcIf|`zQ9jyM3nO6%q#a@wB0jE`SREI%kPYVJSc3tDcu<67iVX_9|QplgJ!pB6GIK<#bU`129h->?jF-F~hx9?T}Uk4w6|K4dY'
    '@wxkfRwUB+Z2B{PFYiNaR|fc-$h-qXFWqpED_*TZNUYYB2-!LK<W)}4dsV4ZorV=bzxBeq6KTJ=d}=qdeu*}AlS=pG$U;^m0~*+K^1V@55n&ceoc59rrK6_D'
    'T>M`uc|doE+&6aW-}gOQ|F&IdR}W9*m5bO8I@Yu$N<VR@&xO&#J#Nv^J?#L1QdrgDmw0Vb?G1Iw41JtRQ#f2EEV+ka@Vmu8Xq5?U%hiI=uQMwF#f6ZnX}%F$'
    'l4G&|oPFtIIs2nADpii{`|x9I8P8YmNjoBXk~}RdA@S3F=%zZJ$tyu;MgygoDd^h20IB!hY%_y-lO#iT>1r<-9sEwo7q0H#r8rl#`O3aZHK_Cp)Ago_9XLkq'
    '+8yJ3Z5%8lEzZHuYf<Z#1nN$%Iyt*(3JKQ5q6@l}aU^p(bUvXN3%t=_^*Q+PldQ_re?4+1K^=?+OqB?Nq7xGND%SJms!fb7z6}6Eh+$ic6RE<Ch*Y?NMx2B;'
    '>MQ-pm@;a_-sBDpc6m<#DJyK9Phrv~EuS6pyo~fJ!Vq7<k5&^A%@^H<c_CcaupKfMWaa;hh}E2f{QPFpld18P`2L=#&j!o68WJtb53%)4X?!G=GCpseyF8`o'
    'yv!aeZ=6|P@-VBLtp7po%m$CIpEs|$AFneiV0ZI4yz^D)F>_q6n2bE6Y6?7J>F@Z~%Jp2fZnj-pWnA-m_Y1)1Py!gZ-vYVPDqg4eR3XbXFLdYrojCF68iTrG'
    'gLL{faaQVwDTP$J@P;(*F&##OZ63je%N<-Iha7Fjhe1}n7cU#<x!cWvY+y)f!BuSkJ;!{U7R@RBGZy?lUxq1~{G*;Po&8~DO7?#Sw0w43C%t=wKfyMk0N&8G'
    'KGXP_!%*TmnW8y&$XAiELMFhSW<vhWDO`|>p4$BRb^5u7=EEV%B?*~4057Mtn{(^c2hRknbpf8=6Yr?&m&)CCRitHXG|_O@Cr$q3FPFC^lms1Eyfm_kZjB?F'
    '=A5$rTh8;;UI}S^0mq|(2%zF{ZlsZB8b;82IQAiav<t*06|H~Uo$ZH?b(8VA;JoPRVgk^@Di)n*1i6_!lzN{;Ei-*;B6uw+02^(0-b@#+v)N7HmR)T9SPv`a'
    'i&acwWQ*iR3Z2tfd68wRV7#v>gHd<lZ`br<BsXpJ!gjq-dhTO1VDL+QObHO<OqWdfH7kSO5XkCqn;t5vrHFQf!r)wEY+&=NYgcF53UbzBHoG9Cb!oz1N*IL&'
    '+*NJjx(<<kwHCp(f*Wix*Qj<y%EygS`dzEK=-j@_+F2$4#%=od240C)WC&-)n>d)Zfcq$3dK;P#F~*|NIAIz5rB<|#_$18bUy<zLSeod(WAp^FF^MN1w2*7A'
    '9EiJ=s;bt~7UwSaBxmF7%O^iR=OCuaBeEL)#j1djm&!tiSoXD(pN5Fhp52cTZFjcnIHo{#YVA%I8rll%q0nq_U@kIUvRMTR=g{F>D^61$<u<lD<d0MyAgJ(s'
    'Vx#LRpw>7xKa|e&NBD+;taDK*M_2Ft0Vg2R7g6^2*`t}TA@g2WOt1!;Q(KY(yccp}>)kM<4D1;sy(A&(D;!qLR}9lAZ#xu^#kR3MNhlF>rVJj$_Ubj^&h0W5'
    'wMP)i|Hc;~+<a83nhsOYqDq93OVCd)gsm}tv~etiv4&8leKBxr%@PvSZrh_f(f1JL!s4i|rb#CE#g|J12>R&=bPB-6hMyaTAB3G4VUQELX*>;nQJ%O?3+|pR'
    'VhmvqV{TZTL>HW0@O!5mQ$xkRt0U5QMkM7Nl(vlQ!I@_F!`WEzL2hvVLcfN&R8^v%JOsJEu3NLuS3X^>|46^5E0^=A@zE*iy`iG{>v>2%TCVZd=0w#g47lO~'
    '4)~BgYKK7h6?o-<lT4u?p#qWq3jd8o0?o*LyfTGeopAL6A+GZ>O0+32wyov*Y&vx$q$wGfZJ*@~4aIPp5jtJ$V=@Hlqn28*b8sV)MC`r2haKH&c<Q|J+fR<G'
    'XaH(j;Nw&{_rngcBvA{N!Rac=;><1rIde9h!~VOGBN@URc`NID1FN=TR1uibSBTmT_;K%28+-3hZqZ`sMr9$%;t$e_q8F-`9KEnAMoY$J05jzc?J^Cs&DGr>'
    '%-VfoP#czu)7a5}7~j3@uv@HqQ)y}BKU>Wul0pO!!WpxiV-_H`PtJOVSW%Z;Qc{`@8qaoJ3{7MVNbS>xx0c2$HGV7>BxX2!2e+SacZpHciB75?utG;L0pH6Q'
    '+0pvLCk5+D_?UXrW-L#>CfC=MItr)KM;Q*lfZ5z`%M7?&i(qVhJv<1shA6kzBSYM=D#{74_%2ql)BMeKkUGjz%-~#}MDu3oAycBWqAQKXoha(61ihLN3?^Jq'
    'W|MK~;Hq{FH4-Bk$UDri%IWHH<$<0E(3dbRYoTi~hQkAmi^vD=Frb%i>feiEB71q7P{g;6B6P$py|(;{W-I#t;@PX4+C6U@&Flq3y%+#3R(<zAvOFev@$@`E'
    'Zt-ohlU^8=)4TDsnAeKXQd;)e)jZK&q2Bpm7*LTE5mK*2^F4@D)8;~jKZD|q^xRDh=V{Hti}NejHcA%ns>kx<uwS#?{9gbvd31j0C(NT|0FT)FWbOvmE1`PA'
    'gp=31uE-sIr_u#6sCDe$Ti73Jk&Rt5M;U&ey~AgkU&>aRdq~&>8R<-(mfSf~&;e^RHZ>i#0fvX=ZS?&?b<iPSKF-PaiHhZSivN2TZ#_E^<HN4Xix*9T>*DPa'
    'h*YWVeY^qj5Zz-Xh!g+k>1mn&2f=9;Z7Mr;e`pJ3R)o&AF~rTWqD;=zLKxI2)M}?qr#_DPnQ>$srI_c>#gqU&nvhx=gN=NC`N|N&jpNp6;aE2x3Uy+9BH;R%'
    '7w0;gnDrJy{V3jqN(>m;7m8IX6Xw3zB>$JPb^Re7pr`7a!Arw)$c?Ffbope)fadZxAxug7)GXlJe+Zk%=7spk-E5?xd?s?Ya7BynYl;@{nXl?k;ny2ZOld`1'
    'GftP_2Otmi1O~0XQylL_a}8&X>+s{nr_vl0kxeE?=OMgd{)4KYyM1N>4f~-2suz(gLIS%)Qj<~0B@h&*$oLDB0HAbkSVvTOSork&?k>3itq1+4Rj9b2SQmOt'
    'XSEt`t~+vNRn*M+ia*Ch>&xFGnKzaxNJN&I7z9aP$cOLO<jN0TDG4h(qV%{Ef18U>dys60Nr}NKLVSM4$<OK^F~^_`q`W)1q1U&8Ag!e|_;1KvpniB0q%}N)'
    'SIxs<t?V7`)8x)pq)-r$%}n4i>EY9&u_Tp*ZGtN9;P!bTl)Ck%@rYoECY`Ds&SJc~k`%jJGSy~t9Wds1T|qN(VmLSlDhA1$7>MSZFMtg$YVA#GLqV(sGODmF'
    '`BSZfcG#w0G}`4iNfpvy6uC{50+xEXz;BlxARFwaiJ2IyZqo+N0G~AYx{^U{DLscsoI8n}R&$4Yg#)wf4SY9cX+9zoP$1p(PPLc8%-LC-(euh+WKKXD6SnBq'
    '#Rkgl#z(TYa*zKK!TLE1b>%Fxu?ZPp4=z@)p{*q&^=HD<XU;U{8$elXV>an5CUU$3mRCja@}7dTU{dcI-POsKz&XdmV<cFJe%0LCLwiS#-AZX~g}4O=D0h}P'
    ';f_A@GnS^XY<CY)9Cs16GoO8EDYqBJ&foDWP_CgJh@b!nGcCbKOri(UUl2rN{a$)-3xGzsgq*x%Hv=dxuX@yxU<9ySzhw6|<!XqPRMFke#a1pL)1_tqm3&P2'
    '28cR!VvRT-FIY|7-*CGgNZASK<DIm`<LHUM>D`*RTRFt<@AA@3!Eh*^h>=Qe_DAq4YCG=;^X+4{yjVJr1PMqHz#?1>9}g;gLS}npMlU^%TV>ynfP62`l*!(H'
    'BwZAPDpZzM(xw~uYSexNVpEx`z78&GoTCO>1foxLMq=7#yNgonziO+<*AI$c?JmJ>q72Bxr=kOgnpMl=<v#&<2K<v{J>nlj5G!~nXtp{Gc&(K(1252`Z`ct_'
    '=J`3^h&devm=}T@*SuIR5GqIouzfGoH>I25{JRRH4t#5(_Bp4&Vh4|R2G&n7@0pyVjB;)v3Z+PU-UCkY2DWoo&*v&o#GXyjTXAf8xxNU;2q^`rJ#hZTncgG`'
    '6T`S{RZu|OL(<1Cw=Ufrp8`F$kC94@vD#n#MHZ+lCXXruX-LRWmS3$RP?y9km*H~CZ*aq>Pm=}d4c1l+VRo^V*Ez5Xya%j&OPm;<a5VNBqjPlI0{83>xj4E8'
    'FH}A#*ujDtV&qG;AAR<eX6MDQvq2hzLlnXHsD!{wL1oe={eWY0f^$Sp+NKJ4zQRM~YX=VG<PV+Pu_1{Kt^-_1P15Hd^6N2{kf;wX)uEtVTv(1zYeLWF;n~YU'
    'u=&7))FIM_D|(UyzPUbVA%(k{pJc$gTexPwz%b*M2nB$O9P6cADZ&Dq%l=l_jUM{O4DkQ<_uOs!wSFS@9o=Q;OU<An6ni`f+JQKR0HKj;O&uM(iw#SB0Q6uG'
    '6)2qfUyYj~W^zK#Md74Y63Owec;!()d<2Rq2Fe^wgV4JK>;b)(qw8ItGA{{xj-K{c!R7>cI&D%cINhh^;m%G56sqrxj;Z$Fh#+e#_&1d^M-dh)*(Tlu^nV-v'
    '@8Um#e62C$o(}q#PKGfusK)bnGsj(vL{4hEa1{`(r=@)qjF2Wp8`;O-g8e&}@R>OSb4^+Vj1AS)?l<vw?)MDCJ6J5DK>vs(aw$kqCyzhRReT?oE7sQM!1*Fq'
    'L0|%g%R5@xgi>fUwRyEFY|27h3py@_7AYatS8jRcF7&&Em*q?n7poH}i^58)qgfvz!dIV-*V4HPS7(Gli<X}X*M%T$og{%&HPPyU>3Xjq2EdxTMBk!YaSX&`'
    'E>^$~KMsoHQ6NGSWeKgVyk2&&Ul>KcZxn{!V|PdA@wm!y%?8&vEFYn|7(*(Lr~Bk%6BVqs8*upY-){x2;c>MaAdap!Plh3~7PL*uCntMA@qthHW0rvLl566B'
    '7Bvma)STSDN88UN+H6nx%A11xuyG+zy(M6xm@(s$#!}Ink$#k5A?h|=biBtGyet7ockj7y=$~?yL-=Z(YS-)(<3}-SyhyA_p-0iB8qF0W0HO^g5i!_v-lS8y'
    'qvOvf6nuVRR~e3yj*o&k(iG)s^jyAfv@uTgjMJD?zJP1K<y>nXpFbSMUF<>?=F`CnkN@uSS#=*gt6`FMz;-@t^2c@KR{J{Qo{&`uE5~#|(8T1H=S1X_CpgBQ'
    'U}UaWTV?NB0Q_uTl4xWjjT%XfdqzKARx7h~2BEfW%OAQP7xmYSu9IMu0aV?q?U?)tY{phBxq?#bB`0j9CL{jpKPDK7j}Wowj26F;lQIOrZ5nipRK6eF<atUz'
    '$RYo)$41ji%~arvw4fLaEa#(`z#+&83`NnE?O8TKt`u3*-v`R-_3nUrL4RDyIV9GW6g#HtMk_gJbke=Jt6kMow;H?XkmV&Q(b5&v`H$7}(UK~x$-?ijWV*4a'
    'lz^;b+4o8HIlxnKC0REZQV{d%55Q=9Zyos(({&i@d$H9?KX;cD)k`QnevO*nbK_GoAaf?k*k7W(!9V2q9{9@;ef^^wbUAKNh}7vSiJ3e~7x3$ss2>x{2Csfb'
    'U=3bH+YPW7OpB0xQp(?9p4PGzmp{u`N2AxMEvSuB3*FZ_c6Mn-c@6WEw1w@o%9;28t<u?C!Q&1-^YfAhjlWwED#yPsKlxKP7Uwkr?j&I?tzYHiFi|BHnkv}B'
    '%NgyoS5%>~DZ>&SC^b>(?|AZHZZtD6g^U(t2m)$&sE?69@Rr=-qd3r+?61c<tFk%<0ynyq5dr+ubQ4l8a%!7wT_Q;g{^q$^@^#RW!yl;)L9Wwuf02JAeBXhz'
    '#i(OAH@_`P?%Tiim};T-I=ntMCa>euZ8%X0<F+AQ1K!D`Sq!nF!G!;>ga64BffN&gL!el$<4gS~HBlmYGU2`97TE2+C;YUhEdsmLj1JZet{gtX9yFw<Tucm1'
    '!VJ+!5(YnbVI(SI$J14B=Y!g@2@r@pvvL!KB9zqp&1do9-McZ`l^LZj-lebLa@hsRVsX7Vc*Rxcv($w8e}I0QIa+B4hvzFZ!NWixgS-d_tqoYyq*005`rpqL'
    ')PY@dI6e2A$mnj$zPL0mIZQ5ZDFa4{+5UA9yM#y=%;gNKXAKKRx&dCIO0K25zSQ<#O54;9k43LWZ6z^NMOG9O(GTEi#T}ZDP0<*XThpnOlp8=6jop8C8!OM1'
    'zCoZPVj63OtzMs8{V8xMG$1hFY`4XbEZ{s0xONqSYwC5P)Jo9Tq0U6Tc4aCHwk=b2et>!=grGuKUERU-WWHDbT&U<hoA$aGgPR0la`8N==(cK(BA9U{zNt_c'
    'TMgS&UMFx9N`M=`X5w5C|HDJNM=y4!31xKI@5V<daQuCPjMi!GYBpT=36<W(F9><|_@#JQSX&-LrsTeX*BKOemz*r<no%cBpv=e@m$G-OxH>E}S_9@n7sfGU'
    'Pgh2ukit0esrae6&E$xAzbe`Zw`2*-YUi|f)&rKc9b-#X0xF)MyKeSev4oA;zI61+RQhjppy%CIubQQF3p-gddK_Wab3L(3G2HZa_|;^m8(r^2f?s62cQB9a'
    'UntsHe;)C>lA@5cevGKlmsRhQwT?n6TBgy&8LsSo)H$w6YlQKtnYNb;hyFA8cAh}S3#M^WaRR-gek>OBU|msS?g<oW`HfI{Q@OzTa5kDK1L)17<adC7b4oFV'
    'gG$DJq5o>xSw)%niuhN(3GaOu_@Hx9;ea;^X>u3MX7$j~C&FoU>1K`gb9xIxnngwQfn*essf>aLwbJL%Fn<-Wh<K2ID!RZ^*=j@}Umrf5_6Y+)%pDvf15~4?'
    'PVv<U^{$>8-xqJyS)MJ>?ggfq^~WmL(c}ZDS7b}_xoM%-v#T0jafYODcxxIWYoSqdFFz$(_{y+4LYdc#dTCzi!GNGcj*>{-7Q^etz9T$Q@50s-bf`nXeq22`'
    'Kla8yuTRlG7_8cqL|AcBDu}->Ri3GF>g#)nS~-GxX`1KmJhB1Z_Y>uEk4%7eqm$C{%BU`N9l4laN^{CnlQR*k&TXBBo_-saeHJFVDj&ad+%;q5f#u9Go5B9h'
    '%R@XWtV(+Us>=loQF<rS$%LQ$6DrP3N!#n3#KfY${dAFF%e5fP)`U^#dAxYe;nopck<_>%;USTB*P;V_>S00F3}cr^wvbZQ6H>)JAtPy*n5My~P7kG6Q3n}`'
    'z%1Ei@)34HooH7X&F52CawZc?fE0(x&0nMRTsESCX5fWl!J{DJb106Pe!rBiW<ydMMfCf@G7C9r`6_1VrkNax`JZf{`!Qd9fIgvh>c~Ce7LQRn8p5j6c*4n0'
    '(c+r%<4+0xph)E_aIX(G`{guUO)-fxVtGS|z%PFXWWOs%)+cdKPxehY2{CRCC=+WXVNa;JZ_<hY30%RUW-f;h1K;tpdVU#L5Q4{P^`&N~R`>%n4oX88x3;`%'
    'kc1K%sD59>fse-Dq2S$}0%DK#!EaujVJDU8kp#FtGOWf{LC5<|0!M7SKv8v^XHf@6Le~1@ne90}&{(1rv6`f4b--Rn!4hQ8JGcM{dpW*O5%PNfRHq`y2K==L'
    '$hCjqoHrm>ARzVOZ36LuF<=BNaZj54kt`Z=9I`5a6!@GMlE>PEP1f*8g;VA0$xHRc1%3QL0P3F@{HFQes5RH5W=X5~Q<a<(MA1k)6ppy9o_V%3-rF`~Vue7Y'
    'Gvs)r2te>>X-lTMgB>9@!1NCw*LPs{j@N_W<stT<Yt2b{6ZN2JRUPFLPWPFA^NSK3v%>8M!>r~SX^9k4?QBxE#H>J=q?_E0?xZCDXpMB>Vp1s}{=xh}L<p{%'
    'uNm<SMX^}7YUmT6sjZs3l`ukI$OSOwR`|BVf~0IjgM}xU)Xr_OB(3*mFuBGfs~Dm)5}{^@IM7M(#aa!Z7vV)VYkN`LeuT%d$~!zm9du4$q|=~uQiJa>!Xk=i'
    '2V@N%*O|7g_L?O@NJm~MH(X<CBtnwLDmiOKPCxg*@BzqyOyb(R9JyN}o$eCLDF?HVQf;eHPfx<)Wg2^G@O?h@*aisEytv)85r=lDGsTE#oO|%CVP>8s;&EEO'
    '=+{4~z_-#VNLc<NVVD`{Z6jBve^4Qd?9P)@obFV{&2%~pdzdaq<G?d{$B=V|#S_5XwQizwfuMxbU1*-)>s8z^%kRY2;0<q!r;S=gV1}W&{_Gs;Li~Ht0INTR'
    'AG?5nP@k{g5j$&@ohn)TPP_t2LDeNEp|(g^gwpgK?XqU)|NQ0Y{+<utOu1`<!ca^7;=EsS2Mh{uTa)ef@mBL8%U|X}Llhr1q!8^qKLA}!Zu-dZ|0{zBV{kOw'
    'V|oc9EOsp9HqG%1T~k|Mf7*v^uBW90gpk14!cQd#p||h;o6m05igrq3tYEKQznFRsS?Tc1w-FO=X?v=y&JIlnMO?OFi8UqLuz93cH-q+wjQ9QaR_JmhX0~$Y'
    'b6`LYqW*4qy8s_MmD!q<>nn@Q7(M2!d|1{zX5l;enGc@-z7lCAL<U+P%6CJfCWM5xE@5`i+#ln^VS@;>5b@B=AY9vREh`y(Cp1<TiQ0Q28g!>4(deNyl?AW>'
    'B27R5RROsBbJRoaJ1T8nk*J?v-7y-%crzza&z>f&&Q(5<|M~un)u*W;ftnn~<P^zuRXUrU<MPR7zIer+Q(vnAS6t;a=8Y?i@oo6o7-&xlGx;E9`P3LF=pA_1'
    '5kLe1@~P-S+-tNn_m4z}Mz)5h1Ir^z2cs~HThOkQ_{G@N%O=#`_5eU^`R4EjoU2sWr<%~Y)Xh4SB<ocAAEvd)S^uMFC`&rVtGrgnY%uth+}Q2yWW(wRCJ=pV'
    '2q9ByR_FLgew|-mBGvMkeSjlkZ=*(5UbReCY0`~*-JQj>Fe{R0AiScfT}fq0DR*>La+5%|B1pye`gNwj6$Vc#_h?iit5SA()?{$M;T(pvE0REExurwG3Qiz9'
    'UajArJULc&;;i1$UDt+8I}FOr_Rdwm>I8k${1TnY=FW1Qr_#C~*~Lo5BqKC|I$Mw{{$cer7yv_$aS`Qqy?z}xshm9cAVS91Txd>}=>~3Gx~NYmA;t~jpQACv'
    'e^saVz-zU;*HU~?<ddND{bA9}lkaUXP=&qzXS_~13alUQ+}(ih*4AM0CE>*(4T+h!Z{VWJg&vn?w3Waylib-E%o4(fz?068-DM@7wYF+&n<{5L9elGDwPx`^'
    'DyjCWmJbeVL@W|E*K;wv{iJV}fmoUd2hqjEAF9E<Nhr$AtAEG$vrBAAn&GLgZRUqD?4~My;G&^oI5~!56HgwbR%`Xm7fTyP*K(@Ob}8sFXs6s8KR(#lH#9H2'
    'tq72{&Eq!y&yn)V-IMj930^CLG$+0+9;I);@G0?|_k*H9Cg3m?+_ZjhS@uajt${O_s0|fC{Y!_%M+qE>DU0?qn2QShC69u_l%T<1;AXU6D69O8W<tE)k93^E'
    '*Jkt@CeCq?$3)#>=ryqtK?dH&PWRZ9{>^nxiOe>tGuoXN5Jb6Q%=BJMqQlSrs^o^anc&#BS*~l>QJ+4euxk|N@B=RB-C(6m<YxnUNiLSxt3T{B0|E-5H*saC'
    'p5o0KY$EJ#i!3ZcIpM+t1_Mre4|6*cdLD|C(D}s&edF5}T@f#8Z~jJ@Fq@FkRbiV$NU$qKw$kROb%~l*1m5&2*|mpJ+q}vB5wL=mKN3LiXMy3<YkXn{dk<IY'
    '>rv_P0KWN{hkbOIgUhRHqI0*1?^&{F2;kcE3mxb&f;-AjGkDRh&N0*-Cuo^@FuI<6)h^yF22SACxJ6jjOlF;0J3OzZMSEUq=O?G$_j~reAW1Uhg*FV$@m59P'
    '<hP~GRGP_&(L>`EfzY?bXz>}iVo;fTw0cSvvx>=-Z`N2jIBQ9ZN>Fr&@SD@-{qq@D{<#o|8v-_r>bGyX;(4u}tT>EEtyORkPKm<7H*09S0VwWyH$W8S-T?s0'
    'Q59Z7RWsH%HwiIFC9;@;t1UlAzzL1)1R&fLOBEqTxJsU{i_iE+2wla^S{h=fv`fv}wmo`)Q728lR;z}hK1=`z<R0_i<}{^hH2?S99Tu^59b{}J0`ip{UxS)9'
    '0aiZ$F)V9j#0XoBWugHh?G$vXL_RA6b<WECL}IlY|ETW#fzSap$I#~^1*&(j3LRQiN{qw@%}gQA%^%+_ul#%P1#HaYK2ksBY^J@7{|npoK2#_MTq%U*Dj6gA'
    '`s-g}uyd8_6#NS}lj!zt0UV4F?<d6|Mj!*3!!G!e!cz(R#|0*j#_~ULItDM<2OaYgACqz&%2TE$%~B=$s(8O;(6|1s_bd7+S%kDBr(YDGStb(S*hagovjZ7y'
    'S#%YfAO6@M7`pR`&nz9~;{3a!u#=oHC8#oHB+&?OuNo%gKPNnR#{5rlA+Gw}nP#f}*NT-8w4i%}Vm0#Tz2+Ml66SG`2Jr$`J`8m&J|+V5rMpGPmy?`EUVc;&'
    'XX30L?D-f0fr#ze&3J=*Z%#5O1y*2hZ}?@_5&;#F2gQA?<+DJiH&~_K>QPamYyr`bJ;WE`JOm#R`ph!{9pqIgsq2BR3-#(2za3Ez<9$0omK6Z7yS;7Q5nHhs'
    '7Vg9t?eg*b@*2e@{+>utly>4g-;JrK6iVGr!)<D*zQn9HNpZQbUhsJ+6nO%zi9mYhy7mY`^{c4lfzas#pMSJ37preS1o0nF9sLoExFQ7a1QMy2ze1q)ewLo#'
    'yU*_Z6jUf<)#W|E(=oFXvM)an?o9VMd*tXlP8T1QlmGEcYy@8Sc4T4%eH`EGfo8k=S3`<?s=lj#nXb3t3wy*k#6aphB|5DKkAK`+Me0Q1Y}a%@`#Z)D`qqu+'
    '9ydyoW&kj#)<Rrhifkqd=3^^O+Kg!eZM}gxpbb~qRG_V@xYc0H92;?7ELsH5&w{y^7*Gbf()Q(s8A*f%DcXkVc=5iYom#1#a_aB2bE~8VnvWhP?J>@zZw}^}'
    'K-^H7)Ax7xWaez0*Vw-lG5MiW`nt#2^^p?$>(QE?x!1$JpSot4rSO;g|1FLV!{%3BI0J|CcIDCzZ@CX?dkKNISUGXRAc2m4GTM=z)?+vCV6iOU7cmF8l|R(Q'
    '<a1dtT9+K}kZ@$zh#bcwfl`JNU++nh>=2%;_`iEx3kCm=)M`D#n0{=-NeShmVce?}<?%uHowZJqW$t?|_Tt)YM%OIZz-ET{rrG+#Y*c*>#7m~1F#?i_?s+IY'
    'z&+}?5>6@VyL}xHQi^kN(M2`MVR|ythkcA%(b}M9P;oS-fl4G0%QwMvPi|EcFsGoX$``_V6K~Wz6e$$9>PZ3o{JkEejY#t$BI}Sp3^)H`{NPBfa=)C70!u%>'
    '{~^Wdr1~6f^!h<I4TjiO08JkEUNL}FDxQ9rSL<8@wGK1AAxpZB;pyct-@Ck{54o_??uGt?s{4}Vr%56TWp*L=6tGie1W{)uBUhdxxX`SmmkW6CO#_K8w?i*A'
    'p;y5zqu2}2S-!_4pqI03WW#S<$o2^rn#H1!>JAj(ggl^nq}JG!Rk*N16p+I^S8};c3E`aay|v0Re9p1`311Z%k1U#AkpjZ!0j&*Gdh>sNz2$P=WNH(6*?4x3'
    'U6gb@bg`pT3Z^2A|3EXJBUj&1OY*wCmNC(=D$>eVPN9W=Si+p`rwq08KE#3PVVVBHaYiw*3cs{I)&gWjz#ZVLa6k_&{AiLG3(kIXoi|wQcUj}9V|_Yh7x|3s'
    'gg@e1hhgeFr9%Z;>GzsZO^-%6V!^+lKDR>A8!l|=;e@&L>Gwf>NtlcEQDv`5av}{f0MW_EpoYaFD)n#~m%&XJVZGvX$7apKS()79#3DNh>t2?cyS{7dKs=UZ'
    'y_`YXYUtGu(bv83lZxx}Ga3Ca48YmvTBaBE*=?6ReQ3QaS15Lf7PHCOV|Yl!v0?2{c+6X=tW6G-5a-l{DU=_<K2#;N{aXu49jw0r^mSvB)^cg=pi>L@M|8nY'
    'gOI900dGOrY_|Fd6`=+I9R|>yTy01{y3}Ol71_=euTi*;b_Y6RHk(5bX}>J3JJ2>r@U?(?$f^*fue0qoq>Xtb*4U6@H2i4}F0u>}z;kQ3>SgQ`VeeSQN4SEL'
    'ZX;D~{cB2$+EB9ZOuzO?TqDZGs?~#BWe(dGibq-ebm|jZunzrqSa;vx#d83ngvp>R5%YqSOE*J7)f2hV!DwA<ptM?JMOq3Rj8I%O+Iwaym?X0WmzIHVw0NDR'
    '7QW~Pm>Z6N1$<lFwX6gpn{^xMGS&3}{A)jA?Ayz1D9ZAvHA4+|C3W><IHFnCmQ*X$H}IBSok9O8I4O_b4BuaK7{*Q@-sZG1k$^1IMryxN>hmlv5M_@J^a#57'
    'mTCk~pb@Cgek{2ZgeF~U_mw(^Igb>j$(>7|VLC1oY@0~@weo=E{b$?!keD%2#yuJ{#;WN1(qQMEgi*9D?B^2H`0zNe1R9wMB|lKFbw$kBr}hn|AxPx@zQ`Lx'
    'e>o3o3#YXfxps%c=yMD#6kim6=4@BzrfACRC#w*MaK{ued}G5V0svj8ja>Bf18oT9E30B)i}uvWChJ*KUOg^ciia^>7eLJtwM;Efa_&&ZP>>_&rPN$e+C<Ts'
    'z{gG$JT>B^Zu1Ox9%G4(n7hGX4>SX?5celr0$VKo1E7A}c80vH@(Ckww@uup+cjPK{PlSegD2h+EfBK(WUQ)PIWFo1gzuCm>kxuGB4!Hz+p_QSD6qAWF&VLl'
    'DW6?PUe>nxAOY90MuYER<qN;3Fodbzk|Hj66ycd4=2oD~kq-JX=sHf4R70r>Yh@tar-|xw;SJ2fN?Gu>3*mAedi(?PG=s^nHrC{PVyWCT$dy7DIH6WeTl?10'
    'K@hNHJ!Pb~|2;c5cv=#%m!LFy@iZ;Q+sANSE1Z0t?jmgfGNffe*}q|prxTt)AGw%-&xP9#4Pwen`?cAA5NsDJ_D4Ln$nSW-&8tFb2v8OH*9l$vVyR2oebMfh'
    'e9&T?_Yy$^%9pEtpR}+NBZX+abHKfq40P%~$i~~H>OR$mNDC^()#KD1ayxIu4*FsAf(UKUM^8fj@+_|2LFKwq3^mFQcK(f!Wt2hSeM?(NLv?_51y65*{A^?q'
    'bgf3A0sO%()RPCRL|q<rkI&C=Js0@1o>g(wY&@4NLIo{aIBi{n>Rq&zI8XbT4Z*I5+hC(IUt=T98IA!u_xuskbK7S}76>Hbt@7loQo(m}A<@s<6t9Rx(zk(F'
    's=c>juu;DlMq`LC*_8pXvlkni3re3%34`!NWIxKp`KgM&%;_`~Z(2bUfUNj+L5no^aAPfK;pRRrI?{c4a>^XUY+`k7YNd$%7&AG~^3pm(-oEXLv5KyRX(doj'
    'pGYY$GnFVfI>pBUP50GTw0I{r`c>KD?9TX~YZcv?yx@OruOH1J6QgSDr=jha@XdAYI8At;StYpKkVCtDh+>C|QOD0t)~(OA=qf74K~p`<oY%LJmP`1>EaPL2'
    'mu<1$g@-bN5YS=_DpssHh2M`}q||st0rA2fR%?JEuO4UnF^T~j&9Tb|#4&))V-;Zyv~G$KZx6C6F$tnA9jw4V!aAvG;nFca8w~zz^D$bitax*CIu3~r#Qb6^'
    '4@OiJ6%!5w;9#WUz?PDUe7gdTRj@^mi+UzEk_*JbZu|ZSa#)#%D-{k|>R>(+(LPcVrd$L>B~#wQ1!UgW?kWbHdbo|I8LZfq!*O$*oY#(Aea+{*3?<7w6aic<'
    'KcInMreU}gQg}IGtZmuj3&X8oIlVpd)lxC-euv@tuZS9e@^xd(UQCGO6-w&}L;e5}BjQK_Mp@n6BX<$28wI-zA`JpY#+h488MO4YDLXh~9%-r35QeU;>fg$Y'
    'r-^5MTr=JHDrwm;w(tErc7GlSuEgm!&|Wg$DTCO+4vkdGw;1N$d(sPxaiHa+^VxVE--f(V+|D`FeeHyO)|qnDp&%`cS3&ZP;1vHVh<z?Hu&gnyH<xxV&eV#A'
    'v-`DBv%k@AY1LYJ3e8!fZ$;tJpqNmhK@_j#A!YnrjP3t>bwfA(Kcq{RU_~kdgtHgO9(zI19U+hp-0g)iHyKa>ezplYv8F<+HOAKzjHHW+cX9fM-K))hN;p1N'
    'Qnwi3+7)Y?c%y7W3=bYIJf&2q4vOSfJQYk#CsEGmbH_y<LPEzxu%l2xN~wZQ8>Isv6|df(x%n`fjY*Y}X^A9%r$)cQunv7+7_nxWkV$z|1JeQ<VDs)+cTXAI'
    '7)3_MKY!Tm>@s^dxh60vaEH8FheO?HECInLlPianh)2Mj2|HQhp$|D<kU!Qf{yzQ$<hD)>QFG1j7A+62_Lisl_l5-9f)xnYq|(ne6*)hrleT!*Vs|vb7=ljc'
    'CW0>~fwIeMF<hxpV~}dGRgeR>e~KNn=J6MO2Ms4Ssm4wtj4epcFoun)x~d!s7(dkDV)7&rf5kVxQQrb$&_qjR*iS~OfRBvJ4dX#-FY@qcFUl$f*shQoT`pl}'
    '8%~b-vW}%E{nBMzQPVY^h_N6><-77YLR^S}{PCvEv05rRV+9Z%wiI0kK*c`n1ys#)I(=o74v1>tA&(PXz#OiH-(b%ei%SkE#1;X#(F^ZvF*DD%FLWD_@R`lG'
    '=vWYWYrZfHr_DsBx=mmzN1O0QBI!yhH-x>2=**iG0Eo+)b($(S`gM_7ELT8WZDnQ2D?hLC_~HT}Qbi3H$#UgwXguC7y$Mhm{-S)k1^}r!dLu12Lbn;)Dy)4#'
    'Pc}w4LD}yRlx-YDs4*%@UIJw+iX>q8YM(I;C)M3-REs@?4@10=1*(lq?#`nZu722jqBa`Bw|KLPJM5%5HO55+5zNjy_0&=Q5yV{GvX50zVxQhO0{)bf(;68h'
    'D6elMfMPHi2;mv|tR2E{D99y8vglMKg*+X^G(vWMRuLDAgha|r9}%dHK}K4~KCK)3w_Cx~vmxeKlNE+K0hrQyQ~@E1N}1SEIg3{pQByESk91rbRy`kqp=S$f'
    'Kv&GOX`|zousp}!0e-EBgUpTQNi=OlJC2Oe%z`;ayca!+4J}2~R~%M9`i@yYwU_o^itD5`mE^fVgK06`cv4Z*-=Y@)4MXlyu+BngEv%iOmWFe@qDdYR^&O?k'
    'pPywa^K-Nib$kQZa&??V6&iWX2hnUqcud$9-SKL$f$H)c1F_ru9F4MX4KvEUdCp<;oq-r*E8Q$y0$bcCMt}05;}VdPKR79zC@o$;5=HKU7`Ulm59$%6Dz0C2'
    '@=ik=Sqajo$g<}4hrW}m^e+cJ1P2130l8a@ZF*HLoJCAxy}*t6{IUj7NZlk8J%;qBzRIQ<{8fkQ`Tag?_>#EiL_uyghcl>ZpgCB6NC=(hUNKOIG(?B^a^iXT'
    '-ps<F@)`?<oW9I4UUYN)T;2&g=x>674{7}XQ&<h;g;rq^-k#tR`$o%&PRuby_i;|#eDqk2CSWq$C8XEelaI|wFE7!C({^vBsiyn?d(fSeFyhlBA{Pgu4BKgG'
    'dPKLrLq-hz)?mAlv82#}d;?8gZkpNZ<-j$j+uq-5%2wUjzLC4<z!<yErT3C;@yoC1L&l&GkJB;x)+shRh6Z4QEwkI@3(#Ox=N6f|7^2!7r%nZ+-?#!jtcb4e'
    'Q&GqCj7gcI-b5eMnO^9r$cpuHzA_xXYuB9v#!9ov**Wk`@ARA^=PfuRtuTvC%mT*^ojlmsNRT_n*>@#SPg+sd`%6b7TSF;1Rg2_(*g9D?;UdzF{3Y>vTdA<^'
    'LZNzWbn}|{d*_C*rf$I##WGPmvIZQPW^n}gZ@R7mF>Bw+0g{8}!)~p5CW6q|v09O1v1TjKbrX7sIMi$C0J#_rxpbv;QnlwLEeDwE8Lhu2`#mXuxW(u$Nlt(y'
    'H2wO<voi=*cx%O9^qA>=K&Oa^+SN=pOQ0UAsE9@1gFCR=flUkV3)8^uYOK+G!}al#u}N<TNFi(34<tiOBD2L@4Z}(lIROOD*#OK@lau%feYCM~R%CtBHC+?J'
    '4JOq;fJgjCrdp;u9eS|_7W*)Rc`0fJNzdtREqI&58v<f~dZ6-jlqKJ0IPHAdu1Vy#Kl>&kf^!$Kx&R}-vVi-j{FPnv=(D3Yxk!oP%`p}^%f9&28XU&AOqcyk'
    'NZfIC492<{s;h5BX`D^b%C#TPF<2o<(24A!6OC=51Z5@yg~3>tkS+%qUL#}04Wv4JWReC>-+Vq`u-F|LLO^~9D@cUyI)v1KPJTx3IYJG7SJsm1vV^Dv=G^hl'
    'owQi_9sUbYjQO`*@9qhh-fHD_BznmP$d`EbbtD?+^0G`B!;?;*ufqMV=4BY<#Q_U)4pRT|D;Hdm1IKqucfK0k#m=sj%+nAsf8a~=8nb2RTEN2mZC$ziexptZ'
    'aTVK0PxWBjjN7`CQ9ncl1iMA4qSa2zMb4b@|D*Zf(4tWVW)K?^6D#gdN4jE8|3=Jl*6Anp!hNOtV9cy=yS~?`IZMK-B+|qgg27AC;SWpGP$l=ojz9j@geShL'
    'W{#D8WK>*fKz@_ZrX}?SgwyIvnBQ}5;}o>`Ab#5aG=}kMyU#>P-11vcKz{rf?$+LkqD;*4>s$w7-SRhsi#XFn5%ob4Z3H8^zEkMH+f^|cRSywbR<`XmrRt-m'
    'f*VF8)tFD7e=e$0@3cOJ=_MJOp>ll}_R@6|hQL;_6xmC-e=MN(U>nl<c>$l<6WOX-X^ybX_aUcOlInU#=QDk`Y=Dy{%E38wLN9+KadI)>Qv<7Cz9}BPAUvmY'
    's{p*L=-V57jhq%kC}=i0^bBW<y{)`DF(Az5N3-Y%Y#wxaRBDK`glSd%+~IT!yiipiM{eLJE(5B>^5OWa8+Bp)OWAOY_?9WC`6Q)!&)gR!q@xHC`TuneQCxH*'
    'H&01}%eo{)Zz9JYryIMZ*?tK8$<i2R{H~!NJjnbS3nvD)Ow;snoR+&(llSzb3+hQ)i%i0MezSHj1&Ba^-A34E2(D<o9s2?p@E?2A16vCyRg%US+UB<83<D~2'
    'm(!y63Or2AIlTt}uC=331}iywd#FtmlwWXQXJ}embP1i=0TAKV?pq?(NBdZFh_u5PNi?uq&*KxC=C7SRbNrC!;;Gpvw8TO;u|hf@MICq)2XH~Ms_r5UD8o++'
    '{6U&9L?Aan-+1?uAt(mD;c;{SK^PHFJ3klXyjubpQM=h@I^Ys9f2gr$P8V5uZ-d+9L-a(pq>_>JM*OzYU4mvtmWFv#`sOtnFuNueEZA$d;Uy*gI-*tshkt4>'
    'SqNjFI=`N-9b)mXL`Est{KRbMDu+0Tb!e?>6|WXBAA4$^_XlqOZ{mhHb8bt^%qD?Sw-10|oC^CI;d2aysC>osZEohnc}TmY5dYwg&$f<?>F?b5T!a`ql?t-1'
    '@<S|folSke^+~8bejd%V0#OpNQ*N>2=fO+Z{#33<d8g!7)KcLe5BR?P@sJElOBd38^2u3!We~U*0>KNi)zWb{y1G}CEIBK9Wj}Vm%2X^w*;AMDezD!ro1G1J'
    'oKaW+l_gKxNoXGN?QayBBcNd{KfPn)uv66<ce^NAyqsz^T-lHzmA&#%ys;IbgZ{lcEnD6gunW$#aiN;?zI-UEK0eB-`9(ouQIf}?zzU`?_d&OPX>}C=6c*#c'
    ';V!Lw)95h<Ec><jE*LiI7m}l{zS72|iqpz)j;YU}fPQ{a^Bf4ICi(Q_So|t^A5sRdj+SuZUae~2Xtsymlh4*iH30XHs6gpJ#a7+kH4v$@>YX}VY2(uydh-pk'
    '+IOJ$MGzTK`$pyuCucch@wXsA{Y)a`FoAhCSSF-)-vE$cU1_`c!{$>MjY<+)^7~wF#RCRWB;Z=JV*s7Nq+}-h{!n*<y}SB485Cg!_>IzZWQRBWM5Y>j+$~$J'
    'IXQt*a&5hfy=^R@@8d&P)aJ!KWW`?ti-kGo!Lri6f^4zGBh*YWlOp;MXodrE&C|*KnKFNyKQjV?ied%~=NEp`YdD}3>%J_d-*kPBLZuje4Y*jE*#{74k))hT'
    'hQ+|M;NytnCs-nRCV@d`7vd>nyn*dxR+n;Boy_r=;6z&CdYTFwYQp^KKgKPF2C(X~WhKI!%XvNClQ0UTsa@)^YeEr~QG(pSRW_2eR}8Y>=5iYa&toI;IYWnO'
    'xoH8?;XSM?U0%RIVXXGUjRcM6Q9p!5Qwdc<Xa8M^vka7wzk3uCDE>8(F?K#uEr%#RPRH>)5XgqH{_KYQ9_TG$Kk9?$X3*OlaKx;nazI@`@6MLEhVJQxLG_~@'
    'GzkAd0D5)qny(Oo?chXuLlTF`ew!MQMIHa01aRRxraUK5lVBNU?5L!g$t4z3BP+s3O(^cj@Dbbi)OW_POs8V4$a|J)i0BzW^_FI9$$cq)V=2v^We^E4m47u9'
    '6TZA=ELDW*rXyq4x&1)lW8YQBpcE5bJvz@l4+6659Ir>i|F2CzW>c9;-xtXI^?g*()y{E?q&}Q{*=3d4jZDUFLghZFU+KI@KmwZIDQhe<x?Q3fbiN}E?+(x~'
    's_Z{!`XM6))}Gln8BP!x{cD;JP$l9h?4}I8_(4pb`co~Pxw|%(;XkXr3E)6Q)e;Jq?rI=Zbb4{$W)*%%q4eKCSK@fDcS#}`Yo2lxRSEI2fEsamZ&#jl3jT{?'
    'X|_k*)NG>Tq`s7>?)m5olu(AZ4zqV*+8}mr%gvX_S$_IRoOL6kbu>vBcwksPZw!0s+!5Hh%${yHhyYE$iaN_DdZDx_R^iJXorjIT@w68~QT26rwyG;^Zb-<e'
    'YM@Z>fS((HTFY^5i!8_Lx|QcD$ry9i&p!g1%9BM_0uTSDqRQ?-5!>Bu5up;F7amavg<!wQ^HA;UyTr>#Nk-v-eVxmHL94Hv^(E1Q#Lf3*X7u@iF-oQs+2%?~'
    '!pWmrr=j46e3qPMS~G}bhGLH=aqp~PDs9I+=GsU%C<|<-Q@8>5;&XZm{RbhGD0kZ=%iA3WtW3acu@K6MLfbFm)4VewR0znu0$C<_1t1F%khZ?k%-8`g*B4LT'
    'wB?a7FXpwfP>4!f0V97SYsH3jf_F-^T&lg{w=ZXx%IC|<5s-E?z_M!QSFSFuXtZk&4@^M3%;!2?M(ef11OOqizY!86%)LAt`rsgUN)N_$KKqMv*8Rdq^}5N}'
    '0%L6a0K^@CuyXwnK@2GHvWd^JeDDMCy`pWZ%q~as$XFcdSUPu+pH7q6O4KSNijXS=y{x}D*+u_j1eBO#@Y71U2nH3HA`KmO_kvFU%HB=SVB+v@rze)>3cJQ?'
    '!#ISEhkK0xbl)Mk+uCaEfu{uT#wKjjk&xpyTHiZo?q4eIs}_xz9&*h51eghE*$=)(yLmZ!j7zKpHE!X&FLs^QC*Vd(tU(;di?0pPXHC6;3W&n_k0C82yl<c!'
    'fF<&6#vf2I_<!#+b$nG3h|&wl;@a(o?ENie<ks^jB6}oKz5-=q=?F*9I&X|-sv~<}Q0Td{_Alq<D>uj~X2^a5?OdkARBp(tibKD+f08ItumHVHh3YGk%oE3Z'
    'LTPV@zww7Vv(ic3Y^;_p16h0fD#-|blq(|2Iv9=<uo)+f#$ma{bS1IerA<x4FMp5{TGmdJcO7`4v*xu51<>~lp=aqQaUe$iLm$82@q6~yZyYN1WY(iui1t^>'
    'v=>JD%DuK50@J3WwP?Cu;d*30mto~eUy=4s?wtK4kz`O=5SSvimtGBlDD-b+dUlVTK9lG&*0n3#5&@>57SiHy0&+3f_Ny6QD1Es>oJ@|rk5+>h(eT<Slf9k`'
    'l-ti4{~7E#|9>v5pkW~@4T3uCQ(wfs1aA7`T<_Q64II~B(r%IUIqs*>zu*P=m_lv4>ev`_;WJh<V2k$8IX}9d_C`1ZR7<kGLvs=dN#ils<O%FD&-umiCRXq>'
    '!IF^fQLjdetQx*#C#KV2U0C>sCAyd2$@BO!@?~mtKf!fG1xvST4Bz|rXWy}cO&Qsqy5s@wK~tfV^9HYK{<#nmI7c9?5fEHJ1u5`zAIjkBNZdC`SkAZ!HL)9`'
    'QqbKReYyJFcndf&tC8Q#i$xT8v%f-Y$sqEUl99*GCDeVb30#;6Fb*{;BZfJ@NVX3?sdlw%5x%c0%{-rhh8n6aqN}vJu6Z;hJoP2{gY>^v12dwNu`B!vKdMRP'
    'Wj$*`#oBPRzJ$(Tu49F+u`7ak`>X`^yATJ8!JnOw_Y1gf4d>`Uu3IF2O82a3)M5m&m@zqYfw}9J*8E{rd^Ot%zHpR3?z1LaF@g;ae3BAY1eieD{@5R2&XHc;'
    'vdWJfC7=K+%q->+dAfiBy7VK-8Tfuqtpv3=SUte>QSEy!l8xoXniE&fRF}tl0yWQ`gt3ZBrHDrbW{0)~!XvhuVt|p{Pt@H1^FoFw1<BTKi?xN&GPnip_=MWv'
    '+_%~X7@T3Ztt-yry>07RTEh@@)$zY}2r=5fo>a)ygks*`c0Pu3t)qG~7wGr1I;=eGTKMsJN=&gd!~b_Oo%Wyol+u}IWwC3g3Q38{oKkir`3o4<*AK(aVr4Ac'
    '+%g(9f*#5du@bsEGuvniBR1%aiNNQ=tWTP!Vs)_3W*L7IYmfg9&>z4p&q}R~{Cdhq2;!3KQY?9iQwDrD+=Gdg;+k0vWmDllI&Swlj?#wO7`QN_(xhu0M7gvT'
    'qm90_{3-ZnByB&G$R*0Zx;Qc!Qm-Fd5N4myUpw{a;XyDrSRA*B#WPXMzk)SrmzVXQ&?xo>pgLN?`qRZ;=u4d&q77Thn1xqRbHQE{JudN*AOV(>p7a@7zsBDr'
    'Kn*rTy9W2rpQP!(Cq)R=k+sV|rKOGpHZMFKIm}HlDV&<5sa{45S-OZ4)uC0Pg=D76G?&)V+mx>HUs>C;LS=Dt=A*PMC3kJ`w9x}g80a*8_F%+<vENK#QC5|U'
    '@mcN%63g4_+AABwCcUe%jCdTR;%$CDT$tKxOT<oj(ZuXoq-sAhQVg5@)V7zC%ioFn@vO3jPG#4_kq`;=d-_~lccd-|<FkW`|K{+4X6{2eRRWf?w_qn#x-BV^'
    'u`mYOI25roDb28b0i6IHiXGDy2I+mM+kjzcEh4<W`rP$mT@iGKeV(aNxXYC8s6Gc^1Gt?d<OmH-6>uyAkC9hc(xjHdIde<fYkUcStmQCwdSDI?e(yvY6Yw#>'
    '1aV+#=<swQXPMV`|635U?`IuR`?iv4fKL|N^PVN)@-EbkQF<62rH!O+oBnx=YWDgPLi$%Qn6h)#(2Jy#rOS>g1^wB~a#F*is`^LADO=fQx(fa=4O;Gyk|@Jk'
    '?!bG>$zt<xTQ7ZA14lYII@1vK>r@ttxj{w?Ecjz)9pH(I;<(w@!xDNfOt7^N!)4%u(r%L2J15L*Yod(7rS?TWM}&GhqjH^f5vn(z*$P~Sl<TB;y=eI8TR#Gh'
    'U%a^jFTwxR`GxvJkAupIVWw$cI~(b~az#<U+#?t4O*mIu=_T@gUf1tsgi5<kjijDLis|NI6nft}1!s!MAgLfGnGqa!rc}0t<`E?iq)OG&<<%8d3DsgY^UjSm'
    'fezr0DZd-t-Ls1mi{Tar@+W#pPSb3HIRFRPsD@KeW`KObYB4FVQ?cbbT>RRn1MvGg{&rw7#>u!@kI<FNbpI;HdYbuZGM&xpqPzfewxoJR{%GNf<n59^WkT#p'
    '?_v8+hjb<GDg~zH-BV%?J-D2|6OkvC;W4*WlIgWejyY2UySe1Z20w4B>pYnN6X~v=1`jW_GYk3Uee*DVh@r(hY<1`NHCY}>(Lj$}`0hJ)VaHdZ$vg}E&o8I-'
    'pS@RCBGRqm)i7ed88p|U(VKx6x5buY2<0b#aRuiC?si6W8_8$cDH?MV>@U-&H?Nz_)#zGmH<BA<bS-zrfP3C9<R2eMsY;-}0+ZNRXAPPC{4>H(<0AaMGj5RS'
    '{LvJEk{?XVor^<8g^z+dj9jqoy)FuEZ<@`0bSJLh6^vlLYmQsnm=^GC7tdUhc)0`Z2!MX5ren{Lm<LFQ=eui?ZWB9tf4`Uxz@tITI3zH;f_&(&@1b_L$3g{*'
    'a`X$lx%3ZPl}RF^mGFRDnH3-~T;^S^{K<WGLl7bYAGeEe9|n4W!2XA=dQ#WUIhLv({Ytl|+rQWG5QL1FZnDygvOmNJaS9N~s<ct0iy2p48`7<X%iaRPEpwEp'
    'J%@002cO#H^}Nh?i2&15#1YXbt9+?h&zMYwU9~#hu+ERXIXBZvjH_Ypj3?LZbY@U&K0~iZ-x<*;Y-k$G5Uk@B@I$Ey=J;zw>lWG=0|ZgI0zQ?Dp)tSSol%@2'
    'Qmw@r$PQSw`!LP@ldT3;0%tp=+TpA_6DMy6ad)JUk^;lqKp)<|PB-a|=<&L+{HmoRDQXcZ^D}=;?3kw9(A7Xsn@{L6qo?>ooyB+MGG&pL)6Q;`N-Q~C6i6a7'
    '`e__f?08#lHI(qYEitQ5Uj?F*rM`e8&rrE8-FB3S>)0oGz=PNo&UqK~Yu<6X0p|9_9l`ohBSwl`z|38>m#)_n_w6HKXQq(KTCeE^+MJT6d{R?Une7R(f<=*d'
    'c$%_1j{gV*rJ!HK1M#b^w@OFM%_?i{Zn@gqyuUxbll%4=3BslrbS@#Q6JZA?uJ0HJ4^M^@xaFU1A1{@SuQVu|EA9}uhZitl4JRSU&G$w@k4rVOut99}k275f'
    '$bZ_bH$`D|%~o7`d{Xy0|2I|HWpr~?X_+nD)N@g*NRIE8bUq>j{DmhNa>=3am&BFmo?=_1n5(jmj}4%_f7&J){#$AeV6><db`kIe&Ck#LuViADj=%e|6^iH8'
    'dHh~SQ6;qm#7TZdfLosvEf6N%Enh4=$U<y!c>M+W3IGZH3kDh_db8S?Bcv!QZ%V<{++R3o#}ip^l*Klh9<kJ<F!gx?vDH_q0NIQ!EjBP8(MnCK(-IDBe16GV'
    'k+Nv91iBch1yUs`9_9=jDPIr{g!qhXZR)}Owx)2oS~@FW5FYBfw@B{I+I{c{vu@|w8lr$NYh+*T6wXhhNc|&$0Z&Q0Kk5Vmk1@N2M-z*k`yo$ydO>yM*mIvW'
    '+2DW*!~V5h+9&3Zrlqd%qM#TK9(OKY2)v0(j}-j!zbdTe3LP<H_ZyHfbM-GZezr{(+h*8*rm1a0jQy-;QU^cd$T3<ovG~$3_Rh3IMH%nl(GlL49sRCG4Zw-H'
    'wCdI=!mX#+xzw(Z!1cTaXQD0dE}TmZFk7aYSAi@%NYAU}h|eKrXHP3dZd=Xf8~D#up?mvJ!1QqagT({3NXD2Em;6ClF!$6UJqfJV&SS<4F)EC7)^Wu^h4FiD'
    'Kd)6c3Q^@5cVhOEEAhci((3Pg@yP+@<W60XBvfY<YQ!?I`4pG;{7z#69o<3K(-WtNz_`P9{t9>;0_aLf9M0l2lTj2@2)#xfvV;heT0dpk|Lwi;%KCsbxJW;L'
    '$CUnZIF2z+?L4d~R{7Qe`8rTBx@_lNg9QenAy(rwj0Y@!j$rk8T4X`0EqUu3;v6r9M0vnEvt`?xDkQwrTV(a-zbOOw8RcF_L&$yve92lDQ#WwDr}p2uqjI^n'
    '@`av`orDG_zi+zvk@dcB9LXvDBqO4{kuGm}^uXAH#Tk1pGcY6-&iuc`0V8VZVuzgGF(;(nE=u3S^{il6Rv5>ko6MTWs}dLROt%y5iY6#V7Dmsul37h<e1o5>'
    'JUfS=Hw=o@n#_qK!7gR4WqJl2yGy*_F+UV**!^D8Q%c%(opIAcD)NycWkhQ;eE7MEbGf;yJwwGBODrHGAut8$(l%2!avVwD0%=w;9v9^VK?#_Q72s*GfA_Bz'
    '`#d+dKtR~5WbB^P4IjVzhH0u`oDNEH%{hf&W*EZpBs$BH+@_^Latc$6X*$&wU*LI+!*A&`xT2UDx^B0HRtXr#e09h|vyYXUD@sCmBI^QodV%DRy&KRm7zKw}'
    'NG;*;@7TD@wP(glAg(rjU6u8emFb{dFAr|ROSN#eA#Zx7cVN$Wc}Fu^o2kbMB+<=%2xCDxA<9s2YIBiZJ5ut}<~@k*v;)HTp8OBDy`GRM4=Cs`?q*}A=Y;!I'
    '{<3VQ_DEn%w<Wet<8l&g@<3L3nlkP0NvykyS<O#(!@Tx2#K+Jtdyp(`*AChr8iK_vC{t4KZZzZh1P^pMEkl)kWcuu<fce6tqKH9$ZHf6Ua~l7y0OG&s3}JsV'
    '=YpcvSW$5(M_&hE)xJ1^4HKw+z#~=|P>uhT#w89n3z)|wo1+a9C&(MlccnIbFz>J#9>$I{&&RP{@D{^bg>dFaKC5M}JX3>4hdH-fdVPW`hsqfg6X-XfNiT%s'
    'UmEf~j;cIt5$i%^Q3DA`iX7sxm?8WUr}GPFuf>^1swE;o51M(NaC*-I^P%r4ao?-ZP@JFW#detd1gj$h!Hhu?Fm0oq`bj#<gjI<tBS9|DO!OnG!0%K+D(f*5'
    'w)3M%VMeKyNAELQ21Fuik)BbhQ;f_5yK$YV@YE;4uirzU`3iPPu4Q>nAF*tyg@xN1IpmjQ?F~o&+f4A7^nLNP?L-ezbjz=R{3CEB6vGcrw&hG`Nn3F%Z7v4K'
    '_S!2+nq!pKN@<#lH@Td1x!shN{`{dVrvC}ldgz^lhw$O5LT;*+G>482$=T|jz8<wk^cwMPgN_zR<Sv3=Pc`s{zp~S)?`VEOFXGnf+;wcb*G39Gq}e+AA)+!>'
    'nFjz0&7TmBlOf;0q%Sen$hW+MGF*2NfQ?T^Io3JTeH9D?;6nl%_}r{_ityzBdmOn>CBTrcm|gD;c@LhI9RkHBNlk2fbzEJgp2*v`!Q%>K#t>qt2UAfR4)gSo'
    ';yGz}x~bbLIqE>V7V3?A&?hr=4?-xOL)Gx8iwQ;Q2vmz7YmC^=zME5BvQgaHKb{P6b0J5a=h@4Ri&qo^;v9A<FXgyJ-;J~szngNXX^~EPO7{&s5Z?|J?qT@*'
    '{Pc45l7%6Z!KZ|+&if?hz8n6&UuX968{Xn>j3Vf+Hi^V|EfU)A@o(79hRkrLgm%Q#*v;h_5SqbjG8;uUOYz%3=U}&SW|TgfT&XJhe!+y2tc9yeiP4EDk*sT|'
    'mOM4~iRLb_wirFe2l8zSfv+T=Ik`P2qq0N9KZjqsaW!*h!z{pJdsryWKTTCu9@MF!KkWqMo|ybgHtcjtLhFK2e-<42VOof4kJ_)JQskWI2D=F#0Y0D><A2zR'
    'T2K;HEYhMo@nz6iuecxn17K2*r60;U@26ZfVX>*p3u$+4FfpTg6NuIQxi>)#h?%7TXUa5nyrxZ9CT`K$h;YB;T55!Di8&<kmN?3vJEB0LMTtRgD*c}7##P@r'
    '&4;_6rScEG2FriKr78_DcN8E8qIdE4$J~ei>Li0iG@Wz;w14v&`oXJiv~c%NQH`w&TXAeLMJC<(Q=*_+J*>sgA2173%>aw{IVz&2O(apR3c2-P#dHvKk|-wc'
    'bgW4gKBxhB)d|?u_+UH@TtUXio)z~~7uTu=dH2+1Snay){@Wh1<$J*qFiH~Z6y>z}^>cZFy9nSBYY?z*E%UWMlFk*?Q@Rg&N)d#x5vE4OQ8rCm!_I}%y5Brd'
    '=5Mn(Z$@QrSGSrfM^>t%^^6e!s41^MLcz<dC7N#I5ef#EVAT$REPfHZyn4T+F~D1Uf<tkvc{(nn0k5Z1CmYx?C_>!A81dw`@!3Yb;N$!>x*3<&=A8+lK1*hR'
    'QLX(a(SqK$W%l?j2jg_-5Q@QT?>s{3zUrovWN#kPGG#*UZo!S-wz=LLJXehYip0?qRO5VGWW;+&Q_VymR6Jy@n&OuNlF-5kwA{-{FykokR;*m30->-<6kG5U'
    '7rux_bJvcm1BTZ!)#!Th3Vj}Uc7}#SL3P`uerw^uQDk2NpS}#NXR4iIKKY^~J0Fwm(d%Vhh_6LiT8w%EV^1(Q>ew{VJ7$KfWCwwai%*8V);4?^Seg<Y6rY+Y'
    '`Sa{}G9SanB`Q-UaE_?HqXet1nEC+AG2FNW(L7){Xqekt<G1QaLL%FHaz{$q_&#F(KJ3yLAZdaLY>o^=5TkOf0%SybU{W><dS}o~K_?Kj)7u;afWVa6y}6_4'
    'uV8RW=jN1jOp|?uV@HmH(If|`t&km1uk6!A_+f9zFqMF$*QKU)olzuc_i-H=q5&as^}m>l#vS3~qKi?|STpWV%w#f>7oyEu`nCP_Wry8Jc(4UTe3c|)7{fO;'
    '^wO7+oE+wJWJhJVx<~{0K36h#ZHH*y0y{PULy+K8@@dr$v%oe_Ct5QX7X2aGQ6)I;Z=}@O<C$g@%KkYc%lW0%2Q|+oA@DI~&j1LQ-$(N(>gb?O-t!)ec%zjH'
    '_gF77TY+K@1@~+;r$KJE3~Ty!IKQJe&p@$Kt;{}6$)}6oP9<v-Uqry<@dM%AgI~X3oh61U!Lv*!LbwNj=-sH-{XCAfnx8($D;ib$LAsWVeE-O5vfwmjp&$i|'
    'UhZ2+(XDeyI?7J?VjMZ7V=I&)1q{h8oA+Uq`7M6aDXKE4N6oPQcihq%K9}0yvhM>TECP`nPj5p5s6{XeRS*)?uRE6B-sd<YL(5al_)faT7;Kt{MK5$hV(!zA'
    '8IZ7DdPP1=tAR+W3<i^;s3S1>`)1cTM|N`&h%?|@HCZg3(-Tx|DCa`bk|&dx_AO|mfuj+1EV&+y4oYU@Up;&b5HtXfj>t<;GqAub=m)%As4=~mtpdaO-6|X+'
    'N>{|hzGl6!Zz061q4ngxzUdm75k>4i5i8f)8h0PXCf*OeyF(#dY7iwl;#|G~3hFXzDf6)C9j=mG>!@<WWrh>q792v9{o_`SsrZxL%_JZ4lIu#ZiX|4bI}#<K'
    '$B^{Z_LmdSDu{Uq(NA5ob9qz0aH+oL^@WIXkWEFHE_<^{L~yc;3B3}@)ENpUQT8=jz*bk~+h%g*whLGuGn$Mgd>qE1VmnrfY^tA=%^`Q1u`mI|T7?inS6Q}O'
    'px_dCu<jJW9lN-PP|;}V%Kwl+Fd13y+BERwF|^*XmL9<^zW&&ww<F0staLg5WdQ-Sp1ynNY7d7@jo`qeI$P7<!ePts&nLw_MXl8bDWO79CPY~@B@|znj0d4G'
    'k_QW=DQK+c%EX_p7V4@crb@1nyT^D%j<AIdQQs5uR8Cz4yVA5D&T<$B)7_i&0e~FYLR!k3MRMku7QWe!QZxWMTu9#K%E>Dn?NI(Nvt%)$CeQWrF?LN)->9OZ'
    'Qud@-sU_EL>8~+>tXt$TWmsYFn1@VefPY8g$Q-n?SX?kF_`_61OyWoq+IS3Qd7L;I-EKd-*p7o<{ZruXxX@K9lf}Q6b2KEvQVm0#1yC6WE)jb7i2JNqtBdP4'
    'cz2G088rFcP?EN`V}g>{)(SjO)eVe`m!oN^$RO|g81s`yuAnf7qwQJ`Sk&_TZ!{=ISDdmW%p841>ioQlfkaRAQw#nq+eH|xM0j2bj04b6yIrR75qtdTE;h_n'
    'a(n?itt|q(t)XI89y{0v{7~yFy?l|kRd+VM3e~ZDuY*tts|ji&AOW0aJ@z2F)Z>1Vx(JlLxFN{<on2RXSv4m4f!kT{WC~?ohnMR$m-??|QeKzwV=5k>nKG&>'
    'Kvq@$`DeZ*qHj7j%61ajAH6OTDIj+79bS~4O|OlbKTZ?YKT`A|D}$opFhK<1?0noaPt$P9ro!B$Gyd3&I{Dhn=G)bCmpPv(ZY?s(4qxU)2?SxRS1JM7MpN!O'
    'UQe;{jAtM?2xA(k@sJgf+waJ4LM=q${-<mEZMoLxDsN=9N)`<7vTW#y5qXcTTxcJZclT){vtq@D1uh?o*-?KucVHO-CLn;467odt6adJ77Oc8ouG(9_=Idcg'
    'w>B$exSX42s!8ZoBqC}W;hRGP$LKHZOE+5xZkt~|jSrE#b+0YS|FtoGNgoHf?d}ZE1wJq%Q_6W8JxgCe6WlbO^%^={bfP2HqPDr^iO^CyYur|LWM1sV!=nO?'
    '1p3(OlaJY}3f>dw2M!PT=3{M#v%x0>rin+NOOP<e6hZe>cwEos4wg%tgk`6N`e|~i>QH?bz6Ky(XZCr^qVU1o<P;xAyqvk|4Y9ta2=%@$E7ZsKw$(gZ1gs+k'
    'nt?jSUF#3xGH^Mo2@?eFKFe;o*^kCc+I>-*W(i{vW!h5NSTA=^EqE{d!l#+ut#LPHuf3iC*|H}C#H^ggkZ1vkNh(<p4!MKOpUB4EcD{=HVfs@*o&!qa+CuD('
    'k<>{Rb|}0;v!fgW+s-ZojQ6{?PxB}Hd0t6jT<YP?HB6Y$3p0+w%!s^=+?+~?CQ{$Kbm82KxOOGsAWbZbge=lJw;)zThzrM8T4ag2^IMtB<=-|}cuK54M!ozt'
    'EOf7#bsXgIwt~aa2qnH8sc}<hPrM;wDiYk9-?XC}Dsch!M-Tg(d?iUsmeW>fKM4gnld;Nh*#Mc|&kEa@0Y?=rcW%eG!rVT9MHs0hVJ0R{?=SP8;V~PN+0-lh'
    'dx%js!LP_mJ}MEF<3cJ+xP=XN^DZ!j4lPcLf_5_sjs+(#r?AG?cCV^vd64L?3*lWNBB>Sbq0+1Lem531CkokkB()F|T*S(<sPy;BQ(t&Fkp0iI>~_J<PKJz^'
    '`--`_!<O{ORHp65WrG3$2fq5zyF6$z8qf7levYc5*<oKB-G~p{#PHrdB%6J4$h2B<cjp9AYiOB#>QuSjP;p#`-Su=&&~NXYDxD&~eTA{UQ7bwkR(1$g4U6u?'
    'Zdj9mi2YF-N?yTa{2?3j!r92rpg|wBJI@15yrG;@A)I;BVwkXYn_0G~nLuLMVdOUF$!KZ}K0@|csoP%8B!fRXXA~tX!vNJe)fPv~?bIv0tKdJt7x~1I>9Y|A'
    '7H0$`6!(IO_bMfL`@oVaua9(Saj??DEdB^g5TBoA;+!1hz(Cx>3IaB)f_V@;cZh!n6Nk7#_q)wuypN@`tq)vdH*AAW-=P{8*Hz<0axYAIYaOO)&JP+N3uTna'
    'DjqHeoq#Sla1#DVSjIP#RI!sGQJmYNdS(p%ow?KpGibgr7&2!ObgD%lU;2{ipYbZ&kGSW>I9xtQ^4UAbg(BH~gW5|;V@&irNMl1c`J_T2S?&WK9%-?e;G|GW'
    '1=K{6(p5(PWOf@^yD=Ex7&fHHw|5iTJ6>%`O*Mw3cHxhtx{bCgvT%)&+xePEANqA2CUz=&$1D<(@=S_wq29C=WSN0+3F>0^z)=Dn@1nOPfV^IT%~^;k)aM!O'
    '(g^J3)!;O5xNvGP=2X4XEN(u<%ic<wI@b{SL&YO#KRNIp8f~FiD8!C|H%S3vo8w*nUaWtPRYoDxxit|TlBZ8dd5kpiD^Fc+5TaFpRS8k=Z7D*)r&r$l?PrF{'
    '?nAMM1nl!cWGY9|HI4rj(T8`L!{Dfs+5Q83&H+Oy4C)~)OV>dy$Dn4h>puvyir{gsR~l+>{;5Kt@P^Rv;GcI4mlpEp&{#$1LY8VfW{y{EVKT@K8sw8t`jSfq'
    'vf51W*UC-uj?;9S_uIVrgGI|_yL3psk24%-=&RiY!a4w<aPpny9Q~cq6&|LHeShkZ5m{ez%17-m{6R~~gPj1-eBT0i)dg=4zkbB}O2a1F%Ju^pW;`C8I2`j}'
    's+a1Ck@2-e{_7=USgW~5?`S!U<%)v!#X|O=-dV#z!5WsLux*u+oCG*nr1G*st60mQ0Y4~(HC_SDJhr!8D5vmck*f@E;e7&CMO-jhiwX~Z3l~X@$>SGg6;|pl'
    '`m2k0M!%Tx)Sy0Gdunl4#$;~sk}<KRDDdn$PL`JwGCuOb`b&xUbh}eIlWrCggWy2j+?85~9?agfU6T@cf!~07%}dYuqWn`S!4ZJWeUtF-Esvm(A&~Edm4a-|'
    '1DoJBTJF=kCn#P9GN87i8jEtNWZ1b0VdnGSpn<E;;CJTg92*<M@C83xS?m#kGlQr(q1|7k$C34(^+qFxJ6ZtN7jE~5K+$Z6Raz2VK;xI0i~5v`Xq}twL#<O)'
    'iCw(O!?ws#G}RqdzM>HDObV+mAbP2Kt<kl1_3Y=*#75)k$zVle*bl9oNPr4FxYHcb=)Mx*X$Lvf0@~1IzJtDb6dlTG?8~zB?QPns$NNMIuDUcNd}_pK8)D~h'
    '*EGg-Iofh1EKU<R<j2ARGt|iRUe{To)XlpjqLi}clODW$NJIagp5nSXTEbHY3Jv2<W=u5K#;!j3hryP}wPy5kJ^7GgMUi086PN7}^(OqI{0L{e1(hCk?v0?B'
    '6Sh#2^giA;HmClScL6`=e0b^!*g{*;)u5~)67l%U?TB5v?2m@6eo#A2nVg*D#N7D<UPtZE0Za_w8yzXZOwJI%s+81;pL%qq5O0*M+RyPS96fmgHN+dg*R`mv'
    '=`l1=wM1l~sg9S&s#oNr(q4TvrLs_7(ITt$_R#ki7F=9OW>49uW)>ZLpLi2~O^we2jupKF4B}|VVIQiXG1^4;l^Z3M?jBtt#LlVRj<*y#8Cr#-!kNAk@Ge}2'
    '<YUq%w1zB<j;$zTuSYSPE)-#pFC~CZAKCo17URDTfq#{JQyF90Xkg5j)MLDCUT1WiHOwG>z^oSJO{-jk&<#C8&h6YX)_)!e+u<+Cyj56Ia^josBxq4G?rr2!'
    'qL@j;@PzaWp*$;jTT6gWW#6M*1|jetUeed2bR0HFF_UPAi*&Ah&l5b#p^jiG!gJ?S-RG$p@kaEqBnM#k5K$nm+1ja)-4rq2s24C$^;s%)>|8jV9XRa)5%t^y'
    'bE`;OXW49Az9T(&C4_X7JT^ut<&ilbvBIx&S^g+-u!w<O_XBKK&~#)L<2x*8{LYdhD%Vw~LVOTh_8N-dfS^KX<{KeE-FFjQSSldE^XmxqfjepF*>%7<`c-*n'
    '@TzA8Y~dZr$&ao}4BQ*xY8yrpQ$mePuSj#nI3Y*c#!nW&XNfH)WVXgQ?Z;x&);5I}x%{kTsy!`vKLF8Fysl?nI)(D<he4}t)uy9x;7Wc4CjMSxtV(sOeEM8X'
    'PdJ@B5o#f(d{ZTU2FQb304D2?HaioNl^$LGhmJ(kt{o&iY50ch@8IZUfD%^Y20BT#xcAEjp&)RYYBpy=@Qr;~nQ6~&!*qgVm-X}~(0w2==KDWqcFw`**L)};'
    '(qe?z(nPq)Dui|q(!Y>UKo8<g%5YScFO=RccJ%+~p^ApA7;hc>xgVLj<%zT^+@tBq7<YfGM}izVBS&l*(|C=5O3{gy_O^Hw&t^oQp-ZEHZki#*tZLr@1o!N;'
    '12sk7^@{!IU+?0VEMu!U5uvVxzHi{%x80XioBd6?S}U4*>ji_50(s(cPKWVJTVIi6cNzY(_46DlPpnV@GG}%Jpd8pj8<3OCC2XX}qD>Fbiuc-MNq`Ml>j$M2'
    '&-EKnvlM2<IT~#QWgyn~xM2f><02lm{w$!>9tTX9Q9H$~+X6jgGuG1Y@x!({5`_9brRepE-jbO~4kZnTen4fdq8TS0r!}JrnNk&KLoq(%_<+CLNtE(5#h&G~'
    'gQXM#@We@j{r(iS{{*nG*t+KA;l23S<R~7I;hA1p)(%K-y!_yd0+MjFFzaR`C-9K8vq5mkg%a<prAfa>fO@@a7GL0{mZ_~om9CmR%2jhLr@cACeR<7Xa7hfQ'
    'P|rTHRCP92Q>zzBXe^gKA*r%^VkxadJDlWPkKAO#hzBe8!_n<{TYnD?Nn&=e!53(u7kHpPK8+rDs&Z(f6)h#vkB-Co#>;#40*9POy_-UgVtLDE5U9HdX2m7z'
    '^Cx)X9Xmw2e)zM>Xd|9+#~^)MQnIKD4mZN2G0`*=AIWQkW9^PrcetI%yvqI7Zy8YQvW02BNqsNaKhY9#E0Rrj(Co`Jgi242NNEbpzGALk3-s`uv#8rg&UJw*'
    'OV{|vhY~X!V8Diu4_vy!n2cBC4aw;MElR8hy&EmHo+76yKdCLnbgH0Y<3n2wm4$=b>Op36%L&!aU9u(U`Ako91TyEMG|Vd@sc#@?V7BgFhfMXE-RGrgTU+?t'
    'F_5PlA?vk(hk2mG(Tn!ZfJQHbB#S)^#Jzg8a>_&Bzi6b5HLPzeX}U3<(?{KMpOPEqNE-97&_Qf_MMR6sT;{=?U#41yhbeVw31a~O{EKAD;S8FqK<qy`ddexM'
    'k=L$pvQ&4h1o&l}HZp4Wcaf!S>OLy?U3VUcz}k*=&!rErVL|$1PqGpx%WlRfj5KxrwJ4;pWTk$UAFHu^cLl1Qd1gAIEM`7HhmdK(ls!yF#6uznwOV(pJ{h*G'
    '^fU_ZR27eN?eaoVF=e~^Xx&&7jnLqAj`bnt*0c4_obX?-X-@eD+{Rmx;CarlPp*Ci`H|rp>>6y@p5FRj-9S!2`!-*gq%Ahg3g_M*&<Vh_4aLn5#+{_p>@2^@'
    '$Y8a3z|hs7%eFTPI`8ALmJ8;$aj>?F<I1in=SW?wXWa?V>D5B#K&|dY_*-$fYTva9osx66h3cibL)rJR9-OK!4MeB_xjOwcS&CCzb(=&t4ao`P)r{!6Nn5)i'
    'Z3MD4i9W@SLQ1D;F7WOiYd4Cr`UoxO1;Z;2%Kb^fH~iqb9Pe^?5BA5kaDAY}FA2LdpSP5naF-CC8Lc=F+eMk4!l|JWLt>~EtwF(Y#MV?z4re>ihgd|Zdk?lU'
    'Z-ih*O$VY4k$Pn!>S?v5A3;wH)t*2qF*9hwo*T^!I&mA?1QAph2za4FaU_)p+E}hjt!uE`aDp=8P~R?wrYJw$K#ID3g`GgXO<ZoH|M4xYkOu7XDyayv*w1jC'
    'eTzprIn{l`h{0tD2}sdUE4rhx$$$sU&Yym>qcqNVWo5?@J}+%%4{QBHzlyB6v@{CO2^Q4;f43S@Kk4**Ux1jVfj=>&7s6rl^PBn=RZJ)nmI|+@_l4klr6Ym@'
    '{lgZU3JhAsD+vBt6q-Qs2R@3!QPAK;>fvEMSrwtvSDj-je38d>o?ALH0Xt!zgA?4wELVepS1f~3io;PF`CcFc)<tw}nVXRL!@zmm$CE~*%Ln*d)}-y~?uB`x'
    'HK}C@7ZmJlUq8<LuJaFi;oV8+c8q&Ss-4SEo^tH<Q}R0Y5ka$^(Ka5ihJV?FHJ#C~@h6}cP!Tzoj~97?f-iJDeBj}B1q$-c>5tZxpW*uO!(8#s;q>^Iu(?PD'
    'xXXfWi<Wgaqf`q;16a>Fl*0-%hN&9xF{Bvr&-`{7VYCMpWeg{cEGKwc4D$0jKEED<dMT#Pf~$*QU1Z};#VZ=!HWL+e4go=djJ$$fuzSi^x5Zl6n#ARm8-R45'
    '`B<xCUSckBDk;Jf(QPpsVxndf_>C%=I41$-as7xnP^SmKR;_RE1w5XQUR>l&yoK2b%IHZFZDx@acMi07mf;HNr^foLZhJLR3`hDj)2n#ys@kBH6bp+l+l(cF'
    '!TPAzQS4$5rWTr+vvg3#Q@0*^wi$hOxF1sIaA-YriI;<XbA@_FQmEji;tSgMlaf<)u^zc<u6jumw)v=B?-zweRXB1uPW3uzAd|%vH*$Z)dDVfNFNTjJnK9<7'
    'DoQemB?W0r_#n7WF+6Y343>q}(yKFA4?de`;GPQ~?CwNwCfM!@G-{LDe`CyQs8`yjmz@_S$>p07L;%0wStfbOJ&-Bpo-^vc!qIQ5oOR^dyCVEP;?$NFzG-J+'
    '#4BxfE!zijl)-q3U6AuwK25J<DhBoNs#!xFIhnQ&B^T*_B)Vl(_JMbb@(~6E5fW8$0oD8Aig{yK!}Y4%>Ia8Q5kmQ0dO3gZC}$jZHHppah+T+qjKqg|9RYg0'
    'o0B6Fh=z1&huTl#5)z5}h;>&t_uS5(>$f^=L>tc}fYs2h+^#%=lj0OILU#Kl4qqPgXw2u9yIhnS=&Gzgda7p|<|f8z@d@xq-e@=bD}|n%35?4BdV@<v1<Q57'
    '=QFX!pDXiGcs!Y-)6$<M#3R~C2f(IEr5mavH_}DKt4Kd)>qfahK|YcVp?qiCwvK+9R3qU6GDe~nGI0I5t>~HfLz98}RB0uRw;`Aj0+7p+XPhOyG_A~5>?4EE'
    'E;E1%@4<=$pp&%u2hUm&k0;V#vKY?C7gK}6@Nz&NwM(If;~sIPTubP0km<3*zcVslO(~7CSum~qA<n*48<_Ng_M%kE=C##Et(H$N;`+mM6XYmZwPB|0<zIE+'
    'bBd1CPv~{pEx0$rNwrYZ{iH#_C_8<O_A#krpw12uAN;cV>iB&+bU$er)@bA(#&WQJcQpRsd-Tl!u<C1wK%vDzhPB$g&KQbh_ojv?mV+=XN;qEAGxi*F9^H%0'
    'Wk@<EJH*0lDGPCTse;*T3=THufY09WoJ9wp2~F}}-W|k&wi`z$f}{xxrh7zI=pwUXsFHQ=2+J;S<G675WQVBQG6}<<RXz}Va=~s>>lVDKr&XMwXQ=C-=IdHo'
    'sCsRIL)Y#vRoV`ZOnkBcoZS<Zj(yR;hfHs_VB)+JXu1Ef{;X!mm*)lkNVvW#?{vCER#x!G+C82(1n&NSwE3;8eYk-FQG0)-<t(D_V=w4<XEV!S$O5Y@m><(+'
    'ZcN3V$ji$ejPucUuNBJtP6Ofh#ftB^N;c9<@Q@`|Cfec8@9bsCd?67O8_bq(ia^v8qG}0*8H+?W)%|;mY3LqPUPxcw;gex6_xfdX;&|x^8TFkg6j|1td0CP&'
    'jdO7+y0ZKzEs{O-DmOljnM9mIuAzLif{qLiDP6_s0m^x**xuM!CXr@IB@KhY16ZIG0+$I)kIaU%-KZ2dA?_7Q6u-FwZr0OurjY~f&h_tma5xIqG1Qz%-wVZy'
    'V#EHI`yVj%^+EazI@%QETuaH*Y}nT^i$|(9juHJ|No*lbD~T^y+3t1q&(Iq)w8Yko_77jlydH-!<PG>q*Uj_r=pI=vsjKxPi?rTE8{*iG`$SoNa0<l&5^kmk'
    'D?cGhQ`j%DO0E9R`{F~4u*bjSB+y1>Yz?+P{T3q;d_A6pKviGLhfNSlz4u`rwKB$qD%$LZ#^wMBh{~@E!cmrR68|G2QQXruyn=6x(qwTxXBd6`TsXm`U1JY@'
    'O9fY;%|)`)N%^frra7wEG99Y1H|BO?UcJY&?11x*Tf6dRUOTps<2RMM<d~>3f;&#tpUZ7BA<;uPRgD-qI{edBjix!_N~ml#W&|>e;2*r7_FlG=n5p;5o~>Fi'
    '827&yJ!g3*qhA^JI{4Q9hu$otLZzEz=^9<AVa#el;u+*aW^uNlA68C*iq%*|Tn+b^118*NYc4HuY29ynbB}-HXgm)Rh>tGs7REEtC@Pa?3glAOwblD&AY;v%'
    '8@<3Kpi%N=tzEfI8`?`PgCMc*eQ`#xz}8$I1x0xd1143UeYTQNc;__!R^73CZakuZj`ZjHcgy)g*<N&I!ox`Td$P-M;sH|7Y<ysTgnpvD+MXy5B>1qU|5P0A'
    'lo!R+Og|>3k1`Wo)<L731Pak=lfg9WqD&=aB|X>nIjWG$ew%&Ee5o}`%3}3JHjy(8wx!_lbD~`uN*lSFC6encB4P(!Xu=d-jXcB|ec%Pkvl~9pCMH-Ijx0dl'
    'PWSK=`oVU^*ZJYZ4!y{|FOKR?;$$hLK<b3CB#hM=LNf3)3T6+;8&9;h_C~^Nu5zhz_rpx31EEwnMbvpPnwRyRu6cfH^%DW#ds!1VT8)kB-GcE8gc?laS}Ux%'
    'J(vf)U8Q3PduPme_Qt>g<bKdn%B`#)PpyI}gzE(k3fm#PQY7l1V?nE?I{v`3={&Bsb(6I17ys4nl@}?o*1r2e_Sml}P72hTMwxt}&&PPwq5HXW&ykp&>V+tP'
    'l)k90ye?J?dO(4}wXtpGx+dR}Zu_1qQFdmr<vr`2_^v6L@5%?LZf@m7U#J+g;gkz<B3hkcN4ldddS!uv*RK$Qcx5&KY8D8cd0_+JHa4(#9S%*HTV^!d-=}}l'
    '+SFx0!-pmp(#NpaudMXrJ_9{_$-Bj@R7$vOmTd_@Y5U$5H77Ct&r<^+K&SpdKmqar-}+n-*uUL6OzQc9sH@LhQ9%w$0*XL|<8vCHidK$C^MPSzHcNG~Mlo1='
    'c_W3p^6bs@E3-)fQ%V$#LhJNJ(wSH1td5?ArCi1#m2a)Jr|7PeFu+|b^iYnj-NMb4yon3wrm@X>dKESaWs~S!h@tbyXBcx9($KR>#My1vvL;x<<SZJIs-8>)'
    'V)pU_sW!lCpTf_g<)j#^a^q*1q5THBSW<5Oc=`SE@=Nrr(?&mPW|qAaRXI5$xqu8W0L){wI52(@3)YwS`_+Ttb$`!BcQ~@pB1#bMst0`jxyrL1RnuLQ2K}KN'
    'FdLT50{LrI(4QtMQ)H7HFHWm8R|qKt{$%(d{jn50*n|=&fd9{LV%Hp@`4Rh}L=SoUXFOCa?jP&Qv!)iv)ENtTQd%lNV->o#>;gT_3=bDg&pF^*XVtQR$GX}T'
    '2MR$lt8Y?#X;8nr7A(q7(w-kes~tmSsp>Fz2Ye*j67Cw$-s*Mh03fA8@={q+@I8nXZ-8s~V5kpsqS+6Dq0!C1C~<%br2F&*6@k<ROOo*{c*%NFN4yjszQ0WL'
    'J>{;e#>uJ<4BppSuB~+prBg{Ab{;VH0`mZbU9Nft#K&%;y?qC<Brn*4n(d_1j=9+kFiG*J7p&QdWD1i3H&buRw0rZdZlegdT8|Y)I*!~dQQvGDrlT<>1W_CT'
    'HKQ!mox>l#ToWvbLs^e2f8(-Hj8qH8;_I-?Ug_ybqfxHK8xgPM&V+bs6u^^dUv6_rXy4L~0a);Z&Q96yi(EuXMPJ7b{fUm8I+u>&&Jd>**O6Yuf!c7wKR%5k'
    'VNYZv8H)%f;4GzP5XVG~eE&Ztj9N=N(4MT;?ZZk#MR6s9!JvqXH$8WFk+8OON6$*1Nae!M5%Tz1_<7VPF2Eb8^%@pNijv=!FOhTk(~^Zzb9E^f$>~7k#oaqR'
    'tN0GN%~0h-DwE@4p1lkP-4(az{=q2EdTf6S4RjCq6nqkZYtP4OeVhMriB!{EP=c4Qt!R()*<R$B@sSE(n1r`ZE9aFX5C3KknxEAC?9**BaEO<=c59<pTa<B$'
    '8kY`b6|K~Ssg*C?8xwIdhgRzEy?I=zK-H3Zkj3gUsArb<m)Z=odr&5nk~dsrI5>};B%_LNwj^G*)+nK_>wvZhOZ|DL#C9XlkKDfYmNhj^-i#MvUsv2OFcHAP'
    '$Ubh#leNJ!Za`)4Dz|b#unBx9kz@W;1ee@Jf<hpz;V9>mfj#Z<@odgBi;TRZJ$PUV?HdKxWc+*J+I9pF3mxkv=Q$SDtsvf1K_XHR9+LZ(7~(|f{yxY)@FxyQ'
    'D>*JaDJ<{kfvOZolh|$QW04l9??(~A{k<`vD{CwQSHyLqX^2T8G)A};i_WP;orE8PitNS}xyG*$t7K!3|5>}^SVtzK?y%$$3Q}k<j@8>EaC&V^_PC;n3>Qe_'
    '7W27bf};*QUtds|e2>5y1p$7?q~>1;;GOVMlpO4`qV&o$!cxxI4&oGpE?GZuk;gKFT2tHw`KL7fvg>cOPMo<j>O;=VZ?h=KJkzOzvrL<9;lA<`J-W9nRwXYT'
    'UW6S)C6=X7(zrYcnZX}99Kv$gkstyDOxto4l`pJB4m>4USqzlpLmeDCu;`D8<voCAo9DEc2c8-j&w|w~I%<cax8f1@wwPX^E`7?fV1kEg@j$6%j=MBZ>x)d<'
    'ZFXv2JC-Ea;_s5k7>l&>fR&Dv5h~i=)SC|_(M|-8v#BR+Xb8y)|E9Y2Uk5`^Hy;q;BByL~t4)ss{q*4j5rct$Z1@t<n)DqS#`Af|ioJCyv*!A3Smp^^$gp$J'
    'ophBmG#kha9KsCKu*Qhr7mD=ncjsq7#8iBLUSQz7g!z(k+Tq(~7E9>N#7L);avUo*+UGS*JOKjOC<bfX(ye-6tRH>Gx;ko~S;P7BIU#|upN^lqqlNy{n%vji'
    '0aIB5@DQ-9aECvyOPhFeXBk~4$KEb|%cJH{3us+2e?-KC6TJI#v%EGZgk|Y~G*Vf;f$LT&UFMDt$*X5s(qI?6tq>Dnx<3!ir1KSmFIU$!l@zCOklWeXM$X9a'
    'hV%1c^Tu6WhPCqIz725J9(H{LBg(7V!!S~>H~zWljyP_v=l)&~8J>NcQ=DCMXDwljOr~yQS@CF?{_&OTD2=iQ8qOt!UHTq${}EEeVb^^I?EER5mMl8Fod9tM'
    'I1O)aizzfdZ?WrcqWo)}B)c#-O}h6Zt>4V|yc}yDP$u4CaH{xlo+d!g&T0p9q$m6PIQ@A44XW3eJ--+i{EyFvr3gPjvx5{3oCO@-TxZ|3>us5T-*`S=1Mxg~'
    '^DkO+>m$o8$e_;W#zxQgO@`-u$-tHUg+Hgnyr{xh7x>Gv7rN-WAP;<(qc$Fc!}QUx`^CGzw-(?b9?TQCai43eDrqK8C$N8RgxqCz3X#IiJ!7*(k(b5GDp#ns'
    ')7WNE-e7rZcUSa|5w*5_L%i$q_E45)C)`-{P>EG}D9ik7*JVZjr8%Ya@_^8<IE0WtlX^8v>F&LwDHVxDNQ3_fCMrO9l*nofsN8%0XKAzi8ehs5`D`yk2(sDj'
    'sX-TwP>th?@6TwVi2TKcr-@flwP}zd8m`9@J=%5rZ@IwGPXhjp{z|(YB8a{g0D{Q5=dl1PoDTEP0gPctSA{M-h7hzPAmKP`;`^WMLygq=FuSZVK@4+z{vFyZ'
    'vfUS)1;6!N^!uPHheW2svZiW$n0Z2|HfNTJ<cuzNXJu)1M>!n7nWAyLQ?g94$OZ#bh2JUG09Dy!PEp%LkiPid#8V}k$l?DmbuWkex6@V#Ey;p%Vi$Iab_v1}'
    '{AYPr^oymw$kUlBZk}!XJK{HujN*O37V~7A-w_pcU;KC#rdXGuig0JD=&74`nK*6bad^Myu)I2eI(6%BnhSX-ia874oXyLwyray$kv8`^9srdZN`(A?EyfZS'
    '7=B<M>@}Y{5IJJG&pKAvhu9J(v2u;!K;o;C+;2Vq3=}Wm7ol3voB~OzF&8&Wn|ZoXJ<$GA_OLeBw0Zz}BiYo^N=Tw7{)l_V7ggIxJNMM(ex`PDe`II?eymuy'
    'ixs~ei5Ch<xkDzhh~IU9%q2alGFPiO`+u0EB~W3gx7_Z^{7rOCEpU1|E)IbH&>@ve8KZ|Y#mq+r$og23A|IihVu1wGyhs_wRU5M{u)q%Vw9#PI{&8dLIzrOv'
    'I)%m!dTZ2O2$N^W(<z01bI&937{+Ly$>^7}sh*K<pGTztICw!jlQ;wc()N_R{BZ~s(l8210=p_gp_G|GRM$!<PbSAjbmtB!yOBD|B4@t)t6VH+a5j(znL<j9'
    '$I!XDRFuLUQvj8N8rnIQWwf&wKB-ppW~I`s!;eczI+hJYuNG0C{kJQd7ND9Zws~h%y~mc%<F;Ng@9TbNukNMgLrR!|^zd~`hvZwK8}%Ea7}*mY;E{+?Xwi=('
    '#Mdh?LeRMoJ(vFp4g=%hp0^74D}O5<28sxz4jBxfDn31e2`VE4rN8!u-QjcD8r6sH%L6YZI=6t#7lWvE(xl12@60W2pBgpW%1XITj?`{;2p~Y7Gnq-P%G$V0'
    '2gL47nt1?XBYi5g=;0XYteV$V3W~`c(*KH1T7_k`?cOO{76yEOZ=ssvsV}$isP&BJoVJUS2Am3S2N69p6X~b-(i-DEz*^g~`$2!WdM?65YIe_nJ3$N;TX56L'
    'Sj@oeK!9zLVm-rI1G17+9?Z$}5UAUTLh;B;$om|nMwiMZJY218-;zIx?-hxRzQt8!3z6KGN&mER0<jmH3&Y8|5;U{smR|@iZ}piSItnAL6IGL{dO>Lsq3*m='
    'zOL&Jbo0(<?pj9PwJ4ebDEc5-L>)2U3*kP{vOzoRqZHp;dG&lg)_HTy&bt9|E!P-s_gtf6pcL-0E5Dm(r;MtEY0gMf0r+u{>xjN2irPc9*>ixL$eJeU{NV*@'
    'WJfb$#f4V)RExK7wyDQXkV}KdzQXtH`ulqu9V$cS@yWnaSkeo`KKC{0-E~4rP=cVp4~G%T0PcYz*NKPjJsR8L^6!Z%opf6enI9=hhg9QSQOeGAg<o~+1-Lbe'
    'UD|9Mvu0|Sghp}hG@(xPz{5n1n7}f{@ja?`144Ko6iBhsRq{@2XRN9k0wQMGEh0>~uM0RkGppJeu}!tnmM*utq}vHoi5<Q8BmV=4unAM{<0gc*W#!#kY}R}R'
    'PM=QECf%N_Bj~F~d2|JIH)E%rCXH$_!4s>IaNkkrz*NKZ0h(pp-_L3z%{D4>Jo$P5HObEBRG^R=5m@f&)s+4}t!w8o_zU?VDh5q}&9G<aa1I}9={LDXzLeYi'
    ';%-z0nMmzn<2<X$omb0+=d$V)iq&jn@m44laRFR0dJ`CQSr@+&ePcjiA-B_#K)!M+-w(xXT->+%*comFo<4r`2|ZpxXS_}gnWyyEw<_bVVpwMwwqlEWS^Tb-'
    'CCM#EGR98%PzB;AnjZYePuOshw5tH2Lq=S9=qh}{W}%2$?1ur6u*eD`Hc=w@XUdC{6lLgWv^)88##cMv*B#BdhX3e${s-KWh89jGiiCxE$EmL-tcS(0JKL;%'
    '&^l)=lVx#CZ<@=kxesK)<1<>dpdnMi2h=v@UDZORH~8_ah2J{v8sxv%D387+N`L!m>6>N%zC#^2o}MVsksYLRP{Wlf-gShJF2MqHF0A98^Q@5|wr5z}&jsL;'
    '5^r4APj?#vKCPFC#7=Gz5c{+~<M4;c($kq&JY;@yN1L`yw;AnMD=|G#dHDnakNUe!g_5ugLVRUaa24p1D5C-}^@;&UB1WR%h<}4+LVaN+qlo|`i_5K5gd7WX'
    '1E~{$Yf$7JOpJQ%^d)2h`kqJfPV{tZqUSW}41D(n?(jqqvGfYfT0RZZL&#Qau++E~&WX3Nc$3&!2)s-b*|*FzOiL`ElEtlFYUS{H>u|dIVfV?-gal+sfQq{2'
    'fU9k0@PJjBy?{7w&HBFw2e^I@$({yUWwRbndQ!htqXB#b1APMqoNn_VHCB=r7Olo;9!aONkQ#ELftHrmTzoQ{4_1R67U;%foRC`fDLSD)hHP|n5Nru|-&ZW{'
    'AY1Ws?Ye{h-eAWV>P$$BRRe04aXOx1+^Qp%=ML9)oD+HOEcB7F!!dk}e?UO{y7a2CtyKbG7m3`js47jsWRPzQnINzy+d=7;(1`K)hAg;FB{g<gA`b~PhNaQ}'
    '_uirh-LdV1NeX9ON?=gjqZ%P<dVf}1$=L;)5jLnl4kEES5;xKgh9vn8l<NfiV*x!PLH@og#m~=MhL<%~c20T5lsCN@RSyAM6;9RQ-PdIQlSJFaxOU1K46ENN'
    'Vk}?V+P8Qy@SV|S^I#w@duKvVG(`Vd5I%LSvLz6Ho%}XA73lCq%|7JBa@ZtL^Og3?IE1EnFOYe0N0`9cAgF%0Wut7>x%cckSfUZr1xIgWcg&I(&wMmoD1Hgo'
    '#vhRH2$pTXyB=q9RTdc+-0J!2c#1nG9MCNVH~>%Ae%EpWG%7aECEJUqw+L;v++<V>KX=AXLL(FAW;qG>@(3)Pd`5Dbq>(@g0;}p}An8v(yXi@%s!;E7D_gtX'
    'QVKxAQ`aDMlO`QY62<JU!xbpJ;XP|A={Vn!!RLLU2d@#MO?2|7$f6|pIvN-%#76x%sjQ8hoq~2ZHGH*9x}L|C3*)pZN-~CFzyd>(Jwz=++9m$gpx{kz<9V&|'
    'BxFMdwJK+c(#bG<b^`tYNx=rcdO`WR)C+#ve6~9f=Rb2mne&)KV{=0QpcXH%d0Zed%6iz8NG@Qny}JP74q2s-AkaA&6_zVdcrD*TM@|+N_2dJo!Y2oN@WDe+'
    ')dhS^MdKq`%_XAepTB>V<(nxi?x=GqHXeOT75IA3=)^}XjW4>&f=#gheC|XbA_q+rALvg(MT3d>ELITf6rNp%Qcd}IagE)iR^BJc3`L~hj8_hP1;pwtG6N%F'
    'Gyz6Zp!{ERHbSZEOu$a{u^6oj$pGmM@O@E<SSoTAWI_F*88{}i3ICSoY+oPp7lA_P#GNR$wpweL!t0_8r^}T5n;v-h*h43H=+AK579e#A-s>vh^-Rq1po16W'
    'Ofou>Q*nG(6^jL_*a0EU@JxC^C>i@^Sd*wTKxau-s>@!cTfo>0+0BI_yUKQW9u6!^K|GHd7`QH3i|{bPJsdBz)N}x+7rZNW`!~>MRVx2(%G+~Q5qt|laR1z2'
    'vKa{(TxMf?XwBVDaOAeh@~rF_l!cB1fU_JV>`IAJNFjA^JHFffdNMHN#ILi_nv9%Gj<x_KhT*C9%D0wiFe-};D^f_Uf&{<Kjh;HBP5WH5HQ<~m>5hWdRVhFE'
    'CG><Vhd2>bX_puuwg_(H$9fzcMlO&`|LArhu8*X#B*7B`qv2FWPkd@lnXp)+ctA3TIFOU{Q;%d$f5!&;X(4%8k;^O6rtdp<YXIl}zbEZ(Yr4AC6qBGc8+sh5'
    'n7<PA12TR}9N4&2B+PrUVY;@A|0O5tvdJaJch9(j{AS%6hjjA{pntgG`TVM{PZA$c3Z^k|EG}Pj4%&OYO9foB2p0?ry>F@L+SRz#Nw&hzQO|d`co_<aSv?Oc'
    'geAA+od(18CP$_cv%(*LU9A-ApuF!K0a)?DsKwV{`OjZx%U8ad5|ch78ho)EZv!c@h47n}={!48$X64sSIY<KTe?{wkQdeF5hH!Jb+}nviD>)LsFQ;Vgc)t+'
    '^-c`Ud8|8(Fc~8Mo2TX5QUI@}vewv&wsy-{ViwcBmG)weAxUd<JX~;@px`T~vFZr|C-Z<?Jk~(ilJAApNi#x&H{)p@gi)7Z8+w|rV@d8gpD>izys@Ov=uwnr'
    'tQ%4}kpC5ZLoYsM@O~v6iQ3Tkuh^^mlfW@!e9=z6ti_@Z1Ea8*7~N6lsz5OvS=23sdGFG*2YzgGPi+juGtrlp^|}ag@&|m!mJVTH-hLPNB{YN1nRcw@R%31>'
    'b(h6Xx}q}r=tKSHtCPu%l+Ng>;vK#;2-&M{4{oOFGS+IA@-K-U0W<%^1!A!qxVn~xT<fWVslKs;rY=n?Y}!Tdv*H~Be+fIkwEu(%NiI;Y%l+T&7ahmG!89e^'
    'k62)4GFfY?q%rkwmn&UqZ`K($V1;MMncUaO<==SQdj07lEYyNrmHNS$aX7EBq|PlkqUagJZnX5~eun+sDN9YtMntoO>BF{EP@e6ibjwg#Z&Tt>LCfvy-V4<d'
    'cE167QoUD><o?&xp(^VL??GZ-hpm?;3g=^2Wx+|8On-&N%H-8_plsk_*@Bp~ziQZ96!$}5dUyf9ud@z*E`>j<v0S|Yxa0^O1vzVdX0hhR43u5+JtzaRZ|R+s'
    '*19IelMr*<u@WAU<D*VfbJU6utx4q!dcf+7|Br-t1=&1|e%<Fj&E0S_m9vml)BT$Q!~o~)n5%;YVCIyA<Ux62T&L??QRBz(%lVeFPE~LT#KNI=$C+j#`Of{5'
    'Ad^5`yWZtS{`R;3pA)wcW%}>W=S&MyXI}bBj!7hGxDr<yIRsEB*TLNHqty$XOZPP|%!2`=ulCg{fI9eD$eJ~V+n>ecXawM@&*m3U<NJ_$D6$y*8pzGR$68H`'
    'W*(DACt~!<Iq1Q&r=E5&{lVq#kM-ud;*$<o=<w2V^q@IP{oWy))KkJ#Xf)eu`7j8<)HA@+Khb3Tv~a%Qx+Sc%DADRkbsf?z-cj0{%?m=h^(anYTQA6zN2*Pm'
    'e)%<aH@82nq@zygoD!{|^$mtlk$jW|a!aO#UO;~GM<Stqd>yH3?Uulwz}Otdl+p()j}tlV21H<60g^&~6Zhl0W0#f27lBfYalL$4q*ub4jP{FNofY7Gm9i~p'
    'g^N_Z`YvR&AI!*vv@QNEyMvUXt6;BbP+p%3&v!O$U2VTzEu!+7l#weD{c#IEVln!bhI-ZSZ&9x=M&y`n76JLoakNzaid^2-ZLwZ&Od2Ud(*zr}qceU0pu2`w'
    '_l#2eMZKy+VwwD?xAQ6f;%oGiFKtr6_&Zb|NDRK0M01W7hS-bjHTD+nu|Fb!DW?BVzy6YFT-*O>n_>yUUzajze_l9Ri4yU2o#+F=sP3gGO@d%XNkPcUCoML+'
    'd5D=B%odR8%GFjp#QAZSw6U16B3V0wFrfD^Hivfh5@*i|GLH?dHl4%tH*C*H`tjT6x8+GZsBo{y<&GJ{d1B*$V$NB<htHTccKT>iX9q>-Qj~$6MV$jtuN>CI'
    '2)_Y%Kc}&qzM_3Hzu`uvPu<j4fSg$W8=4$V=wmM~Y*SZ18Oqf9;PU>4->ugKB3JAl>?R<#hU*5^Lb!|fD4*MhnlWkDoWUI+?$I!xOc+`MY|>ew|IL+3hU$uK'
    'p^(SXXNSJvVzd_@H2u=7X&X{iRo(r6wA+{qXPFJuWJNV=rS~Ul2Jxd>B;Yt*(VLpCi38(yu4H+Glq}>b)@$!GZvz`3k!oRDRh6}%U;Oog=iwC=xXyQBEQw!Z'
    '1?h???9b>$(v57c#yUTK>aIE2xcuBhu*sx)7_dbsI|*qaM_lyZ4}LK-bq8p@;SuGU9@qQrL-$Mj4p;cU5eiMpjmq`jKoU#uq(&Eo_;WJy#>6~4y+rNHVu}w_'
    '(h%CA7GgWq%M{xha81IY+8PpeMwV3Zuok`IwsGrEytmv0G`He#W?iSxUbe@WYBE(FCncCNg@MU0%8dx`xM?<@TX1%*b(et&%;)Hz4T2RszcIcsD^Y>PI!xz!'
    'o`dam@9ful3+F|RJtcd7qv4AJn`VWKAWP&JEAj*qLohXm{icU$6LG(SQ`<m6M&;s*!>wOd&X`P5<I{9UPG7xwF9>266SA<wW3;yM^6ysL;L{75tMVAz0<QYB'
    '`{M2yF(`Q@xilK~-nbpvd{V(*v8vd|WJw4qQOJi3sxAcrgAlJ)Y51+cI0OgEa4(ezqN4R;_NSsaj`#~<dVq!sCe~S6B%2XB3umTUo4FqGL^5f!MQBRT{2SE8'
    'TUU)r4eYbSBpq3w6kO-iipFHD#5N-yIfxP3CrrK;FX_+D)x=Rn1>iapD>qyt*yVtk22xB6@lrj>79E$s58EV3bpHXoci-lz94TFY-(am0Btl{;tKs}zp2$1j'
    'gJ+t0abwbuT=tsxZH>r2RmY`F1mY`@1E3ex(8fd^cM*)B*y`;~&pGET&Rg^}kIwR&K85E^ps6-Gf|7HAdl8!*X-@17-T2N{a4#FN@zmftbGXxEg_shhO!KRr'
    '1qZtMCmi+K=a3=oWgYrkmMekNMn;PX-1Z;W?Mq;}KJ4SH(}$=J0k;fhF4HYsR?6`-+Fo(l{zQ{i>)#A9y)|hGe~es`gQ~$!wk_>piVP#$mkcgJw5Q7ur>0@^'
    'uwP~LRjT0XFAM$#vsLS!56TR>aC~gMIxNM}X!r%?8rA14?ctO8gm#8)xUa}i$9PgZ76F$&?y`Fnex&*}tmq0ghyhSw4Qe4dUPn<F$bL^?(1n84mOgy|aTc2u'
    'Vj%<WXHv!Rcm7jS*Vaq=VFp9+7I2=d@OZI#ZPl$8D*3p3d7}WA-vHw&rv7KFNip39Z|lvcHoA_&2U{|BPd^6*sJf$o^_0Ym#?~duutFKGZ`K?5-+tFekh(?>'
    'yosnzvE^^N@>|S}TOlf(0amNf$NWB!Ua=Gn;;Jb;fz95Rq@)|8_nr=NaMI|1a5N!0&e8#{+`<6*^=dT=h!57($+q|ivV-p0sWG$*pQW}IEBw<xA8a7fB+&sF'
    '^UQBA*RX#qOZ=JN%t3zvX{)oOW~tcx|H#W-Img8aE90BW#LnoMK;mq)C5JL5r_3RP4Zk)|EFE_$qN;0Lh#AW#m44Lz{~86B6O-h)r@5d<7bo+nM?De4s4q8F'
    '6^<k@nZPmTsq(p7fvQD%L1z4*_7KLfw+r^dZwwcBX!S(~yg$)#fF2{)@-VAO<*KtQ6E8}*dD^}JNJD*gbAjMFz$NzcCCYSy@l-*LdwbZ*>;~Gv$mBUPo&?Xu'
    '%ON93Dcr#>n5w#_fDzn9aQo0n2$r4jhxT|27Edcr*s~u7?43o8vg4XF$fas`UF&8r3Z~D#c%wPBndKd38$CfHU)(q1mf+Hg&nihhUPZK={fM61K3?xsDC|Cg'
    'AB{!I`JVOX=qBAbEsKG+c=KvI4X(^{OLAZ4lBFH=S<G-^(sTdSemP!*AEt8V!WkUd0QPtf?6jBvkMpt%Hs>DhBQaJvq1N~+7;zAKhN6~nNtFO$=giawdN6mA'
    'SPg^3uxkuhX(+C5Wk%srxFWsAwhBfO5Oz;^37bTS4j&<2UB;Pg=bTcmW3$^uhc-xKRvGl#f%D#l1SPGLsSGr}>NoX3oH5B2dpc=u_{CfOr}S)qC8w@b2qb$J'
    '<^L=fC=!X2uBgMV^<|}yc*nNTp{9FFNJvwr2(DD<W99NHve!pU%%cxt6J}2ETATIB)xY=lo;q1QEf>_--W-l15^}(+A_+gpm2tkRxrgWz*e=f$bJrC0+@)jl'
    '!O}l*7P-Mo$%`u;zxjZRSP2=8#QE;5tFrKWCT@eMPeBMI6pwcC`k(0$SZX*;B*ckk+S&RPio}-4Vg+Ua7P4p-QC0r>vpA;jo9{QNIw@-YE5=taJREyqYs)B)'
    'k^Ya)WRBU?OS9@Stfw{;3NCiUg(FbkI0s_7RC4*bfwh@nSrv)Q$exjIpO`AGj%@i-e6JFRDvz_mTO<7OX!+;7owfxi?81NvBcT-3=H$C8WV_|UDR(FsuhkPY'
    '1o9Rkks?lJm5wH{F2?UHA}`^dM6OxrTyTA@W`B;}8XJtOK&I)FQNKW)yk3#lIsw^&!ZBJIEOaOdqr_PoQ<aVbFj{v`XvTCrAyB{59kBxJw#z}v!Q2S{S}Qpp'
    'lam?yJE`z>AW89n)qrN;o4n1GY;+Sz#-L?1Mifr2Cs6xSc8v=z(Dkx*^yWY$@P1-P+B_~wO1&h{K1g(EtPS3D4>z;d5qt@!rdVqhH$P7PXse8dSCp!fStnQ$'
    '1rFc>jgA4l8^~64x6@ykjp?4|%<swv<$J~|qh$-g!wybYvn)=+Q=RWM%Z8ASw&ImU333Nls*y5mf>Jk@H#KPS=aj@%DCL#vjSb33^`#|sLM6U!OA8f=;bU5w'
    'EJ$U|Wy|t}=JOh*byXfj!sd&ahuvDl4X#5VdaDQ<tShBXjX!dHi<ufE_#&JLtK=OB2IwJK_T((zc_A6=zRyM70l-xT={|kDmi``!T1;I=EG8*j)nsCf0i^6H'
    'p4!W$$~bn6eX8JMJUeD4pMxlIr!>HNSDpv-P%Ruu>jdNOpJq)zvSzPhh-hSvmLO9X5Vu;!tn|hsO(97aXR}|^<MRtF7x*3D<t{eOBPa&u>x8<bZNkutTEj{T'
    'NyO^MX6)n~Mbdp~mgaUotbHm`zhvomU=&T>5I*%>N+3@5&D*{mAUw~=6}-{5=(H7n*hWf}x!?yVWz%7{=@enRM50Y>B>4Im!g%K3yZ$>uD7ioNwh7I-1U5R~'
    't1D8?J&;d;Dl2Dhw^z;^vHW(RV{#0d^m`!&x}B4+p!`7?+aQz@PG^7w@vn3;+c24#ioUm1CrD(4k#B%}c6+Z=H%sz1)I}3N3X8HuJ?iUk$anUYx%L)~(*q3k'
    'COy<xby`0m2MBOQ8fJkcw6Kht*)QgQ^V?*Hq*vcTE--T3X!duKQB>N;Uc^sed`KK#CqKs6L~fv3jX}9LS#~Qs3>9*fK2J@-7=ZoN2Y9C`Ok9eEOJ~*FLuD<Z'
    ')UL|%(xoVc3r;x*1YHeLt!-7G7I4m~Vj!@Jw}yJCUCu>+zpM@K25Z~dMQuaOJLwq*l0(5crSqSiO$6FGrd&78jLqb`C^p&mHAvjF5CdLltpbV<$W>+mZ4Vl&'
    'hdNr(J9E+xk={6^s{0i8E;P`{;V&{9vPq$${T1W`_wdL`#o6Q61fWS~0#XC*zln+&LB7ut2pL$Okid5=xTQ&jZho9iM`&h8T8-032nMoadbbMo^3=z}J>8Ef'
    'ML^*c5`YU7QJQS$%j2G$LfX2(EV9FH)fK!3F#X<>99r}{?#aOrzbFH+y)@fcrSd;8lFE=i8Fzrc#t<?O9nDuh9xOE52k@=fD#q?uFkrygZ`JBy5w~q4ze1Q_'
    'q^xgy__TF!wocqOpHvj9#vp=~P8s9G)z|sZb3tZdkcWo<>QJ2kMdaL{T8B~N)=gaqoqlFKX9XDyb7dX?9d<ZBZ0jt7hq?u`0iJOI%48C^nxaEifRUcPLtFR3'
    'UlfpUevq!^f=44gQsTCcxVo9Xah(^L>jZS>Ri;I_4);WSBMy>iPzZD+3-jJauD8?J<XOChw#}FtU6Q0;hk`%3>(k?F;d*CP1Kc|#aCm2sYv9Y&Rs+*rh9rUR'
    'L~y4XFg&P)ob1W9CyXL=Hz-*q0cmM48Cqqb?G4X-!#KZ=MWeO3l8|p|04gi)QeN1+7TR;9Pb;qC9cx?lws$Av5_ObEBlp9ECtJArfChNp|F?Y!h(<Ker~|Xq'
    'K8Jdl&1iun2v*ln$;4rL*%zJI7jOPk!d7m`cIfAoIjTXh<)vGB=gy$PiVkiRIt?nH(kTaWjAr9V&shg#9zxK2cX|~50C77#?Dh%iE}4eM32(K9)(~2n7(X~S'
    '{ig;eLlYKUu<$&AU5mVIKUS#GKxUjBu<zu^As<V}koP;h;Y;qE_H4J>V8V`V1)DiEcZG|&a|J&p(lYj}^h(}!%{W>JVl)E%=fJcwv7J#aKnmCtIg%G{R80%g'
    '#^@#h=ctkBGZ08k$q445Eq@LXt|C^AZ#Yd2?bBFa<g7z|oVd>1ULJ~${ZKGU+L$_ghzs?55uS+M_HimTq{DUFA`$HQ%~H0R=0f1SkuMfC(q?@m$W<@+c{jQ-'
    '0=-?;84o#!Z-4BPWRLI{b-iWi&@NOiV5b>ZMh|JM3{s=W75FAy3+bjS{rWzPYTD8aB%M0G<J{51y(o+6w3cZbPGF>`aYQ*H+|2q-yNe@7@7XDD#4M=s!Z?>Z'
    'A*~9Qm16Y0ueNz;Og^18Z2WvYW5dCu4xmV0|Efy;o%98B1w38_*@+$%O)z~A;uFxVi@LqA84Y16!mUv9GfldL#v*5d+L8V2zn9KN_R0>X=}dWLHkNc=bjv7%'
    'h<fK_lJAbZD?oA}+SE(V(d$HAjUIVLJr`C)Bc`t>7m}ELso*^MH@XCz{Ij+Wv|ZuIX(iC&8@&XmiLyorc-{<XIgBn2mSe9&(X*)ZV*Ol0d20oun5eQfe;V<S'
    'FzT~tmO#w5Vv*LM<wM3agY4~$YhV$AB8?|^8D9RswMNJs?!RX$8Ed~=#BqKVRTduuS=A)m{UuL~66Q=7NW%|0H=h)rv$KH&kB=F0IY6f-`3EPra5>OX<`5`P'
    '28C8Y+aGnbCh$cmsOHTZksy+7u1$`VLV15*#3=%aX3w;<-Jgsi06R!TkgdX?0F6T%2ITus8xvG3d>Fs7M>V1|Ey?P1CI<NRw6|)`DICtv|5Kkpn`?>+RqbVS'
    'F<4tNA-#rbYV8QxI7Ms(i4d@QfVueA@8RbHAKOM@i*!%y)2^d%4hp6pu>KA#p26<p$#hcBLvnsT8t~3PDSaYUDKp>5&~a7r$-vux3|pKkp0NFDLPjKJK*$;1'
    '67%nj7mly8XOgk)&jOT`i6g`dkvz0`S0448P^ms&^@nV84c(bXGWLfuG_@poeV_kJEXf;Jsn=U%IOTt$c1IK`3K7&mbV6=cHvtE%9u!z=DGm6BreKSS&(U}&'
    'Q3@x+Ev;v=mnhU!3njYVvWD3@ctWRZgdo+9RA!mJ8O7cfP9uMHclo7hQ}NNsgyVY*R$tX3ly#zzL)Q$_Upto`KYSQDkuvyi8<N87K)Slb$=R5m-TG88#r~BE'
    ';DY^wF3Z+nNXuFQiwo`5?sL_VnfZV{zu0=0;kTghO!x=<Ua?*Yw~GQ>TWWoTs^H@}QeeGVNO;}<cL<rd_0h2fXbJc5o%lXF{Wb~1%S@BLVnx`9;5Gdecc?@T'
    'yet$uL-yCbvAYS7*y6)5Gd$b;z?ndY26s&M*Rc?kC(gw7X$orK?>vdSKwj{i(M83+82F#6(ndWZh69fm+D`Ijw_3d@NoVR(yC#_q>3jz{iA5;r!FPjv7Gb{E'
    'U`>W!eCkcK)t9Jr<6?glf7+tNFx7r436O!hwnbo2yFCCViaA)*lP60{rlvhZR3u27&^64v-KHXxmJXePt$VN;g5P(`<Y!Vnm^qK6=EMgi0z<C01D+SOz&r!7'
    '?2}5Yg&(7zfp2!E7Hw46k=p^;sXbnv^YqW7EA}d$vIX2o`|@C`nu#p^dV0Zu=T-d46%R@x!Dpc?8Q4u;F0#qH+NqnkIEQ;{GN4<aOL4k(hCj7v=3gAs?qlj>'
    'p54RY&}IJ?;!_V2?Sag~`(B!~h6#GDHc>ukNYP5ZOwsocg^r_+t-L}9g8y;q<XMFKqccGzKjR~XhrmQrNu-VQOI|GFGZ>UskV{0RC2ioVt;8f1T1m}<r+A@l'
    'nBKXo_IeUilCl?T%V*V`>PN0nyNtekp&&ZqzL(tjRU8pD{7G4f7&4d{c3OfdIL*YKbphyq1b#5S`Z|<wMJ1B`=ZV5|ijm9T66#)NKVzjeVfiZnD+}qtt;h)n'
    'C6f@bi6rAhqGxIp;ms=%0c*a<ha@70f)E4K8PZ^Q5sXE%XB3Q)tneAj5b}9EOjGIx*mIF*#^(cv)*A6JfIE_h<3}x`2-vA*C1s$d0%)%$!DA&WUeJ5v`*SCj'
    'F4-bZ<fraTJdv@^(-p7~)RfJt<n(8x17rGWKQKSKro8x{Eq#>y_t*cNtN2=SFbLkgL{kcsub-2x?4n%R*DTwWcc<`C(xi)UJh`YhhaN|?4qS)Ii&nAm?F+Cn'
    'h|vxY7+q(r35KPY4f^G{o;WH}%~aRI(gP?ANT+|#tzLF<7P^VK*N4>sCA&vhw61wRLW`icV7zT*w38u3yQU^di_)T=npLGh{8cj@kI@_Na8opTI@-d(VHG-r'
    '>oEM%!DmUz8`mc^T)DvqGhEG18$tf5&LRzePC<P>T#Sv5AlH$3KF)owgb6FFr=t#`y8B_Ekvn4+ET)oDVoHhjLV&;&pTsXA-pKblMdFCMG|ykRR4su;OKdhr'
    '1r5t$Vln+}VRwh=hGHzZSCZ2le&Q^)V(EB=Q;jjiG#s2TLtACtA?M9IKggDtJ=vLRQ(Vk9u(#<TS4>2K3+QTxrpV?oKn<WVEG--UnfZX#KaLQeDuDC-Zz4)-'
    '^j*Nb>4+7+M}<pmldNW4>tHm&W_s_1eBkD&+l9}>m*VB)J8iw>t*YRZgYY0!OC6A+dU>wZtvVl#S_4huG>QzaQqeFh5D=oI!9e^`O(w!mGrL-`om-hTWUA_M'
    'YYRNvyW=jx->WWB10LPlU^PT*+8mxBfMLU;GFmM}(`A3nofs5Zpj*N+m{0~WbSlXDq6q{hCK+{aP7MWkz{abwA^DHAjE!G=A-i+=seS`Upz%|qEmv1Oft6HI'
    'RdX1|p%GdJbHm{spq^`7>X34~4?uPS1<bDryPA2SSayDyz2fsWhF!^7<l&@`-Ynx6_x&5vCCN+emsQo|qXA_~l-L^{LB{s>r4sb90U39G@9H=LVAu}Po`3H?'
    'Iw>e$g4K#C*ec_h*FPgQ7S_eQ#zm0D>RJAQuIGaT1r2xRS2AeS(!OmWCD`UZ$Mc_L?#DpR)GWI3-Xh3*toq7eC_ETXQX1FX57Gw!=Q6cibvy@0#i(Qm?y^pt'
    'o~=s7<t@K56|%yuIZPwjlcK$B@7_z@$6$88(d0`9c%5wS!jbM&2%;64@%|Lf@+$>o;sV4KIXCF$!6e>G9(sqS0*H8-w(-?z{gJa@%UYMDIkm0@?VhTa#DaJ>'
    '0Ft187?q0SteJswEFcyzt_qN>Yj@!~2W4ztSXHIm50?<|S9$YCwwnpHTor&?T$jfOl92YA@}jRkj-krnp<Q)7dI%5etT{e(V9m`DQ?*Tr6xw+JN)9``6~@HP'
    'C_JS7v)M*o&J$F8FWWC?mm9R85(7!R={M=u0~X=KXq^61tC<J<E@6v6-%}O5D<QOC#?^>8wUbcCG=(bTs9*R4s$4$ilUZssB{)aNafSzd`=zK-H*2irb!kp>'
    'YQkkZWz>6uEi=xoxuxNLd=&gwprhkF;dEHjJruC}$ODvYRkR>Wk`z;^6Dlw2)4S)|El4ggr!wQ(%(zVKz^p_!tYXs93L|AwH^EvXL!dZvxH3;(I>>CKbD2NZ'
    '?S8*CW=%88xc*peutQJ(sQe!mWE5+VBcs7loc~m{cmQV+n`fM=JQrEzgS(eoh42bduUE<xtHGal%57_^na<q`ELW59(*^IW&XRMzeSKKCOuDD{jH-?66RCMc'
    'QB$RU*uGYdo4rCGlyd~E&VDqs2#2iFT?kVr>~bZAE=6TjWt{~{<}T%+${_)RDe$pLYOWc%AYhX2`RLp`sl+bK*W%0Y-y6NG%QL>@b{OhzJiaD(c<kS||2DMd'
    'r>(KPc(<|yl6Z?)l{}g0|8g}WyKA=xPY&sp9Da`)0FE*C%9ksn1AZxr9l5Qa+{os=v0|)d*L=E9=Y29ZlnnEY3a{QXrs3IPIH|nwr|#lr(G~oSG>n&5Y$V=|'
    '!6#!Be-5KyQU^L_ilBgh@|^kL3@hmcTIOLi&$<zkXq4B8AG^7zFjvP6@m7?+>*81m2V?3Y4yN4!V*VKn1jao0zy144utPk6O`%Q|Z2>Oy>>TBN<bQ@*JS<Ha'
    '?+&_U;JHNFa>k-HpSoYIRbX@73ZVfVMXZ=%RdBD3o9?JTXE9!hzK4F1gix6qxtxi~O!(dcOelq-*{JNAQjuV%52cDF=3jB#6c0<l);So<1Q0p6Dp<?hOAzaH'
    ')p|kX@*!~UvSRqKgTu;}ZB<;pSdUo`Hcg5m6SG7SatzUr?#|a-sD)`S>=_tm7E~W3g)GwxOUwxMtn&JQ%&=@{xy^+p%yNjXQ#kUfF-On*HFc6Jx>7pGZd|x4'
    'nEMcd&t>DXr+M=6UNWucW8|FC%26zoq4uU)2I3xIv{d(ZD%H|x0<uFHPG>TfV?QPO;<m#vOsKu$P>5Gbk0=JA?MyjMEF1!a<Bv)hX9sleMW5S^sw-LtIJvHo'
    'WH=>tUDR}1aRjn8uKtWQyy&<9P|d8oFQbb$dOJu-WYLz(wcEhY1U75Htv!T%>AU~_dg&s=Kq?O>sMn^p57CPv^<qGtUa^fU)b26V1v5}xzWw;IkOSlwESn#@'
    '0?|5(Nbws_$#B5FG}DFdjy1n<PM|-Qw3iP#adI?6{`MSP&|sz*ta<6B+lgF1LlHMm`~aAfl}$1#-|EY)*mh<AzAWdq4s~_Ljo+BrSZG98rcfi!CW|xT*~z9)'
    'BWE78E!X=>Q6wPtJ@|)v4B38V=yk5f<v@u=IAVEvT1!4%Oa*grs@?3ZpUmBjmp>uiY9O9dDWz|>xpq+nkW3ZQMvmNKq#FAJk};(5(pQ{iN+^2#BvVNk(v4>^'
    '437567NQz{5^nIqEn#^U63|FmH2ez128z!N*Rdmp<1V!@DZi$h^iCks{2Y;)c*!48NAjFhi5057BG>`guNnXJ!WVXII*59kQnX~9WX-Cf1kF;j;g6x=|FzqF'
    '{>EP;kG7a8k=TteY$Ro7{tg$EO{Od6MyEDqD#E#{d-2^46kw`WH&Uns^zpJP#F%?nA404hmA+(LwO!oHEoj{3^2?pdUl46~D}hG>Lc%?WD|AmZo!-roUHf_='
    'RYbqag?qQ$5{q&QF_o3T+$A}032Y@P{X{u{+iq$Pk*zY1=c`+DJfl>3C})|^UETQj&JLoJIl=3kPr8!cljPiwvoah_Y=+s;9qMc}WD0p=)`^yMOZ#hu{hi3)'
    '>rl$<kwdphk-6|Y3`qfV;k64KTt?CH1@L+iF8Kg*>+wZ5erC>1lMW|sTo1@681Z9*z-oJWPAqjdDAtXP1r8?Sz&?cnP^zIT`Np;iIXeqS`<u_3lA;=!zGk#L'
    '5)^|~3Ebv>5}bIpe{fheALOPI2O%;fEDC%awAy?r1KxXhOOLbU>c%Ewd@m=16Es>&8U{<FzeShT)3e1geN;g~&)23=-dD8hMd?K|O7BCl8F8w;043VW2O%S~'
    'PUw?*MS45wY1@TYK@KYWEq~eJ)6Nl^BU3NNaYGD$n`GF__=<!l4u1r8aq-vUWlz~u9TI%+t1|4s;Ol1=t+>!pf0p`?=!avnd2ZS-u4LdItMAc4s$<G-VEZWa'
    'w*`jVBCT)03;Fz@lv<Sx39KghDjA&0r0N@J2n#l;?O_zpyUN-*nn6vr_?a7BiSuz9`Ka4!1PB29$1ro(sa}O-xK6w>G9%}mO65Y(S6#_w+3RmZj#0j_@tE#?'
    'TP!rDR8G`&?j#zf#yYb#yVN-@oWj~_vrnQ+6*}#Dhv@=13UKQrYYV9mdI<b=g!J4LNFz}`adx6LwMn}@Sd?&O@WjLG^51EjLEztLs$(2^N<7JtbuSzMfhC6T'
    '(W*cQz=;FesUuf$s#G-t*=MCdd^&IsJulxW>CWd%*1*uie?J*`BtW?a63LLnnUJ(i?_ZsC<3Rw8bqM-~D4={QyR<799mcQeviphu^wb|CczF|iFSLQ=4#da+'
    '0G{3(c>g)pK3nO0FTX(i$V_VA%=Plm#W56MR`~Oj?87)LuU!=u93gRvQ{_+0qgtP&8BoJ364@6V1`Sj{eJ6uG&9m48>PQH9Aw47AfH;buvK#0&-2x<xo3jDV'
    'X!lh@ilA@g)@#@*t7s)<_<vlxOlKeq7<;Io4N)9HZ<P0NKBv`$tW*bgG`VfyE{>bfUEF%0o~*L$ZYc}WvVuLngDWyhoCKV6=*a(Y`6{WiKGZehO)E$qnEg{1'
    '`2-mpZVLw4v>u=hfsJozmeu4wc`Pc}0^(vo3z!lXM~K*Jrp%PDKdKj@`JmX;712N>(q@+`IF)#-ZtgF_*m|hadQH;6B2KH0xhsN31bx`XgHM`)EDv`Y_IVv7'
    '?)|o7ud|QkS5O-pN@eMKs+Os-o?9AimxnvVo2|MS=GE~pnT%E$Q&%hgTFQ#Qs8E69PTX`w4Q-nO=tgd4<mrzNmRBElI$l+Uwuv|w739LQgA^obJfrzN-a-bN'
    '_U<EnEi?JjZ)K3cRJlZn(&KVC;T=<*vPky-Ep;!rSdl4m!`swFBTSeKo59NNnZ%Z)?{HDs<|A_&t3!X`l=9`7Q(^WV%J4iUM)I#Y<`(Z5U+|;9G4(%V(7OB~'
    '%|gdTC9fv*1*f35d<NUJGY4)e*mk&#aJG$!F0&($sZ4d{5!t+dxx;|%GDB01OE}!xQi^#7eshrVC)4jBV3d;wv95ADp`cE{mZp?=C?97Jd>l=S=y)yA(vDCn'
    'wO#X0JdwK^pz@2X+|sh8s<)Mm<Ag)i&@6ZF@E&~G7m5Cccp3P@(I|FQ7LR)g#P6PUY9b4y73~6(Wh?USyZVC>Sp;9$Avoh%i>AwlH!->Zhf^HMa~VcBsjWFT'
    'A-mI1fqO|HmNcaF1b3^2X-A+YlPkH111-g>lhgVb=T?(;C&$~)nM4Q+nL*`z?Ol<YgKUqnbt$Qg7GeLdAxrfD6n8m>Tq&0Zpvp1%HYoqKg-ybbLHYRN(GsJ_'
    '3RJj)|6jfA{rGKyaQx3T8QN{OJ{E6Q<}`J#1*aLiK(S0JMU&o2)L8uiG9OggFOUSodb?57nj&4;u*A+BJ&z&Q;{r331kMd~X6NNVU*`Mc#@o|o%qZe6`MO<A'
    'hGON*uRsGLhxQAav8==vj;*RtQoC?urK6lwGbKnxiAP0Lf0LkRngsRad0((;U+C{tNoX}~OJywfMW$g3YM=T-j@_W(CK|pZX831!ySGHvuSqK5;IPT%FAq>4'
    'P<vBp|8kSMqVyPV^kyHTf1d8-E7Qj<et*{QGi5El{JB<N?Qhc=CIm5^ix^Wuzn#MRaY?4L;L=Khk(M6sd!&UKt+f$=>t}+#`S52}iJbaJceh+~cpENVdX$RW'
    '<w21Q5yeVOEtO*$pBWVm^D}&)zlo{zZO-%;O{hQgRK~j+>uhA%sWrY-zCp9#-01I{7yUu#K>qW8)nXO-#-E=8lUF@75((KS#uDTj=d)}ATwD+fKyKqxp>-{P'
    '1<m<%aAY_CI5fsjCmkk}nR$(?o>|4%bhfnX8NgK;k?@{O`AxyWrn~pszs=`HBE&5L$2*8Rr)*m~iDRwaj~iu<54@(UVx|_&Z?h7=T<GCLdLf|jtWMPOdWj&r'
    'd2vOxbr&5`%t;5BV5>-$RqIqEC+kZEC`OkK?}`@80BtbEJxHMA6sJ4@ojXCCk=sA)Qb1-V7rVS*J23pCAng2J<Q(Kww>zOiql#Xi-@Ggw@;W#51G%#}SV-sB'
    '&LQS*awW;;lB5iKB61({z4V5o$8DRxi=%TuDDtuA0saC^*qE|Vhf3v;q6#D#jQ<^cb1RDEr@hF3sML?2ab_6%>lH<ViOOj%Vw6!Pr#&PXL(ghPPb5@McV8*T'
    'T4D<#i&Ewtv^i7_)}~59!zDdjD*K$0JF@$O11R4vqP+>n(PvMPMk&sVvCjLP?`8L1w)DlIYd#(!vRc#VJjlV=6oYO>`$X#-S~Gsj8mO!|5OK#!I9e!|Z<oFr'
    'Fr;6@JTjZM8xH30zwCzc>G@!gpo4r1+ej<EBfQJr8RqNjGM2S?H_c#xQ^wP#z!%=)AVIZf5!JUD+Lxi~!7TW5WBqz<_(TARYgr$Rv3{}Jd))0v0$Z&v0qKXe'
    'vInJ{)a2;(hl4oYTnMypYFsd5uZFh#7EWfRL7!2?-<`9qq9CE!GTV3tjFy_j%MnmXC$ZHi{(`+(lAi~_GYax;b3&;CoT)O3bSI6nAtA<7H4u>OOtE(g?(gXm'
    'E~dIuM*>^aIYZ-0c!%k|KOYnn8getP{Dl0T7WP98s|b!IB=|BTwLo<F!$bc<WCnP)cJ}Y|0!KFstXHjllH4Q*@|lcs0xA=xU!5rd8R`vsZam80o0bv+n|B?H'
    'q<3ltOI<)u_*En4oBVyg>jWwnUL>5`SawYZ9)QQzu=kdPE6-GaaJ;@k@>X%LIN&i)a?L)bS>QIlvy~9Wb<vyef0bOdLqiWaW=6VWC<nUQsUrM4EQbo8%MdN@'
    '2of{Sk%)nQv>Zl0tsS<9s-?2`{V5lCPj0b3E@)yAOm5!jIr5{k3lojgl5{L4EK71-<{2&B4aHky?cGvkyg7lt%xe8mB9%^|ornfJhV4LAl4*Q$xUvJ)Q+p(a'
    '7SL50U_iSjBoAfl!B<5L`_3mMvR$@U5#O?4ZYOi#yhJihQ@J*oaot-$i!;Bnv%X*A*1~a1l1NC@#*WIoQ$raCmb@KXs_2+&f&)cb!H^c15D0hIx<8H#VU2ln'
    'UJLl^S}H*5Z1I;zHtWc3kygQ#v8zTCpY78%A+!%%B>n5p3)EhJ3@Xo~o)@sB7;_9F(+*O|W?<I*1qwCEO((u+P>pbNNKYY-8Y7UNPDI5aIsaZG<cj-rSeZUf'
    '?!Z*lbhWrM^I;cWP&og-UqBe+BA#qhpOJ*5+#~|ebq-Q2lw5SeR_$e`)*9DD#>GGDXx`OdgzPK=))}y_UJ57t-gsC7*;5IJy|#)i6<LZyCo4qzpm6U|F4T>O'
    '1&JIAbn!hm3$`UXUWfY#&PSI+K^=Ii@q0(-Ka;1<9-9<UEtXaIR`T!^<S<{++W)r-<dvEELsoItfJB1)sO66Q#*~?!_E^(QL0(G4^S~;p0Lg9wvjzH5EN)UM'
    'l@50TW;Z;$I!nvDYI$52Y(>p!&(BQD?S7-fHd(!{n&&fz=dAgT&wFIt*NYPr_d-9zQ=5(ZMUkCiH|YzB70%_7SGGC;YF};>_Du?+T%e7;jOp(8lQ8&ujt1kw'
    'ahHdU;Iv2*n_@y#>4%AuXA)mxk}r5Es;N)LaYg5S;3||nE850ear-~L=r#<-&;%`(^Vd{1KnC%cLbDK)zPDzj*|MCkgsEn9?g|I}8~yQ3z58n5Ajs&r$DW^a'
    ')vQ1Xc^yHC{d#}JMwf}1xs|X%0BOXpY-ma|&`b69v6B+StLMAO;yrdwF1T@Zx)RRfrBc?%fHt&V%t+Ub<-X^<>c20|xvWzDv-Tg4y@bdfWwcM1nq!@B5_IwG'
    'icnUmL2~;UJK4aa^eM0uqkLSM4-jw@<_p5?wyO;wE7zvERh>ioy|lZ|J6x3D5DjFP-MCgY&_|U;s%w?|lH(awkCo4Ag$RF-{bnT;E(Cnd-%TU)oy;X2JHa+<'
    'X`M3I#ir;%4(=-S;AlBegcI_;pW)e9c+qMvx`Q59W^8P@X0Mv;p*VFv%oRU%TY(T**6VsME-4_VQb(aANqcRw{DaGb&)hYA!8u}a;Dy0($p8-7)k$qqwu>ZK'
    'nh$n_@gv{J4La7RhdEb7OC?RTQcWJ2JSN-K{<&fHmBCSPQGD*+jF;Uak#uu}mqJpEH3+#&p)2<<aBDeI;@eF<`*1&@M{V9UJydEGk}DR5p@qoeYlKd(2Be$7'
    'MVnDKdh16h1K-SU$%^K@g%NcON4CMrj|hwk#8lmp`?qS)EX^#ps?CwRC>fKK^L&!ZQ+VYxdcHx38vzSS3;|d*ICJ0(dpGrp$!mS$mrb?i@e&Tsoqxkr^~*Js'
    '(gYu$v`9psrzx!T)_P&@|7{Aj!_MmF@Bt6t&>sxA1hapL_wC*zEJQ!!EQ_UgVNJ=KJm|cB#d=TX`XyP-sx|wvnAEVU!Q+xQ2oRAi`SeiDti9##tBDzR0Yt78'
    '3)n*_gJ@$*7{wp~`!8*NU&#qAADUGHg<p}P_-}AZu;X$u1lCsnHtqb@)5SynprJr-ANXvnoVn)e1p(FvBM7C?w_KAu&Y6H3gefBGyFa}`ktVhrT>wW8R(#{H'
    'h}EDAT#;$bKR;E;7h2&jb<L!u=d@=&1Y~zjdVg6!Y*<SP>M<=mYEja*WzsisrM59Y*QRwVy;Y3mwN>-lrtobi>lF8tLVAhJktt(HPi;b%t1+^@@Y1K&HnQTN'
    'c~@gVBi+l*H*&FbP#cBhzrD6c+#Or3jksDxKnn|7><WSTXT~}d7Gs=q3c`IR_T-zBz+a32XFSnMm3dvCoppdbzU*un9HY1EMNekU-LpQm9E){@2gvcUPmnQl'
    '+_k`t_-}NYhqTQe{9Q#o6c>S3i1%mcI(ufkv9zkt*^}=rQcp6Vu#z>4tuYU!0+%;gfcIK_D|+JBCpfw$m&*lmJxz)Tgty~L=;Q%$_p;FON%FtM<ef*|X=jB6'
    'taclT(Ck~;Ego#kJzJo`&@LK5sDHtwyT*j^*$f3fxKXXjK*hX^bp30L;87b&o(T!)0*r3Phd|{ZB+mAO)s#3T*yfEwMB#vRk@GMS*AwDRVfKlNftKiVpg$|w'
    'q=c^MRi2kMZZtrqTKP&Zn3Om=H1BUyTWZlJ+dmKd@&)uYP$kaF)pZFdm>oxgp~3Lv=Szd@!~m+0m3)_lPk-rVtz1etYP&s3=8*0X$bbSP+bV#}o#>S|?yj4%'
    'NvLo=eZM12>PnBa``9TEPy+>44xxDO@x?}<rQ3vJ&q1-P!Tk>d0e`Z95*@ImuUUThGPV!%GXv&(Z3_hJ9HlS!m;?;aL{d2art?x*xQ{DTd6b&T9oZM~3TkAc'
    '6v;X!A@v51hKz}Pt~#!XRz3kPcof$+*Kt{uG|e?TbGk0Dt=wQGX)`#K&hv&Hi@02P+WKByhcTPU`Y}nU0u(bXRNhny38{kq-D}A|SK?;J7tI-m{vRHlgXaC9'
    '1>SRCQeRb7C%w1AfY?X*J8Tb)N%NKJu50h#23pS>X}6J|xH}gQ#{@Q-d55sZeEzikLr|VvNt!Z*HZ>6Ruin(}W>8-m|D{3LQPeokmZUc{g(A;tg!>@`HCmj`'
    ';VrEmX47dy0h>Rhlc@*K^B~dai@Wq+ixO@##l2ABt{&u`a`*JV;HHFxWL@-i?f*x9L7`3)<ly)_vBDd0tw6vtPhW2hjBdK)`6Nyu(yrWSp^5nehWQ7~gcs-z'
    'LF0mO!z`Pnq)tFm8rTnEv-|sJVyT$AlCe*M#yUVD1+h39gp(X>ml8US^Bf(kVIwl+ubMWs1$zClWFE+`D5|CPf3HL=Ud1B82mQY?pBSVb7eFbXSaHsFai4i$'
    'XjkBy7FGqf*eoTbO8iW_6YUJ_-yOGLzmk9?zX6|Iv0B^oly7Bu(1tSVO6q5Xcfu%($bEz%p-aY7>cwtJ1Z8V*HR-vYfwBVGH#s}UG1ST(WZ<b0sS&^>_&TWq'
    'rkVlXkz8dM&1+LBw~b54rr!ykkrs#c68e3~=n>r}Xa3`l=XUoX>|mGyW|}c=c>EW6L53Bt`S~gh4&nLiB(7(IsFT9(g*_Cds-s9G#d0!q6<<zi?8=xj#|nA|'
    '2U_iK2@s<8ccf~4?Ya{TD~{}zs>CH9cf62aI(PP|Jmb)Gjb0jKPmhICDr8~cOfb=>(*xNy&;y<AF*7{GvbJUZ(%e6N)U4U8=z;dqb|fvHVO3W?u-~1yeBWcm'
    'r{w0ARAJUNy>*Q>>nGw9$994snDJ<Cq+d`@G_>c&?o#3gGTC+X>dYLWsDbM)0gJH1q-JcVw3JO|5v~be!@ID;s(>fkbIB6Yzej+5$)V7mtZkwvap{ix<!)7}'
    'qOxQOw;M1InI{!*Bn39TGs!*iE_D5ZGvc=OC_H92=A9j@tta3DfZ9l(syNe@8uhgU^P+PU0RYMA#0dV#?P4tB?n9;VhyIf=WIM6H!lT{U@iHs+@$H78T{}0u'
    'UMTAAxH5??7OJfFJ28CbG>SR12xl?p1Gd9+$fTF!m3@XMHir9(JcuW?n)<5jcdd_^Vhfe~*CRa4QqS3z(03_UCsPHD<~SC3g;9g4h{`zuHc(I%apB^u2n)v%'
    'Xkq_BPcx^JSai8?YDlsZzghXVr~RmrjNQ3#5$Vy!7%ZM_E!i?Kn`J-r*KngYlrh~ITC1|2wi>B)j9zwBEjHou<LfM9c)#`!&wrA-TRrv5n8s6HNZ#40Bk^@E'
    'XDRn4M*HPcdveep@#0^510Db4={FL;O2sRq$A2*G+bmAmF)0O&q#XZ<)+d~=c0Dd$ean1SwYrcj44Bs~y&SL|Yu1!>P4Ys;URD$-3G;hgxj%y?38N!Qyfb&U'
    '`m^d*eG8@_<)XzqFR>Jaob?VvSKQWmHjfGUW_?RELaNH<<*jhk8|AFy1vyh?oNp`W)}AaX?}5g%q!8)^3-)pqXc3J|qwY2&b3BJj9qOTh-MgZu-+EeoJ5x9k'
    'qf7Y<ar6P7rerwU-R_F;De{()psxGzF~MG3LIELDTIdJ3f$tJGo<Y<5^O%i#;CgF&(-gq4n5h-A&<ruj)DLa6-kpAVhQyby+@tnDWh;U;fXWZxhd}?cZYxz&'
    '6AFNc#F&*`HENk4Lrw)fIHo>nEs)be<sdJ|6kjYwo2Nd30;b&7Hq)Oqu#W9)0VS0={#PTe!czRCvTIcSAL>ZS;D^zWto=@gC)UB`gWU7tL;AyRuaJ;1FD+<t'
    'Lrx>K-j`3I{{)X2K(#6B;`Y_Z4BRwDv*+8D8ZO~Z8yFMU&W!(i`A`P~u=o9tN5)~^pU8<|!%j4J)Lur^=y^WUfrU+tFe?|n&~Gq?fxPi0an7f>3lGj{gA91A'
    'TXqi#YU?0@ms_2@j^im!5Ea}+2D4N_fzh%gMw0z}yd_Cahl7sfnSTtj^0RF*$ZzA_^DWUAWgp5ZYrvc>@JkNeC2%%c2&Z+6GgDj~?M>j|TK$aB33$iY^R&K{'
    '%~p993Vt&wVlf=>^Lk@l_R3n&Ox%Ag952l}YOdb`Q}#z#jsK{c>rf|cT4M943;_d{)`u;bFoJo&#xoNC)~3r+RwB^&G)FB!3#uq%t?1+Fq(Mi9dvJ@q%Ih8F'
    '<{SmCtE4v~*k^CQW@5ZAH$(`Pu{i{ok=Jiq;6w7G@^kNx*%m7%hXfo;P#`J_)eYx`tuQPUtgD%dxaA~*3fc>F&6$csax&$355D-@;UhyzGcHMn&Z++Y<c?n{'
    '8uPYLI{LHdAmhi_^m8Hx0BZ#2VwP;=OYwSkUnhWB4O-Jm3m(zOBuFFHN>1!E(BZOlI#5T|566tcGa4?Un+hphQJN3!u8L~p6ZF1?qx*}k9pM{&!4ZRH55PIo'
    '<!m#UE^5v&c$B8ruo1aTQ2sLe1~;|!Svu-b02^)zd3(mnEHEjx`*3sDSlFrQy>Zk7^2}9`U*3INWKf0Qo%3%Q7)!Ln>5T<WL5Up~)|OtqP4+ZJUKsjO^2ZFd'
    'G;)>Gs@jT0652VK814CC%=+GZ@2&+an(>&P5WXI<ZHYMLNDm>5o<CK+y)KNe?imjZ(BY1xcZ7@-3n~8wmRBHub2#8%91_+~&B^)k3qvCLicuM6k%9L-#c@@d'
    '+!a6`^mq=1GH58<)yXuZh4Rk@NC3{wP%&mHH`!l_eM2BKUX#=zMK@PNZ=Xf}Zd0k5NKzHg;K}x&CT?kc4@fl-kvE&jToy4)VAnVEu&lDv6+vHV%UY@iK<jX&'
    'um5eJq@%iQPb=LB!P4)!zfRO9Gp-_R_uUGU>^T;>1cVb?!AllT=J28}?7m=Y$J^_4YcXP**{3fHTmiO^JL-jfl*Z8NP8qrBW~#c<G{mALF;7QQ4TD@^=`1m7'
    '3MD0~zQ<ajgDpAupH^yClx)X)iEop*F-w6>Ej%m5UU^%zE|?#<m=@|#<MGtHSqdsC6dwRXl0$<$HRv@0TO@>sijOVtqMb3aW3kdCf%qE}`Rx4U0}6dWF-9u{'
    'cj}Vh9!PgJVJYAf>wWyt^@(H0E&NuNH?WC8chSzVXFGJyK1r=O1X|{1mixuwQ!S^JpLx~i=NYs@XoJ9hQyqHOr+Qp=_SWhMM2}3<q;V(#qzfg=;VvfSn@|a5'
    'kAT2em_@eZ8zu-AD}><heDZQ`e10+NN4rSeK4IdWEGr$jzAs;|5zh$-|H8T#MO_craAQwHBI>O^mnd}cceA3^+%k?aI8dJls&ZnV<?6Ya>}Vsf{r_$bNc(}('
    'A?0FozD98nZK5&<?NR+~-Ck0OWc<sHshD;+kjJ5%TGk6U4+M<%m&n6gSjNVHhn`{-6v($_ah(AsR@IJ-`9R~L10gjnf&5m;M#oHr-;zmYZVq0<@-M|iG=-$&'
    '_C|FnAi<6?S=E_|5FlMHCm^<8VK+KwO=!U@FBhq<CHi9(5mc!kf10h!l(kRhakBoeQeLwAzT(a-Y@cnnsaw>{VLXkW+2wtdGRW|wT4F^4e%i-UHQ~ekC?(hg'
    '-Z;G+;{(EDORkTgK|w5qPY$|kF<;<l-qJknF%zYGDv_`!z9okJ0VG?tk(7e?FYPa!vNoX8XmdAO{?bC<%ULveNa}ty`;9qw*aXLLXM|GzEp4O43Uy0sW=YPK'
    '81-z#YWjfjG?>w#(icSmCGx(5(cTA7z5^sp<}2PMeQ0+rzHZJ+aijp!T+q>K$Y{aFW$+9V0fKeVBD2?9;sMl+8j|^{UB2UUWuwIr`q#+<VH6DH$qh<kw$wYv'
    'i6z24J!$=G%dL&upB19e|DBPl^_{Mxt0R<Hp#vuKZ6TGFVX}OILy-%3NkIn$L&B!~_bNX-13T1LBEFmVg-c$i)-?ZdKZ7g)71fpg@W27fvodMb4Rf2R7Al7R'
    '&U|2CMO;B|gJO@J6J{;%kuM!|USiMJxXo+(Do8TuIovDF-I6q7npQrDzw=597ZMwMQh0He7pspfpET+SS!X+3_&x3*nw<gSS2eL>j0GnF0U&EolQB0mpLz!A'
    '6OOgMa>*yR%_-o+)&+=TEF)U%=asnrY*73-X3jcmO*;v*B_6Yl6EiJZ+M!~&42TwAnr$dFo!4Yx#WMS?r_#o%ka`g~u>6ag51&}VqfF86Q#ee&;zQMIy!>Vc'
    'H%PVU){vz4hg&L$?<J=H6G<yNgTO3Ha+A*}77%_oq8X}5P*EG>FD{C*@faRzEcty=o+3XmKhS7qk<*PSPm)8fuW!Kr9_9WeET<Bn+U4fq9PwER+u~@<1m)cA'
    'tn^3*2u&H~u&b+C!@{`pRd>}~sw1uYqWMuDTcHh#Fs(g0>9Lo};Xa&v%`c|HbTQB{(<%~t{TH5{g->0@byOqVo6&E7E7$Na3v1DC6-}NL-A?zwEA_SU0Vh+m'
    'bMmpQTdv=-v!OxztcP9q0@nmMu%7(Fc0n<<;6b_cypxmEzP_&45w+b@ib^JSX+}^tPYvB2Fg~3kH$e6U>dm3VfQ*e^BilSewQSc{!~m3&l+NBTtY&O&+1~h<'
    'z2RjDO$H<40YuEgb^_(IBp|kGI>EAXEkV0DS*i{#bIpw#Bak1qKC76XO%8RG0|Nj#Gb-jEEjhR)B@CcT3+U7A9G&!$&c0rdM%I{{+vaq1WVnl*pFAWNN?S_{'
    'WjQM{mu|K)E+7Fc2B)0|&oHOER^;?@!|>eegi+jP8(@Fx1Sb^F7=7)5lD?pQPiol466zS_N>f{M?HV49X_8O+!|}FVsW--3B1uK+C?9guu00{?*2{B>uNP_r'
    'gQKVYjri0xG5e%k|7vzRB+)TT@=Buhz@7;HjZ78!62#zWhpY*qV<|%=e$w9tKK|KAD*@PecC!0NewFEUhueH$gzNK@Ba^i!tjGM$H&N>JPUaO~4{DL;x)f%p'
    'MsiB=_R2*xuYeBPDg990?iS0%M*>TKzdAR&QEz$)$S@%Rme0LS*sPO2US(<ySL3Ao_15#VO5wYd^53TiD#}}r_K7<gaZy$JuK;DC;xgND#~##StXT%wXY^zZ'
    'J8$kXv$vie?1P$<hyrm>^|!d2-7uaxQK<QB9$!K_`XTkQA|0WNZ)SO;<*sV@UYWZvocOp@BcVN>Ki?kZ;7My;?iCmqftXoQ(4a;(eL#2KA&{)UX=$^g7A1WU'
    '+6=@{L&;Tekq{umkPB4MM;6Y3wbo;7_6!Ab0KGGa#hb1xnvVn~SiXA<XGL7#J`CEk8b7-8@s*8wfyi;i-L(&D!dkKC#=zaA4wgn506lm-dDL%KFU{)NaTFJx'
    '-cfv2CSiYHH`I<Bd(lt}G^rSm`krL4l}n+lQ-3flwTyKp@=mFsohzc>kAdKdP*Mg+3{HX2v?M=UY%u+uPT96T8C@6&>-VTR(2dC69^lgC=~vVwZN}E+vis}5'
    ';TP^&&mJjc_mFDgZWpkR9tz9j1ivNRBPUUXd#c*jPJd61WLDj{Q1zr5{5T<V{f=K%)l9bfLI6O~jGtwF6hG94-Yr~7lM%gBsH?-*gMIeWbA)s|F~M_M^O8Xf'
    'W#^V3;2d+f;#Ih#Lb#YfRQz)FYYS+7*%V2v>-4T5WQaksdn?X|FMV0WzQ8Y(o#`6w_{D~d<^8Q$5sq#&B86wd*(~ygCz1)AgQ6WhM)6cm1l=7n^_z*R2@d*D'
    'Z+xJW9OnfA0AB)%J&38+f~cq%EF*O_=u3Vy_2o5$_PoNKZC+py^<_NBA>`#mA0wN;683y_3t81Q<Uj{!O+sNDsJMBfVKl{oZ8WN_qzw2c2Z(2k0EmI2oS3s3'
    '+;kEUX{XV0>2erVMl>+h<`wed10>zfk!v^V0(y(t>`=?UKB#lAT6}e%9edxI)C&hE8V737C>dLih5pBG0DGKse)B;zSU#on09*Rx7qiHxA26eM^I}!NTt<<*'
    'vjst%sQU$b*xF4))lXD<lOz<^tz$9F;-rkbZ^+==C69h@IAR(U`e|l)4Ptu<01u#+?0;0*vHD5&`%!hV%|CGy0eMtA+lIwqpQ(U`#^eAc?&TU^MQwvNYsH*T'
    'Egv9j&o3hhz-1fq?$&Mep#Z6c1{lKO-)Dy?4_~unLQgE$G8k{gR!!$my!=`YCt*9JXp@H-yUgWXRT5fk831I>Am{PO8oiVwKHQz+97UC%#GkzvuxBb4jr>R!'
    'j~_l}L~@kaX<^t@Xt^nkTWB-r66~(r6otHi`s9C2?3am$WluXCqmFgu%{^dWwcz<E&}e5Oi_1BVt;ke~zoB@aY~A%18hL_k5hDs5I!{0GQ11{o8_OsH3^HSe'
    '(QC(|%V<V@*_9%Z-BWKj{zJQEx+k+&e*`7(eEf&G{i*Pmf1CCxk|p>TsCHEwYLKh8!_>1mpk@gee~<ngj#m8iSpOy1=fgXANjuyV5QzJ~M&DFzwDe)-)WD8u'
    '5$GWv#4smrxUn+y|9B@NEFDBY(F5&<GPS_8lCu5LE;&dhSUoUp%>a8OTZnG?**NZ+{<hClzt6G7<QZtw4tfM!uD-2yFNiw~o(ol~CZuH*z3kKw4P@y!Z}<Hf'
    '2b6@HUBObedE43<s;z6EW%f5I+%RuGBAeWBi~PNl$ErUhzc~d&tXR3nDJ9Ug+2qd@WG<^j&uP^h2tI=k>ZtRg-s+=ZWXQ(el|FMoN?7FLk9|Nu6Q1$*QEdCe'
    'mU}c3tW{9Zg}y8;1{#Z;GfAU50-OE_f)ecHccDiHkj+idcf9iqY4i-AB`c|x)*_b59}+*>&@$3S=CmZ^m!LGbBfqItevG=;mg-YI)!$vuCih`ewob(zNIeUa'
    'v?z9G?1H^Yc1&Ff8DE|^GtI-`;(vM?GNRk3K%eUmyn{dnUY8Y<uSg>O3()1I_wEbxh$+b=<%P1cc&|SzN#aU1_+1Y=4hwxsf^S}m5VbP!WJ38qVSV8B69fQ$'
    'kiSRGYiW6T#}Z7qdc)d-=biKnVmMZJ$!y8Gb>qqC{1+)n#p{<()2RNn#nru6g*J0RKueo1N3^|H9P{&`$^{BjS-!mA)nIPS|1)z7DES1`%Hq4h<AXAfr~BXp'
    '!vy1=$gpAK#HMh$xT2pMhjtz!j0Ps5U7W--%467Rlr?sU#~Njd$mMgp{#JKn!EI$ztiJQNX)2-#pDO<rUpCi+8=HxD|5X|ecS{RyHkJm!UFjEpg>IP(To#v`'
    'Mz9Py6sWHM@H^p8`e8H)K>ao4PbJ*Aj;2;rsn9nzck3FBu(Q%i@X=$+s1f9gJ+Ys5q&_Sx7ZB)kJAjH|rj7d*)(foHp(z^l><!uDtHYFh^~YM4`@KC^%k=a*'
    'Jc!)N_IZrO*-~ByJ6H*)zh>KN^wmdLQa4B;!?7;Z6sIP+V_Z;!m6Ae2^uit>mHvvJZv@91Kl5nR;sN=2byQ7e>*;&KZ34=s&!v_(QzAw;bDXl_Gbb0#U98Bx'
    '2xx~SO7bL%*Q?|oz$oQvgGj-iEGjLVu6)4!Fj0YOJ%>VOGfI%29%zU(oBw<mmbyhYKe(Sc9z97K@&2zcAk%4R0Wws67;d05`rdU)noX8;7J)gx@PZnQF@FkG'
    '!~xD)N9&c+e-MUBNI-F;Ipm=LtB#RsV^eiR+h38foV%+sG<QhfZ8u=M?=qiOa}Y@rqcP3H2fQIs-&X;mmbCZ5R62hQ(oM=0M(^X)7^U!-<<6tIrO!ZF1Y+<`'
    'E$AfjnQ&L&8@fx1%5NL&#oxpKo3rVWdqnHP(E9>AHbg6WO{QVVY4osD1#v4T3rRR5OraMy1X|eI+sdPjw~7^hy6cmidok9?h)u^rhWsjE6wLlMm$3?*^Fc<S'
    'fnjvW(84k&YO?k|v902MWv{0~PzL7$V0QDC4<xQCFpKbl=DEqJpo6&%Tud!#CS)wn(`rqHBROF5qmlOE2;%1wXKep;`r!CRitQ|{l6vqL0jg4GuiUh4Vb!$n'
    'MwUO2NXo5mX@slm_WCLZcS=Q0FtWxWRB-1LoJ?{a5f@e{USQN8n(S?EnKWB|R1QCv$E<DFb>x=Sij~uXHh%uv)-bqxkCf@Uw{Ea6@AdQee40x;+X@zyWb@rB'
    'ea0%~j+KC#M}POkrPNsQ32?KDmB{jI1U&n{6gUfKE;#2dWk0}ggLD!5EnUC4$22V((q%T9nAV_x3NRB#6EGS%%8^nK6PaHk!^9DJn0rt&a3NS6jJLG{LvsLO'
    'D%9YVe2y&SVvlev&Lpc*-n8lq(8>Dq3KeX6&VrSyjc8pN(wHe{aFsNRQQxd$TI((P8?Zn0r}Tx{tqT9r@gP-tR#d5g%xU{_-AJ`H+4iwaUB>atL78&WZteH3'
    '@Zs@}l0qkyAv(4?D_U(#sTVT{$Vm}#i=~jj(><@X*yzzi+#jRH;gKaikSk;zclXplVBoyM9jlr?{%k|a0$5p!#SFvx=2JRO&o*unF<G6TZ7C<t$PjgPZdnNR'
    '8C%|S#FyM+;6DDg@qZ}!UeUqKEZt>n5Aym9bR~A-@-CyMK;XzPaWDmXCdG?=1blBl`vm@y2EYW+e@<~vg960EbZ9m=lmC6P3Atr_va-n=S*=ibN5Q}4;1@lP'
    'zwz)ijdQ<YlpT^jYF*CtW;RH=G!>oE@gENk%}IBQ==|su;;Hl*MIb;S$I-m-Vi>497|G2lC0nbWpj#OGF3nvYvgQl^RCo?8a-Te>TUCJuDlHM;rq<roD;*wd'
    '05b_gl4KFsMOM*|o-yHoQtPY%P&>F*Lp_a)9*!&W#v4B!<J(guD5LOLK}<hRwVxz>px9x6iaK1F&^{WQg`E=^5*D-wG0`SQM}oTr3?cn~#Yse&viJl=<}7qE'
    'y=KDdL-1`^P1q&OA6?&XhopF5HeG|dG)%X>I&%e((V;KI-H7I9%6n(2+d}Ke2Ye_y*mQo5^Xy#oiB5_<;)W~!_q(Wb8!3@@O|{BVEI9wiN%yL1UF1n#@_GT6'
    'GMAs!P+!pn@8^(8yDCoqwUwLTf5X@J{&`@4c$O5<*3brksT%AH*a7MH@vH9M21NrA*k&G>+igWxy(>ux^C9kF#oDgD^D8S_dSSg4bdo?5`LN%NjA2fPCK`f-'
    'v;9yB0F1t|5jIA3EVD^R2vQ{zaoIyfccVp!K{V5@Le5Es%=8~zho~a28197g$LEV{D(bknPlNt*c}H~4t9#8h@_2$gL)ds9be(gNW!_$QhXT0Z2*|Cr7N)U3'
    'R?~qnQPnNsqvjpyZOY0}!^$S$rtD3$jeOaQZ(lDfyuI2q8Q}3^EBFS^S&mr=6&y5YZv0k?Yl3|q2TDrbNLtF=W0WVh;WnmL@?aCNGS$6aITYjKej1@wD6~tz'
    'UC7F+XQ6I-_eXPa^Z|voJ?GLCpw(gz6>iW3{?t@@Tc6YicUcVPzu&A;dS1v#mPqArFJ@S^BCmJ;trz;%q)isN_jS#3vzi0XEb|GQ5WO9AvBQ<}iC@76gRZCu'
    'Y$5yXq8%Gb<x(D(`iutww#ctll3#niCg4~r6C0fHJ#F%%znY)mWT%|;fY%*avfwEvgS1^C@$FX2bIYtTDzC-x^PCAD8))+1%<1@=$4AXy^!`A)_6ovjc$QUK'
    'zZi#$5;2)>+95LCQXNrSm>LUw2|7Tv*YP4(^%yjrWb=VB1Md1kAAXv=ZRMlKdo{V==lZ5Ba-?fkBM`FFLmCm0)0H{wh!PaNER~h@*YWwfPFT&&G(fsTPLOY%'
    'jhmfY2yx%*1`Z~h);>slS!8`b>4WYN5bubw82a0TYsp>t^B2@07kMKQy+Bg0oi&cXbRf<2CG*J|pBc}f<OTHzt}QohbsmH*C4WBAyr0J|>0Tw!qP9bmwggkE'
    'su^U-Pq(07b#~s)iWrml-Mt0aW1G~j0a9m8R35bXk@!%EW8qhNTH3w@VzDm{a4krdX<+=78~c!Tv~wSDiI=rg!XutS&T^(0L4;s`uYZDVLHssb!a=C4@bKni'
    '3A0@*>?~L?3hz(WfJZ6ygxQIvco22WIT^;>u$0Y+cB1>1YTy^wV!(hUhGP`QgEo^pn&)L6PWPEHJV-OLx<-lZ_G`0uN(UD-jvai0sgf`_zxe*+!g;igGZ>1+'
    'PA5GaHgdnZcZf3Ed#JBh)vcCQ)p?rsaoDmRXEzR_G`}O2b)-HaDuk8^uCXAlO0nGb0)hmm0W>mTDELd$_+iqIo?lXu++Q^W2L<186H&k26I^iqWQE|5bE4vN'
    'pbPIjYqj$xA=0AxC=r`}CoAVN;phIF5phHoDqja&!)8Jh_0S8xeW8)|Esc}dGxO~&3~?m>uayjR%k`@#jiW_18_etkvW6o*CsPW&`Bz4Uf=l(--y)vTCSK=x'
    'xtEA=tXOFn!+l|)k?Zuvw6E0k13)3tV<n1h?t#aDd?x~Wo^|CfP|XS~&M`uL<eV4#0T^qMtOVe{P4sPSD&t5PPK*S_azfo+Y95h);RU4??Wb_PLc2^S40M1<'
    'X}wNFbHo^h@Q#5KgI{Mqi9<Hn8hKP>jo~Rfh$o=84w_PS!G68F^}2?DJUVMEa9m-Uq4c~J*j(4dV9bigQaImBC9j7}@2ua!6<g1Ba61iwSk%RG^p|fc26Gkh'
    'ER-ukaIx{AZ94k%w1$9ZngEQ%Y7Vpr60$zr6K?{4s_5q{hC$8aosjVS-Z<B6DN1*1F(va|8TtRX`Q5;mIyt@8wFK$oE$s$iQfDf-IF`NBFSCpCCAJ}@^Jfev'
    '+UAThffkXgKztH+<+zDgtioN_^S#1(Y3p<ewtklJGTb>sZw^2iNWTJZZjm01!@|_+;|G6IJ)q+g1Yc{lw@c))10{z0!7B=@G^nnjIgxz#vU<$o@M>Y@1-=ej'
    'MF-&w4xU(^#^aM|2TfS_K&!K8&|1O@FG0p~Y2JQf#|5VOV*8=$)=qhRnFWfn<_iMy2`&=+-b0zli(2=^CN;aNsBz>?xK8Xilmy;R^~B}Cw6!CVm`$)WaOoMR'
    '2<z?MS2b_5;s|)cobl)I5MK?!vgj=&+1X^qjUQ*aozkI~v$`YfxxoK9u1z}B8jg+1dQ=fyJ5u12HTtdE)jm!2PD+tn5K80^ODz!tWWQG83V5N2-1gi&Z5oo4'
    'nRW%5)^VWKlU*2JKe%GRp*TzpB2jC{d+X5RbWz2k$1st{Rt#U#)AisB1k2g`_cfavG=|2+!s(t~44o`{|9A_60a`5D^7V24oN5X+eg9~C{Qt=OE=!t~eODE9'
    '_4zrXYDmT9t>_@ZC5`k&T3y6}@aBS$zYxAe{!oxP2QG)oLd_ltK<}F8A5w&B^s1MnxgR59TZ?+G`=cVlCw<OH(3=mBq}ANvaaXAX#S9SGrdF6j1M{g->L9U3'
    'w7_CjW^BeNiD6pxRUDf5A%9+}keq$a7qeS`L~@I3dt1};%H~$VHrp9)_`2Y;(?rYXrV_KfZd8_V6<IlioTLg4`IkT?cQ$u$u{xE!{$p+qw;blEU%2L$q(G9X'
    '+FfNBc0%FXrrEVZS5E@Q|3xT4&eTucw%H=d)Y&Iwz-kykKGImi1m>KVi4)d+8v9U1H?uKG#P0u<6WJvzzZhh+SS_lC{{xv3faCJ0#){wwDxGJN*&+YxgQ<H0'
    'NYUYtM0Ey|2+;vxII}8@RoTN|J3-(q$zvJM5|KiIjyqfEJ+_Q)-RhY2(j0mGwMsPR30YW@(o?UTvV$baz_Z~=ueo|*sFJht7|S#QbyPCb%gC4g+IkOb+KXEj'
    '=;`qr>(}%)r69F1E6E0k>&G7UsP8X<Tq|Nfl50U!Kf<4SH4PSu&-&n8yZ+f0rqEb2S=`y+&qQ7{(hBQxrlTkCz%)!twtlmv_nS+hqQ_n4(fX2GaY@J-?;Y)e'
    'W+RiKiS@5)NXrUL0yX9&I@LiK2bKJ20WD`c8Q?V~S$G+t8QeHnx?}j9d;W6C=?l+z!qykfg8XQ$E`B1K)d$(qaw)aM>~N(#c8abs3QL+lv2Ly!Hd$-fd`Ccu'
    'MC?OY?ZTR0>FGHAzJ_iZBEr6J%*}(|vV@ysIQ2)BS4ffZ9M}@H@ho!uAE{|TI`@ap<}6pX+W7p~M-VBWOm%ch#jF)y(`(PyXuqAtoGW8z(twoP%;4Gowa7sR'
    '5K|y1BR~ky-GIbuxI>^QE%PPi@{1&*-~fRDVE+gx5zJm7c2D%A!+gFTEwk3%FdYu2Xm>2J%ia{+anz>3%QhJe_=~6pT?D2t0)M#mmjQoa5vPNhK-{;$Ki<US'
    '$u%-2^-3HbKLIxl{152vvGyO;G;Gp#a=v-|9TJ=0T^$asQLv6H(Bf%ZYF>BA-2F%TP`M1L4|Zu&bqI(;9tLtUn!Ue@NKD)$xD2mnCu;x$JV+(yPhGGv?O$}F'
    's+vu^^yjgVr`y&ACGPDGYZv2`FLf1u;+^|Ss7J1x1`Op<NqHhpSN;G+_tLa1VNf3SjO3my)>(ji{ouT$9P#FMk(sM$n<#eov>yFA>K;Gxo?dNC1f1^s(N;pF'
    '>CSzzq{&l^>_U0&l=URV69PhjsFP&@2bXl3KyEv6UPaF6K1OCSV_5v6O{ro{e)5#4G|CYC)*S>TY{i%n^@8{RK~4;!IRI{q$tr&{^LbBWujDw#3p(!UK)@rw'
    '*BJF?lys*Q5~mfaF9h!wS0}1ZqzZlCwXA50{o2V{d1T-{W~lAgX&unlT%g>8Sv;pTh8;{5QFFzs&|kyk6KB*-+uBH$E`unaLOC#}zXEQk(2e6{qcV6_ZA!GY'
    '?_Kqo?v{!9Z{5%QsVHb0POSlS^k%oH7MZl2WW7y^YKdP3Zkyi&0^)Ife!M4&_WbJz7@bj&8W7Qml>4H5-}{apmR%=UW~9aHzp><@9c9?w<6O-tDHx20*Y4=u'
    '=$}Z#<mlo>TOVF@n*CjpqDuffSaa~<bcpp~M#h3cgi{wyu;U(Xm>nO1k5x(}^An|I1L2ey(_roF>62?r$p0-RUYS&^k|ow%4Kjl^3jtIBD}ohEi=6{Z$%j@y'
    'r35Y%XXu2ik$(;f18)e2<|Hwe_|7hkR4zKVWDiJ?e!SYkt<?<=6j!5#1<V?G4cHQCPp7U&Nc)$>+HS6oKrDcoigHW~dTJy?ueg_w(RmUrG@`m9am8yt3IKqN'
    'av$8cJV?EwDfH@UbLX1t#iuj{b7%f8-G+fA-_ncfdj?7{ya@&k#FH#Pvs%KJ6GFsd)y{L+qO%%DI(GC<!4IglPi)00+8^J7!k<O{f|rjhxmwvDr%R(Y>VK;@'
    '-Bp3m-?${*j)tL+thh`Sw^;ifFwfFm)=AAy2Cz2vOfB<RzvJF)&Yx(v-=k9_BVRguH<}y6Vv3nTL*=WEb9u2wXluD@7}q6{TyKi?LLh^RN;tk_6aA9}g+$!j'
    'Y%L}x_sF#7yz%JKejw3y=U9dhlRV+1DG&Bi!%X|8@~@Te8-H-<i#SV>=VZc###_Wxie0@Wb?#Ss2~#?ayl-Z}odKSPL2(75`X=Z-=7J6e)t4Mob9SKZ$>qh?'
    '?}juH$Hlh72dG3IZV{?NMzuedM+FW{p1Jbz0c3j7lV5;YTy75Xq>G;z?Z$U55#FbQCZ;i@CS2KzIMh~12?rL1_%Ks!(jwLnJSTYxACBc3%)Pz@N<bd&!oeNZ'
    ')3<?Kw>8bLj+6*D*xQ}M&9W+a#$>|HX|T}+NA$1(3Sl*;6axn$p2k1fMKa*i%I8C%Fg<<~?y?KYi$ZK{e=oFE{Or4U$iaYexe$tZ!dTqy&Wi@J^UL=9b`|3`'
    'd~nnf;jbDt810IdtJ5c2Tj+BAn5HX;a!6bXH`EskC6Bp!v>z9me`|hq5UC8zw5#ov9J3rO(}^+?k<<A#t^c~VM-1(}KfF%9G-9E~#}yy8rr>RKH>&Zt8`P3?'
    '8R^-Bu8UvC7vHn8@(VQvwddEZhBVc)2W(;iu@wzSq0l!;hiReuh9&n{cJ%)r&GICU1&2keHOPh#haI+FqKwZ})UYf57H@c`;I>AIb<<~UuI`xn7AHXS%4w3p'
    '*gQmF?3Z{j>k9jZj)W`Vg&vDTYB63$m0?n_XDUW7McRvv_i0l;VO@!`^_Lh%mg)wyW@b+~6(pC66J|br*pUw2`IjBf_~^(oiC23&ox@^Wd`_Nta}(f9vL-Ks'
    'B|HB6UsPW}`vuhFuUedtp9{VWBoTC0MU*JvAbj+9Eo=4{wskoqDnO^Aj085f5gD61oIxHJ+~`I`Ug|X=9gazeFFGlINtQsP=!eS_hs3r$kF>GRkv&2xpVu&5'
    '6zf0joB*G;(laj0dOZ}3%e&q_rOUYtt4V>9m_aYRTzO=-0yGb`o+csxhl|4mFXALf^S!n1Yc9VW3nFf1n|yoXf;d1>oUyl;nC3aWb7h;pNW6+GKx<Lg2vMMg'
    'Cn>;pz`K}5)w=Hqq$kf4Gb%NMS5!f2{Rj&fz0ur5u{evpEvPX}Vi8!{FyuGFi{*;_h(jHW2&n|7o8b{se7ZBo7(0wcu_Qy=%5Gb!ysNGK+)YfDKvE&6oc&_K'
    'S9@-8pbZu)tK;BV&N<nPWk5z79?7S7D9<hZk7Te;RB#nZfx?taznW6VLsxfi?84+k4S6W>v)Za8Q)HjRtN58W_AiEL(tC07&b2%W|5o@sa^Ah}_!yuPA8;dj'
    'Mo>AV#Xt+wf0F2V6&BUtjXwm9qfR7BC>+2;TFT5K(|Q0*^ZOk0Vgb6$=UE_$&_Du0-u6}QsPiY*p=@N9u6<DJeyY@0`T@aRLkPHyEYd~?u%U2PdI~X60vB<G'
    '=|Y(Fd&7x}(GdeZ^HN-8q0HNqT2PW$o?u_B5+Y9#R~rW+xqROR#L?w*$slyK95)_&yz<wYgU|pA4KP+Szq?u1xYY*y1#(wz4>j94P|eayx(1P7*Sw?rV~bBW'
    'cYo|f+5SR_@I*AYW#22<;HBU#Ke`4lFc{V@>YChFY7wqqcA|+J%#5+1C=Yxuxqo(mHq(RtPqi9~+$Y=|y`{;&dvap?joR`m`-hYQkZ%v@(AQsZfH9Zwc--6$'
    '(`5~Wt=ztP69HF;OFgtNWgwjtr5m!@p8gpCpMe)BciP^!J|g(K`0*=n7I7#_=v5MTcdt7Z_bZOsorBNOsjr+Y6CR+i7P!Q~zJ>z|5Dy0J6#iIbfl(x|FvYwe'
    'ytV>TCpGUHp2=b(-KWkLPSQ42*Wtwu9qx3fmifJR^jBMYD;MRI{799>-Ie}aNKj=<_Rkg8<h>HcMEBBThBrBUGAv`srF^5f<@1$$W_5Zk^SsI%IwN#_QZ@bV'
    '$SI7(pp03ww=rrpaW^)ThTWbegyZwO+tev~J88yu0#k<$G4qXQ-)(I7&eozXcrw^tlY#+9i}FVp6r|8Hr+&Ce^KdU+)>%s6WyyQc9cR|+aMo10C{D}`<2^wS'
    'gXlF!^CAyFQcW1>B{?mH#%vr_souXqUucwqq2L*I&<8~}Aa1o;>wX*e-Esm2*C^+tNrhfuHsdJussA$4<AP_lYeXKb0{*cV0vPnu@+GS?PcJ`>aw<Wb%OruY'
    'PTxXZmJ0<C5k?W9Ft*k96HB2xx~;v4lwN{k&ffmT2B-@1*%p|naL4Hgnj`g170=g2*BUraJ$n{*pY(p71xAEA0u;lRiskEcM99U(7c(@TEi*4{G^7nLD8rsz'
    '#%C%W^9YOY%r>wCPvl;(EiW_ZAtUT8DCG|m4h0CGx(uoHul9!K?rsPO7UR>-K%%JBh`ux#NV@x9#LiO0B;CPH*@mB<SmM-pnuWc;f*M@=%0eOH{6fvUeTtC4'
    '|8<qS|EFWk8hMP=@;2LFUWHy<Uu3dybSI3l#!jwe6o+zYUbH=JwlZq}1>-WRkZ`ZJdL4!sO!sniiC0$~A7n<`GgtwmVy;j&?(jKeEPnf&t*giS-R^-st<Q2K'
    '+9WW}42(9vIJFiFb(bn)tH|%@cTH9jE3qpCJP9939OlRaC0kVPVRV^P(#=ao>z_&G_;@fj=3ymPmslB&_}qvgnub7-&CG5^YzA@k9_n+;ZPmQ5l)a?v-|&<R'
    '-5k^51j!vc{pDt99;fysPWb8Zyl<!UMB|FTAhD|!r;a}rRQB%mvP{^L>@_ztOCMeiK4AVxJn?RPUeZWn<@pl*-$rPel(dS!Ic<F_LlrqvcESXb^bZ|D*X#58'
    '$>I|D!g)3Br7hmx9qrCzWVHeG5S)1}cF~@orea)cG0<%Zl0Dx)DzG%kd^FtJ-02p6m2&A(E?D3vTBB$PAf0sP6I!#)Xv9gm+btfvj-9iVQ4qaS^2C5f`WKa~'
    'dAddlM)V8VN$YA34$wXZHqtp{F_#Q~u>>Cq4$bJsG7vX*o>$@a_Q2lxWrQ1u&?^XTiU;aKMD<Blr`(?TBmFY^k`#oVq(#mcTfVtPyECKKo<Gmbw@FI11nF1Z'
    'T$NV{JiX-TBnt6SN{zufuZl*G2pxU~r~go{bnv0tA1>Uv23BaQ4$h|^Z7A)p*3EZ?E1aO%Ogbw)pKqhGTEkg)+qR2Nf79GFLv-dhbX9^k@LDdZf10?FLCBgg'
    '<ourZlIpCtdo|V3jcXog1jUc`P&yfPhJmk;r+uQ>^adH7lKGp79-m+f-a+ZkMKBfov`QlVB;Ic_<*oV5PGbCZwW*c<oivCud)y64e;zA&2DOSxvWN)DLqgIR'
    'VZv;FG7V02bS~^A*w-KT0T-rvop{NeSZD;jFH~CXai`<!x3v0aEy^UX!WkR|6Vrc^SJMDkHx?<QvU5H<GX?y_tFqva&7efdwe8i;eA`;Pg_x;@#zKYx$-(nG'
    'uuNuCv(aYDZ>+MtLf6z3gnQgpj#)XLzr;wxvpgkzxGRa*jJu>wuIk_QiM}Yi<;XfMhArI?`YdWPW^3pJZ+<znD1{=W{|hGmlU+F^q%?xYfBvX%SFEO4{ff)?'
    '9-XX|blRO#Q~`R(i<6X)#G}~xYo-&UY~yg6!zxC<KV#YioiBAM7}`BRE&Kyl(B2XZAkrv?Z_grOqil!HFvd|QcvN_!;8J}cZsZGLqh@D`utZe35!1*aPbNe-'
    'G{>GG<8705lCGt7GnL`Z7U5P~v#7KyoOLVjo0VWMQ;2*rrTo<1r74ch6Z7tm?k041imUoZVU`82Bw~7d_EaZZm-u$1wverS;<V$V;7J1gf`2n7;o1GRZ<e5b'
    'dNtGaSEpYXl0hj5u*#4s5c$r94i$H4#ToBL@L3(+l8~`UwsOYW+>Uw%eZH0NtwWzS*Fe#65FP>f;)6-lV(M537Zb3JD@`kzH9~0e#JJ2~vQhZ~QeDTQWazUr'
    'Dz1CDX5c{a(|sYMo(1c&Ic)Cd$Gcjc$S!xG{UZp~!6Hf*!J(xV^o{N4TBxvWPKD;>CWQIDx@8VNk*kox?nu^NF4Ce$pg65J+sS#6ZNtW3f#uTm7p}9hX&kzQ'
    'akNn@f9(CtH<z;sqS!y(SO=^Yk>r>MH6yx9MN|zc2Q1kbve)K+wW;3ixz;;NaWDH!taglm{86=Pl{vF-0OY-|;>0^c{>003gg-PJP2kUo#eSvndo)x3?+F%D'
    'u>WiW7ai!JpG{ub28;s=i>mNz&9&DAFUtV0K8i0h7e`U#97n!2ntI8&22P9ITo{WR!bJYe`1;OKe|KD=2<c!EebKrvCdp>B%j09t$<ov!Ze6o=nIA1*995vH'
    '!RwZf+$B)XKNL(LH}Gq(A&H7(yD$roz$}B0W^4W&OOu11Z;qAC9N>^Hhe7-ZbP`#u8FD_LL74-lYtXJYN_sZK*ZR>1R#Ag?W&dEDO$W#`$);_INlP>-8hwgy'
    '7pqX}jz=E+<kq5ZP<B*K+1#XwCu0OrazJok8bc1CJKg#Aq&U{4tq4mE?@*kJD`^9G)##ywozB&g$tu&az$z_K<9tCnpyv6Gf+LLxyWF)L{3?VdrMATcnzR6s'
    '0nHuw7UjOj^p&YlNRhxv-9GEDoCPmr)@IB}Z4Tu}mk&cIR}N?P-vO7z0;q}akm9k(&;C=JhodR4jcctl2N35NC|xQkrrR)W3gV@RD*$UMgcNIDc5@n2ZM4yY'
    '+a52ah>oaTi2ib^tOV^7u3v#0Q8pKHA>=72X;ssmmJHz%d;x2;Aw)C&q0xra=_q6lalDXKby_Sn&i}6P`TS&lfS?>D^{{$l157oFUyU@kFxOLM&Rbbm2?&Iw'
    'l<tcasnKG4wKxY>_qDTUar5vnngMjL6NCr~pid34vu}&xxeJ&^rh^+{p*Hkok12PH6&q2EIxW~oyau4pbH~OYY@jK*jL&pi+cBe!z%MRUZq8rYQi52LGu-BR'
    '=axP^YPM*njH{tAAAkBV>V|U_-5P(?m=VB(fw_a{;w!wj+V?QYp)=v<Fqukaq|#y|i$$k_RE#9t`r&W}seJ&{?Z;-6UZk*EGYR#iTWsCk%ge*76>9wn{aY#4'
    '?@jFkf-@!(8;d3PuOL8Nx(-~f5Appi$BDd51~`bC9LR$?EMZsF(!ha82l>L0!VglKtP^DBPCS@U2i%Q^b@^KNFwx_cx7iJJF457R*vICc!!F|m>TJ}A`%XzY'
    'qKp9;M|mmyx<EMg?xsZOw9UI(#yFm9y}DB`;?$-u;kFQr;)L^m_s8iAdk3ORwF?5aD24nk;uAGbZ-!r#t25W2ut;+5mM_W+%b7FQP8y6X-H<Su>-!EMFgf4g'
    '?DlR23ianVQIoY5E@4KI$!P0xe8%XQq_Oa(CyE12?@y01vt_A&>dmVaA3~Ewe}dUL33w<iHB@=l9mrG!BB>VnCt)S{77(CWu*#@`wvR)6Hx3As5nK@6hQ?`o'
    '9GGwSyJy=~k+<5lYT=zfk4v~2d*agxxN?WJl-e<A(N$#9{wc0zszv-jAnI*`o<X1PfU~}>i}fvhXT2A1C#~o$W|O6QhCOOdi2!JIjfs!(E)|0?@*i*P+gFZn'
    '?w>wct6j14b5Ei2pl&MdXuIVlgaMvKg=;y(t4B$c8zP9(sDE%Wf|A6PEIkt;NR;i@%O7lXGxqGM)ltp}o$+(N9q8`XGPqk(hw0;hR~rp)qc=k4{VqPG61@24'
    'dun^O!cqkit+JgJIfzHOn{&JR9|axu;@q(iMaN{BQ>Pg@4V-{IMR+#DGx_SgZ!nj#9D#FI8%3rL+ChA)C>N^q=mtKxSW~%g+Va@2!L4Qt2^B1uiCqiLj~`jd'
    'OUl?kDwx2fl7T{Gn2mMJ_LvfL7`J|@kn-I*&(K29L*u)G@{qTeOa5Lf{`f-y$LElpOTT!8H-QGa%Wpl|lt53d%sMu&2DP^azswGbB<^m}ri4N;6(Lw<Vnus3'
    'I<A+^O3ppos{3vV(JdAFe8CD(BRhjKJx3l{QDT1zMR*pH?EOSCzu&fZQkOa|a;MTjmp_$R96GI#ql=~9KpW<}uP5bBcNBIp&wUoRbcl-+W&_=Z(PM{!26^3H'
    'lNmUU3r!kxBr0<O)dmT=c>*I)1n`iQ1s%<e8F?_O_}*T$sU1_x_Yc?99xLJ@ht!q--Ull)Ae1yaY&K)D_RzB_+#sC?8Llb_@c;Dm1GnpK#xfff>dc-B!DYwG'
    '29kxY^&<u7a`C*z{!GWSX=6u7K)F-9G2ky%?Q$QZ{orrE>dp;Dz%hwN6%M($=kZI<Nv|12?+`<b&mcIO57V0Ots%_pjVs;l7Oq=;KL^4&mwO4Sm3l9Preblb'
    'AO$um2gj!5O#Tf#&E1N}(~;`<CHd>M?)21rm(*kY?y;=krO>-^x|EwB%E%K45Jx{78)8|EY8kfyYT{(Mm^_m}4=82?-W|#+m39E2#;>mY@Itgxf(V}gML~_t'
    'z?o9&|71bBy+ZH^@@4D5uARvt)?~V@c>z?iI`}a&^1`O>4wQ=E6*P<$*G?j;!%UqsQiZ(Nlo^HO$})#4gv6=30>rE(W4}1%%P7>F18jRQPa4|b1>NR4^`X8J'
    'JN#UNg7t{FsKt<1O31nV0Q@fG+npC2FA|A1#gV1ePN?w%^#yb)#)N+0#2PYHCeR=_f3%t}pA#dC;Y-mV1cNO1i8fA0{@IcEmDKMu$_uWYsI)MRdae}=UQc&7'
    'zXFQ2d0OH0F9%<mmVliD4Hl!q$Bn5x6?98t3%c~xIdu9-IE<dr_39Nk3{6LcWG>!7iYW_VQk2jn%+A(l>r(|(JHku~2!vijP{paRLY3^qey-^lC5fOEJDzLj'
    'SKVaHPVKZG-NfwK8Xwswb#*E!9)b?BzwkcJxWp7>U*s(>3a<x<^$r3$mEw5un^2rRG+%EBM=O@)R;SWzymG|fPYgv^YU%mH8jDqcut8ZZub^ww<MNm4>1FR|'
    '$;V9g0DO*!Sz{69{W70j8mNoQX(tRx-aXx4ns1(Vz`3c6)pS0SVMH=4nN~*x5xjwkpY1K~LW+SjQ%Qx>pbhjt9zE~tqFf7&wg2e@u0S~_It-V3jNEr~y$-SP'
    '#`E}t{o5^`oG})Y<kUv3!L7RLmCb6%x*-g3Uc)xx>%C>$K;~RxfMHuLB?ha;Rf3<f_<M~zCM*||djpa$DngX7S!hju4n{-WLST&sV~5~>LO$|Qjov8m;Wnbo'
    'i-(eH=D<}Wpgh5>R>7REjD1Fy#qBxr(We{jeI@yKXO94DR(cdkxin5WMtiW+R&+MZs0B-FP8$3|9Qs<XG~<Ey*oiVcV(wz(XyWTH@DvRuwQ(`Fuloxpj`A?#'
    'o}sR2J8l%P<~!~$z0~0ewHTi$OtnS?ySytW4|$QvYO{haTdWgY!T<K6x6U<rY|}tp5w^c;NklQIvnEd!6mn&HLGjDNAQ%zvTaO1%N#|1>sk4@<m6gvany?`9'
    'WrHLGA-zFvO{*=%A2BOnbp%EY|BTX98!K&#VGN^3bVwZ@=P&ANDDA+`Vp})6>wRN9eM#u%(cbYujrc6ce0Qo`d|d^2o^!!qq{E?AGp`ndVE^15*P?u`hI$~z'
    'LT78@2Q?0R?33Ta#OH?}m+2h4jgg<4gqOCsHb5-1{zD?1Q$hwmjidmo|3J61gDys2B-{rcogoE>Ot~#7Npp$3e0MQ2H=CsF%#{#W{5aFbi)vyt#!X6^0E^|('
    's0rN@0j`$&ropK&Q9q5N(NL^G=zp&GWQF3d2ju&v-OmP4E23sjmsVhctcbnSj0jW&Kk*lt=fPmXuul=I$Kc<?b6Sw?y$!m%(vsDe^kis%cx=p7fLGFV#N8ib'
    'vuh8?o|o=dQ`7*dl5u4AJ-C8Puw>e1S&l{5s@AJmt}NgR3`3VA@*+lHjp+Y=9r5BvZSA%MB1pvlGI5C1$c*b?fQ7z85zXW`G@dnLdUki7YW`2Tb7YVj0!6rB'
    '2v1)QXd&z4Ct`_vzlZ=nU7COjd)YfM4h8hHk#x<nS5X!=P`^EXsN>};b>FbL&W2TLDUo;_aoKeXZ_@eFqqSWI&TGs%u~j7jLw{T6Awf~WYuwL384xA<0|6wi'
    'bkih$z;lAodV8VWQ!qCaNOn)Gw~?oy<n&1W3HqbQrD`+H;w(oo;5c)B;+HnW`^_u`C4$dZ3r|zYT|0D4bJuaqSo=+@T;x)YC6IDeFv>X0pS9x;uBI=*fR?)c'
    '!b*GfD8iExCWwPAe*BhqKU{8`d%}R=h(Fntdn}S}MgeQLN_!@wyKIdiKg{A}b^qXf)9JCY6g~dU3n0PjomsDClQzV_JkC(FC^g<4+MW7IUj?*JRS90(<R7G5'
    'Q*i3n=k#)3*H#*!WpAu|GXGfFnr$+mJk&r9acwhJ(vt1{m!#%hdyy|8bnYXs!s6IfA5ip)5I$&kHf{w2K6>)@uPNzabk(6}Z9DGbanx{MHJSiav2zk6W89E~'
    'ceVC8Gpthcwc(P+?omkpCH60%F_d-=IZ-;%pd%Y%67Y?@y6<&0yv$f$<8jDMjl=@S1jp(uKD>G1<O3&;tzU-aIQ7{r!E1z<oDypXaZ;cA)QQqH2}=I3F55$N'
    'r<+G7OfF57#%dBF+^U9Vt*`ZJc7D=S@^)eH5PVl+(e0Y7h&ag(02UHRfMa(fY}PD3ir**CRPLr|8$`0@UW4ST)hG)3X6S1fabv&I#(B;4xAjk2Q-ze=AO}l0'
    'RRZzzyO#Ym;cLxI=v&sC^dvibxOp4L0EbhsW_WNvKEU?K;US&CJ$CEaH8B(3uOK*6hQbdUX(JHbezbDN^h9^s;1hu}@3!&uipNxn9~==T=<v}SdMkg@-lIRE'
    '0;^|N9p1YIUu&$j&d_gp4Lg;qY_kl!G~Nhqy#Dqgv7!aXEiqCbcuppd1Gz{#i)N*a3t7Ru<&2)zBZ`QgS~ypyDE0P~K{t9?uMT=hOBETne=I5az&}pfQ)Y+2'
    '8U3iP_Lz<PRqrcY)g&+vg(IH##IwcKkyo~MT%32i`5?I?^roC_ggi7-r;s`d`M?~w|NUpBl}-_cXXLb=GD?HyYrFVZG_2y5o+_Dpu58frgQa4B0me+#a3>s&'
    'o72RL7~nkl-w3+Y(k7v8UW8s&J>1e>{M)+IQZppRM>x4m7K|CI3*O}FGMSMIlUb2}-WePz{rbK}{YzU`i>o9?N#otaXI`M->#{l`nm(=5>Gu2B#ri!_W4B{s'
    '6Irz(!-Q^$qtHA(h*qzL*;DWW7N%MBIpf~OYt^>(#P@ZC?m4|jW1Q5<J{RWtHfSzxiKtt;cI>7dQOdGIbD5b}_vim^z#fzt`Z@MtM2;9$DXJe);oNz$)?Nf5'
    '7N}2#>h!W_hF4PvZEN%H|4&Y1Zwhxa%Za%z!1*YMglQ&?@Zku)8P85Vtsj>47BVZ!v?Iocv&B$+l4q<6B#>ML7TVs6X=pl6aa0k>UAL!Y0_s$gZ?Zbs^4E}d'
    'Z#-C)LvL}=%Vn)Yc7RNo&0w>!71E0l_Nc%-yKul(mplrX&Aoe8Isf47@?i&wgGvl&NC{5<LiSLLSqG?HG~jc)zG#KLQ<cTjopNdfmmUp3eG<v>+aR005;L=r'
    '6<uIZk_%+p&1e%ex~GNo8LyiVcN=O&PN_a?>t#`<n+$DY9#m85W>-kHu;Mc9M?s=$E%^dy))Gj;nz|Yvr|(j>-;nYJ9mkviSbfhxxD2Q<YWrm`*ua7ul+%pL'
    '^Mrfe!p^96=*vi+)YeQ(o&Zs_8pkBsw8@qEwatlQNmg1skeo3xb<@re+;BEoId+Vh|JbUw-W&J&`WO{JzCSk5L=zn?l%HbKg#^cgJq5Hp&|EBSK+(I*6W7z<'
    'VYL+Yu10MT#457rY7jbsJmZML#)|U(sm0f=*9asFn_3X=RZH>++@x{&by7Sqz3%{NdTQ#sF#e~0NlPHdK{P^R10QPNIq{63lule*&vBo?=f1!~Dlae5Y6x^b'
    '434R%`<D|lNmPHV_<R{#^uh<j9A^RrOWOef?j-hnh~F(wLr-5b)G|h)D~c!IbaLyF#}-C+OW%{d?9Wj-8IfOvvteO5<3<-sl)_n~qWaXYgd}DdlVb#=zI@#^'
    '|LO64lb>skQK&0opMxTaYk1wGqT{FWr~3dW7M_wqwD5mLDUKA_o+vPssy71V0;Z)yIE^t;-57>{iCw*lR33z8A)Z@#$%}8HS2+pzmOCDitC?Q{l~fk3sp8(l'
    'fy1IFNHb{sgkBLgKyi_Oz0EAihIkjC(gIUEe;{v}CFc6GY}13%4^FVKh5slBsp9084*n<iGjK}EvB81v{*)7*OO!pmp*15-7OHRSq46>@Fr87z`XDX%8s??y'
    '=V7a+S8>wm@*7N_cbtb-PQixvrL=cp*DihWvm~T>@+@%uvEto+R$>u8)}I6uEggXA)Hpeaq7E{F@hf6?ViJ5-w=B)wR`An6k>L=tMP_*Tqo5H>@QfX|LNAv!'
    '1?c~71PJb>K7UJN<-(8N!n!o!5xlG-JJTM#(7BhUa7Z+1Pq%b}$B5J6LXo4S&^k1O-NAdmF1Uu6t&tk5=(vl-yO0*DQ<?6M+_%(13?u+p?^nR)tv)o7coa7q'
    'T@$hRp_A{rzrsj%sZT+`tfXp6sz8wIGDm+u=2?&hu+)I5FKQnU$pw6lNX{Yz(<_J~&QYZ*Y|`i~Y&OSgCREc|+69%_PXP$&<=j~oifU;Lc*jwI*ua8Kxnx|1'
    'EAX8>=G6qKj8nv}D(>2@l`(pjt&c&>pGZlH*QD4-<Z0d3Io=<_HlP$<_DoVAZ;Qd+;SYQBmRA{ho^zqfz2$JojRK(gN+~-)Za?9)-lz_*<I8Kb;vp*wrn;(3'
    'd34PXAxCK@$&{?L+zEFGT;ME?Knq$udbQ`uaBJ2bS(~@^gZ9RHqv9#|#AE96+OY+DMA9qxG|`Q72-uGZ<Li851tX<L;ieL%b{|At>wXb!m!lF<H^XM4pRoi!'
    '1`n>+HO(li%=@gxGkVZX6A>qp`dpK^Ru58=XdZcstHBLSR<XtJznkRlr|dYf;seSRE14UH$WK<xPbggEi)VEgheLqN^2KyrjgRv3bA{dq<o;<fMDa9|)e5$M'
    '6Jd>S(^2354cZ1L>^lN%1BzuBQ^7rc>~4w0WeL(%25Cl>raFJMnl?cDJD8xt<4X@}-4S<Ej)oEYi{LS3(vtaNoeA>nxG7X^ip7w$b2q{rxEApvUA$hiw9qte'
    '>TLq5pB0(}kKu|6cOouwWd=E{#g)p2WcJ2UrwzM^bY4pxHG;H(YjS;|T;&VO&;V++Kt+JN{v<A3wg)h+A_Ytb;2>(i{3LX<3mC#(eqa)irReRxx#>U^S@;&N'
    'n*xTU@HnrohfM*lrT>+$R4$Y?pT{<y4%E7ANE*{!?O4Ch{|B_gLB$P{6ITJ!9mJ13l=k-=Qz`m8L*vPWU@tktb*WiM>JG+yxbm^y7B!GPWcwefQ{v~^{)&mE'
    '2hYP-UpqkElrPE&wvIr^Y9AdFFXx>c+hOiEDPU`Aa<xWU!e0cpvFFAYxC`-gw+Z(Xr4*dGqJRHjpBgOWKlu~r%(a$b8wEPfu1}cnadF1RvT52x;JYIkdv(UH'
    '2L8TO4y1BvP64dA*1?((?w-jSxC&H3smJIjqy#(2z8GVe6-{xqI4_UyX$Uus!m4H4TwEjLU)%c5X~u}l7@<<sH1*#<3)1eq_jcM$N>#4or>S2#k%*v9?PYXv'
    '^mY~pJAyaY5=M9PXU+Pzh~roDpJNxY4#1yT;A&r?kSK_XH>GA+x2I|@j**-LO<(b^e<}W+*4?fbViKEy%G)_je=dSZmmWbK$xFoKg8uK;Q*iM}7hU~IqqfhX'
    'R;KDj5`=V?paq2V_}qC?f2Q37wOLya4BXSUlf9b;gI&7za(Fea6Y$5nbM6GIS7ZDZvz0d-(m(va{tC}!W%@&w2L!#H(dub|SL6Lp0tYsjqo3zlC<W^wj_UN8'
    'bWY`o*;uZ(U~=1}JkJA^`l{+&;=*G(Sd+^nsCyHRx=drlyz@_bqGA@Zrq!P|amy(AO%uSi{VJ7eg0tr69*=>$-Zj$XIV*95`v&Wjao&8_y?oTL1I~tpDS=a4'
    'pkGOyBbN7QOB6mqOt*uadsGz=SU8eVS$_Y?+99_SvdyOBv_GBD-U9!VK_DR<E3dSNXoAM$x-KmjR0#PuVr$M<G1#V@3X-4Z$=6D1--6B5l@g!Tp&~1-#S%AP'
    'FNNOL5_SZStLa(f*U7)}r7TBI*iM40DA<%RIvhRvN4{)J>uP8}QSU0%HbDBNHAT5=?%i(+v-6060|KrSV?7<Rj2PVc`F5#S0nQv;8J$YJD!>mq+D^X(a{z7<'
    '3$97XSyWY(vEhpQnfSy7*}qC5J<?DwT_+KDlu^pHh@XoHLP6nQ-uM~6tI{PK#57zyG~BT<9B|#uKOdRz3iIe=H<lGlmPaTKV;fQw8p3uH<pXq9CDtXd$v$9}'
    'austgB(jqJ8*i@s2TqxgldoY*1r;4!H$3{Qjh@UsHunMwgS=~UHnh%QTgj_>wea#v!B-u=oJYD}5<RPJDYWIe>dg)MT(+&c=j=Bvv3J=73FN|(<nEaS{Dd(w'
    '!iF=*-Fw6?BqcSs$U6MtG=okir?$(aqWI+Y6+d}ub6rHd9YW~4WBY+&sM|Mkzs^0*`v-q^SfCOc8i#&nn~R7z*b3ht0gk=9n{SvfCaKC)#V&=|NTfmBqhQbY'
    'Naicp8^E#!n2Rw_fseP0(4tmd{bCv_6*xSa!qkFB>XKT*M`>TP9mnK0X9WU0V`;@!7lNd!^ei>fK7<vE`+b8Lil}}+vEayd(C~_%mk|?YD*~zd2GTU#Mnz^U'
    'gx1*u;UkmuF&n+e6{Xd9uAP!TTTQn$K|NsiMwl3z03-bra_(W%`bJ4I_|=%;L^F7eV{hVuBS{d0y}ZIz@E9rJ9S_3oR%v`56;Zi*M!K2I^&-3azi{EF(ja4s'
    '3F>4hrw~97rlEgbn5jkeue&|G8~J(P!d1O+k?M_*n7W>5v0q=|yQqQfUQfx}+DO~C>z#`rFgMx2Y&hJ!q@c;t;%GP4#m3(7NpQFyHO-RYU+?{hPjM4MUTYtY'
    'jtvj6jnaR!-4fEkMpONfIVeJ4xQym#xENF+-IxfhMxVId`mSi%YJt`r*9i*a3H+A?WCocdb2!t#5G*#sG-vxLNaHD^&~CIcxT)g^K<}SgKzFL$Fgfj|6V;mq'
    'Bx(h@J(ntUB~?&zSJR5AED>pj7;J!)x_(Jf1`9!wW<$Q&+`DIs48BdbzcaUTEH4Zn=6?Bc5R~p*0B<Eotg9)miS@`JB0<JOa=D=M-i@OcmwGvDRUU#!#dPyE'
    'oN6=~+x^Zr3czF#M1`a21rF8SWdX->Vay}y+ZnQiO!G!X#ft9hndQ=VX7zF5eQ3`lyb1|qXk{W-BVt~4Tj*ac;az=%si~F3$%yjxQ72ZtOY#6l=yj$(-dH+7'
    'z~nA62?_fL#-s!&T%M_fe~t=l2ZjP|D`o`_`5DHNM`o@{^@6sHCodM9Dmx<1eU6H8qq9^VZMO-tBfJ9kO<_<2$CgP0RzlLLFIvUT0a{R6A<=%%Ls*H%q3k*l'
    'KLXVNK#?d&kEcduVK{B9_cE)_JR{OL99QE8DFIg;xyu=Xa3`i2RzGF=z2rqQ>Ln32B+l*cQjgmQOFTpn4!rc0NK;5Zk5NU{;F7NgK_s(E33Mq+>SJyH|L<s-'
    'nFUTI6e*QY{3_0mqobzE8K!I3e;+W6hxJ%S4x*sCVr=5}r>L6Gnoab8%$$Z0_y~D!Q57H*SqH^d@!v4=m&9cQDs(S)HUBUHWdb%hH9pWTd?|-TI7DDMM(W~9'
    '4N2|a9YU>Ldr7vQZkgK<v5w^o^1JoO3c}so;4A5wrAbL0gy368-Kb{Op6}+UeARc}<P97I;>US@WgYAWI3qF_!WXy3ivb|<>SZ;3?>=qxef5)FH=N9^#)7Or'
    'Bm1paj6|A^NPD4TgKyO93`L`OLy2tW5|uK|i(`q1(g4!)bi}Qe13hiO=q#UWQ8_BBPiZlBwtIkCT$6KXm-$BN23~ZTwhiI}!E9`P5K6#|wb&=S%4dqn({}+#'
    '=yDYirLf9k5gh6!DbnDY0e{(YCTMJ}*4;><b+wrL&z|)u3zDGFF&r+rH}Oxy?RI15v{~{Pmx+esvBg?8uV4*>IF$_KvmA9Y%&@$B5^oYRz9^K<xVlNSet{7U'
    'Q1_+C=RA$VF{&^~t5eHliuONJ^LksSbDy^$SPvve{}DUR{IZY*<xs#QW%tDtdbf5xF$CET<Eb3k{oX!SGcO_2KWs+QB-xIS8?A!Sc)>r!dxaw-u}FSC3bxLo'
    '48S3t<WY&z%%`%VRJ@1Muir*CnV4XeDUif`+xT*^$p#r@>uI|IgiRo$DU2{ESM(xJGXVFHVg$y-w*@bhL?gvCm`xuM4?%bVR%KYy4zt%|MTG>emWZ;iH9TV8'
    'Y4HKfpsysAeWJuhFPo~rNcR#s6rhNnn5;!ee*>CTstrB*RTG|+p`T}(Y7+r<l7!%}2HJczfWIN+LYXkuv-xT)xPIHWS>hN}UvdMyogKfo0B*<NEkXLwY+5Oi'
    'JkwT=Vef)J*!f1sw}=-wt;B8xv;$^WJzzPaVe3FQ@ZY?~o7>ycpvJ<#Jb&%tV_X)}X&kjHB!E0+pE~T&EYvmt<Ue&g8MkjDOO(XxZ(h(JACCq8^Hsca_7m3e'
    '8HqGX8Eyd(0j2{(cC&C#uKgHgKZ5HT-6-wf>Sin|x6CJ>e%O|w$3~Ow-<1pZ8=}M_8uD3vLYUV?0Jh_fDh){hb!a1ZXUx5H3iNxx-cP}8d~mhKoY=?6wRBZb'
    'M34nKMKl(lB6rs4y$N*SOwc4mG-x+dg$r7IW)oMTDSOq3>Yp#<Z<^h|k|nGe{#giOzRvbPZKeAJ7LRYfKWBqCjcvPIHKb1@?so{Y&x|i$ITJ5J+D>qg?XJOD'
    'c^}%!JtpSv`A`q|b?LWaW&GLhHo~w9ANA?EzqyNa$^At$dt<V+trU%?hY1mkrG6T*RTIb-q<3Z$XJihS2%#Mb1KDYQ@cRmC-IV-=m*`2&pzlt4D@eBbL(bp_'
    'UI_bCnFLd>z!xt2B`Dt@WVFGb1FwYBzR_)WF7kj!c+m~(Py4|he!r2%Au}asQ)Z7?e3T6S36Wzo>a)tWHHUrF>>^Es8QJ-T(!JOC)=KzrFs%!@EP_vp6j>kh'
    'sR!G26)rrGh$&|O%Yw`cX?(bgA-?*1QDtARM1?sZaf~WM-*aL78}d;Sm7fBaX0_w2Uq5?#paX(q_7lXNo8vaERDvenGE$yYe&6NLa*;14-XQE2%a_q!G*dn('
    'CIu#r;K-Ju%X_ib&H!y!U@{>SZ8v1(%0hnI(3d=GN(IUyN5+7g>osIk0OGP*Hp|T0#(Vy7;`MdJItEKvs7A(rjHJ?=1HJH5e;Vz(Xk6<~&wW_-;$hmI6#Flm'
    '#CYop6umVcw*K@Fhp1qa)-Zw!Nj~E?y$NJ$+1hk@ezr(})8)Fu+ajcSwEa;N>m8C8doH^7KvOq+XwV*<^uZ-5X^J>c7W~<`O(X+yVe@p#lvB6stqJzOR*k5Z'
    'l?}O!aL&a#V<vDGBD-upQ;uZC?PFj#ZyRX#$3J->!7TCH<z2;S1wDSumLVT^Q^0-RVj4)tvN6v|UiX4GRg?FBCmG$Qr)_eLbip%6jadFKHXtWz?NfiCPNOR`'
    'DvazM%UF3#>cIuOLh|Q|yCicFq5<Qu?|qd!OBam^_W+^Bquv4=8r#^DkUGi*qKGhyC5&0|zKT`Ez$~o!I>#V!2`ve1xlokw{Fz*LGzW(^uz)lM!}u4$Z8QDc'
    '%643YtJ6={pJc2Bc++ZW)!_#a0m$0J{tJkI7La8J(Puta{_>Duxz~GT#mfokys1U&M*=Ue*T|68E)I}rMzJXnn3n#6o}dXlxDwhCe=D2f&sGKBgn|XFMlh!w'
    'QJd9g77{&o^Lt1cDLG*-49F^T+Q~}Cw?nJV>rzTmpGhq*u>g`5CNqYT1~ssEc_^CYR5cNrXW<+c$0P6dpDYuut)aCOID;~=p=B2N8mGi6S3#U{jx&Skxd=hp'
    'L}$7^NXauHexA8Lp#ILxpKSWE+Dse&;o}!!+-l`im_S34-<s*a>uU7maDN!nF)#22V0grfYpsD{G8u0vu*sP&cNXlAfvFxV&m_^2hw&K<s17+;8z|bAp0!CL'
    'BZn5AS2B)?)?XPaCmjn5Xv+)glN1jOs8YB-tk9$H)4IO#HR0ebL9RJ_*=b8m_X}yn6{$A<!;z47-TYNZ^#6$c_iws=xw&Iua~6Mp4wu#Ey@~4no4pqe68sH}'
    '7U2N>EQnz$xVe5u18tz)*e41R&ziF!`37xh%d~4PYw*L%jFpHimhd^9WrnI2HIx1)a3X~XT3X(t@HPUFbpI;-u{1-0u1)@kmTx9(YP<W}ZDISUtruMV+PR+f'
    'KIKo}F8n3I?q6CcunQhX=%wh-E&%#><yPwvtn7!8A!9kj8-kyj-(&*u*TE;}fy~WI@KwOt^rtnoQSITBR5C3Q`@;+0V`5-VM~~H1j@PtzF|g?52Ux1pqlAlG'
    'zJ@}n8uzuDncXUevxugi3$`^Sxva3zDx)3j8Bc_}L`En`4;2%HLtvKj#?9>BybExNwuFoOF#5(2J&L1MnWz3KC)?p%yQs7-SjmZm0y4pX=@T%}x2ACI=zCh5'
    'L(FB+{-|+Y#*nMzNxMybHE>AP%i?YQ>ZAh0r^<z7fd3D{jvp({-0X*z<72wlKE1j;v`i@HS$qC7sYu#f7s&_KKt~cd6-9PAKTnc$XLKYlAaHjc{F$Y+vVQf~'
    '))U}|3J0m$f|bU?lpE*nV_OfHpCZZH*0*E>%YA{Nh-8pT%7bAV=fx9;QE^+S92osfn&85Q)X36DR-}z{SPeJ6cv4@P=VB_g7H4|oQ`5&ROFCGp-XHJGOlZKI'
    'tS4Kc1@NVM<En5Sn0@-4mI;9H!~vwwcru_f|Lv`FT>!R{qrK^Q`?GMvj#RFBlXXrZ7>jQ9h?u97ej}C_ErZnN`BHeA0_T^6GadeRf0p5UVxsM6*9EM*8B>6C'
    'SNSGz15fv=xSzVxsR1eo<!C8RJb1T;W#Yt+a^l^K-K(hQyGP#gx)JgxAVjqD=Z&l)EU;<yiQ@JttZ0t<7vKWvkti2v`w{roC!>A#K$++SdJxPMZ-oe~s%lI;'
    'A|(7*AW+hra2cB(A$Dm;{6sJ#76}Ni^k7F;R%5#^RM^YuVT}n+F?<-M?wV?Lz4R`vV#na?7<|+&#nppj5vcDG7`AKn3m0ARFlO&oHmOcLz~&P>7u4_DlUkHM'
    'c>QcGPM74Fsx4GvYa*4!s4BZmI1JE7Qh@d7dRpVNv4tGkIr<GONG?$}MlRa?RI(PpDDg96t`FSIX+;L^yqrD-Dkob*IEKkC?2*WTyRy?uA7byN!AhCys+1k`'
    '7_nIh9H^e{+T4LV{UkZO^EXhA?R<hyZ01k;3x84Rmm5&DkuRv0!$~yl`zRMn<xQ7hjmG)5$|EOFyD>!4Q??fCUsO-?6WR|fb?xJhc=7^F=4?bmed#rI5PsjF'
    'HuxEoao+HQr?Mh?$@|!Oj`Z4Hax4R^II*OL0-(q#hnm6PIQP2QaEiL!4U%XR5>W!ict*7^zRiuVozj=W=~j(E`Ta{DeTHLiJhfLFxVX!$LzP0=-c93eg|c?Z'
    'CN01fV|~|`!$lhm1#2RK=5l<@4Zb=C(v%^6?u4|}1~UmOmTX=7Ya10c-c|%TIaHi0hI7ZL`M@EqDF2H9X#Je$G$*OVTo$o)M<W84(*%DcMJl%Stl3@F;nO*-'
    '#UGU?ydwXqI3nLXO_^_RlSn<9YS`{`>DZCaQY3I`)$2{_5YESI0^`JQKME+yqXX4*tt9|aodbB`=G@e@f{gE8GpaIRDK$&{$X9&7i}ccfTl&*YV*+q@HU(yp'
    '#4FsKC^JE`XRIc5Mk&)c(|CABYR*sz8i@JF#JEX$b5>s~@tC<N{di}yo5l~RpgL$U#-9|2Nu`?=CP?GQy1q|bns>&F;5#@uzeL=AYe&mN{P`-Rbch~sS5`DA'
    '8t3FUNI|qQ$V`1I<%V=h!K=QAmt$01DgY#)r{2Q4I*W#hf9qmtz(wOJ@BbQ2+_jG23~DxQVWjSho|_x{!eosjRNHEV9%eMgzkNcOb&57e6sFeguyCO@?wp3!'
    '0{O2+KZ3nY0<(L%t?7&3D%Js877;O-ZT9Iyp@WHedJAu2BoH~?DQCp6=3SOP&F4!y)5=Xp*5h&_6__RoSsrd*e>`w$tSB7F#tn5!G|<Xl_1XPmcG}gwxI{Ui'
    '29<pbso^IxryIB})7{?&wo6YM*BCkR={!<p43;_4sZ{zc3rg3yM80u+OHhUj%&x>*9_BG(!LjAXlsps}P#B05*DxPKr2ewE^X{wnPg&Opn*)qD`}>_;21P)6'
    '@RV}%0YYSuG8Yljy}NDgvHOj$!SwemT8=23T-6EXEFo7&KG{-dtV<}5KJi38F1|<i&K|g)57`i_#&`Fem#2>)92_>&<sd>_cDL6>a0CRx4R&p2;BMGB$Sb&>'
    'k7<mZ$l4N-lwgE4!xY2tM?<x>y2Uv*g7}izvGRKXMTp1|HaB~lA)jM?1<>*{cra3*D~N+|;DBF}d{2Ny`8Vs9)I9e77?ulywYVK5WjnoALaGgb^B>47A5$kh'
    'T1rs_ZbY7n7P!H61Y#@j5dHE(O(+J+D&CbOoR|yMB5=z;-fKLWoDU%8G}96>fYme)Mj@5sIRXxct;ef>dSUbTqcw?6zD>QV%<Wk-Jqr`NPqG_Hr*=Syx@(<h'
    'Wqhko#T>JvKeBZwhx;bK2#GXIsYz~aROv_RgAEndlA$HDrm)#4Hua4_0f-K7KmvHd@)WTs^bm!79lJAcFb}+s{HRoXSBzzeAzJA)r$TXUU*ezPZJ+iHtv5ld'
    'U5F_aE*y@VFdsUT%FV=gn_CAA(jMKRg$5{-;r&na?dPbsHg}z0t+-u;8$0ek3?2{lDlH9K_dI-<n_h)(g~|JKsl-Jl29dBn4^EHr{>ZLf;XR9nf<MEDoc0`@'
    '`A-);v!J>kMQ^yw=w0q%XZrPSOyJ9AC`SMseeE~bv6SmcW~q1#5lt@LNLH4Ca{#BNu>H#V1eSePdp=hC*eST`ndO>anvyuQ?{D|=)h`uT<`&7}qk`-p{QI#K'
    'jNb2Y=PHa6@Z+a_3cQ=C%t4|p?F-S-ZYma;lCMssqB1HKXgACgcEZ@nrV*I;a?)l|rHV+Lvg_qK_|Ep}INobl)1xRB=O5m;%?v@F7Q!lY{Ty_cKpt`CfsB-1'
    'YR<&Fm8inPUNqI?x0#wugM8n-sBz#4IV#%<y>Z=Zq{1BIitXH8+P5liq<kTNWd{(IAQ~R}Ze)4diLJj2N;9B^Z$$VdD6SSxl@y@)9Mli`iG&cFKMcE>$#$^S'
    '6Y3lj75mN?<(>;z`oHV(e!PY!CH=T;iJxY$O7uni%EryPa@VD^xKM7Q)<?Uu<^qcWE@VaRay?w{=U-{O@usoUjqBOk?I6^+uGwRes?6xcNgYbyWf7=*mA0D8'
    'ToYxxzqBpHA1TJsF?^-%7=|Y)0aOo_YaM$LJSz${BI{xUs>t)SK&*S(1@i_i79N7<?ueKqp4-)*b*DlW82LZHCZ|dbA(eMsCRLK!y;!?|Mz}L0q=GH=Yor9V'
    's^m8C1N#t)&~eVT-!IeD_$#$}aO%L~MapUU$zbf~wT8j+Xg27#3jAiWc?`Q%a>nId8r$~(;E^Zf6s2K;P6VR;r#f>L!r>7Ln0P<8P!5b^JmgSl^W!S~lC2}u'
    'um)K;K!-F;Ml~x`PYV$Dg^OEOW0kLT+SHmGN=TPOQM3wU43ig=Y&D&`o`_Qf(5gg1ToC}^Q1D|jO8d)<J*Pd)a5_2)Z}^n*-Z2XAswTy7=6)Q6&OU3SrU*?R'
    '3v_7Ci!)(H=|oI8en(<{j7BeENdZ~1o_lhiY&23?&)a*)3lA`R&BYgOE7h<-*{JGu$p7go$X<r$Xo4%BQ`z^s)S;JA9~fZ(7#ykudq&CIK*D}rdHGW@z*CS;'
    '&0PzBCSyL2avwOgL9B|>;&=hOz+caGaF6x;P&YsWH3&ua#o5TS&rZ6ZdKr&sckCJ6?ix5et(5~y)KD%ksLjFnV;v9ddfHb<TV_S2H=&Q4EK+S9=Uh0*AhZHp'
    'c^B9Q{~FMpzIZDI%et`X`b&yl80bLikO@}Nm7x9Gw}j+?P6sq;gjc%6r9m?t!Fb&zQXsZ;dF#{z`14Y_E~6~H0h1klku1Uo^Q>xi)`$hU?L1urT~Q1lc96AG'
    'RN7&`1t1x$KGh<ah%Jyg9CR!7!5{mcY31q69K|?BEl9HH(Ep$nUqjPk7NW}nayYn+({!^p3^rA>V)r6f+-o3L;MVUTI#bAZIgL}`9}=dj^;by|#tDqPlKuQc'
    'K6vWr6{vR*zD`)+RiTr>`k%pv$>iK0i}C@@Un6Wf*t9Vvv*JbSCAG@h`&kxJ#99Z4QP({2%_%FTKqq!sy{}ft`#`e_ccIPhx%;qx_<LrFY)9vA6FI(;lCd@t'
    '7Ve}Do180$WuS{N2%|>qHDAhO0C<>tUyrr47NLCF;Y`i9wEVWw^K94C)j0zO)Hp$K^$%4j4*bef51=FG0%}>3CyU7u;a@j(%$id80hN&jWfv@AOo4uE%fEo#'
    'H+w~h-q@|4+%$3E;PP7^IQvKGz#5U7CV>;k0VI>HPm~GDS4@ZlXhKh9+o(?YrLPC<cMSedYn>~bEcx(Bac@@p{%$Y72hkD;lZ|;s2Shyk{d3wt;&&Zps}2b+'
    'nhbx=v0@|I3)*LyX|FFHJZNPlw$<FK!ATZYiF}h>|8Yay@k)Y18|SmO0pKVe;ta3?B_`yDwmO8xL_wzzoz1ap*7cH3ZDT_43Hmsi$A`cMAI=b;E{u{cbl_5?'
    '4D`*%0HBHJg6{E;<JfM6rX#zV$W+3TUacbQ-A?2RyD$v0@j|>8JzE!_S^exAT6YHL%3e&BrO_|GFowQa&u6q9=iMWwBLFenWXij8`xe_F9-E{AEku9<U072x'
    'P8m}zQUPCbV;*Rte&RP|D%;$gG+{u>MCIw7uh-pthoC<p8Ic;u5hPOVZ*nz(j9HS5*u1_%$?G%X;IbVR9<zDUSp^ytKet*ZSs>~g*16Hd>*gZ-1Di$E{9U)7'
    '4%hHG1Igi~f=fPI>;ThKZk$?H);m50Fx_&4xZl7R@n+!?Aq%ZV{S>Vy(Chtl--5~Pm4PHqdJ5rg>TI|~A#m9S2R}$fv<{nrr=E?tW0r2M{DItkKXCi}{3%1)'
    '=IOS04|J^V<`VVH{i)vIMM$kVq)Rm}T6_lNlU06o0`#M$IihENHQ1U7E8XLi+&0mQHHHDxGVxRI{lLUsBe9R8e1zo0P)*j+>|^Yx4rDsx>G3Go<zur_2$?eO'
    '9Sz%BbReZZ7>o<7^z6j+jgUOdno>df?Cy8bXsD+)M6!$Ui!S>_(>XEH`c?;f?z^eCl)Q(#@0}za6OdH!gTlkd3fc)(ENI<Wf_#E*BVejkc(~`!P=pCahdg8V'
    '?1sV{@Y)T)1Bj>n7J!G<YPeyPy^;w@;IBdaT-b}lL|Dkxhd`>}EeK=4ijlKjQ|Em(`Y~r`<*75U986h%s-`%CzA!T?@=w=!KS#y!K@_`S<ejEpf>TQt$If1f'
    'IyFCH-!5hMjZjo>^2$$ftOd%2zVJI9yxJQ}u(^Dw70#qhk>tIteSdDoZE<1_0%Mw{PI>W_SBcc270UfZWa4BiuC}3Ij5l2=;pb4X|D=U9$SzE#N2H@i&8=vN'
    '?C&Fd&JKT^P$!?Gtsts#uXiVpC?Q7YG#Y2^DS6!-4VTwHgd&QKvMT28XBz(_$RKG7MWmz|s-dp4XuiGMEAKy9higd;;(@20I8qp*Nc^$KFC10Je>d7(#oi_Z'
    '3`C~I?;%1wY+fOpCFFqqrv!Pb)icHY<*-OBe=i0?WbtZyics%eAKF9Zo8`a}R@xtNX1z;$F&OF+)6)?(t$E$(>l3!Rt$5z^EU&hetvuXt`I)GU9c}P=UiDhd'
    '5Se@A(u6mCS$5~=><^pO?FA$SEO_$MLi#t=xs&zv)|5X)g;`Bl-9dIgv5}8wD55D%!^mB<xHIkx>s8iI5in7b=98fLWYTZQet9iU)q*m1hS75tC}A`0N6Xv5'
    'M{rY?dX3|~fmV+!5GCf!jcB2bhLFf&y0svApcf0RGD%cZRd#}TvaGif$dRmbdwbsAay>C60_h}JqoXx84)qdq1I}4T{ck4*RZ^3LzAGewOi;r$X_(W;kt@v9'
    '$dixVri1Ro?OSP+s!EXTr0n<fUk~h>HRF$n4P|%_1BAtKAf`))!@j`u$3dP8fRNG3aLZl~hT<Yv)R3WVoOJ4dmoLd_jP3Ey-5>O`Ut~6&FvM_+4RhVr73Utq'
    'znPX_P2AMhkuD1TDbEw4ON+}2&f`eb&3!ghqDAy;E{ODebn#D{?{fz<BjoSavstGb@l<+n<vhPKYN&jG8cdiuAIsKq9-0O|x${Es6qB9nZ1HZAo>n{^J-|UE'
    'y#!wNWUz)X%FPUkrvY&yT82^BuTomP4ZCr~I9*mKYy{=78r@7OF6xQx{E1rk%uq2PPFVT>W5?wT?#lf$Fn!q>HX=vym-k5={VbKQ{#3Kw&VAfqLkVQL#*-u{'
    'RW|eez=kC;zp296Th=2`p|nHe`k`0<5Fq{R<d@4NX_KONdkyfRiPI71Ie#wZdSVyLvA-frG&SxCXLFWpyIdN3(Ex)3yrXm@ko5R%IUZ+xSP;8;q!vVT&yW`}'
    '3*n9VTU5O9#g4f{pYju1l!ohNQ3CWV8(`4un}Mi@j2Db!e|__T>r`ksnCGC}6-NKuU&BMaYhsx8m-%@N>SB!#H5W7;i$T1MvLd@JfyGG*G_j;u2v|_77lqjl'
    'uyTtOcQif1>^#uOG%^L^c>1x67*V=m$qQ^EPWCuaaM3x48m=%0HpWVu$UR4Duoa!7G3@7Oc;rC^^cwx7d4f=*=7^}HK9aN7FBG$KM<keHdl7oBMY&|FAgte@'
    'DnmM#`OQRk^k;z5E7mIp=#8qN1Y&5HvO@+?NhFz1d4}#)1tD8Plfi$q_U<i%uiO9k$??HlzKrJT%NT#dGk5W_<+DP<zc=KT{<GQ-&@1UiHY)upzv(gM-o-YS'
    '#_HjXM(7R12+hy-@rlHJ8P57LQvBN_Y`3Ds^y<GoT%+=HC|hCo=+%-drygb{V!JO}AxeFpVoG#WX?Y~0t?V$k9u;?106zf!Ukb4icy`_-gQtLry5Begrkalr'
    'pa<h&(kGpR_Ml+;YC30@9UG}h9}p~%Fs+}TFGlzRC%EuPizAVpQXQoMB#x>Brq`~#<$WOtw^CfV_*NQD@1!URk0cg!slT-ljRu@S1Mi@dE|BP)1%<JK87`<g'
    ')RH2@c|te_MqiUG#c5_lef1WJu*O%ECE7wdEW@X|q*dqO5EugiL{9LHt#^$?#@W5n(HlxNbLi1#g9bT!jh#wosP=E?cR%0lJ>&QxCE!t&cp!78do(bYPe@Zk'
    'n?eOW2Ws@<0;ue}y-Ujh!fCgb=)iw!kHYt5VH8xPfa#CXbXomVq0@=&UxnleZD(HX8%8#6-159t#8Y%7XNLJ*ZTh_BmxDIkoCt2-E?F%HrTkD&xZ{|5i3%Cr'
    '@bq|IBAW7XwdATMS<Etn8kWPG>DB{mBTLZ&z>qLcW{SLW(xXze&~>sq5e!4J+))0Rp_+|MB2(iogHk0=Xqo&b7bsWonT)MnJ}7{PCRQv*Ol~p@#Ib`m@LXIc'
    'vGo0NN>#W=xH3%L^QQ*PDC7*s6na+Ab*v_kR#Bw(%IylJqT*TJR$WE4YOY?0<ob=tFxG+sKN`G%0vU{QRENfV3z;qbo|{rB#bL^C&1A|8$&FskB7G>5?nRa='
    '1iP3kWvNE1@h=1wh%SKe{S?K~dZ&IAl6Uv>qAfjOt__upq`Vx7WHMW^f=8*+IeLX@+6m++b~hd4`g@%}b}(|zRxsjZD`KQF(7D||!yNy$DX$iZyHp=h;Q+R%'
    'Tt|0Uij6xOgZlW9^B+*5HfAYxxr7OITb<Ok;cA>n2HZ*KYZhCS%E_;K`CgC9g~P`C&6)u@S}~xk9a?oIdIiOto8j#+<YT~;U!xx*5xnaW9F#t$7fJ^^{w;bK'
    'DzL0TgyXgl4*SJ=OX+co;xTtlx4TVH?<QhHe4=j4<Ew913N6;JGZ<B)7w;=&ocGDngv?T`^YJOu8`?9r`t|}yh8oiYxMmSl)wv~RKDh!}xt~Q%a>^3M(AHGt'
    'agt8`-&U1`bA)t7!atJ_ua<Kiu1HP$&r*fM`5-9-mERZkFLYx2K!ONM>tRBQ1&0Gs_dWCj)}C?uG~yc1)6$|Sx4kHS%Ub?`RSUvX+%O&V&PS8BB7PdBYg~2E'
    'B0~glbtdz&eLpamL|MqG2GQvbgyHW^;1qi1fTex>reNpBta+ubHtQAEYW>e_f2$$w9#S&G5(U3mK)h#$){WrK=s3^>{}36SCnTorI}I)2r=cJPbcUPhH?lL+'
    'm|Q7<h_Mj=>-<NRfoI&js)(oelMvq9QU*)|g(Q7dEl<m26Blj36}=PSG9p7<4O9*u45EvCP(fJJ$ZL{I(@-{E%Gg@;!Wk||6Z-7LjL7((6ECoXz5R*ZMGbWb'
    'HX9ogLBb1as2b6rS7b6Inaf$(;vZ29CSv9y%?^*?5x5t=44ZyC<OuU%xBJR*71-KjAc9&j?}Q_n$gh0(&j{@|@NlSh2*|*CQ%`(lnfKk$R&<o%(t{TG+!FL}'
    'J<i!87@9PQBXoZA#&tdJGAv9iAEvdMkMX;2EWO@oW}BTvnUW>gQlgmeNd^fwdDAK$kuo=FYH@%ojB72L0!-r2G4IQ^G#`{}8??nU9bae<*~b5zq;W(QF~D81'
    'Ti4-p4xj1!tlHz`KIBd|JGbG=D^rTigTYtv)K1G7a7YcrDWpWyO8hlKs<9~PDY~x;z1wDoaLzpEfLyMw4^pP6_osdeML2@yXP%BLl%fy(sXOus5WP<vcd*J1'
    'O;wVhg9fYJPws`>Fh9SCsNJVuH-0`Z#>~ia+yF;4>h)eUV_v?GWK3yaKjp5BIX7Q1{R~iOfETtp5k|tAHy5M7a|q9j+${eB#O%k~xAbF3PR}4kqmKGISu3S%'
    '52KQA$Co`IEyDZ$8EpePpi9pd|0^*IeD)sycA#b)!i>;o?141=y%GK4AtN*?aJ*763yUDJ=iZjXj4+Vnra;v`$D)yZkeUZwKWh7-vafjyIx9){No=>H^gtNz'
    'ioN@$>6%jr1*evT7=?JcPwLFaU4T$6b8Bl-03p!H*thGa9Km#f;2y1_i?Va{?5q2$Kpv!aDm6@G){^lRhuW*czRENG+x|3US5;Ay+xp=GAXtn3)8q2rf#<=I'
    '=`f^GJpEC5Rq-^z(O8mX<3v%dfV_xF(rHwfXb97a;?+<OejryKpE%oRpQjgmgb9k;EnX*Cj1%3PnNH&pTH&uJ@e&-ICzJr}%}J=TEaK!m^C)}8PYg_hGFhyx'
    '*4T=Ufd2nXfAiL>H|N<VwJj9e1<s03nk4Cp0z(`1zp5XsiiO$X^qWppO&tUwZcI|-G&LL>AyKPVZfkZ7dYwvZA$-BVL(Q(5Be(N^`s~$zE97?Rb|PlMywW=W'
    'YLzV<6l4^0ryLs9KOdG4Nnc)dj=buoef8>Z?Wj3%W`(+?nakrhEOr6vLfub5^MBzzMSgWqkJsqxyQ$%H_0$^qNmz$>w1?>nw|smpcm0!5UYvYPEkoI%A<PXS'
    'XNYON_CQlxYgCQoDC<}E25lYg6|v?}zLh%3VF*{oYEJ_l!rL!*p!%LC^4t7BG-;K$+oAvb+mdHTIt?w$aK~MVN>*1`KUg{E8H@G$G7cor5-I8LF>FsKu3PoX'
    '(+SA>`iWz|#O53*Ic$%n`}7wg_1nbvti$c_{G2^i;ie=(Htz9ef70?^*|EPqEx$2kp}i*b&+P+~LQnAtU38esAE7zIvX1-nEfP;k;ax!VvJ5$Y{82Clyr4e{'
    'Ue!8pNbe4i4IBXE9k{rstqED8>_@G9SoPRd4A4k_G4l#rdE8k$t5Qh3{ttw_ePgOXyyLTuYf~l|OuC?RcEX_t|8gf#!De>j__>Tr@yXJOykU=gBaxhSWdFTh'
    'qNb%Q0WnX>VaTxpg20R-37^-i)<d3ed;lkA>h@26vb2EEd%$x8>osQcM=l$bAId7&8)~yg`i2n<hs|J+l6*rta=FY(B)y}yq!=a`bIrqxP2u$Ky_EXC>-WaF'
    '_zw^dXn0}K3Zah%D_|*i*7hR(h1ha7fuTd%Z4IeQR9YkQB=437iM;+Uhxs*EOwn5=l<*?jbYp;0%t?tIm<CdKT_E;12UVA>7Xq1HA?!ro-O<Ib^}n#qjI1(C'
    'ZM=+dgh7Rb@D2EAF#Cf8>$_}exM#rx8uR1F6ue1@ilp=#X=Z#c`u+bB61jDB$N_qFE<wcW3P%&DQnf~R+~g)e^6yxJeREE4#S4+h&FkdX*yp;a`Ibw(JNXTs'
    'U7w>*iV`MFJy=KGOMe^5=sH+uTpET55~0J<ezXdl^@~S8Sw>Nji$z>Y`tQ;z0I-8U4v`>;oqy7c$1;wG!#gj9pTByS%W=-D;p7G)+B?ZduP`fSUc5bxNB=K;'
    'Sd_o|dR(+2=eP)$wIz?)yh%@LwpQ}7l>x_P$v6*5O^zhL^fawA_x!sD%F|~`=PS<}sKJ?oXS#4jpAY9Y*w3csAhUbX3W?KQgKDtTnaJ{bV0t+oNU`LUa^(D)'
    'Qr4#dzs1U+{n|*XIYM@e`1yvloIQNf@j){Fx*Bi+f$`1fOeVx@R`sxxsaL|zgES>w+@VNvsig6Gd`VxZ_HnL3VXYM|>U~_)D(yw@$Gncm;|V-~&x`ZV4wpKo'
    'Ole?ZdqZ-7uqQA=Ia66KMvpktxpdoWXG1TN2~iehYq^Jhtc5VrOb0J9!86uLbd%JC#|`7Om<|YB4`ZrwFJ$`4Mv|i!&y}P@ar&+=AiU7I6~@$26Kw@i&oR*w'
    '>E+;kAMFf{KI=X$nREg9(znLx==W8Sytrs0LV;mu4!nVg2py_jnrKc}wD?U|H`D@bA<OKE;qp%rZRk%B*#M647drKL$wM(hGR1rhKmLmxyd)Xa8^EROv78IF'
    'S<zS8|Ksbxg81e}OdXgbm(sV+41<@R8>|Otkx5v(nki}Qd8>?U_VkR1+{|1#00#ZNU`x#hPZP(ZRnYrNap(F7!KCjWnAtw#4$Ex9xW`3IV-`pJG--J{l4rY?'
    'gPqQtS0^$~<)agXZM2UEu-!azU`^(6=5d9o9>9vcz}K72b+?+(>Qqyv`?3cVP*oe+G^eZ__OBR`DnNs35kY1^ZUHOS_!VuBW{B}L5#1PfL5~C4n;gD9ED<%D'
    'id+8$uVzg`mGyfLSQE+hPuH~`teX-ohxm7S<h>Z=*N-Om%0pnh>uiZ1=6R@}>wA2Qr%CMzUQnU9x0dn1Zpz)kn-DAR?#7EBM3{4LocBj_-$1fJ&Cc4m#aj4a'
    '4+_HS1}<3+)NG6+Fd3U}Kp&87RDFUJSxFp{%JK5l#Qy`5-Wk2938c~D<A&x1*{3#r;U-BuL8+`_>oDOe<kjm-0%e^5x`^7$mR#Kb$}!aue4Ufu@=kMW8@<fk'
    'c>-{1@Aa3H1dFo)LWa{F1QQ0?<IoT!r*%qkl{g&-wfcUBF$SUzLJie!t^!s$e6-j4FpEYEE6zB(uQZjq$Ph8mf>$wF%K#8!p|VqPWn4_y3Ai(RteviP>g*@!'
    '44pA&j@on7Gv)Bil=RcJzl<pzrv}MCHKGN(?mHR_=B(xt_SQYj5419X<LROUO^<h(wg5U@57WrSz74l&Ltcdj*c)Zf#hhS>z2Z+_YQ+=J5WVur>h`vtX^w|@'
    'Q*|e9Ne8D%6rPp;+ez_W%uOW@P6hT**<Wqi3_zGx1_La*Yr_qEX3&>YjtPY;>{A_K3!di460+&*MzI*o;i@H5Yp;J&PlBQq7Vov1|N71IIepo_%d--yOk4LS'
    'B?=6fyKsz7IU9^&Mopuj`|hOB>w4kZ)Lh<!3)b>VEM|l738-Uo*pBGfm1OSYRp2x!wE6<X`Gv8vkQ+5fwPx#r5yA~SrjKFZkfQVsQUFntO2DMun@s1QDI>o7'
    'WD*xfx){P0aIq%9vumm=aEHz-rHrmvb`woSsxostr8vF;CxXFg?%N%7l^mlzfuQ{+{U;j&X3j=WF|{(`jgrsM^w^YWRDz~3mY#Hb9U-@dcUM><giJ7PZuRg8'
    '2-_y5uXkR?QC767fr^YKy<1foDHx6Tv|8a8@kb&ynP8hCwLBpVlVH&-h6j`hNC2|5l#f$ajY_?<L|s>#vMomD4SauOq$ZoR+uIhhm7`TCu(Q>|ZfCq9gWvoJ'
    'SG-7zK>Fli(4<5cqYl)MM<<0jB+5+fanZ(IC;%`2R3aUYO1)r3q&`6H!@ZOf3_%+;ed5rK0$*C5G~vTitCFcJ<8CR2v!oMhVVMV7)7k#?WX+OxVvOUm2cv=F'
    '>a=4*ewmO>aU>VFo9Nz{fY7ujy`6;HXA?WT_y_bqX;)da8i&b0Y*W%jOj&fLLhi<B6N58tR6~v7DA!ql!9v)|mN3AsT$9UF?W??)jdDL;NbBdD=?J!o_=cZV'
    'g?bB#62{MaXO0eA>i|OoYcIaX!Zr%2=Kx9(z*i}yPlSQi(T#%7*=giX!vJK6pc&ML+MKPF)AxYU4=#-6@<Mwj|ML%WN>WQN_|N5ZrVg%vzcg{LF{h5=<1CHh'
    'Ib=HJfLtb96<ii?reEhDXnT%@6|zTPzc%In;7}sv?$Lg7G@8@m<0~|S|2bt?GB=PP#Yqrsv9DZCL*wPP)hCm5jSP}C;^y4B%UtY~4Bk`HPML47SdI@qCj|5~'
    '=P{?{Rtt7Tg_>v@9gy;=s7jD?Vy12l00pgfh&3queJ9JY(QTxxc#kyFZSDVjuo|#LGI^jBgT1LmL=?mT@g!SsEE49M@m#pCvTXh(t7i5eSCmwuB1wznN9n7D'
    'duBo_v-@<G<%&qPpyl@+ZelpWTZ~a38xbV^9Grc4n3weCHLH02TZ~7;ukIOx^kq&`PP>xd7LB2eXEBL=1eetk($om9A*3clb^wKfEZeDf=Y?NWxfu;QPkNDX'
    'ho&5s?x-tG8EqCMI($15vmC=umvv>l*v)DSco)m#^431(n6aIi?CoESKPJq4^cQL??|oSxoFSI`m%}f8*t{tz8~)D02+bh?QMkn5;EbQz-j~%)<jBtel5djr'
    '#boGgQtiBKpwxuMfkkgS4Fv&6%ZA9f=^tA+dE#582BNg9e^F$Su@-Z_jZ<_ceFf}_4o`DQuK3MxsuXh-ZKMUS^{2V4JbZOR9-C9=cm-SBR|@Hj2%iw!#vCti'
    'v`U=MuZI)uQ0XB-mz^lSS0;)C@QHP<TDU+21>g;hq?;p03V4W}CPzSOxbxjoPiT~uO|S447i}bIK5!yf_$u}RcD1aA*sR2rCVlY41)5IC+`ALkgEXh28Wn2@'
    'YGI(EB95&&qDLq6deY)mmJYLbN12uWL9&o4yDa~S2~Dem3!4NxcY|rk*uIhVD^)e|9%a2zG;Sa!vx(6BVYCoGOeUbnkIjWLaRt}qY(q}LqrPEa=eVyGKRC1!'
    '_gq1wZYk&CP-IL14!=_$LtJdtdWl(uCBltBXFGBP)PTGT(?Bd?AMxJ0tRWnU;Q08cfIB=4!tD^nzI$P38s(F|#|bSTbYi|?mm-cx8lF;~agrup$|H|811;m|'
    ';-O;&(Y@t<N6@%V*l_!Tzgyi7U>C<?DK+8e2FIhHhgB#=vOFi+I;ZNvC7>Iqc+co+6FG*T28n|ABN=lrWyJckwAQllvz7qJ`e8yyr-LNjJN1ExAUDa0&V};V'
    'XgJyZeDk>-c<aQ6gwbmIVq|@1@U(XsYr-}&UT>bczBQ7z=GO3;GrLmf?~f4W5K9wTO119s+k-poDPh(^A9Zu|TG(DrsU9AT_hNHqJo@_m@EcRK1Wkt-FHql#'
    'MQ1Zb#)N?{q@JCRjt|{WgE~9KE<fjC>Pv3b%r}WW?~DK(@m=SRYWfeubq8t`#}Dsf^#O9fvTs)A)+z;xE7ng~$sa%cL7#sBnZTyeCpr3>`1(^zkBSW?C0IBP'
    '4A+2R9LK(?B>`<7CF7kVR7#gQKXf4K#fn?_DtW?g;R)Y75+D{R$48r!0H-0_Q`8ob)u+&%mj+$D(VutLX!1y>wav7(l4AW*3tHAp9?V4&4i9isnJ%V-$c+P9'
    'WV*#K`K;n<Smpx_`J>oLcpp9x=F<U;LFmpWqu{mCT=S$M&YL%=G~0sC5g&SEGWiipUtG7!o<J(U`6>Nc2b&LV2!8S}*2NZ<n_(R{_!+3{mBis~kt~QS^r<V;'
    'k+11j00&8xHVs8XsszvHQDJf6(R(-~C?Dce?zdQoKB8w%9T$|b&yW4YLwc5*6uicT3!TY6Ys|Zja)@l$9Wp&p02K3ek`q_E%$Jre%_Go{WJExM^5{a0?~(qJ'
    'l1I#(a>qFr8bpq`e{w_oE;__)6(HKKOFae_A)Dc@e(UjRhC;tr&0V3n3kC2_7^iYHaQIwT^%KuPXd#(xx>RUeJDcjf{?D8?h^=z|%G4xg2Nt?s<aiJun|!ey'
    'Q`igw_D=NG;I{n*u^Z?8W4?p_2qy=jtQ+P8NAJEyHK3_avPpg{ONoR@<gkVYuDY~@PA#0n2MFkyUl*J7s#4cH9P7b^&D|5uC(q7#FMph)+4mciAvT_oepJg7'
    'QNM~$*$(ezXQvv)!@aQc1=YkH?c<+K_}v#_%ENEYhk+;XPpv7wvLDw+y)Q4q6fkFb=%bBSdyl5#iq%;cwDPNkVKiD!%J#+%sdXIaJ|dM~x>T=8gCvB$CJcXk'
    'YwFAu2sD}MO$&5F?>6b<s|bGps)ONo!x!2hMtV|uEbphnQUqMA2S}EO<y0`!mR4HksIEZk*36`yN+4qnNmvk46ClLu<iiS7(w0Y$IwR86*2P1UKn7v^C!Nni'
    'qkTfJy+dVE`BZBX((>z}#gyb*@`YQM1{IRGcnZMWUCIxV-qW$;g=9pwVrt#Y>xO<=<R+1;NiNi3Ubl@QxF^j!#<4`R&Mk^}62SR=ap6w(TnkXql@cxh>D0oE'
    '`uPlPvg>OOBTZhhPBxPtGSEj~NN{>uf9nNrtJ`3K0u{LBO+;$t!}vnU5yl@|=S4pG)L|@_QUiJO5^?}wYvNY-P#7?{wCA^JbOSLs7obN%%=I-p>4~3tZi=7G'
    'Zz?eZJuC47_!9o;y11AUa$<{=4}=O<?omBCXdD^(`8}fh&@U_1IOWEosyI~lcU|2;6x(pmW|23$9bm^udHr*T@3_Z0HPSOXWnf#7kg|1CfDLdJbO@(X4<rMg'
    'y0v7E9DWyT(shz~b45UdwlhGw0PffFdYe7eP+4$s{6x>i(j9#r{P~C`SZtjuIpaC(A<QB?&oA^8g@?G_Ha=9nwyYL!L&P7E=>W-@v53*);clmHObV+|(bjhO'
    '+;pmo$t<IEq(}9?|I$Jon4|%A)z=0vdwsadvA|DpQcOQzF*6m<_TVaU>y4$&8Z~#dksb_5D0dhtve^we3(Kru#9)Y^pl7b5>j^j0-(ItlFVIeIxhX{8(J%<R'
    'BYRWJ^-V|E4!4O9k)O#@d5EQXPZj!XH`|qhqB7zL$8suxmB7_)4Y0@EXd`m;Ru<91Sq>D!ur5JVfd9!r#IBcXO~z%R#!&czhs8l+ITH(@H%QCn-ZbYVSfgtZ'
    'n{UYNlW#DQo}6C6nK1X)V7sSD1d~#vO>-}lMK!7Av38;@V6cvnbN8TGEo8PkRHzMD@VtB1wvJnED)ZpLARA20eDgIHOur76>i*LyOIm6srvmIMAFfPzEhft$'
    '6hfh99`F2kbqH1nE$x-O;CDbdw)M{#@!HEFL7fsK^vRKxu5ah%ee>Fx3o^3q?09%qw-lAkg{jr|NrKZD`XX<{ZCLcuMiTxnW<{*eE{We4Y=-G|Qzs>z@A0dZ'
    'hj2KO9hN6R`>?N=*HriRdk~;TJmpFAeb3G~!v3|mf?+l#gE?ar1`Wb+hsvq}ZIn-4sws4w&#YFzlc|y?G>L{#P_F*nY$sw)Ed+4^f+;al?pKW>&d1oyAeRux'
    'vab#RB1U%@Jb(_AVl^uKDCq?75u6bBocxI=$bG8U7y8P&K~66NE@!O89WtpZrLh+RYYe*0%zF$D0yLM*d_@qpALvL&5s&1F(wqc9GLJuv`UY#Q@&L+m_p+Za'
    'Cs4S!7|kj!3t3T+hef$Iish=rDlzCy8@h51gACAt+|Zv2QUiQIc5}4%?&_n0t+S^)x}H-B!zF|FMaV^rGDouuGAFrJA#WqKU>r?OypE@XMt*ZWh6TPdRYR~d'
    '?C1F}+z_xdkiF&X5}p0^clz4rleIue(7YQI<H(hYn;orRqK`UskwXB~^!Y*5_<I7_rqlLE@cVje5NwA}TJ>Z74+>SjK`{=zh$woEz=^dd+_Xr&L}|zCoCI8|'
    'ma^N=3W{|<LdrZ#8rM<0j6B}@(vGCBplTCL=|{$528C8PVrJ`L;wrqRT_vN-VaJOW%lkceBy3IDM_HSz;{BWG(BF{otKyj>=)5(0?5X3xf-gt8R=y#z^y?>U'
    'Hd;)tT^Li;R5?iy75THNEI-X*--s=r3a|>eBPg&Dx-mhXLBnM%AW0&}|6zM_6h6}*+4%KC%M{_^dO`l2?aJ$6CDm!+s(rvs3EX~I3JM!Yp6dO$iAGth5+6i>'
    '7q)qw6%qBWImqO8p%UpBQtwNc{6gCpfpuPRC(=scciUjSOp)mP7zLRb6tjNi2J`Qkl)C<7W(u~>2(W#|^#;LX6)hDhA;W&TA>u4bo_f&JCtCyUMvn!?5q39P'
    'A>vufFyz6upX+p${73fQVsNqLePiFTMth_QL@W%t&w%R?0H%ZpwX1?fr?&$%$92FV@-<WNUtZGyUi<bXk7YNq`+m=g%*b_b5`&0dT>UIGn=&~|pLX#WG9xhr'
    'G<J#el0dgwi<R%8JZ}#m9E0M20Ip8bg0UzR?W6Jz1zTk17$W>6n(TJ6s<;m5aMWy`W=HPX&uVEyAfSpfv>~|RJlyUUoQ;1Iv^b8E3xTeH)gGJGDCU~<YiBpj'
    ')!Hsn3-~k^Aji{{z-M`p-&ffbqwCc-j-Lwhx3F_Y+-o81r57RWj_$DlA5Ml6P<xSygvjxV7!hDFPBSHNK}T|XI-BIj)nJapuTr7?F+ACUAu8w49h}v%rDTy#'
    'B~A#SSH$}ig(7k1^41X2TyH;_XpUTv4L$~#%C>|;ad+6}3H7$T7a^n$fu(uNG-Pt>Y(l_s)Y@}DH)5Ct&dh$6TF}PM@K$CakJLK0>BP-}XQl;puJEVm;b(Nk'
    'KLFbZwBzz`s_QaV+zb*(i^-*Uvl$i#^iaa@i~7e4i}78FO#SX$jgbcN8OdRjq79=bB#<)B$Q3tX@=<!B$xs3w`eWgs&Vmbiwbiu>=#S;KdBK6&VLF`~XVsg2'
    'DP)O{`&%ARJXv_;&SU?#*ZVDRi;BcDLp$TKM>O-#+dGRlOcf$70-isEt71Wf`%rNkp~hv;D<ch9y5gP^!F0u?YHQ`x+O;|USh5*;XX9(1;~{wSwi_hRW@l~C'
    'w9qAN359HP(Xcr<%;&;F^mnCK;Np!i*Y^*sKZkkDeW`cfId0z^kYP+4_w?}>-BK+E95=jl3olqk*HkjpUwZYmfa_-Zszw#UTtwVUIUHL`Y<{MEAN5-M`&a4y'
    '2ToInVyTixFK2&EvmL@iC-a*=n2t5f@3lU=_dTG9aXsx`t9WZM(++w@T`6^W0H41RplyLn=(>^Mr7J=p*~`~exuBDS2o;4Kv))Q18+(s^i6F%d;mq(|!I%Je'
    'Y9`d@SQY(`gWxF@%$V3D!!3j$ZUT>#>C#h<(CY^(Bcb{x$0YBNR{3udfK-#z5!x(`8Q2xMadBC;<BhucwPYvm7h4=Hpk~%~g&=iQ8-)05WA{&TYh7n$xpB$-'
    'K+<*$MRl|B>NctwYeXM+I*ibF{y6+)McAlE3MP2M4-SIi=9pX|xxh95<es1t&6l2(Hht6hrE`=hx9#j&Zs{SNuW3tTStf+vt<gKoqK4`F$6}Nk35mz$9$lpw'
    'kdH$#xRHXrE%7v|LM#<5$v^$g{+PSd1ej<OW!Zad)V-UIpYD4_bdhgH@T)SWBKF8u^D`6FyvR0;W43Fi-%WL%S@pc84HkDn&S-7`4>*gf<}lF3=StAdOUN%N'
    'UmEn}{X*ns0Nvx911(*-L`G})uKnq^db<pFE19EVX@%kXSMMleZ<=wG+j3q`2Typ0#t?n07fhx^>u?CLGi3bCvwDksup!|8_&9&m+%F6|xE{=U_6RKe;TgG8'
    'D@`|e3#s8BN*QDLu^klIcs86OpbxiQ9+kX*`*ryCA>IaBKP=F@Z{i5j%h(^FTJ%5ZL$t?rr7ncRJ<Z0O_7{dqv-#I(0xMn~YU4qjdz`RYuYHcA1W1(HY&n5I'
    'lQ~7RRF_Oft32%~UX@9Zis9AdD8rwDi>?*q8HFD&vlVaB)W{<fXoPfe=f>lx|E8+zbcz!gy;kI2JTVh^!$Ja5`*oWz(d9c`bus$Z=dMA(QE{OuixJH9%u0*1'
    '0Fpn)ehPEknHAr`;rx+^&{L^yj%3_|E8*oU;Lo)4#IDyu+Rg&OPx)jm?@W)r!5DAbEAe~P7coeA0i6hEn&lx=Ul6pQe!ugfwsrda%K(sQMKY?5q<U~Yc@sOd'
    '&&{kefHfr)DKAHkLmkLyep&Y4uMvb=PMnPep8KPDdxoN;hOuCOhMU+Ud`#mELsW^-wSS2ze(?s1Em>OqUr*pBlk7tIY&1uzzw}xOz<OUTQmszx7iaJP8Vvtp'
    'uS5<brlsqjjq82sS;F`}Pp;kbUc$beqM-97;BNh(p>E6T48{3IqemU?&Q3%QL{dji9hG415R>dErO;__wYKdqGmX2MewL0~RvKqLW9xN+KwDz8wt9Z9zSR|G'
    'sAlH7eVg%<BId4Kd1<?(0+MQHzE3<7sYRT>lga)UNs;E>ktHrV|Bd+&mHL*60Ubf?8N@Vfo-0|~>2ZE+*jyIf#{k6rv%Xdcaniv&FB5UB@h>NT97_8dK;tBH'
    'hrrKFV6y5SgZ=%pQZ~R5Vl@1kswjp_g0nr_3t&Y3iO17L&Qt3(4yFSxaj-@mbw9v~O1}0HDLKY>``0Qkg>p;C$7Cg=%T?qO3}0p%^VO!1q_wWMR$DK}Zs2VU'
    'SWMzfnp0m&>Z}g!`ui7cH_pTqd)_2HIddL!M7*tF)=1L@sRXYg0L*TZ=APQu-FT>$R#DxJ6vmU9r6V^g8)f2qkyRf2dJXU)4z^PW?U#D(ebp`4d-lG1I<U3l'
    'sM?7+_UYrWXEdh9sJRZ?@Q~h+!fZr73Eim`NsM<f5FpRxt1ML@K&X^7%gw~Ra__NuH5$!oAcE(Ddsjpg1Ze|A662k7F(?gFv%GL^qp^mvDUq6TI?PmZ#x{*-'
    '@z#fPz0MD@##*z4pv^Oq)_nXj^`JO!wS(wB4ORk>y<f&CWz2I&DfS|as`A+5z!{Gghz>>~JG7i{fER&pOWBUjH;U&GVMn}^dk^cQt59s#`?U%4b`;6wty|5L'
    'J$|^0U^T4GKwg#V4L8XP?jwgC5`K+g!0z%dZ<7Z)c#9x4a@1Vi-!h?KO-i1$-4kD^&5}o6io4a95W;?NI^iglu#q4NOjP>Dq-%gJZTcu86UJ9SHjITKHpgTe'
    'xeHXW4K0E4T7Im{-*phnTzjxv4p<8Nnd*vZppOn=eiWdusz%Nd>*-Py!$BL|=OY2I*6#FlyIcK!q>N;ZDTR<%626Z!3*}vHdmvT&H#>(;a>Wy+v=UeM2ueLP'
    '_J>@Fu{4fh6LPIOh)Fw?k6E~tx7_Sq-I~flbvA|9c|l`Jq952gkEd_y7lUf?L>qn0u(NbH%nLU(P5M23XGopw|A#hwddkv-oq@GWe;CpBb!hQw#^8R`siSmz'
    'LgAj2P`DPeJ&tB($ju-8%+)p-RaT<#0vrvajf|0b>c3V>lv)&1gjBEky?lc<$s?8DpmW(?u=DK+%BN5_?05@hu2<Aggce<Lg1~?EuhIRsD$<Cu$s1;;?2Z}U'
    'TH*jrSU9dFql-e_2<JbRT}4ERFV_rSdPBs>r>SkL)pc|c(_)szSc@aZ&HEp9@f}{HnNUQX;$<l#<;X18(qjfciCi`RdCxET`hG#fy0g3kd+3s{TKYL42G-ay'
    '@46<1pJt~y$A~zQB;`)LInpCurv6NjMIfglwKnsuth4`<Xmr6Dz?1ZU82#*$zU~oTJdN}Mv3kXT;nGK#<|=jZ^ncl)$?ACZR@=)(>%w7D3QIU=8$T;muV4B7'
    'qF}u~YT}7E_ZDSU&$1uzbl=L@A)i{8n)sr;s&ITq&2le-OBpgm!n<?21hq%g>^{owfRx(^<kaZVj?_}mCoPb~6(SoTo*M1Wd<If4?<rhy&ujyqJ1RB_vc|5_'
    '>un=~bnlJU(ZYM_<g~{$XD2>B{Vhw3-<Ra=l8mR4oVjn$C>9j_m5DScF?d<L(0gpn4d9B%#NVhe1*_1Hi1bz5Wsm&WCy&_|=cm-GUPFkiJ~mVYqa9-mFIhcJ'
    'yLb3mj8!@IP1UGOgg((`9nEjsrGTLP=V+OQM9z#?^9+q!8!j`}%?B_%nB7`{wn$6tGH$D{iSeOD$dKsi_`W+=Z_<abs1~aF`1;#MZN!>QG_4~$OqJu*F%)m&'
    'ho!e~%V+8NE1MqDe3y0IeMLmW%!B$l1kzi9_iWA53r>86^V<&@s6k?nJ%nT_0E%Y^zo!Dy@Y#nS)dcwy8hB1L6tsPCbthh?Ws!@lXaclMf{jH%6*Kk$%K9r9'
    '`k}PaPuLr;q)b%-1Xg*pbDC!7PSp8<tNY@L`W*d56riYjk~y~jX?kswg-KNpd5{tq+5sNcDOQVA6o3g4X69Eb^@o;+6_L8K2n><U=FDSJ1{og(YO2ERo0A(h'
    'U{jZUTaZ37utf$&7C#Fs(3`?S*uvm}=21?$TtJAIbbzn;mhtC|9@B+W&o5C0Kkon0M#+I{<qL<!TU|RpO|F-h+g$*x>#_Js`nQLmf0C;jdE3Q_H*$t{&Ck5F'
    'DdyY9Hhx5R1&X;%D;`)Krwm3BK$lgHS`OE3vROX$q5QMW!1xKLRhg=anx5Ru|3T3uo<b<FOQYWpU&s76`hN#At$nL@yPhc6tZ}p_$FN$gke4uO)Z3gfU}_8f'
    'e~;EVEa*29=oLOSf<$lPrF%b!3$>f@ffdwc_3+CpOYPpdaYN=hlO)^>Nq|#v339zYZ-e27UaTpkn*>A&f9-%+#gxmuZw6v5(b{bJT=~tB<%fiA0O9Z9T{8L%'
    'ij0uJi!V8mDpJ{TS&Zz{dzqg@!p<<=g*zQnIssB&piz8*THQd;ZrrI#=RdomO*{VK<JxBJOO{?66K^W}H>AbKWq9pyLy`rCKkjz_X<39)#C}}P{2nT{B>TEb'
    'R03Xmxqt=(H`<1gEiITZZ*)Xu{vThqvyJ?>v}FNJxIRNRK%|ajUGPwjk*WUj;OsLQ?F~vA<)n(7d2FMo$_Jf2w9+habgH3Vpqs)hiwJX`7T@}IlRPW_vqLdx'
    '^~gC906pWm{lh1|fN;Qt&5Xjo>r+S8uYt|YMhiX28H7fAZC`6Zd1(;cE_!C7H8tg>@2~c0W8)+{R6mA$-=EpE#)#{%?b!B47Y7e#@Ymlc45Sp;im@RI`{Phd'
    'b@kz*AKI(1i!ynIkBQ!}V9Ga3PZIjJl$hH`YhW>4w>J)T;;J=Kce!pDgU&hK{w+GcHUY6rF^d^L_rPaJD@x6Fpori>N3kb`sC!?=zgli$@Lqg%YA2eo_zXo?'
    ')O(O34+R*8`7mOoNY3+Z0h)Wc(qR5|uliunbbl#*&g9uabg3x7jc(XY@e#oJ7GUk}cCjOLA23)2r0?ul$p|{1Tu{N1q9-Bq?}M@1$~M(6bd%jCC9&<-8khVA'
    'BFZCYc}^HZ6D?xs;*=91Fxf_eph+#db1>+y{J_QlnB<NB()8v9S51ZpH|prhtLV5@<FP6Qmapfi$bG}>#|1L4$T1IiZq((A&SR9Xykxv*<LfYx!H!SjPm%(U'
    'GQ*ynQ971|O9{Qkm4#3K^prp7lEZx>a4Z0&Sa{_gcGdy|l7Xz#^PP+_fYRKAb`>?#QWp}P!p7htC~p<r`p5T6>X8|8o?Wb$dkj7`2X*_#7D#r>siMfC=N-ND'
    '_nTT?CU-Hzyc&qVCq190WKa_=!EJ!7v&CHSRKv1NU2C#czmJ%p=DvaoHtf7v$G^@C(2|LwPBS7`YJ!$DX@?LL*5b2b)eWzT??w|Km+fFFNnt<s)O_55Z6>Ww'
    'cDs)!0N8%&xY^Qoztdg^#n+&-5)Zrbrf(kg-o<@S1*$q(z^iG@j{<xrG0gQp!rXM%KAQ&LP53i{N!0t&{&dtRJ+X;f6^t^}Xd&agrMjAVpo)oHTRLam>vSAE'
    '{*AUbnnyuNg1AUsKN8^~t=U|>kt)}KT`hX=;<LX4lbBLfbe`D`s6j}o>C1a!>4Y3}$w8Wh@=BzKraQmpM`Fjmy%L~Y9h&T!iJkl7{Ka02qTcu+_&A^3=@wht'
    'h5ibB%|9(3`)DD@bUH=R*lclbBlX*M#NWeMHOFT^x-Q?m#ZHZ9VwKQyInp72(rkNU8)~)aaPV8d_Q`=H)!zRQ<qN^6pk`QRW3uu{YYBpHeG&M<&?kSVggnh+'
    '-6|fB0>CLd)mXoxInMk5A+0tgZeVLJ={D`3v&oU$tpOk~++|W*vR?RGoVDhp(qrSPKCp-s3QfRAd2Vo~ye7~QJ}|G&UPs@tR@}9#HGUm3L2mbNQc~_1nLnhN'
    ';)bf*C!qU06saN3I!xw4*7?)WlS^jGH^@brIT0fE94!G0e-bfKZ-mnw=l`ykIzZbJkv!xg?`2~LoIjSVk;C|4ncSs2NX|Ok&$pg4x&!m#9(IRVySjy<O{?*w'
    '51v&3u~Bm14-v4qEokYdcBP&wGA9|l80_6(5~vgl2R3Y+U9gPH28|POvmsp9YvHTrqcXB&B9<6w4M<&DO4F|q#;WjPH`l(6P_D%+@EPgm8DCuRRTCZueCy$S'
    'x4>+kdjm5$Zr@ZFGO**6ofya`vxptfffWZ9ZAtcuR-lv{+0t~CmNSX%n}~gFGbN||G!ULGi2{SlFYS`;jG6ODw3;cW2YjovIRD0maCc?y6377!tD>OqEZmkj'
    'Zvt%FguXJEHe~ob<UqkxJJNN!FZnvwvoeo!^@FjSo>VQi{2z=)Kv^XW`ZC@`{^7F-P8h6ZQeC+C<JKcz5X6XyMxKf>19<Hmrvf$GuOp|Q{b7`wyez^qYKu4E'
    'Cq^$Rg#+sz$E-XZoZH-qB0=vnaQ@&@(32-nsGoWI+%FF#4ZGQJ)fa|F^3E+cubJA8beItmF<OB`dV%UnxqgcxZ#$Ckru%&})~AipaXo(8;6!-ehz6K~VHcc|'
    '>-6bU9hgqO2|Haz5GW{<ZRwAO-ga&=92v#~+EzCV14tN`0H!TSXkDQjbPB!L;twhUZ?&9jQ(FY?D(ujKW2LE-!k=m)5F<la_yOzp1IxAhg3>^zHo?TR03@$5'
    'Jv>N>L>ekkd9D!Z@9C#qq`iLE6w-de&;Ao*Ov}5n;}ew2AC5a}u=~{%DP+KL%D8AxgL3Dg8~9?{bIz_0cF)0xBpwT#!GPK+w->(l!m*sU4mHPK2aLRuoSrKS'
    'U1f2~1rMCiC2@^rh%aCTl&|?FsPJhfFkWDd>xPMqoa2nzaAp%K!W3k$l{BM|Ww)l$Stn8QC&(6x65OV*V$o+?Ie?XE-`~IPs6%=P>WzZzQA`)fo)CA5Rw2Bt'
    'd=33zpg3trtTE79C6B^5Q<kmv+i1sd+&84w)2{YC7C&7p9L)(3Ex@1Co|QB>k`#cKFH_5rpYTR4T$X2iR6$a~U`Pu06uLthK(J=T1r|Zg1$dR)0RSC=VqFA`'
    '82e~oEmC{<2@{K6RF*LX%6r&~ny3@W+BQ=^(ZVaLUs9=6)%~SmEXKj`%lo`osPFL&WH{A;TRZ=#-5S@n*cy&CBu3rb9TD=_f!zCSM)@h}g#1d$Oa*F&i2O}g'
    'xwmrHlYz_ZWks(CIh53oF9ri@ho*y3iV}kQcNe8EBb_BCud+J3Xki`CsShh!uvGOKA1|z8!~FR=!oXFufU?`n(cw^`r2Dkt@YIHbx7iZu8hql|G=O8e;Z_Ob'
    '%r!l{sGIe((=IvRyU=GdCwDGf16LGibUr<?D)M|josf%t`2vu97WIFl{PyIBLhP*T!c7+UM$>?B4~^(NWOK!iHtsU3=3`!Jn;uJvp44T%3ZqxaVO2&AH&m^w'
    'Uy=&onHQcffZuaG9?36yXPT+Tmbn<giSwvTUwFA~3#0yq5<nxW$=Grr(*RNUXHv0^yZ{;&5P_$p{7i5MS+GSBORw)m#M{w={{?eyKVwykCj()vNm9|>?B2H7'
    'b$X7QYXPXN0ni#p8_%X@V?&d<{6JBp2Ek#}R_QqAH6Kl4bJ|uiN9)b9zD$$3tqR{FRbVv)#C|9BbneCQCiMYWr}Jb!|JYghpVc~_L9)5|%YrtEjAa$ISUgBS'
    'cHpcUuq4_qkG%RQWA-0J!<zkdBS25cWz)Oh3-Ik!sJ-{c6gVm>Y$4pmZo5zap4<pg-qKV8Jx~)4&V+CID~!S0bb>Fn_gH4LI@_2OmuWFX2{&G=veMZAQ-dIQ'
    'KiktV1F%MHJJfCt4~&gGk?qD_ahf_;n-4UQA377ycDSzd1p@KkQf#IadA8!n#mSElpu6XEbosUwL8XFbyKREE+dxf-X%vITx@=TgT-s;^{7wB;&<Dn80N&^+'
    '5u)E0VsBJ>GxI(bL<!3B+0XM1Ib%Yci2wV7DihN?6~z037h5F^*u>04{=$k!XcGvfQq9qp^8GbT!Mb#ng|Ickpbm>c+OB>SVrB!qbQB-G)k92QL!{?qpHsQW'
    'qnf?BdXO}=Of%k(V7p-l$D1*jwrmgCVf-*599HvGnl0aNuXde_^5Vj<v<CXWN{*I4KWTNjl+9gX?v|@7HCtoq%mQ@KnrP9W!`G-Ff2tuARp79oC4Du3sMcSe'
    '>!?~Ect(|rQejTkyIM7hHQLlZ1rKWEggc@SAR=vt>Pvy$6~|#z+Dj;2tjpZWL(TO0Ey!ERGF#jq($Dk#zpsN|ajuB)m#`gs&^puS=%}YCZz&!J>_2T5dceK5'
    'FkPYUw)BuW?q+1*#Nl;Q?YN|QM9tARpjYs7JWMlbD3FmAK>5fMT^CbArFtg8otxD9N2(V-H}oL!?_LUPuI*!h`B*(=D=TFfWv&J-mj_G^+GP-fQLjnbeZ_z^'
    '!^FTr$34{fijsHBR&U}qMF(o3`sPOiMc%U%hh5A4E+3$nmB{G7$q()7L;UnZ8m)4by8XJ!KECk@mJ?F2Gh6<%14}Cl5`B#}#Roi6R31|etsc_VM!<^XP^crZ'
    'f9sc-Ig*yz6J!uj6qFwff%u3}#R&xagzyeY1*2UE0agiRpsD@0qGGFGw{~@W{z2rrTBEn+jd_v=P19eja|#w=`B^hdW8z3W7V^O%T%0gUKrFQ?R+>TG)}X99'
    'F+7fd`n!HjyA|EzVIOj_Uy`q&a6eB)wuI=V0CmAHz{zO>WLSxNY)_A`Y)@qS+&P8rNKS+b0NG0uQc(NM8zXJJso|r3Z>;s3%5MfcGcBSyy@8&rtZDqp^-*dW'
    ';H!n{v;_Fkk&@!k4*K)LI9b!Hdr`Zm*#P?5-&?4Qr>4ts8~orG$Z6_dWIVy%*`aWeu1mrPe23>#vx@OM7w9M$)9`@pL0Z}O&Q(rm7+Pi~`-L(m=RIO>JJ=`Z'
    'c%ms?ZUz=z%rp=QAv*)S@HJh0^WOeqREMP&;%?=Q#y$XVlL@w$JoF(AredYpRI;~k$58DL=ZCKx&uPdl2+H|&dU3K&fp)dMV6M9YO~RxtdZ0cL=QU~Tw~4Fr'
    'OOAgB$<xG=5K?ql;EpB>5V}$E=bUzk#yycfE-`$E#hzq=_^MOJ5(c31kDcIOn?&*)6#N9k5W6oh+S#CPXfWX0Fuo>j$@z~!_ZhjGwi7E*-Z?pdRBgk|!PNJm'
    'UhsRepOpw3kCE@muhca+6N?h`q?<9b7?)b{5Qo70TZ_W0>+h7TlH8QcC1VSaVaNedL0#_1f@6(=l$FG9^NuTv0vCI4qD_aD@gNoVuCn#Dry$ncGPj~$G?w<4'
    'P_e26Oa|@>v3Bu?ZJ<@G7|vdDF081jiS?!7?MYQuA5-mj16ULCDv~^m;)4i$|0jrlWG3CZOnC`$`Ss=cLHd(qB>YjKHrf98ht(BjA|BkUQ!e#=^bmlVqftid'
    '_$uEtemV|sktUW?$f%iMK3)7DGw=4%%RQM4ZAg!{9~LfrU&{={Ob)e6ZryEM@A;$C%X;Ceu~a>6;$<-e#3#nd)y!a~qr3kl4+}vw4~vmZ%`~V@re#Jt^pm~*'
    'V6e);GTU_l5R9&+@6s(fzoUZ!Dt=hf5D44g0K0ARoxxbusyjVP0)HiLwBkO;E2Uy6<rEWCyZg`dAq0TZm*M4aXDURj{UBFmJ^I_jPvXvRxwx$|PeN7iazcHL'
    'Jl$E+xDL)BM>%8FZJ)K^2++-$c|cc$dqJfarJI-=;6dl*{38rhrWsB?(OnB7Eaq90pr@RiumP9>0)Nj#y3|M&yK-eJ*FC3$*;L)hft1@5HVr@>ep}4h`tEkL'
    'lf8x47W^5B6Lmv67GrvKX(QSb&77Z>Sbd(uu>OB#C=|1#=BR1OqDAT5#nwQW+NCHzG>&PYW?k|5uII>aNiO~1F2JHCtnbeqeP^`CsFj!ftMFX6_rB7#qd#x)'
    '^pH_bY<1T)9_E5tgAW3sc6(`Sc0p@4X1nc=l6I$2w}9R!(ft?z00000Y8KzH4{boW00HH%7T?xGR$jZjvBYQl0ssI200dcD'
)
