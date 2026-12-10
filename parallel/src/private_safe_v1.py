"""Private-safe CASMI 2026 inference helpers (Option 1 upgrade beyond 0.531).

Pure-Python / CPU+GPU-safe library embedded into /kaggle/working/private_safe_v1.py
via %%writefile in casmi26_private_safe_v1.ipynb. Designed to:
  1. Fix 5.93% tautomer-canonical InChIKey-14 lookup mismatches against priors/pools.
  2. Replace plain pubchem pop prior with enriched MeSH/pathway/LOTUS/NPAtlas priors
     plus sugar/acyl neutral-loss consistency via pool_units.parquet.
  3. Score candidates & bounded SuperPool outsiders with 5-fold fold-safe FPNet
     inside an isolated GPU subprocess so CUDA memory is 100% freed afterward.
  4. Fix ExtLib Source A (mono_mass fallback) & Source B (true MassBank adducts).
  5. Preserve AN2 + 6P ordering on ranks 2-25 during STRAT weak-group protection.
  6. Uncap cross-model neural rank-1 swaps (arms 'a' and 'b') with confirmatory
     v80 + 5-fold FPNet margin gating.
"""
from __future__ import annotations

import glob
import json
import math
import os
import subprocess
import sys
import time
from collections import OrderedDict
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

_C2_BAD_SMILES: frozenset = frozenset({"", "C", "CC", "CCC"})
_C2_NEURAL_KEYS: Tuple[str, ...] = ("_v10_out", "_v9_out", "_cp_out", "_v11_out")
_C2_LAMS_6: Tuple[float, ...] = (0.25, 0.25, 0.22, 0.10, 0.10, 0.08)
_C2_LAMS_5: Tuple[float, ...] = (0.34, 0.26, 0.14, 0.14, 0.12)

_TAUT_ENUM: Any = None
_RAW_K14_CACHE: Optional["BoundedLRUCache"] = None
_CANON_K14_CACHE: Optional["BoundedLRUCache"] = None
_FORMULA_CACHE: Optional["BoundedLRUCache"] = None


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


def _ensure_caches() -> Tuple[BoundedLRUCache, BoundedLRUCache, BoundedLRUCache]:
    global _RAW_K14_CACHE, _CANON_K14_CACHE, _FORMULA_CACHE
    if _RAW_K14_CACHE is None:
        _RAW_K14_CACHE = BoundedLRUCache(200_000)
    if _CANON_K14_CACHE is None:
        _CANON_K14_CACHE = BoundedLRUCache(200_000)
    if _FORMULA_CACHE is None:
        _FORMULA_CACHE = BoundedLRUCache(200_000)
    return _RAW_K14_CACHE, _CANON_K14_CACHE, _FORMULA_CACHE


def raw_k14(smiles: Any) -> Optional[str]:
    """Compute fast non-tautomer InChIKey-14 (LRU-cached)."""
    if not _ensure_rdkit() or not isinstance(smiles, str) or not smiles.strip():
        return None
    raw_cache, _, _ = _ensure_caches()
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
    _, canon_cache, _ = _ensure_caches()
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
    _, _, f_cache = _ensure_caches()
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
    ck = canon_fn(smiles)
    if ck:
        keys_to_try.append(ck)
    rk = raw_fn(smiles)
    if rk and rk != ck:
        keys_to_try.append(rk)
    if precomputed_key and precomputed_key not in keys_to_try:
        keys_to_try.append(precomputed_key)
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
    """Load documentation, spectral, MeSH, pathway, and dual-key NP priors."""
    pop_map: Dict[str, float] = {}
    spec_map: Dict[str, float] = {}
    np_map: Dict[str, int] = {}
    mesh_map: Dict[str, float] = {}
    pathway_map: Dict[str, float] = {}
    alias_map: Dict[str, str] = {}

    pop_path = locate_first(input_root, "pool_popularity.csv")
    if pop_path is not None and pop_path.is_file():
        desired = [
            "inchikey14", "pop", "src_spectral_library",
            "np_coconut", "np_lotus", "np_npatlas",
            "log1p_mesh", "log1p_pubmed",
            "src_natural_product", "src_metabolite_pathway", "src_chemical_vendor",
        ]
        avail = pd.read_csv(pop_path, nrows=0).columns.tolist()
        usecols = [c for c in desired if c in avail]
        if "inchikey14" in usecols:
            df = pd.read_csv(pop_path, usecols=usecols)
            df = df.dropna(subset=["inchikey14"]).drop_duplicates("inchikey14")
            iks = df["inchikey14"].astype(str).str[:14]
            if "pop" in df.columns:
                pop_map = dict(zip(iks, pd.to_numeric(df["pop"], errors="coerce").fillna(0.0).astype(float)))
            if "src_spectral_library" in df.columns:
                spec_map = dict(zip(iks, pd.to_numeric(df["src_spectral_library"], errors="coerce").fillna(0.0).astype(float)))
            if "log1p_mesh" in df.columns:
                mesh_map = dict(zip(iks, pd.to_numeric(df["log1p_mesh"], errors="coerce").fillna(0.0).astype(float)))
            if "src_metabolite_pathway" in df.columns:
                pathway_map = dict(zip(iks, pd.to_numeric(df["src_metabolite_pathway"], errors="coerce").fillna(0.0).astype(float)))
            np_cols = [c for c in ("np_coconut", "np_lotus", "np_npatlas", "src_natural_product") if c in df.columns]
            if np_cols:
                flag = df[np_cols[0]].astype(bool)
                for c in np_cols[1:]:
                    flag = flag | df[c].astype(bool)
                np_map = dict(zip(iks, flag.astype(int)))

    np_path = locate_first(input_root, "natural_products.parquet")
    if np_path is not None and np_path.is_file():
        import pyarrow.parquet as pq
        cols = pq.read_schema(np_path).names
        read_cols = [c for c in ("ik14", "scorer_key") if c in cols]
        if read_cols:
            ndf = pd.read_parquet(np_path, columns=read_cols)
            for c in read_cols:
                for val in ndf[c].dropna().astype(str):
                    if len(val) >= 14:
                        np_map[val[:14]] = 1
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
        except Exception:
            pass

    return {
        "pop": pop_map,
        "spec": spec_map,
        "np": np_map,
        "mesh": mesh_map,
        "pathway": pathway_map,
        "alias": alias_map,
    }


def score_enriched_prior(
    priors: Dict[str, Any],
    smiles: str,
    lib_hit: bool = False,
    pop_w: float = 0.08,
    spec_w: float = 0.08,
    np_w: float = 0.08,
    mesh_w: float = 0.05,
    pathway_w: float = 0.04,
    precomputed_key: Optional[str] = None,
) -> float:
    """Compute weighted documentation + MeSH + pathway + NP + spectral prior for a SMILES."""
    alias_map = priors.get("alias")
    p_val = float(dual_lookup(priors.get("pop", {}), smiles, precomputed_key, alias_map, default=0.0))
    s_val = float(dual_lookup(priors.get("spec", {}), smiles, precomputed_key, alias_map, default=0.0))
    n_val = float(dual_lookup(priors.get("np", {}), smiles, precomputed_key, alias_map, default=0.0))
    m_val = float(dual_lookup(priors.get("mesh", {}), smiles, precomputed_key, alias_map, default=0.0))
    pw_val = float(dual_lookup(priors.get("pathway", {}), smiles, precomputed_key, alias_map, default=0.0))
    return (
        pop_w * (p_val / 20.0)
        + (spec_w if lib_hit else 0.0) * s_val
        + np_w * n_val
        + mesh_w * (m_val / 5.0)
        + pathway_w * pw_val
    )


def preindex_pool_units(
    input_root: Any,
    alias_map: Optional[Dict[str, str]] = None,
) -> Optional[Dict[str, Any]]:
    """Index sugar/acyl unit bitvectors from pool_units.parquet, excluding metadata flags."""
    units_path = locate_first(input_root, "pool_units.parquet", prefer_sub="sugar_and_acyl_units")
    if units_path is None or not units_path.is_file():
        return None
    df = pd.read_parquet(units_path)
    key_col = next((c for c in ("key", "inchikey14", "ik14", "scorer_key") if c in df.columns), None)
    if key_col is None:
        return None
    unit_cols = [c for c in SUGAR_ACYL_LOSSES if c in df.columns]
    if not unit_cols:
        return None
    mat_cols = [pd.to_numeric(df[c], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32) > 0 for c in unit_cols]
    mat = np.column_stack(mat_cols).astype(np.uint8)
    keys = df[key_col].astype(str).str[:14].tolist()
    vectors: Dict[str, np.ndarray] = {}
    for k, row in zip(keys, mat):
        if k and row.any():
            vectors[k] = row
    gly_indices = [i for i, c in enumerate(unit_cols) if c in GLYCOSIDE_UNITS]
    return {
        "unit_cols": unit_cols,
        "col_to_idx": {c: i for i, c in enumerate(unit_cols)},
        "vectors": vectors,
        "gly_indices": gly_indices,
        "alias": alias_map or {},
    }


def _extract_peak_arrays(row: Any) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
    def _field(obj: Any, *names: str) -> Any:
        if isinstance(obj, dict):
            for n in names:
                if n in obj:
                    return obj[n]
            return None
        for n in names:
            if hasattr(obj, n):
                return getattr(obj, n)
        return None

    mzs = _field(row, "ms2_mzs", "mzs")
    ints = _field(row, "ms2_normalized_intensities", "intensities")
    prec_raw = _field(row, "precursor_mz")
    try:
        prec = float(prec_raw)
    except Exception:
        return None, None, float("nan")
    if not np.isfinite(prec) or prec <= 0:
        return None, None, float("nan")
    if not isinstance(mzs, (list, tuple, np.ndarray)) or not isinstance(ints, (list, tuple, np.ndarray)):
        return None, None, prec
    if len(mzs) == 0 or len(mzs) != len(ints):
        return None, None, prec
    m_arr = np.asarray(mzs, dtype=np.float64)
    i_arr = np.asarray(ints, dtype=np.float64)
    ok = np.isfinite(m_arr) & np.isfinite(i_arr) & (i_arr > 0) & (m_arr > 0)
    if not ok.any():
        return None, None, prec
    m_arr, i_arr = m_arr[ok], i_arr[ok]
    max_i = float(np.max(i_arr))
    if max_i <= 0.0:
        return None, None, prec
    return m_arr, i_arr / max_i, prec


def detect_neutral_losses(
    spectra_rows: Any,
    tol_da: float = 0.02,
    min_rel_int: float = 0.02,
) -> Tuple[Dict[str, int], int]:
    """Count spectra per sugar/acyl neutral loss within `tol_da` above `min_rel_int`."""
    counts: Dict[str, int] = {k: 0 for k in SUGAR_ACYL_LOSSES}
    rows_iter: Iterable[Any]
    if isinstance(spectra_rows, pd.DataFrame):
        rows_iter = spectra_rows.itertuples(index=False)
    else:
        rows_iter = spectra_rows
    n_valid = 0
    for row in rows_iter:
        m_arr, rel_arr, prec = _extract_peak_arrays(row)
        if m_arr is None or rel_arr is None:
            continue
        n_valid += 1
        nls = prec - m_arr[rel_arr >= min_rel_int]
        if len(nls) == 0:
            continue
        for name, target_nl in SUGAR_ACYL_LOSSES.items():
            if np.any(np.abs(nls - target_nl) <= tol_da):
                counts[name] += 1
    return counts, n_valid


def score_pool_units(
    units_idx: Optional[Dict[str, Any]],
    detected_losses: Dict[str, int],
    smiles: str,
    match_w: float = 0.06,
    sugar_miss_pen: float = 0.02,
    max_bonus: float = 0.10,
    precomputed_key: Optional[str] = None,
) -> float:
    """Compute capped sugar/acyl neutral-loss bonus minus strong-glycoside miss penalty."""
    if not units_idx or not detected_losses:
        return 0.0
    vectors = units_idx.get("vectors", {})
    col_to_idx = units_idx.get("col_to_idx", {})
    alias_map = units_idx.get("alias")
    vec = dual_lookup(vectors, smiles, precomputed_key, alias_map, default=None)
    bonus = 0.0
    if vec is not None:
        for name, hit_cnt in detected_losses.items():
            if hit_cnt <= 0:
                continue
            ci = col_to_idx.get(name)
            if ci is not None and vec[ci] > 0:
                bonus += float(match_w)
    score = min(float(max_bonus), bonus)
    has_strong_gly_loss = any(detected_losses.get(u, 0) >= 2 for u in GLYCOSIDE_UNITS)
    if has_strong_gly_loss:
        gly_idx = units_idx.get("gly_indices", [])
        if vec is None or (gly_idx and not any(vec[i] > 0 for i in gly_idx)):
            score -= float(sugar_miss_pen)
    return float(score)


def discover_fpnet_5fold(input_root: Any) -> Dict[str, Any]:
    """Locate fold-safe FPNet checkpoints (fpnet_fold0..4.pt), fp_bits.npy, and casmi code dir."""
    root_p = Path(input_root)
    folds: List[Path] = []
    if root_p.exists():
        cand = [
            Path(p) for p in glob.glob(str(root_p / "**" / "fpnet_fold*.pt"), recursive=True)
            if _valid_input_path(p)
        ]
        # Prefer dedicated casmi26-fold-safe-fpnet dataset over bundled copies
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
    """
    Jointly z-normalize raw v80 & FPNet5 scores across combined base + outsider candidates
    per molecule so base and outsider scores live on a single consistent within-molecule scale.
    Falls back to z_v80 alone per candidate when fpnet5_score is NaN/missing.
    """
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
) -> Dict[str, Any]:
    """Score candidate parquet rows using 5-fold FPNet ModelBank and blend with v80_score."""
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
    v80_raw = (
        pd.to_numeric(ev["neural_score"], errors="coerce").to_numpy(dtype=np.float64)
        if "neural_score" in ev.columns else np.zeros(n_rows, dtype=np.float64)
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
    if np.isfinite(fp5_raw).any():
        out["neural_score"] = blended.astype(np.float32)
    out.to_parquet(output_parquet, index=False)
    return {
        "status": "ok",
        "rows": int(n_rows),
        "molecules_scored": int(n_scored_mids),
        "n_folds": len(fold_paths),
        "device": dev,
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
        delta = q["adduct"].astype(str).map(ADDUCT_DELTA).fillna(
            np.where(q["ionization_mode"].astype(str).str.lower().str.startswith("pos"), 1.007276, -1.007276)
        )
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

    # Phase 1: Collect deduped windows per active molecule & pre-rank non-thin windows with fast 2048-bit v80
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

    # Phase 2: Score bounded shortlists with 5-fold FPNet (or fallback ppm/v80 order if offline/no-model)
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


FPNET5_SUBPROCESS_SCRIPT = '''"""Isolated GPU subprocess: 5-fold FPNet scoring & SuperPool outsider expansion."""
import json
import sys
from pathlib import Path
import pandas as pd

work_dir = Path(sys.argv[2]).resolve()
for _p in ('/kaggle/working', str(work_dir)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import private_safe_v1 as ps

def main():
    mode = sys.argv[1]
    if mode == 'score_parquet':
        _, work, inp, ev_p, q_p, out_p, w_v80, w_fp5, dev = sys.argv[1:10]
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
            import numpy as np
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
            f"private_safe_v1 subprocess ({args[0]}) failed ({proc.returncode}): "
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
) -> Dict[str, Any]:
    """Run 5-fold FPNet scoring in a subprocess so CUDA memory frees immediately on exit."""
    w = Path(work_dir).resolve()
    script_p = w / "_psv1_fp5_runner.py"
    _run_subprocess_script(
        script_p,
        [
            "score_parquet", str(w), str(input_root),
            str(Path(evidence_parquet).resolve()), str(Path(queries_parquet).resolve()),
            str(Path(output_parquet).resolve()), str(weight_v80), str(weight_fpnet5), device,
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
    script_p = w / "_psv1_fp5_runner.py"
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
    cap: Optional[int] = None,
    lib_guard: Optional[float] = 0.825,
    min_agreed_a: float = 0.25,
    min_fused_b: float = 0.40,
    min_v80fp_margin_a: float = 0.10,
    min_v80fp_margin_b: float = 0.15,
    formula_fn: Callable[[Any], Optional[str]] = mol_formula,
    key_fn: Callable[[Any], Optional[str]] = canon_k14,
) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    """Uncapped multi-arm rank-1 swap gated by 4-neural/6P consensus + confirmatory v80+FPNet margin."""
    lib_max = lib_max_by_mid or {}
    n_dicts = [state.get(k) or {} for k in _C2_NEURAL_KEYS]
    ice_all = state.get("_ice_out") or {}
    gl_all = state.get("_gl_out") or {}
    v80fp_all = state.get("_v80_fp_out") or {}

    all_events: List[Dict[str, Any]] = []
    arm_counts: Dict[str, int] = {}

    for mid, raw_l in lists_by_mid.items():
        L = list(dict.fromkeys(list(raw_l)[:25]))
        if len(L) < 2 or L[0] in _C2_BAD_SMILES:
            continue
        if lib_guard is not None and float(lib_max.get(mid, 0.0)) >= float(lib_guard):
            continue

        di = ice_all.get(mid) or {}
        dg = gl_all.get(mid) or {}
        has_i = any(v is not None for v in di.values())
        has_g = any(v is not None for v in dg.values())
        arm = "b" if (has_i or has_g) else "a"
        if arm not in arms:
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
        if not math.isfinite(_safe_float(z_v80fp.get(lead))):
            continue
        rl = [_safe_float(d.get(lead)) for d in n4]
        if not all(math.isfinite(x) for x in rl):
            continue

        cands = []
        req_v80fp = float(min_v80fp_margin_a if arm == "a" else min_v80fp_margin_b)
        for chal in same:
            zc_v80fp = _safe_float(z_v80fp.get(chal))
            if not math.isfinite(zc_v80fp):
                continue
            v80fp_margin = zc_v80fp - float(z_v80fp[lead])
            if v80fp_margin < req_v80fp:
                continue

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
    selected = all_events[:int(cap)] if cap is not None else all_events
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
        "arms": list(arms),
        "events": selected,
    }
    return updated, audit
