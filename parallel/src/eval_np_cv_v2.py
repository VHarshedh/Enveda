"""
Leak-Free Natural-Product Cross-Validation & OOF Feature Extraction (v2).

Fixes all 6 bugs from the Kaggle diagnostic:
  1. Scopes to real natural products (skips synthetic enveda-180 queries), builds
     fold0_np_all, fold0_np_verified, and np_panel_250, and supports MAX_QUERIES.
  2. Excludes 'kit_staged' from v80 discovery, loads casmi_spectrum_model_ours_v80/final_model.pt,
     and asserts SHA-256(v1_model) != SHA-256(v80_model).
  3. Supports 'smiles_coconut', 'inchikey14'/'ik14'/'scorer_key', and 'mono_mass' in
     SuperPool ingestion (coconut_index.parquet) and matches both canonical & raw
     inchikey14 in 3-tier recall (including PubChem pc_mass.npy + pc_ik14.npy dtype=|S14).
  4. Unlocks fpnet_fold0.pt by safely loading eval_ckpt.py via ast/importlib without
     running __main__ (never skipping eval_ files) and scoring candidates on GPU.
  5. Unlocks DreaMS kNN by joining Enveda180_DreaMS_index.parquet on inchikey14 (and
     train_idx if present) with strict self-exclusion and embedding non-enveda-180
     queries on GPU using dreams_minimal_model.py + embedding_model_state_dict.pt.
  6. Excludes 'source_row' and 'valid_structure' from pool_units.parquet unit_cols
     and exports top-64 Level-2 OOF features to cv_oof_features_np_fold0.parquet.
"""
from __future__ import annotations

import ast
import gc
import hashlib
import importlib.util
import inspect
import json
import logging
import math
import os
import sys
import time
import traceback
import types
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd
import scipy.stats as stats

try:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    HAS_PYARROW = True
except Exception:
    HAS_PYARROW = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F_nn
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False
    nn = object  # type: ignore

_no_grad = torch.inference_mode() if HAS_TORCH else (lambda fn: fn)

try:
    import rdkit
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    HAS_RDKIT = True
    RDKIT_VER = getattr(rdkit, "__version__", "unknown")
except Exception:
    HAS_RDKIT = False
    RDKIT_VER = "unavailable"


_FP_EXECUTOR: Optional[ThreadPoolExecutor] = None


def _get_fp_executor() -> ThreadPoolExecutor:
    """Return a reusable 4-thread executor for GIL-releasing RDKit fingerprint calls."""
    global _FP_EXECUTOR
    if _FP_EXECUTOR is None:
        _FP_EXECUTOR = ThreadPoolExecutor(max_workers=4)
    return _FP_EXECUTOR


# ── 1. Tautomer Canonicalization & Key Helpers ─────────────────────────────────
_TE_INSTANCE: Optional[Any] = None


def get_tautomer_enumerator():
    """Retrieve or lazily construct a standardized TautomerEnumerator(50, 100)."""
    global _TE_INSTANCE
    if _TE_INSTANCE is None:
        if not HAS_RDKIT:
            raise RuntimeError("RDKit is mandatory for tautomer canonicalization.")
        te = rdMolStandardize.TautomerEnumerator()
        te.SetMaxTautomers(50)
        te.SetMaxTransforms(100)
        _TE_INSTANCE = te
    return _TE_INSTANCE


@lru_cache(maxsize=1_000_000)
def canon_ik14(smi_or_mol: Union[str, Any]) -> str:
    """Compute RDKit tautomer-canonical InChIKey14."""
    if not smi_or_mol:
        return ""
    if not HAS_RDKIT:
        return str(smi_or_mol)[:14]
    try:
        if isinstance(smi_or_mol, str):
            smi = smi_or_mol.strip()
            if not smi:
                return ""
            mol = Chem.MolFromSmiles(smi)
        else:
            mol = smi_or_mol
        if mol is None:
            return ""
        te = get_tautomer_enumerator()
        canon = te.Canonicalize(mol)
        if canon is None:
            return Chem.MolToInchiKey(mol)[:14]
        return Chem.MolToInchiKey(canon)[:14]
    except Exception:
        return ""


@lru_cache(maxsize=1_000_000)
def fast_ik14(smi: str) -> str:
    """Compute plain (raw) InChIKey14 without tautomer enumeration."""
    if not smi or not isinstance(smi, str):
        return ""
    if not HAS_RDKIT:
        return smi[:14]
    try:
        mol = Chem.MolFromSmiles(smi.strip())
        if mol is None:
            return ""
        return Chem.MolToInchiKey(mol)[:14]
    except Exception:
        return ""


# ── 2. Mass & Adduct Chemistry ─────────────────────────────────────────────────
ADDUCT_SPECS: Dict[str, Tuple[int, float]] = {
    "[M+H]+": (1, 1.007276),
    "[M-H]-": (1, -1.007276),
    "[M+Na]+": (1, 22.989218),
    "[M+NH4]+": (1, 18.033823),
    "[M+K]+": (1, 38.963158),
    "[M+H-H2O]+": (1, -17.002740),
    "[M-H2O+H]+": (1, -17.002740),
    "[M-H-H2O]-": (1, -19.018317),
    "[M+FA-H]-": (1, 44.998201),
    "[M+CH2O2-H]-": (1, 44.998201),
    "[M+HCOO]-": (1, 44.998201),
    "[M+Cl]-": (1, 34.969402),
    "[M+Br]-": (1, 78.918886),
    "[M+2H]2+": (2, 2.014552),
    "[M-2H]2-": (2, -2.014552),
    "[M+H+Na]2+": (2, 23.996494),
    "[M+2Na]2+": (2, 45.978436),
    "[M+H-2H2O]+": (1, -35.013305),
    "[M-2H2O+H]+": (1, -35.013305),
    "[M+ACN+H]+": (1, 42.033823),
    "[M+CH3COO]-": (1, 59.013851),
    "[M+CH3COOH-H]-": (1, 59.013851),
    "[M+C2H4O2-H]-": (1, 59.013851),
    "[M+AcO]-": (1, 59.013851),
}


def parse_polarity(val: Any) -> str:
    """Normalize polarity to 'positive' or 'negative'."""
    if val is None:
        return "positive"
    if isinstance(val, (int, float)):
        if np.isnan(val):
            return "positive"
        return "negative" if val < 0 else "positive"
    s = str(val).strip().lower()
    if not s:
        return "positive"
    try:
        num = float(s)
        return "negative" if num < 0 else "positive"
    except ValueError:
        pass
    if "neg" in s or s.startswith("-"):
        return "negative"
    return "positive"


def parse_collision_energy(val: Any, default: float = 20.0) -> float:
    """Parse collision energy across scalars, strings, and list/ndarray values."""
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return default if np.isnan(val) else float(val)
    if isinstance(val, (list, tuple, np.ndarray, pd.Series)):
        if len(val) == 0:
            return default
        try:
            arr = np.asarray(val, dtype=float)
            mean_val = float(np.nanmean(arr))
            return default if np.isnan(mean_val) else mean_val
        except Exception:
            nums = []
            for x in val:
                try:
                    fx = float(x)
                    if not np.isnan(fx):
                        nums.append(fx)
                except (ValueError, TypeError):
                    continue
            return float(np.mean(nums)) if nums else default
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return default
        if s.startswith("[") and s.endswith("]"):
            try:
                parsed = ast.literal_eval(s)
                return parse_collision_energy(parsed, default=default)
            except Exception:
                pass
        try:
            f = float(s)
            return default if np.isnan(f) else f
        except (ValueError, TypeError):
            return default
    return default


def _safe_float(val: Any, default: float) -> float:
    """Convert value to finite float, falling back to default on None/NaN/Inf."""
    if val is None:
        return float(default)
    try:
        if np.isscalar(val) and pd.isna(val):
            return float(default)
        f = float(val)
        return float(default) if (math.isnan(f) or math.isinf(f)) else f
    except (ValueError, TypeError):
        return float(default)


def _safe_int(val: Any) -> Optional[int]:
    """Convert value to integer cleanly, returning None on None/NaN/Inf/non-integer values."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, np.integer)):
        return int(val)
    try:
        if isinstance(val, str):
            s = val.strip()
            if not s:
                return None
            try:
                return int(s)
            except ValueError:
                f = float(s)
                return int(f) if (math.isfinite(f) and f.is_integer()) else None
        if np.isscalar(val) and pd.isna(val):
            return None
        f = float(val)
        if math.isnan(f) or math.isinf(f) or not f.is_integer():
            return None
        return int(f)
    except (ValueError, TypeError, OverflowError):
        return None


def calc_neutral_mass(
    precursor_mz: float,
    adduct: Any,
    polarity: str = "positive",
    pol: Optional[str] = None,
) -> float:
    """Compute neutral monoisotopic mass from precursor m/z, adduct, and polarity."""
    add_clean = str(adduct).strip() if adduct is not None else ""
    pol_str = pol if pol is not None else polarity
    is_pos = parse_polarity(pol_str) == "positive"
    mz = _safe_float(precursor_mz, 200.0)
    if add_clean in ADDUCT_SPECS:
        z, delta_m = ADDUCT_SPECS[add_clean]
    else:
        z = 2 if ("2+" in add_clean or "2-" in add_clean or "++" in add_clean or "--" in add_clean) else 1
        if z == 2:
            delta_m = 2.014552 if is_pos else -2.014552
        else:
            delta_m = 1.007276 if is_pos else -1.007276
    return float(mz * z - delta_m)


def ppm_diff(mass1: float, mass2: float) -> float:
    """Absolute relative mass deviation in ppm."""
    if mass1 <= 0:
        return 999999.0
    return abs(mass1 - mass2) / mass1 * 1e6


# ── 3. Dynamic File Discovery & SHA-256 Guards (Bug 2 Fix) ─────────────────────
DEFAULT_SEARCH_ROOTS = [
    "/kaggle/input",
    "/kaggle/working",
    "data/raw",
    "data",
    "parallel",
    "artifacts",
    ".",
]


def find_file(
    pattern: str,
    hint: Optional[str] = None,
    exclude_substrings: Optional[Iterable[str]] = None,
    required: bool = True,
    roots: Optional[List[str]] = None,
) -> Optional[Path]:
    """Dynamically discover files across search roots with optional hint & exclusions."""
    search_dirs = [Path(r) for r in (roots or DEFAULT_SEARCH_ROOTS)]
    excludes = [e.lower() for e in (exclude_substrings or []) if e]
    matches: List[Path] = []
    for sdir in search_dirs:
        if not sdir.exists():
            continue
        try:
            for hit in sdir.glob(f"**/{pattern}"):
                if not hit.is_file():
                    continue
                p_low = str(hit).lower()
                if any(ex in p_low for ex in excludes):
                    continue
                matches.append(hit)
        except Exception:
            continue

    if not matches:
        if required:
            raise FileNotFoundError(
                f"Required asset matching '{pattern}' (hint='{hint}', excludes={excludes}) "
                f"not found in {search_dirs}"
            )
        return None

    if hint:
        h_lower = hint.lower()
        hinted = [p for p in matches if h_lower in str(p).lower()]
        if hinted:
            matches = hinted

    return sorted(matches, key=lambda p: (len(str(p)), -p.stat().st_mtime))[0]


def sha256_file(path: Union[str, Path], chunk_bytes: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest of a file via streaming reads."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Cannot compute SHA-256; file not found: {p}")
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def verify_distinct_checkpoints(v1_path: Union[str, Path], v80_path: Union[str, Path]) -> Tuple[str, str]:
    """Assert SHA-256(v1_model) != SHA-256(v80_model) and that neither is kit_staged."""
    if "kit_staged" in str(v1_path).lower():
        raise AssertionError(f"v1_model resolved to forbidden kit_staged path: {v1_path}")
    if "kit_staged" in str(v80_path).lower():
        raise AssertionError(f"v80_model resolved to forbidden kit_staged path: {v80_path}")
    h_v1 = sha256_file(v1_path)
    h_v80 = sha256_file(v80_path)
    print(f"  [SHA-256] v1_model : {h_v1} ({v1_path})")
    print(f"  [SHA-256] v80_model: {h_v80} ({v80_path})")
    assert h_v1 != h_v80, (
        f"Checkpoint collision: SHA-256(v1_model) == SHA-256(v80_model) == {h_v1}. "
        f"Paths: v1={v1_path}, v80={v80_path}"
    )
    return h_v1, h_v80


def discover_v80_checkpoint(roots: Optional[List[str]] = None) -> Optional[Path]:
    """Discover casmi_spectrum_model_ours_v80/final_model.pt while excluding kit_staged."""
    hit = find_file(
        "final_model.pt",
        hint="casmi_spectrum_model_ours_v80",
        exclude_substrings=["kit_staged", "casmi-spectrum-model-v1", "casmi_spectrum_model_v1"],
        required=False,
        roots=roots,
    )
    if hit is not None:
        return hit
    return find_file(
        "final_model.pt",
        hint="v80",
        exclude_substrings=["kit_staged", "casmi-spectrum-model-v1", "casmi_spectrum_model_v1"],
        required=False,
        roots=roots,
    )


def discover_v1_checkpoint(roots: Optional[List[str]] = None) -> Optional[Path]:
    """Discover casmi_spectrum_model_v1/final_model.pt while excluding kit_staged & v80."""
    hit = find_file(
        "final_model.pt",
        hint="casmi_spectrum_model_v1",
        exclude_substrings=["kit_staged", "ours_v80", "scorer-train-v80"],
        required=False,
        roots=roots,
    )
    if hit is not None:
        return hit
    return find_file(
        "final_model.pt",
        hint="v1",
        exclude_substrings=["kit_staged", "ours_v80", "scorer-train-v80"],
        required=False,
        roots=roots,
    )


def discover_all_assets(roots: Optional[List[str]] = None) -> Dict[str, Optional[str]]:
    """Scan and resolve all Strategy 2 NP evaluation assets with Bug 2/3/4/5 fixes."""
    resolved: Dict[str, Optional[str]] = {}

    # Competition train & folds
    hit_train = find_file("train.parquet", hint="enveda", required=False, roots=roots)
    if hit_train is None:
        hit_train = find_file("train.parquet", required=False, roots=roots)
    resolved["train"] = str(hit_train) if hit_train else None

    hit_folds = find_file("spectra_folds.parquet", required=False, roots=roots)
    if hit_folds is None:
        hit_folds = find_file("*fold*.parquet", required=False, roots=roots)
    if hit_folds is None:
        hit_folds = find_file("*fold*.csv", required=False, roots=roots)
    resolved["folds"] = str(hit_folds) if hit_folds else None

    hit_splits = find_file("*split*.parquet", hint="split", required=False, roots=roots)
    resolved["splits"] = str(hit_splits) if hit_splits else None

    hit_panel = find_file("panel.parquet", hint="panel", required=False, roots=roots)
    if hit_panel is None:
        hit_panel = find_file("*panel*.parquet", hint="panel", required=False, roots=roots)
    resolved["panel"] = str(hit_panel) if hit_panel else None

    # Candidate pools
    for key, pat, hint in [
        ("v2_pool", "pool_meta.parquet", None),
        ("nat_prod", "natural_products.parquet", None),
        ("coconut", "coconut_index*.parquet", None),
        ("ext_mass", "ext_mass.parquet", None),
        ("delta_pc", "delta_pubchem_tier.parquet", None),
        ("growth_pc", "growth_pubchem_tier.parquet", None),
        ("pc_mass", "pc_mass.npy", None),
        ("popularity", "pool_popularity.csv", None),
        ("rules", "selected_rules.json", None),
        ("units", "pool_units.parquet", None),
    ]:
        h = find_file(pat, hint=hint, required=False, roots=roots)
        resolved[key] = str(h) if h else None

    # PubChem keys: prefer pc_ik14.npy (dtype=|S14) before pc_keys.npy
    hit_pc_keys = find_file("pc_ik14.npy", required=False, roots=roots)
    if hit_pc_keys is None:
        hit_pc_keys = find_file("pc_keys.npy", required=False, roots=roots)
    if hit_pc_keys is None:
        hit_pc_keys = find_file("pc_inchikey14.npy", required=False, roots=roots)
    resolved["pc_keys"] = str(hit_pc_keys) if hit_pc_keys else None

    # Models: v1 & v80 (kit_staged excluded!)
    v1_hit = discover_v1_checkpoint(roots=roots)
    v80_hit = discover_v80_checkpoint(roots=roots)
    resolved["v1_model"] = str(v1_hit) if v1_hit else None
    resolved["v80_model"] = str(v80_hit) if v80_hit else None

    # FPNet fold-0 + eval_ckpt.py + fp_bits.npy
    fpnet_hit = find_file("fpnet_fold0.pt", hint="fold", required=False, roots=roots)
    resolved["fpnet_f0"] = str(fpnet_hit) if fpnet_hit else None
    fpnet_hint = str(fpnet_hit.parent) if fpnet_hit else "fold-safe-fpnet"
    eval_ckpt_hit = find_file("eval_ckpt.py", hint=fpnet_hint, required=False, roots=roots)
    if eval_ckpt_hit is None:
        eval_ckpt_hit = find_file("eval_ckpt.py", required=False, roots=roots)
    resolved["fpnet_eval_ckpt"] = str(eval_ckpt_hit) if eval_ckpt_hit else None

    fp_bits_hit = find_file("fp_bits.npy", hint=fpnet_hint, required=False, roots=roots)
    if fp_bits_hit is None:
        fp_bits_hit = find_file("fp_bits.npy", required=False, roots=roots)
    resolved["fp_bits"] = str(fp_bits_hit) if fp_bits_hit else None

    # Optional casmi code bundle (used if eval_ckpt.py imports casmi.*)
    casmi_fpnet_py = find_file("fpnet.py", hint="casmi", required=False, roots=roots)
    if casmi_fpnet_py is not None and casmi_fpnet_py.parent.name == "casmi":
        resolved["casmi_code_dir"] = str(casmi_fpnet_py.parent.parent)
    else:
        resolved["casmi_code_dir"] = None

    # DreaMS index, embeddings, minimal model & state dict (same directory preferred)
    dreams_idx_hit = find_file("Enveda180_DreaMS_index.parquet", required=False, roots=roots)
    if dreams_idx_hit is None:
        dreams_idx_hit = find_file("*DreaMS_index*.parquet", hint="dreams", required=False, roots=roots)
    resolved["dreams_idx"] = str(dreams_idx_hit) if dreams_idx_hit else None
    dreams_hint = str(dreams_idx_hit.parent) if dreams_idx_hit else "dreams"

    dreams_emb_hit = find_file("Enveda180_DreaMS_embeddings.npy", hint=dreams_hint, required=False, roots=roots)
    if dreams_emb_hit is None:
        dreams_emb_hit = find_file("*DreaMS_embeddings*.npy", hint=dreams_hint, required=False, roots=roots)
    resolved["dreams_emb"] = str(dreams_emb_hit) if dreams_emb_hit else None

    dreams_model_hit = find_file("dreams_minimal_model.py", hint=dreams_hint, required=False, roots=roots)
    resolved["dreams_model_py"] = str(dreams_model_hit) if dreams_model_hit else None

    dreams_sd_hit = find_file("embedding_model_state_dict.pt", hint=dreams_hint, required=False, roots=roots)
    resolved["dreams_state_dict"] = str(dreams_sd_hit) if dreams_sd_hit else None

    return resolved


# ── 4. Leak-Free Natural-Product Slices & Verification (Bug 1 Fix) ─────────────
def categorize_mass_bin(neutral_mass: float) -> str:
    """Assign mass bin (<300, 300-500, 500-800, >800 Da)."""
    if neutral_mass < 300.0:
        return "<300"
    if neutral_mass < 500.0:
        return "300-500"
    if neutral_mass < 800.0:
        return "500-800"
    return ">800"


def ensure_molecule_id(df: pd.DataFrame) -> pd.DataFrame:
    """Derive molecule_id cleanly while preserving raw_ik14 if inchikey14 is present."""
    if "smiles" not in df.columns and "normalized_smiles" in df.columns:
        df["smiles"] = df["normalized_smiles"]

    if "raw_ik14" not in df.columns:
        if "inchikey14" in df.columns:
            df["raw_ik14"] = df["inchikey14"].fillna("").astype(str).str[:14]
        elif "smiles" in df.columns:
            unique_smiles = df["smiles"].dropna().unique()
            raw_map = {s: fast_ik14(s) for s in unique_smiles}
            df["raw_ik14"] = df["smiles"].map(raw_map).fillna("").astype(str)
        else:
            df["raw_ik14"] = ""

    if "molecule_id" in df.columns:
        df["molecule_id"] = df["molecule_id"].astype(str)
    elif "inchikey14" in df.columns:
        df["molecule_id"] = df["inchikey14"].astype(str)
    elif "identity_key" in df.columns:
        df["molecule_id"] = df["identity_key"].astype(str)
    elif "smiles" in df.columns:
        unique_smiles = df["smiles"].dropna().unique()
        smi_map = {s: canon_ik14(s) for s in unique_smiles}
        df["molecule_id"] = df["smiles"].map(smi_map).fillna("").astype(str)
    else:
        df["molecule_id"] = [f"mol_{i:06d}" for i in range(len(df))]
    return df


def extract_e180_only_keys(train_path: Union[str, Path]) -> Set[str]:
    """
    Scan ONLY ['ingest_lib', 'inchikey14'] in train.parquet to find keys that appear
    exclusively in 'enveda-180' (synthetic library) and never in natural/public libraries.
    """
    p_train = Path(train_path)
    if not p_train.exists() or not HAS_PYARROW:
        return set()
    pf = pq.ParquetFile(str(p_train))
    schema_names = set(pf.schema_arrow.names)
    if "ingest_lib" not in schema_names or "inchikey14" not in schema_names:
        return set()

    tbl = pq.read_table(str(p_train), columns=["ingest_lib", "inchikey14"])
    df = tbl.to_pandas().dropna(subset=["inchikey14"])
    df["ingest_lib"] = df["ingest_lib"].astype(str)
    df["inchikey14"] = df["inchikey14"].astype(str).str[:14]
    e180_keys = set(df.loc[df["ingest_lib"] == "enveda-180", "inchikey14"])
    other_keys = set(df.loc[df["ingest_lib"] != "enveda-180", "inchikey14"])
    del tbl, df
    gc.collect()
    return e180_keys - other_keys


def load_np_verified_keys(
    nat_prod_path: Optional[Union[str, Path]] = None,
    coconut_path: Optional[Union[str, Path]] = None,
) -> Tuple[Set[str], Dict[str, Dict[str, float]]]:
    """
    Load verified natural-product InChIKey14 set from natural_products.parquet
    and coconut_index.parquet, plus auxiliary per-key flags for candidates absent
    from pool_popularity.csv.
    """
    verified: Set[str] = set()
    aux_flags: Dict[str, Dict[str, float]] = {}

    if nat_prod_path and Path(nat_prod_path).is_file():
        p_np = Path(nat_prod_path)
        schema = set(pq.ParquetFile(str(p_np)).schema_arrow.names) if HAS_PYARROW else set()
        want = [c for c in [
            "ik14", "scorer_key", "inchikey14", "in_lotus", "in_npatlas",
            "pubchem_substances", "pubmed_articles", "patents",
        ] if not schema or c in schema]
        np_df = pd.read_parquet(p_np, columns=want or None)
        for col in ["ik14", "scorer_key", "inchikey14"]:
            if col in np_df.columns:
                keys = np_df[col].dropna().astype(str).str[:14]
                verified.update(k for k in keys if k and k not in ("nan", "None"))

        primary_k = "scorer_key" if "scorer_key" in np_df.columns else ("ik14" if "ik14" in np_df.columns else None)
        if primary_k:
            in_lot = np_df["in_lotus"].fillna(False).astype(int).values if "in_lotus" in np_df.columns else np.zeros(len(np_df), dtype=int)
            in_npa = np_df["in_npatlas"].fillna(False).astype(int).values if "in_npatlas" in np_df.columns else np.zeros(len(np_df), dtype=int)
            lsub = np.log1p(pd.to_numeric(np_df["pubchem_substances"], errors="coerce").fillna(0.0).clip(lower=0.0).values) if "pubchem_substances" in np_df.columns else np.zeros(len(np_df))
            lpub = np.log1p(pd.to_numeric(np_df["pubmed_articles"], errors="coerce").fillna(0.0).clip(lower=0.0).values) if "pubmed_articles" in np_df.columns else np.zeros(len(np_df))
            lpat = np.log1p(pd.to_numeric(np_df["patents"], errors="coerce").fillna(0.0).clip(lower=0.0).values) if "patents" in np_df.columns else np.zeros(len(np_df))

            for idx_col in [c for c in ["scorer_key", "ik14", "inchikey14"] if c in np_df.columns]:
                for k_val, lt, npa, ls, lp, lpt in zip(
                    np_df[idx_col].fillna("").astype(str).str[:14], in_lot, in_npa, lsub, lpub, lpat
                ):
                    if k_val:
                        aux_flags[k_val] = {
                            "np_lotus": float(lt),
                            "np_npatlas": float(npa),
                            "src_natural_product": 1.0,
                            "log1p_substances": float(ls),
                            "log1p_pubmed": float(lp),
                            "log1p_patents": float(lpt),
                        }
        del np_df
        gc.collect()

    if coconut_path and Path(coconut_path).is_file():
        p_cc = Path(coconut_path)
        schema = set(pq.ParquetFile(str(p_cc)).schema_arrow.names) if HAS_PYARROW else set()
        want = [c for c in ["inchikey14", "ik14", "scorer_key", "key"] if not schema or c in schema]
        cc_df = pd.read_parquet(p_cc, columns=want or None)
        for col in want:
            keys = cc_df[col].dropna().astype(str).str[:14]
            for k_val in keys:
                if k_val and k_val not in ("nan", "None"):
                    verified.add(k_val)
                    entry = aux_flags.get(k_val)
                    if entry is None:
                        aux_flags[k_val] = {"np_coconut": 1.0, "src_natural_product": 1.0}
                    else:
                        entry["np_coconut"] = 1.0
                        entry["src_natural_product"] = 1.0
        del cc_df
        gc.collect()

    return verified, aux_flags


def load_fold0_np_train_streamed(
    train_path: Union[str, Path],
    folds_df: Optional[pd.DataFrame] = None,
    panel_keys: Optional[Set[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Stream row-groups from train.parquet to extract:
      1. fold0_np_raw: fold-0 spectra with ingest_lib != 'enveda-180'
      2. panel_raw: spectra matching 'enveda-np-examples' (or panel_keys) for np_panel_250
    """
    p_train = Path(train_path)
    if not p_train.exists():
        raise FileNotFoundError(f"train_path not found: {train_path}")

    pf = pq.ParquetFile(str(p_train))
    schema_names = list(pf.schema_arrow.names)

    candidate_fold_cols = ["fold_identity", "fold", "fold_id", "split3", "split"]
    fold_col = None
    if folds_df is not None:
        for c in candidate_fold_cols:
            if c in folds_df.columns:
                fold_col = c
                break
    if fold_col is None:
        for c in candidate_fold_cols:
            if c in schema_names:
                fold_col = c
                break
    if fold_col is None:
        raise KeyError(
            f"Fold column not found across {candidate_fold_cols}. "
            f"folds_df cols: {list(folds_df.columns) if folds_df is not None else None}"
        )

    priority_keys = ["spectrum_id", "molecule_id", "inchikey14", "identity_key", "smiles"]
    join_key = None
    fold0_keys: Optional[Set[Any]] = None

    if folds_df is not None and fold_col in folds_df.columns:
        f0_mask = (
            folds_df[fold_col].astype(str).str.strip().str.lower().isin(["0", "fold0", "val_model", "0.0"])
            | (folds_df[fold_col] == 0)
        )
        folds_f0 = folds_df[f0_mask]
        for k in priority_keys:
            if k in folds_f0.columns and k in schema_names:
                join_key = k
                break
        if join_key is None:
            common = [c for c in folds_f0.columns if c in schema_names and c != fold_col]
            if not common:
                raise KeyError("No common join key between folds_df and train.parquet")
            join_key = common[0]
        fold0_keys = set(folds_f0[join_key].dropna().unique())
    elif fold_col in schema_names:
        join_key = fold_col
        fold0_keys = {0, "0", "fold0", "val_model", "0.0"}

    required_candidates = [
        join_key,
        "train_idx", "row", "orig_idx",
        "ingest_lib",
        "spectrum_id", "molecule_id", "inchikey14", "identity_key",
        "smiles", "normalized_smiles", "true_ik14", "molecular_formula",
        "precursor_mz", "adduct", "polarity", "ionization_mode", "ion_mode",
        "collision_energy_ev", "collision_energy",
        "instrument_type", "instrument", "neutral_mass",
        "ms2_mzs", "peaks_mz", "mz",
        "ms2_normalized_intensities", "peaks_intensity", "inten",
        fold_col,
    ]
    cols_to_read = [c for c in dict.fromkeys(required_candidates) if c and c in schema_names]

    f0_chunks: List[pd.DataFrame] = []
    panel_chunks: List[pd.DataFrame] = []
    key_set_str = set(str(k) for k in fold0_keys) if fold0_keys else set()
    panel_key_set = set(str(k)[:14] for k in panel_keys) if panel_keys else set()

    val_set = None
    if fold0_keys and join_key is not None:
        try:
            val_set = pa.array(list(fold0_keys))
        except Exception:
            val_set = pa.array(list(key_set_str), type=pa.string())

    row_start = 0
    for batch in pf.iter_batches(batch_size=32768, columns=cols_to_read):
        tbl = pa.Table.from_batches([batch])

        # 1. Capture panel spectra (enveda-np-examples or matching panel_keys)
        if "ingest_lib" in schema_names:
            p_mask = pc.equal(tbl["ingest_lib"], "enveda-np-examples")
            if panel_key_set and "inchikey14" in schema_names:
                p_k_arr = pa.array(list(panel_key_set), type=pa.string())
                p_mask = pc.or_(p_mask, pc.is_in(pc.cast(tbl["inchikey14"], pa.string()), value_set=p_k_arr))
            p_tbl = tbl.filter(p_mask)
            if p_tbl.num_rows > 0:
                p_df = p_tbl.to_pandas()
                if "train_idx" not in p_df.columns and "row" not in p_df.columns:
                    local_p_pos = np.flatnonzero(p_mask.fill_null(False).to_numpy(zero_copy_only=False))
                    p_df["train_idx"] = row_start + local_p_pos
                panel_chunks.append(p_df)

        # 2. Filter to fold-0 and ingest_lib != 'enveda-180'
        if val_set is not None and join_key is not None:
            col_data = tbl[join_key]
            try:
                f_mask = pc.is_in(col_data, value_set=val_set)
            except Exception:
                str_col = pc.cast(col_data, pa.string())
                f_mask = pc.is_in(str_col, value_set=pa.array(list(key_set_str), type=pa.string()))
            if "ingest_lib" in schema_names:
                non_e180 = pc.not_equal(pc.cast(tbl["ingest_lib"], pa.string()), "enveda-180")
                f_mask = pc.and_(f_mask, non_e180)
            filt_tbl = tbl.filter(f_mask)
        else:
            f_mask = None
            if "ingest_lib" in schema_names:
                non_e180 = pc.not_equal(pc.cast(tbl["ingest_lib"], pa.string()), "enveda-180")
                f_mask = non_e180
                filt_tbl = tbl.filter(non_e180)
            else:
                filt_tbl = tbl

        if filt_tbl.num_rows > 0:
            df_chunk = filt_tbl.to_pandas()
            if "train_idx" not in df_chunk.columns and "row" not in df_chunk.columns:
                if f_mask is not None:
                    local_pos = np.flatnonzero(f_mask.fill_null(False).to_numpy(zero_copy_only=False))
                else:
                    local_pos = np.arange(filt_tbl.num_rows, dtype=np.int64)
                df_chunk["train_idx"] = row_start + local_pos
            f0_chunks.append(df_chunk)

        row_start += tbl.num_rows

    fold0_np_raw = pd.concat(f0_chunks, ignore_index=True) if f0_chunks else pd.DataFrame(columns=cols_to_read)
    panel_raw = pd.concat(panel_chunks, ignore_index=True) if panel_chunks else pd.DataFrame(columns=cols_to_read)
    return fold0_np_raw, panel_raw


def extract_fold0_train_idxs(
    folds_df: Optional[pd.DataFrame],
    f0_df: Optional[pd.DataFrame] = None,
) -> Set[int]:
    """
    Collect integer train_idx values belonging to fold-0 so DreaMS kNN excludes only
    fold-0 training/validation overlap (not blanket ik14 self-keys from other folds).
    """
    idxs: Set[int] = set()
    if folds_df is not None and len(folds_df) > 0:
        fold_col = next((c for c in ["fold_identity", "fold", "fold_id", "split3", "split"] if c in folds_df.columns), None)
        if fold_col is not None:
            f0_mask = (
                folds_df[fold_col].astype(str).str.strip().str.lower().isin(["0", "fold0", "val_model", "0.0"])
                | (folds_df[fold_col] == 0)
            )
            folds_f0 = folds_df[f0_mask]
        else:
            folds_f0 = folds_df
        for tcol in ["train_idx", "row", "orig_idx", "spectrum_idx"]:
            if tcol in folds_f0.columns:
                vals = pd.to_numeric(folds_f0[tcol], errors="coerce").dropna().to_numpy(dtype=np.int64)
                idxs.update(int(x) for x in vals)
                break
    if f0_df is not None and len(f0_df) > 0:
        for tcol in ["train_idx", "row", "orig_idx"]:
            if tcol in f0_df.columns:
                vals = pd.to_numeric(f0_df[tcol], errors="coerce").dropna().to_numpy(dtype=np.int64)
                idxs.update(int(x) for x in vals)
                break
    return idxs


def _standardize_spectrum_rows(df: pd.DataFrame, fold_col: Optional[str] = None) -> pd.DataFrame:
    """Normalize smiles, raw_ik14, true_ik14, polarity, neutral_mass, and mass_bin."""
    if df.empty:
        return df
    out = df.copy()
    if "smiles" not in out.columns and "normalized_smiles" in out.columns:
        out["smiles"] = out["normalized_smiles"]
    out = ensure_molecule_id(out)

    pol_source_col = None
    for c in ["polarity", "ionization_mode", "ion_mode"]:
        if c in out.columns:
            pol_source_col = c
            break
    out["polarity"] = out[pol_source_col].apply(parse_polarity) if pol_source_col else "positive"
    out["polarity_bin"] = out["polarity"]

    if "neutral_mass" not in out.columns:
        prec = out.get("precursor_mz", pd.Series([200.0] * len(out), index=out.index))
        adduct = out.get("adduct", pd.Series(["[M+H]+"] * len(out), index=out.index))
        out["neutral_mass"] = [calc_neutral_mass(p, a, pol=pl) for p, a, pl in zip(prec, adduct, out["polarity"])]

    if "smiles" in out.columns and "true_ik14" not in out.columns:
        unique_smiles = out["smiles"].dropna().unique()
        smi_map = {s: canon_ik14(s) for s in unique_smiles}
        out["true_ik14"] = out["smiles"].map(smi_map).fillna("").astype(str)
    elif "true_ik14" not in out.columns:
        for alt in ["inchikey14", "identity_key", "raw_ik14", "molecule_id"]:
            if alt in out.columns:
                out["true_ik14"] = out[alt].astype(str)
                break

    if "ingest_lib" not in out.columns:
        out["ingest_lib"] = "unknown"
    else:
        out["ingest_lib"] = out["ingest_lib"].fillna("unknown").astype(str)

    out["mass_bin"] = out["neutral_mass"].apply(categorize_mass_bin)
    if fold_col and fold_col not in out.columns:
        out[fold_col] = 0
    return out


def _group_molecule_spectra(
    df: pd.DataFrame,
    fold_col: Optional[str] = None,
    np_verified_keys: Optional[Set[str]] = None,
) -> pd.DataFrame:
    """Group replicate spectra by molecule_id preserving ingest_lib, raw_ik14, and is_np_verified."""
    if df.empty:
        return df
    verified_set = np_verified_keys or set()
    rows = []
    for mid, grp in df.groupby("molecule_id", sort=False):
        first = grp.iloc[0]
        specs = []
        nm_val = _safe_float(first.get("neutral_mass"), 200.0)
        def_pmz = nm_val + 1.007276
        for _, r in grp.iterrows():
            ce_raw = r.get("collision_energy_ev", r.get("collision_energy", 20.0))
            mzs_val = r.get("ms2_mzs", r.get("peaks_mz", r.get("mz", [])))
            intens_val = r.get("ms2_normalized_intensities", r.get("peaks_intensity", r.get("inten", [])))
            specs.append({
                "mzs": mzs_val if mzs_val is not None else [],
                "intensities": intens_val if intens_val is not None else [],
                "precursor_mz": _safe_float(r.get("precursor_mz"), default=def_pmz),
                "adduct": str(r.get("adduct", "[M+H]+")),
                "polarity": str(r.get("polarity", first.get("polarity", "positive"))),
                "collision_energy": parse_collision_energy(ce_raw, default=20.0),
                "train_idx": r.get("train_idx", r.get("row", None)),
            })

        f_val = first.get(fold_col, 0) if fold_col else first.get("fold_identity", 0)
        try:
            f_id: Any = int(f_val) if not pd.isna(f_val) else 0
        except (ValueError, TypeError):
            f_id = str(f_val)

        raw_k = str(first.get("raw_ik14", ""))[:14]
        true_k = str(first.get("true_ik14", ""))[:14]
        is_np_v = bool((raw_k and raw_k in verified_set) or (true_k and true_k in verified_set))

        libs = [str(x) for x in grp["ingest_lib"].dropna() if str(x) and str(x) != "enveda-180"]
        primary_lib = libs[0] if libs else str(first.get("ingest_lib", "unknown"))

        rows.append({
            "molecule_id": str(mid),
            "smiles": str(first.get("smiles", "")),
            "true_ik14": true_k,
            "raw_ik14": raw_k,
            "ingest_lib": primary_lib,
            "is_np_verified": is_np_v,
            "neutral_mass": float(nm_val),
            "mass_bin": str(first.get("mass_bin", categorize_mass_bin(nm_val))),
            "polarity_bin": str(first.get("polarity_bin", "positive")),
            "instrument_type": str(first.get("instrument_type", first.get("instrument", "unknown"))),
            "fold_identity": f_id,
            "n_replicates": len(grp),
            "spectra": specs,
        })
    return pd.DataFrame(rows)


def stratified_sample_queries(
    df: pd.DataFrame,
    max_queries: Optional[int],
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Reproducibly subsample df to max_queries:
      - Preserves ALL 'enveda-np-examples' rows first (up to max_queries).
      - Proportionally samples remaining ingest_lib strata using random_state=42.
    """
    if max_queries is None or max_queries <= 0 or len(df) <= max_queries:
        return df
    if "ingest_lib" not in df.columns:
        return df.sample(n=max_queries, random_state=random_state).reset_index(drop=True)

    libs_s = df["ingest_lib"].fillna("unknown").astype(str)
    ex_mask = libs_s == "enveda-np-examples"
    ex_df = df.loc[ex_mask]
    rest_df = df.loc[~ex_mask]

    if len(ex_df) >= max_queries:
        return ex_df.sample(n=max_queries, random_state=random_state).reset_index(drop=True)

    budget = max_queries - len(ex_df)
    if len(rest_df) <= budget:
        return pd.concat([ex_df, rest_df], ignore_index=True)

    groups = [(lib, grp) for lib, grp in rest_df.groupby(libs_s.loc[rest_df.index], sort=True)]
    total_rest = len(rest_df)
    raw_alloc = {lib: budget * len(grp) / float(total_rest) for lib, grp in groups}
    alloc = {lib: min(len(grp), int(math.floor(raw_alloc[lib]))) for lib, grp in groups}
    remainder = budget - sum(alloc.values())
    if remainder > 0:
        ranked = sorted(
            groups,
            key=lambda lg: (-(raw_alloc[lg[0]] - alloc[lg[0]]), lg[0]),
        )
        for lib, grp in ranked:
            if remainder <= 0:
                break
            if alloc[lib] < len(grp):
                alloc[lib] += 1
                remainder -= 1

    sampled_parts = [ex_df] if len(ex_df) > 0 else []
    for lib, grp in groups:
        k = alloc[lib]
        if k <= 0:
            continue
        if k >= len(grp):
            sampled_parts.append(grp)
        else:
            sampled_parts.append(grp.sample(n=k, random_state=random_state))
    return pd.concat(sampled_parts, ignore_index=True)


def load_np_evaluation_slices(
    train_df: pd.DataFrame,
    folds_df: Optional[pd.DataFrame] = None,
    panel_df: Optional[pd.DataFrame] = None,
    panel_spectra_df: Optional[pd.DataFrame] = None,
    np_verified_keys: Optional[Set[str]] = None,
    max_queries: Optional[int] = 2000,
    random_state: int = 42,
) -> Dict[str, pd.DataFrame]:
    """
    Construct leak-free natural-product evaluation slices (skipping synthetic enveda-180):
      - fold0_np_all: all fold-0 molecules with ingest_lib != 'enveda-180'
      - fold0_np_verified: subset of fold0_np_all verified in natural_products or coconut_index
      - np_panel_250: 250 natural product benchmark queries (with real spectra joined if needed)
    """
    candidate_fold_cols = ["fold_identity", "fold", "fold_id", "split3", "split"]
    fold_col, fold_source = None, None
    if folds_df is not None:
        for c in candidate_fold_cols:
            if c in folds_df.columns:
                fold_col, fold_source = c, "folds_df"
                break
    if fold_col is None:
        for c in candidate_fold_cols:
            if c in train_df.columns:
                fold_col, fold_source = c, "train_df"
                break
    if fold_col is None:
        raise KeyError(f"Fold column not found across {candidate_fold_cols}.")

    if fold_source == "folds_df" and folds_df is not None:
        f0_mask = (
            folds_df[fold_col].astype(str).str.strip().str.lower().isin(["0", "fold0", "val_model", "0.0"])
            | (folds_df[fold_col] == 0)
        )
        folds_f0 = folds_df[f0_mask]
        priority_keys = ["spectrum_id", "molecule_id", "inchikey14", "identity_key", "smiles"]
        join_key = next((k for k in priority_keys if k in folds_f0.columns and k in train_df.columns), None)
        if join_key is None:
            common = [c for c in folds_f0.columns if c in train_df.columns and c != fold_col]
            if not common:
                raise KeyError("No common join key between folds_df and train_df")
            join_key = common[0]
        folds_f0_sub = folds_f0.drop_duplicates(subset=[join_key])
        if folds_f0_sub[join_key].dtype != train_df[join_key].dtype:
            folds_f0_sub = folds_f0_sub.assign(**{join_key: folds_f0_sub[join_key].astype(str)})
            train_df = train_df.assign(**{join_key: train_df[join_key].astype(str)})
        train_cols = [c for c in train_df.columns if c != fold_col or c == join_key]
        merged = folds_f0_sub[[join_key, fold_col]].merge(train_df[train_cols], on=join_key, how="inner")
    else:
        f0_mask = (
            train_df[fold_col].astype(str).str.strip().str.lower().isin(["0", "fold0", "val_model", "0.0"])
            | (train_df[fold_col] == 0)
        )
        merged = train_df[f0_mask].copy()

    # Bug 1 Fix: skip synthetic enveda-180 queries!
    if "ingest_lib" in merged.columns:
        merged = merged[merged["ingest_lib"].astype(str) != "enveda-180"].copy()

    merged_std = _standardize_spectrum_rows(merged, fold_col=fold_col)
    f0_np_all = _group_molecule_spectra(merged_std, fold_col=fold_col, np_verified_keys=np_verified_keys)

    if max_queries is not None and max_queries > 0 and len(f0_np_all) > max_queries:
        f0_np_all = stratified_sample_queries(f0_np_all, max_queries=max_queries, random_state=random_state)

    if len(f0_np_all) > 0:
        f0_np_verified = f0_np_all[f0_np_all["is_np_verified"].astype(bool)].copy()
    else:
        f0_np_verified = f0_np_all.copy()

    # Build np_panel_250: prefer panel_spectra_df (enveda-np-examples from train.parquet)
    np_panel = pd.DataFrame()
    if panel_spectra_df is not None and len(panel_spectra_df) > 0:
        p_src = panel_spectra_df.copy()
        if panel_df is not None and "molecule" in panel_df.columns:
            panel_mols = set(panel_df["molecule"].dropna().astype(str).str[:14])
            if "inchikey14" in p_src.columns:
                mask = p_src["inchikey14"].astype(str).str[:14].isin(panel_mols)
                if mask.any():
                    p_src = p_src[mask].copy()
        p_std = _standardize_spectrum_rows(p_src)
        np_panel = _group_molecule_spectra(p_std, np_verified_keys=np_verified_keys)
    elif panel_df is not None and len(panel_df) > 0:
        p_raw = panel_df.copy()
        has_spectra_cols = any(c in p_raw.columns for c in ["ms2_mzs", "peaks_mz", "mz"])
        if has_spectra_cols:
            p_std = _standardize_spectrum_rows(p_raw)
            np_panel = _group_molecule_spectra(p_std, np_verified_keys=np_verified_keys)
        elif "molecule" in p_raw.columns:
            # Join metadata-only panel.parquet against train_df if spectra exist there
            p_mols = set(p_raw["molecule"].dropna().astype(str).str[:14])
            if "inchikey14" in train_df.columns:
                matched_tr = train_df[train_df["inchikey14"].astype(str).str[:14].isin(p_mols)].copy()
            else:
                matched_tr = pd.DataFrame()
            if len(matched_tr) > 0:
                if "ingest_lib" in matched_tr.columns:
                    ex_sub = matched_tr[matched_tr["ingest_lib"].astype(str) == "enveda-np-examples"]
                    if len(ex_sub) > 0:
                        matched_tr = ex_sub
                p_std = _standardize_spectrum_rows(matched_tr)
                np_panel = _group_molecule_spectra(p_std, np_verified_keys=np_verified_keys)
            else:
                p_raw["molecule_id"] = p_raw["molecule"].astype(str)
                p_raw["true_ik14"] = p_raw["molecule"].astype(str).str[:14]
                p_raw["raw_ik14"] = p_raw["true_ik14"]
                p_raw["neutral_mass"] = pd.to_numeric(
                    p_raw.get("measured_neutral_mass", p_raw.get("true_mass", 350.0)),
                    errors="coerce",
                ).fillna(350.0)
                p_raw["ingest_lib"] = "enveda-np-examples"
                p_raw["mass_bin"] = p_raw["neutral_mass"].apply(categorize_mass_bin)
                p_raw["polarity_bin"] = "positive"
                np_panel = _group_molecule_spectra(p_raw, np_verified_keys=np_verified_keys)

    return {
        "fold0_np_all": f0_np_all,
        "fold0_np_verified": f0_np_verified,
        "np_panel_250": np_panel,
    }


def load_fpnet_train_keys(fpnet_dir_or_file: Optional[Union[str, Path]]) -> Set[str]:
    """Extract training keys for fold 0 from casmi26-fold-safe-fpnet if present."""
    if not fpnet_dir_or_file:
        return set()
    p = Path(fpnet_dir_or_file)
    search_dirs = [p] if p.is_dir() else [p.parent, p]
    for d in search_dirs:
        for fname in ["SPLIT_AUDIT.json", "train_keys_fold0.json", "MODEL_INPUTS.json", "train_keys.json"]:
            f = d / fname if d.is_dir() else d
            if f.is_file() and f.suffix == ".json":
                try:
                    data = json.loads(f.read_text(encoding="utf-8"))
                    for k in ["training_identity_keys", "train_keys", "keys", "training_keys"]:
                        if k in data and isinstance(data[k], list):
                            return set(str(x)[:14] for x in data[k])
                except Exception:
                    continue
    return set()


def assert_fpnet_leak_free(fold0_queries: pd.DataFrame, fpnet_train_keys: Set[str]) -> None:
    """Verify strictly 0 tautomer-canonical InChIKey14 overlap with FPNet training keys."""
    if not fpnet_train_keys or "true_ik14" not in fold0_queries.columns:
        return
    query_keys = set(fold0_queries["true_ik14"].dropna().astype(str).str[:14])
    overlap = query_keys & fpnet_train_keys
    if overlap:
        raise AssertionError(
            f"[LEAKAGE ALARM] FPNet fold-0 leaks {len(overlap)} molecules: {list(overlap)[:5]}"
        )
    print(f"  [VERIFIED] FPNet fold-0 is strictly leak-free (0 / {len(query_keys)} overlap).")


# ── 5. Candidate Pool & 3-Tier Recall Audit (Bug 3 Fix) ────────────────────────
MASS_ALIASES = ["mass", "mono_mass", "exact_mass", "monoisotopic_mass", "neutral_mono_mass"]
KEY_ALIASES = ["key", "scorer_key", "inchikey14", "ik14"]
SMILES_ALIASES = ["smiles", "normalized_smiles", "smiles_coconut"]


def _resolve_col(columns: Iterable[str], aliases: List[str]) -> Optional[str]:
    col_set = set(columns)
    for alias in aliases:
        if alias in col_set:
            return alias
    return None


class CandidatePool:
    """Mass-sorted candidate pool supporting O(log N) +-ppm window lookup."""

    def __init__(
        self,
        masses: np.ndarray,
        ik14s: List[str],
        smiles: List[str],
        sources: List[str],
        v2_keys: Optional[Set[str]] = None,
    ):
        if len(masses) > 0:
            order = np.argsort(masses)
            self.masses = np.ascontiguousarray(masses[order], dtype=np.float64)
            self.ik14s = [ik14s[i] for i in order]
            self.smiles = [smiles[i] for i in order]
            self.sources = [sources[i] for i in order]
        else:
            self.masses = np.array([], dtype=np.float64)
            self.ik14s = []
            self.smiles = []
            self.sources = []
        self.size = len(self.masses)
        self.key_set: Set[str] = set(self.ik14s)
        self.v2_key_set: Set[str] = set(v2_keys) if v2_keys is not None else set(self.ik14s)

    def query(self, target_mass: float, ppm: float = 10.0) -> Dict[str, Any]:
        """Binary search candidates within +-ppm tolerance."""
        if self.size == 0:
            return {"ik14s": [], "smiles": [], "sources": [], "masses": np.array([], dtype=float), "count": 0}
        tol = target_mass * (ppm * 1e-6)
        left = int(np.searchsorted(self.masses, target_mass - tol, side="left"))
        right = int(np.searchsorted(self.masses, target_mass + tol, side="right"))
        return {
            "ik14s": self.ik14s[left:right],
            "smiles": self.smiles[left:right],
            "sources": self.sources[left:right],
            "masses": self.masses[left:right],
            "count": right - left,
        }


def build_candidate_pool(
    meta_df: pd.DataFrame,
    mass_col: str = "mass",
    key_col: str = "key",
    smiles_col: str = "smiles",
    v2_keys: Optional[Set[str]] = None,
) -> CandidatePool:
    """Build mass-indexed CandidatePool with full alias fallback (incl. smiles_coconut, ik14, mono_mass)."""
    m_col = mass_col if mass_col in meta_df.columns else _resolve_col(meta_df.columns, MASS_ALIASES)
    k_col = key_col if key_col in meta_df.columns else _resolve_col(meta_df.columns, KEY_ALIASES)
    s_col = smiles_col if smiles_col in meta_df.columns else _resolve_col(meta_df.columns, SMILES_ALIASES)

    if m_col is None or k_col is None or s_col is None:
        raise KeyError(
            f"CandidatePool missing required columns (mass={m_col}, key={k_col}, smiles={s_col}) "
            f"in {list(meta_df.columns)}"
        )

    s_series = meta_df[s_col]
    cleaned_str = s_series.astype(str).str.strip()
    valid_mask = s_series.notna() & (cleaned_str != "") & (~cleaned_str.str.lower().isin(["nan", "none"]))
    df_clean = meta_df.loc[valid_mask]

    masses = pd.to_numeric(df_clean[m_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    ik14s = df_clean[k_col].astype(str).str[:14].tolist()
    smiles = df_clean[s_col].astype(str).tolist()
    sources = (
        df_clean["src"].astype(str).tolist()
        if "src" in df_clean.columns
        else ["pool"] * len(df_clean)
    )
    return CandidatePool(masses, ik14s, smiles, sources, v2_keys=v2_keys)


def _normalize_pool_frame(df: pd.DataFrame, default_src: str = "supp") -> Optional[pd.DataFrame]:
    """Normalize mass, key, smiles, and src columns across heterogeneous supplementary pools."""
    if df is None or len(df) == 0:
        return None
    m_col = _resolve_col(df.columns, MASS_ALIASES)
    s_col = _resolve_col(df.columns, SMILES_ALIASES)
    k_col = _resolve_col(df.columns, KEY_ALIASES)
    if m_col is None or s_col is None:
        logging.warning(
            "Skipping pool table (%s): missing mass (%s) or smiles (%s) in cols=%s",
            default_src, m_col, s_col, list(df.columns),
        )
        return None

    out = pd.DataFrame({
        "mass": pd.to_numeric(df[m_col], errors="coerce").fillna(0.0),
        "smiles": df[s_col].astype(str),
        "key": df[k_col].astype(str).str[:14] if k_col else "",
        "src": df["src"].astype(str) if "src" in df.columns else default_src,
    })

    cleaned_smi = out["smiles"].str.strip()
    valid = out["smiles"].notna() & (cleaned_smi != "") & (~cleaned_smi.str.lower().isin(["nan", "none"])) & (out["mass"] > 0)
    out = out.loc[valid].copy()
    if len(out) == 0:
        return None

    missing_k = out["key"].isna() | (out["key"] == "") | (out["key"].str.lower().isin(["nan", "none"]))
    if missing_k.any():
        out.loc[missing_k, "key"] = [fast_ik14(s) for s in out.loc[missing_k, "smiles"]]
    return out


def assemble_casmi_superpool(
    v2_pool_df: Union[pd.DataFrame, str, Path],
    supp_paths_or_dfs: Optional[List[Union[pd.DataFrame, str, Path]]] = None,
    queries_df: Optional[pd.DataFrame] = None,
) -> CandidatePool:
    """
    Unify v2_pool with supplementary databases (coconut_index, natural_products, ext_mass, etc.).
    Supports 'smiles_coconut', 'inchikey14'/'ik14'/'scorer_key', and 'mono_mass'.
    Tracks v2_pool keys separately in pool.v2_key_set.
    """
    frames: List[pd.DataFrame] = []
    v2_keys: Set[str] = set()

    if v2_pool_df is not None:
        v2_base = (
            pd.read_parquet(v2_pool_df)
            if isinstance(v2_pool_df, (str, Path)) and Path(v2_pool_df).exists()
            else (v2_pool_df if isinstance(v2_pool_df, pd.DataFrame) else None)
        )
        norm_v2 = _normalize_pool_frame(v2_base, default_src="v2_pool") if v2_base is not None else None
        if norm_v2 is not None:
            v2_keys = set(norm_v2["key"].dropna().astype(str))
            frames.append(norm_v2)

    min_q_mass, max_q_mass = None, None
    if queries_df is not None and len(queries_df) > 0 and "neutral_mass" in queries_df.columns:
        valid_m = pd.to_numeric(queries_df["neutral_mass"], errors="coerce").dropna().values
        if len(valid_m) > 0:
            min_q_mass = float(np.min(valid_m)) * (1.0 - 25e-6)
            max_q_mass = float(np.max(valid_m)) * (1.0 + 25e-6)

    wanted_cols = list(dict.fromkeys(MASS_ALIASES + KEY_ALIASES + SMILES_ALIASES + ["src"]))
    for item in (supp_paths_or_dfs or []):
        if item is None:
            continue
        cur = None
        src_name = "supp"
        if isinstance(item, (str, Path)):
            p_item = Path(item)
            if not p_item.exists():
                continue
            src_name = p_item.stem
            try:
                if p_item.suffix.lower() == ".csv":
                    hdr = list(pd.read_csv(p_item, nrows=0).columns)
                    use = [c for c in wanted_cols if c in hdr]
                    cur = pd.read_csv(p_item, usecols=use or None)
                else:
                    schema = list(pq.ParquetFile(str(p_item)).schema_arrow.names) if HAS_PYARROW else None
                    avail = [c for c in wanted_cols if c in schema] if schema else None
                    cur = pd.read_parquet(p_item, columns=avail or None)
            except Exception as exc:
                logging.warning("Failed to read supplementary pool %s: %s", p_item, exc)
                continue
        elif isinstance(item, pd.DataFrame):
            cur = item

        norm_supp = _normalize_pool_frame(cur, default_src=src_name) if cur is not None else None
        del cur
        if norm_supp is not None and min_q_mass is not None and max_q_mass is not None:
            norm_supp = norm_supp[(norm_supp["mass"] >= min_q_mass) & (norm_supp["mass"] <= max_q_mass)]
        if norm_supp is not None and len(norm_supp) > 0:
            frames.append(norm_supp)
        gc.collect()

    if not frames:
        return CandidatePool(np.array([], dtype=np.float64), [], [], [], v2_keys=v2_keys)

    combined = pd.concat(frames, ignore_index=True)
    del frames
    gc.collect()

    combined = combined.drop_duplicates(subset=["key"], keep="first")
    pool = build_candidate_pool(combined, mass_col="mass", key_col="key", smiles_col="smiles", v2_keys=v2_keys)
    del combined
    gc.collect()
    return pool


def _decode_key_element(k: Any) -> str:
    """Decode fixed-length bytes (|S14) or string key cleanly to 14-char string."""
    if isinstance(k, (bytes, np.bytes_)):
        return bytes(k).decode("ascii", errors="ignore").rstrip("\x00")[:14]
    return str(k)[:14]


def audit_3tier_pool_recall(
    queries_df: pd.DataFrame,
    v2_pool: Optional[CandidatePool],
    superpool: CandidatePool,
    pc_mass_path: Optional[Union[str, Path]] = None,
    pc_keys_path: Optional[Union[str, Path]] = None,
    ppm: float = 10.0,
) -> Dict[str, Any]:
    """
    Audit 3-tier candidate recall ceiling:
      Tier 1: v2_pool
      Tier 2: SuperPool (v2_pool + coconut_index + natural_products + ext_mass + delta + growth)
      Tier 3: SuperPool + PubChem mmap (pc_mass.npy + pc_ik14.npy dtype=|S14)
    Sorts queries by neutral_mass ascending so PubChem mmap scans are sequential (not random seeks),
    and returns per-query hit flags ('per_query_hits') so subsets (e.g. fold0_np_verified) can slice
    without re-scanning disk.
    """
    total = len(queries_df)
    if total == 0:
        return {
            "queries": 0, "tier1_hits": 0, "tier2_hits": 0, "tier3_hits": None,
            "tier1_v2_recall": 0.0, "tier2_superpool_recall": 0.0, "tier3_pubchem_recall": None,
            "tier3_pubchem_mass_covered_queries": 0, "starved_under_50": 0,
            "per_query_hits": {},
        }

    p_mass = Path(pc_mass_path) if pc_mass_path else None
    p_keys = Path(pc_keys_path) if pc_keys_path else None
    if p_mass and p_mass.exists() and (p_keys is None or not p_keys.exists()):
        for cand in ["pc_ik14.npy", "pc_keys.npy", "pc_inchikey14.npy"]:
            sib = p_mass.parent / cand
            if sib.exists():
                p_keys = sib
                break

    mass_arr = None
    if p_mass and p_mass.exists():
        try:
            mass_arr = np.load(str(p_mass), mmap_mode="r")
        except Exception:
            mass_arr = np.load(str(p_mass), allow_pickle=True)

    keys_arr = None
    if p_keys and p_keys.exists():
        try:
            keys_arr = np.load(str(p_keys), mmap_mode="r")
        except Exception:
            keys_arr = np.load(str(p_keys), allow_pickle=True)

    t1_hits, t2_hits, t3_mass_covered, starved = 0, 0, 0, 0
    has_pc_keys = keys_arr is not None
    t3_hits: Optional[int] = 0 if has_pc_keys else None
    is_bytes_keys = keys_arr is not None and keys_arr.dtype.kind == "S"

    # Sort by neutral_mass ascending for sequential mmap reads
    if "neutral_mass" in queries_df.columns:
        work_df = queries_df.sort_values("neutral_mass", ascending=True, kind="mergesort")
    else:
        work_df = queries_df

    per_query_hits: Dict[str, Tuple[bool, bool, Optional[bool], bool, bool]] = {}
    has_mid = "molecule_id" in work_df.columns

    for q_i, (_, row) in enumerate(work_df.iterrows()):
        mid = str(row["molecule_id"]) if has_mid else str(q_i)
        nm = float(row.get("neutral_mass", 200.0))
        true_k = str(row.get("true_ik14", ""))[:14]
        raw_k = str(row.get("raw_ik14", ""))[:14]
        query_keys = {k for k in (true_k, raw_k) if k}

        c_sp = superpool.query(nm, ppm=ppm)
        is_starved = c_sp["count"] < 50
        if is_starved:
            starved += 1

        if v2_pool is not None:
            c_v2 = v2_pool.query(nm, ppm=ppm)
            hit_v2 = bool(query_keys & set(c_v2["ik14s"]))
        else:
            hit_v2 = bool(query_keys & (set(c_sp["ik14s"]) & superpool.v2_key_set))

        hit_sp = bool(query_keys & set(c_sp["ik14s"]))
        if hit_v2:
            t1_hits += 1
        if hit_sp:
            t2_hits += 1

        pc_cnt, left, right = 0, 0, 0
        if mass_arr is not None:
            tol = nm * (ppm * 1e-6)
            left = int(np.searchsorted(mass_arr, nm - tol, side="left"))
            right = int(np.searchsorted(mass_arr, nm + tol, side="right"))
            pc_cnt = max(0, right - left)

        mass_cov = bool(hit_sp or pc_cnt > 0)
        if mass_cov:
            t3_mass_covered += 1

        hit_t3: Optional[bool] = None
        if keys_arr is not None and t3_hits is not None:
            if hit_sp:
                hit_t3 = True
            elif pc_cnt > 0 and query_keys:
                cand_slice = keys_arr[left:right]
                if is_bytes_keys:
                    hit_t3 = any(
                        bool(np.any(cand_slice == np.bytes_(qk.encode("ascii", errors="ignore"))))
                        for qk in query_keys
                    )
                else:
                    hit_t3 = any(_decode_key_element(k) in query_keys for k in cand_slice)
            else:
                hit_t3 = False
            if hit_t3:
                t3_hits += 1

        per_query_hits[mid] = (hit_v2, hit_sp, hit_t3, mass_cov, is_starved)

    return {
        "queries": total,
        "tier1_hits": t1_hits,
        "tier2_hits": t2_hits,
        "tier3_hits": t3_hits,
        "tier1_v2_recall": round(t1_hits / total * 100.0, 2),
        "tier2_superpool_recall": round(t2_hits / total * 100.0, 2),
        "tier3_pubchem_recall": round(t3_hits / total * 100.0, 2) if t3_hits is not None else None,
        "tier3_pubchem_mass_covered_queries": t3_mass_covered,
        "starved_under_50": starved,
        "per_query_hits": per_query_hits,
    }


def slice_3tier_recall_audit(
    full_audit: Dict[str, Any],
    subset_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Slice 3-tier recall metrics for a subset (e.g. fold0_np_verified) without rescanning PubChem mmap."""
    per_q = full_audit.get("per_query_hits", {})
    if len(subset_df) == 0 or not per_q:
        return {
            "queries": 0, "tier1_hits": 0, "tier2_hits": 0,
            "tier3_hits": 0 if full_audit.get("tier3_hits") is not None else None,
            "tier1_v2_recall": 0.0, "tier2_superpool_recall": 0.0,
            "tier3_pubchem_recall": 0.0 if full_audit.get("tier3_hits") is not None else None,
            "tier3_pubchem_mass_covered_queries": 0, "starved_under_50": 0,
        }

    mids = [str(m) for m in subset_df["molecule_id"]] if "molecule_id" in subset_df.columns else [str(i) for i in range(len(subset_df))]
    matched = [per_q[m] for m in mids if m in per_q]
    total = len(matched)
    if total == 0:
        return slice_3tier_recall_audit({"per_query_hits": {}, "tier3_hits": full_audit.get("tier3_hits")}, pd.DataFrame())

    t1 = sum(1 for r in matched if r[0])
    t2 = sum(1 for r in matched if r[1])
    has_t3 = full_audit.get("tier3_hits") is not None and any(r[2] is not None for r in matched)
    t3: Optional[int] = sum(1 for r in matched if r[2]) if has_t3 else None
    mcov = sum(1 for r in matched if r[3])
    stv = sum(1 for r in matched if r[4])
    return {
        "queries": total,
        "tier1_hits": t1,
        "tier2_hits": t2,
        "tier3_hits": t3,
        "tier1_v2_recall": round(t1 / total * 100.0, 2),
        "tier2_superpool_recall": round(t2 / total * 100.0, 2),
        "tier3_pubchem_recall": round(t3 / total * 100.0, 2) if t3 is not None else None,
        "tier3_pubchem_mass_covered_queries": mcov,
        "starved_under_50": stv,
    }


# ── 6. Metrics, Bootstrapping & Complementarity ────────────────────────────────
def calc_mrr25(ranked_ik14s: List[str], true_ik14: str) -> float:
    """Compute Reciprocal Rank at 25 with deduplication."""
    if not true_ik14:
        return 0.0
    seen: Set[str] = set()
    deduped: List[str] = []
    for k in ranked_ik14s:
        if k and k not in seen:
            seen.add(k)
            deduped.append(k)
            if len(deduped) >= 25:
                break
    for rank, k in enumerate(deduped, 1):
        if k == true_ik14:
            return 1.0 / rank
    return 0.0


def evaluate_predictions(predictions: Dict[str, List[str]], truths: Dict[str, str]) -> Dict[str, Any]:
    """Compute MRR@25, Top-1, Top-5, Top-25, and per-query reciprocal ranks."""
    rr_list, top1_list, top5_list, top25_list = [], [], [], []
    per_query_rr: Dict[str, float] = {}
    for mid in sorted(truths.keys()):
        rr = calc_mrr25(predictions.get(mid, []), truths[mid])
        rr_list.append(rr)
        per_query_rr[mid] = rr
        top1_list.append(1.0 if rr == 1.0 else 0.0)
        top5_list.append(1.0 if rr >= 0.20 else 0.0)
        top25_list.append(1.0 if rr > 0.0 else 0.0)

    if not truths:
        return {"mrr25": 0.0, "top1": 0.0, "top5": 0.0, "top25": 0.0, "per_query_rr": {}}
    return {
        "mrr25": float(np.mean(rr_list)),
        "top1": float(np.mean(top1_list)),
        "top5": float(np.mean(top5_list)),
        "top25": float(np.mean(top25_list)),
        "per_query_rr": per_query_rr,
    }


def paired_bootstrap_ci(
    scores_a: Union[List[float], Dict[str, float]],
    scores_b: Optional[Union[List[float], Dict[str, float]]] = None,
    n_boot: int = 1000,
    seed: int = 42,
    query_order: Optional[List[str]] = None,
) -> Dict[str, Tuple[float, float]]:
    """Compute paired 95% bootstrap confidence intervals."""
    if isinstance(scores_a, dict):
        keys = query_order or sorted(scores_a.keys())
        arr_a = np.array([scores_a.get(k, 0.0) for k in keys], dtype=float)
        if scores_b is not None:
            arr_b = np.array(
                [scores_b.get(k, 0.0) if isinstance(scores_b, dict) else scores_b[i] for i, k in enumerate(keys)],
                dtype=float,
            )
        else:
            arr_b = None
    else:
        arr_a = np.asarray(scores_a, dtype=float)
        arr_b = np.asarray(scores_b, dtype=float) if scores_b is not None else None

    n = len(arr_a)
    if n == 0:
        return {"ci_a": (0.0, 0.0), "ci_delta": (0.0, 0.0)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots_a = np.mean(arr_a[idx], axis=1)
    ci_a = (float(np.percentile(boots_a, 2.5)), float(np.percentile(boots_a, 97.5)))
    if arr_b is not None and len(arr_b) == n:
        boots_delta = np.mean(arr_a[idx] - arr_b[idx], axis=1)
        ci_delta = (float(np.percentile(boots_delta, 2.5)), float(np.percentile(boots_delta, 97.5)))
    else:
        ci_delta = (0.0, 0.0)
    return {"ci_a": ci_a, "ci_delta": ci_delta}


def compute_win_loss_tie(
    rr_a: Dict[str, float],
    rr_b: Dict[str, float],
    query_order: Optional[List[str]] = None,
) -> Dict[str, int]:
    """Calculate Rank-1 win, loss, and tie counts."""
    wins, losses, ties = 0, 0, 0
    for mid in (query_order or sorted(set(rr_a.keys()) | set(rr_b.keys()))):
        a_r1 = rr_a.get(mid, 0.0) == 1.0
        b_r1 = rr_b.get(mid, 0.0) == 1.0
        if a_r1 and not b_r1:
            wins += 1
        elif b_r1 and not a_r1:
            losses += 1
        else:
            ties += 1
    return {"win": wins, "loss": losses, "tie": ties}


def compute_complementarity_matrix(
    channel_preds: Dict[str, Dict[str, List[str]]],
    truths: Dict[str, str],
) -> pd.DataFrame:
    """Count Top-25 hits uniquely recovered by column channel that row channel missed."""
    channels = [k for k, v in channel_preds.items() if v]
    mat = np.zeros((len(channels), len(channels)), dtype=int)
    hits = {
        ch: {mid for mid, tk in truths.items() if calc_mrr25(channel_preds[ch].get(mid, []), tk) > 0.0}
        for ch in channels
    }
    for i, ca in enumerate(channels):
        for j, cb in enumerate(channels):
            mat[i, j] = len(hits[cb] - hits[ca])
    return pd.DataFrame(mat, index=channels, columns=channels)


def compute_spearman_correlation(scores_dict: Dict[str, np.ndarray]) -> pd.DataFrame:
    """Compute pairwise Spearman rank correlation across channel score arrays."""
    names = [k for k, v in scores_dict.items() if v is not None and len(v) > 0]
    corr = np.zeros((len(names), len(names)), dtype=float)
    for i, n1 in enumerate(names):
        for j, n2 in enumerate(names):
            if i == j:
                corr[i, j] = 1.0
            else:
                s1, s2 = scores_dict[n1], scores_dict[n2]
                m = min(len(s1), len(s2))
                if m > 2:
                    rho, _ = stats.spearmanr(s1[:m], s2[:m])
                    corr[i, j] = round(float(rho), 4) if not math.isnan(rho) else 0.0
    return pd.DataFrame(corr, index=names, columns=names)


# ── 7. Safe AST/Importlib Module Loader (Bugs 4 & 5) ───────────────────────────
def _safe_load_python_module(
    py_path: Union[str, Path],
    module_name: str,
    extra_sys_paths: Optional[List[Union[str, Path]]] = None,
) -> types.ModuleType:
    """
    Load a Python script cleanly via ast + ModuleType without running
    `if __name__ == '__main__':` blocks or top-level CLI entrypoints.
    """
    p = Path(py_path)
    if not p.is_file():
        raise FileNotFoundError(f"Python file not found: {p}")

    for ep in [p.parent] + list(extra_sys_paths or []):
        if ep and str(ep) not in sys.path:
            sys.path.insert(0, str(ep))

    src = p.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(src, filename=str(p))

    filtered_body = []
    for node in tree.body:
        # Strip `if __name__ == "__main__": ...`
        if isinstance(node, ast.If):
            test = node.test
            if (
                isinstance(test, ast.Compare)
                and isinstance(test.left, ast.Name)
                and test.left.id == "__name__"
                and any(
                    isinstance(c, ast.Constant) and c.value == "__main__"
                    for c in test.comparators
                )
            ):
                continue
        # Strip top-level bare calls like main() / sys.exit(...) / parse_args()
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            fn = node.value.func
            fn_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if fn_name in {"main", "exit", "parse_args", "run_cli"}:
                continue
        filtered_body.append(node)

    tree.body = filtered_body
    ast.fix_missing_locations(tree)

    mod = types.ModuleType(module_name)
    mod.__file__ = str(p)
    mod.__package__ = ""
    sys.modules[module_name] = mod
    code_obj = compile(tree, str(p), "exec")
    exec(code_obj, mod.__dict__)
    return mod


def _describe_module_signatures(
    mod: Optional[types.ModuleType] = None,
    py_path: Optional[Union[str, Path]] = None,
) -> str:
    """Return discovered class __init__/forward and function signatures for diagnostics."""
    lines: List[str] = []
    if mod is not None:
        for cname, cls_ in inspect.getmembers(mod, inspect.isclass):
            if cls_.__module__ != mod.__name__:
                continue
            try:
                init_sig = str(inspect.signature(cls_.__init__))
            except Exception:
                init_sig = "(?)"
            fwd_sig = ""
            if hasattr(cls_, "forward"):
                try:
                    fwd_sig = f" | forward{inspect.signature(cls_.forward)}"
                except Exception:
                    fwd_sig = " | forward(?)"
            lines.append(f"  class {cname}{init_sig}{fwd_sig}")
        for fname, fn in inspect.getmembers(mod, inspect.isfunction):
            if fn.__module__ != mod.__name__:
                continue
            try:
                lines.append(f"  def {fname}{inspect.signature(fn)}")
            except Exception:
                lines.append(f"  def {fname}(?)")
    elif py_path and Path(py_path).is_file():
        try:
            tree = ast.parse(Path(py_path).read_text(encoding="utf-8", errors="replace"))
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    methods = [
                        f"{m.name}({', '.join(a.arg for a in m.args.args)})"
                        for m in node.body if isinstance(m, ast.FunctionDef) and m.name in ("__init__", "forward")
                    ]
                    lines.append(f"  class {node.name}: {'; '.join(methods)}")
                elif isinstance(node, ast.FunctionDef):
                    args = ", ".join(a.arg for a in node.args.args)
                    lines.append(f"  def {node.name}({args})")
        except Exception as exc:
            lines.append(f"  <AST inspect failed: {exc}>")
    return "\n".join(lines) if lines else "  <no classes or functions discovered>"


# ── 8. Spectrum Models (v1 & v80) ──────────────────────────────────────────────
def z_score_scale(values: np.ndarray) -> np.ndarray:
    """Zero-mean unit-variance scaling with zero-variance guard."""
    if len(values) == 0:
        return values
    std = float(np.std(values))
    if std < 1e-6:
        return np.zeros_like(values)
    return (values - float(np.mean(values))) / std


def blend_z_scores(score_a: np.ndarray, score_b: np.ndarray, weight_a: float = 0.5) -> np.ndarray:
    """Ensemble two score arrays via z-score scaling."""
    return weight_a * z_score_scale(score_a) + (1.0 - weight_a) * z_score_scale(score_b)


if HAS_TORCH:
    class SpectrumCandidateModel(nn.Module):
        """Fallback PyTorch SpectrumCandidateModel matching v1/v80 architecture."""

        def __init__(self, cfg: Optional[Dict[str, Any]] = None):
            super().__init__()
            cfg = cfg or {}
            self.d_model = int(cfg.get("width", 192))
            self.n_heads = int(cfg.get("heads", 6))
            self.n_layers = int(cfg.get("layers", 3))
            self.fp_bits = int(cfg.get("fp_bits", 2048))
            self.temperature = float(cfg.get("temperature", 0.1))
            self.fp_score_weight = float(cfg.get("fp_score_weight", 1.0))

            self.peak_emb = nn.Linear(2, self.d_model)
            self.meta_emb = nn.Linear(4, self.d_model)
            self.adduct_emb = nn.Embedding(32, self.d_model)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.d_model, nhead=self.n_heads,
                dim_feedforward=self.d_model * 4, batch_first=True,
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=self.n_layers)
            self.mol_mlp = nn.Sequential(
                nn.Linear(self.fp_bits, self.d_model * 2),
                nn.ReLU(),
                nn.Linear(self.d_model * 2, self.d_model),
            )
            self.fp_head = nn.Linear(self.d_model, self.fp_bits)

        def encode_molecules(self, F: torch.Tensor) -> torch.Tensor:
            return F_nn.normalize(self.mol_mlp(F), p=2, dim=-1)

        def encode_spectra(
            self, x: torch.Tensor, lengths: torch.Tensor, meta: torch.Tensor, adduct: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            h = self.peak_emb(x)
            m = self.meta_emb(meta).unsqueeze(1) + self.adduct_emb(torch.clamp(adduct, 0, 31)).unsqueeze(1)
            out = self.transformer(torch.cat([m, h], dim=1))
            z = F_nn.normalize(out[:, 0, :], p=2, dim=-1)
            p = torch.sigmoid(self.fp_head(z))
            return z, p
else:
    class SpectrumCandidateModel:  # type: ignore
        def __init__(self, *args, **kwargs):
            pass


@lru_cache(maxsize=250_000)
def _calc_cached_structure_fp(smi: str, bits: int) -> Tuple[int, ...]:
    """Compute and cache on-bit indices of Morgan fingerprint for unique SMILES."""
    if not HAS_RDKIT or not smi:
        return ()
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            bv = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=bits)
            return tuple(bv.GetOnBits())
    except Exception:
        pass
    return ()


class FeatureHandler:
    """Spectrum and molecular feature extraction for spectrum models."""

    def __init__(self, fp_bits: int = 2048):
        self.fp_bits = fp_bits

    def structure(self, smi: str, fp_bits: Optional[int] = None) -> Tuple[Any, np.ndarray]:
        bits = fp_bits or self.fp_bits
        arr = np.zeros((bits,), dtype=np.float32)
        if not smi:
            return None, arr
        for b in _calc_cached_structure_fp(smi, bits):
            if b < bits:
                arr[b] = 1.0
        return None, arr

    def peaks(
        self, mzs: Any, intensities: Any, precursor_mz: float, max_peaks: int = 60, min_peaks: int = 3
    ) -> Tuple[np.ndarray, int]:
        pk_tensor = np.zeros((max_peaks, 2), dtype=np.float32)
        if mzs is None:
            return pk_tensor, 0
        try:
            if isinstance(mzs, (list, np.ndarray)) and len(mzs) > 0:
                if isinstance(mzs[0], (list, tuple)) and len(mzs[0]) == 2:
                    raw_m = [float(x[0]) for x in mzs]
                    raw_i = [float(x[1]) for x in mzs]
                else:
                    raw_m = [float(x) for x in mzs]
                    raw_i = [float(x) for x in intensities] if intensities is not None else [1.0] * len(raw_m)
            else:
                return pk_tensor, 0
        except Exception:
            return pk_tensor, 0

        valid = [(m, i) for m, i in zip(raw_m, raw_i) if m <= precursor_mz + 5.0 and i > 0]
        if len(valid) < min_peaks:
            return pk_tensor, 0
        valid.sort(key=lambda x: -x[1])
        top = sorted(valid[:max_peaks], key=lambda x: x[0])
        max_it = max(x[1] for x in top) if top else 1.0
        for idx, (m, it) in enumerate(top):
            pk_tensor[idx, 0] = float(m)
            pk_tensor[idx, 1] = float(math.sqrt(it / max_it))
        return pk_tensor, len(top)

    def metadata(self, precursor_mz: float, adduct: str, polarity: str, ce: float) -> Tuple[np.ndarray, int]:
        pol_val = 1.0 if "pos" in str(polarity).lower() or "+" in str(polarity) else -1.0
        ce_val = float(ce) if ce is not None else 20.0
        meta = np.array([float(precursor_mz), pol_val, ce_val, 0.0], dtype=np.float32)
        add_map = {"[M+H]+": 1, "[M-H]-": 2, "[M+Na]+": 3, "[M+K]+": 4, "[M+NH4]+": 5}
        return meta, add_map.get(str(adduct).strip(), 0)


def load_spectrum_model(
    bundle_path: Union[str, Path],
    checkpoint_name: str = "final_model.pt",
    device: Optional[str] = None,
    code_bundle_path: Optional[Union[str, Path]] = None,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Load spectrum model (v1 or v80) and verify strict state_dict compatibility."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required to load spectrum model.")
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    bp = Path(bundle_path)
    cfg: Dict[str, Any] = {
        "width": 192, "heads": 6, "layers": 3, "fp_bits": 2048,
        "temperature": 0.1, "fp_score_weight": 1.0, "max_peaks": 60, "min_peaks": 3,
    }
    for cfg_fn in ["config.json", "config_used.json"]:
        cf_path = bp / cfg_fn
        if cf_path.is_file():
            try:
                cfg.update(json.loads(cf_path.read_text(encoding="utf-8")))
            except Exception:
                pass
    if code_bundle_path is not None:
        cbp = Path(code_bundle_path)
        for cfg_fn in ["config.json", "config_used.json"]:
            cf_path = cbp / cfg_fn
            if cf_path.is_file():
                try:
                    for k, v in json.loads(cf_path.read_text(encoding="utf-8")).items():
                        cfg.setdefault(k, v)
                except Exception:
                    pass

    code_dir = None
    if (bp / "model.py").is_file() and (bp / "features.py").is_file():
        code_dir = bp
    elif code_bundle_path is not None and (Path(code_bundle_path) / "model.py").is_file():
        code_dir = Path(code_bundle_path)

    feat_handler: Any = FeatureHandler(fp_bits=cfg.get("fp_bits", 2048))
    if code_dir is not None:
        try:
            pkg = f"_casmi_pkg_{abs(hash(str(code_dir)))}"
            p_mod = types.ModuleType(pkg)
            p_mod.__path__ = [str(code_dir)]
            sys.modules[pkg] = p_mod
            for name in ["features", "model"]:
                spec = importlib.util.spec_from_file_location(f"{pkg}.{name}", code_dir / f"{name}.py")
                if spec is None or spec.loader is None:
                    raise ImportError(f"Cannot load {name} from {code_dir}")
                mod = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = mod
                spec.loader.exec_module(mod)
            model = sys.modules[f"{pkg}.model"].SpectrumCandidateModel(cfg).to(dev)
            feat_handler = sys.modules[f"{pkg}.features"]
        except Exception as exc:
            print(f"[Warning] Bundle load from {code_dir} failed ({exc}); using fallback.")
            model = SpectrumCandidateModel(cfg).to(dev)
    else:
        model = SpectrumCandidateModel(cfg).to(dev)

    ckpt_file = bp / checkpoint_name
    if not ckpt_file.is_file():
        pts = list(bp.glob("*.pt")) + list(bp.glob("*.pth"))
        if pts:
            ckpt_file = pts[0]
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Checkpoint '{checkpoint_name}' not found in {bp}")

    ck = torch.load(ckpt_file, map_location=dev, weights_only=False)
    sd = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
    cleaned_sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    incompat = model.load_state_dict(cleaned_sd, strict=False)
    if incompat.missing_keys or incompat.unexpected_keys:
        raise RuntimeError(
            f"State dict mismatch loading {ckpt_file}: "
            f"missing={incompat.missing_keys[:3]}, unexpected={incompat.unexpected_keys[:3]}"
        )
    model.eval()
    return model, feat_handler, cfg


@_no_grad
def batch_score_spectrum_model(
    model: Any,
    feat_handler: Any,
    cfg: Dict[str, Any],
    query_spectra: List[Dict[str, Any]],
    candidate_smiles: List[str],
    device: Optional[str] = None,
    batch_size: int = 64,
    fp_cache: Optional[Dict[Any, np.ndarray]] = None,
    cand_chunk_size: int = 2048,
) -> np.ndarray:
    """Score candidate SMILES against replicate spectra using bit-packed FP cache & GPU autocast."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if not candidate_smiles:
        return np.array([], dtype=float)
    if hasattr(model, "eval"):
        model.eval()

    fp_bits = int(cfg.get("fp_bits", 2048))
    temp = float(cfg.get("temperature", 0.1))
    w_fp = float(cfg.get("fp_score_weight", 1.0))
    max_pk = int(cfg.get("max_peaks", 60))
    min_pk = int(cfg.get("min_peaks", 3))

    records = []
    for spec in query_spectra:
        try:
            mzs, ints = spec.get("mzs"), spec.get("intensities")
            pmz = _safe_float(spec.get("precursor_mz"), default=200.0)
            raw_ce = spec.get("collision_energy")
            ce = parse_collision_energy(raw_ce, default=20.0) if isinstance(raw_ce, (list, tuple, np.ndarray, pd.Series)) else _safe_float(raw_ce, default=20.0)
            adduct = str(spec.get("adduct") or "[M+H]+")
            pol = parse_polarity(spec.get("polarity", "positive"))
            if hasattr(feat_handler, "peaks"):
                pk, n = feat_handler.peaks(mzs, ints, pmz, max_pk)
                meta, add_idx = feat_handler.metadata(pmz, adduct, pol, ce)
            else:
                fh = FeatureHandler(fp_bits)
                pk, n = fh.peaks(mzs, ints, pmz, max_pk, min_pk)
                meta, add_idx = fh.metadata(pmz, adduct, pol, ce)
        except (ValueError, TypeError):
            continue
        if n >= min_pk:
            records.append((pk, n, meta, add_idx))

    if not records:
        return np.zeros(len(candidate_smiles), dtype=float)

    z_batches, p_batches = [], []
    use_amp = str(dev).startswith("cuda") and torch.cuda.is_available()
    for st in range(0, len(records), batch_size):
        b = records[st:st + batch_size]
        x_t = torch.tensor(np.stack([v[0] for v in b]), device=dev, dtype=torch.float32)
        l_t = torch.tensor([v[1] for v in b], device=dev, dtype=torch.long)
        m_t = torch.tensor(np.stack([v[2] for v in b]), device=dev, dtype=torch.float32)
        a_t = torch.tensor([v[3] for v in b], device=dev, dtype=torch.long)
        if use_amp:
            with torch.autocast("cuda", dtype=torch.float16):
                z_b, p_b = model.encode_spectra(x_t, l_t, m_t, a_t)
        else:
            z_b, p_b = model.encode_spectra(x_t, l_t, m_t, a_t)
        z_batches.append(z_b)
        p_batches.append(p_b)

    Z = torch.cat(z_batches, dim=0)
    P = torch.cat(p_batches, dim=0)

    chunk_scores: List[np.ndarray] = []
    step = max(1, cand_chunk_size)
    n_bytes = (fp_bits + 7) // 8
    fh_local = feat_handler if hasattr(feat_handler, "structure") else FeatureHandler(fp_bits)

    def _compute_spec_fp(s: str) -> np.ndarray:
        try:
            res = fh_local.structure(s, fp_bits)
            fp_arr = res[-1] if isinstance(res, tuple) else res
            if fp_arr is None or not isinstance(fp_arr, np.ndarray):
                fp_arr = np.zeros((fp_bits,), dtype=np.float32)
        except Exception:
            fp_arr = np.zeros((fp_bits,), dtype=np.float32)
        return np.packbits((fp_arr > 0.5).astype(np.uint8))

    for st in range(0, len(candidate_smiles), step):
        sub_smiles = candidate_smiles[st:st + step]
        uncached_indices: List[int] = []
        uncached_smiles: List[str] = []
        packed_chunk: List[Optional[np.ndarray]] = [None] * len(sub_smiles)

        for j, s in enumerate(sub_smiles):
            ck = (fp_bits, s)
            packed = fp_cache.get(ck) if fp_cache is not None else None
            if packed is not None and isinstance(packed, np.ndarray) and packed.dtype == np.uint8 and len(packed) == n_bytes:
                packed_chunk[j] = packed
            else:
                uncached_indices.append(j)
                uncached_smiles.append(s)

        if uncached_smiles:
            if len(uncached_smiles) > 4:
                computed = list(_get_fp_executor().map(_compute_spec_fp, uncached_smiles))
            else:
                computed = [_compute_spec_fp(s) for s in uncached_smiles]
            for j, s, packed in zip(uncached_indices, uncached_smiles, computed):
                packed_chunk[j] = packed
                if fp_cache is not None:
                    fp_cache[(fp_bits, s)] = packed

        F_np = np.unpackbits(np.stack(packed_chunk), axis=1)[:, :fp_bits].astype(np.float32)
        F_chunk = torch.tensor(F_np, device=dev, dtype=torch.float32)
        if use_amp:
            with torch.autocast("cuda", dtype=torch.float16):
                M_chunk = model.encode_molecules(F_chunk)
        else:
            M_chunk = model.encode_molecules(F_chunk)

        cos_chunk = Z.float() @ M_chunk.float().T
        fp_chunk = (P.float() @ F_chunk.float().T) / float(fp_bits)
        combined = cos_chunk / temp + w_fp * fp_chunk
        chunk_scores.append(combined.mean(dim=0).cpu().numpy().astype(float))

    return np.concatenate(chunk_scores, axis=0) if chunk_scores else np.array([], dtype=float)


# ── 9. FPNet Fold-0 Loader & GPU Scorer (Bug 4 Fix) ────────────────────────────
class FPNetBundle:
    """Container for loaded FPNet fold-0 model and optional helper functions."""

    def __init__(
        self,
        model: Any,
        nbits: int,
        fp_bits: Optional[np.ndarray] = None,
        eval_mod: Optional[types.ModuleType] = None,
        casmi_chem: Optional[Any] = None,
        casmi_fpnet: Optional[Any] = None,
        casmi_spectra: Optional[Any] = None,
    ):
        self.model = model
        self.nbits = int(nbits)
        self.fp_bits = fp_bits
        self.eval_mod = eval_mod
        self.casmi_chem = casmi_chem
        self.casmi_fpnet = casmi_fpnet
        self.casmi_spectra = casmi_spectra


def _instantiate_from_module(mod: types.ModuleType, ckpt: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
    """Inspect nn.Module subclasses or builder functions in eval_ckpt.py and instantiate."""
    sd = ckpt.get("model", ckpt.get("state_dict", ckpt))
    if not isinstance(sd, dict):
        raise TypeError(f"Expected state_dict mapping inside checkpoint, got {type(sd).__name__}")
    cleaned_sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}

    # 1. Try explicit builder functions if present
    for fn_name in ["build_model", "load_model", "make_model", "create_model"]:
        fn = getattr(mod, fn_name, None)
        if callable(fn):
            sig = inspect.signature(fn)
            kwargs: Dict[str, Any] = {}
            for pname in sig.parameters:
                if pname in ckpt:
                    kwargs[pname] = ckpt[pname]
                elif pname in ("cfg", "config"):
                    kwargs[pname] = ckpt
                elif pname == "args" and "args" in ckpt:
                    kwargs[pname] = ckpt["args"]
            try:
                m = fn(**kwargs)
                if isinstance(m, nn.Module):
                    incompat = m.load_state_dict(cleaned_sd, strict=False)
                    if not incompat.missing_keys and not incompat.unexpected_keys:
                        return m, cleaned_sd
            except Exception:
                pass

    # 2. Try every nn.Module subclass defined in eval_ckpt.py
    candidates = [
        obj for _, obj in inspect.getmembers(mod, inspect.isclass)
        if issubclass(obj, nn.Module) and obj is not nn.Module
    ]
    # Prefer classes defined directly in eval_ckpt.py first
    candidates.sort(key=lambda c: (0 if c.__module__ == mod.__name__ else 1, c.__name__))

    errors = []
    args_dict = vars(ckpt["args"]) if isinstance(ckpt.get("args"), argparse_ns_types()) else (ckpt.get("args") if isinstance(ckpt.get("args"), dict) else {})
    merged_meta = {**args_dict, **{k: v for k, v in ckpt.items() if k not in ("model", "state_dict", "args")}}
    alias_map = {
        "nbits": ["nbits", "n_bits", "out_dim", "fp_bits", "num_bits"],
        "d": ["d", "d_model", "dim", "width", "hidden_dim"],
        "layers": ["layers", "n_layers", "num_layers", "depth"],
        "heads": ["heads", "n_heads", "num_heads", "nhead"],
    }

    for cls_ in candidates:
        sig = inspect.signature(cls_.__init__)
        kwargs = {}
        for pname, param in sig.parameters.items():
            if pname == "self":
                continue
            if pname in merged_meta:
                kwargs[pname] = merged_meta[pname]
                continue
            matched = False
            for canon_k, aliases in alias_map.items():
                if pname in aliases:
                    for al in aliases:
                        if al in merged_meta:
                            kwargs[pname] = merged_meta[al]
                            matched = True
                            break
                if matched:
                    break
            if not matched and pname in ("cfg", "config"):
                kwargs[pname] = merged_meta
        try:
            m = cls_(**kwargs)
            incompat = m.load_state_dict(cleaned_sd, strict=False)
            if not incompat.missing_keys and not incompat.unexpected_keys:
                return m, cleaned_sd
            errors.append(
                f"{cls_.__name__}: missing={incompat.missing_keys[:3]}, unexpected={incompat.unexpected_keys[:3]}"
            )
        except Exception as exc:
            errors.append(f"{cls_.__name__}: {exc}")

    raise RuntimeError(
        f"Could not match checkpoint state_dict (keys={list(cleaned_sd.keys())[:5]}) to any nn.Module in "
        f"{getattr(mod, '__file__', mod)}: {'; '.join(errors)}"
    )


def argparse_ns_types():
    import argparse
    return (argparse.Namespace,)


def load_fpnet_model(
    checkpoint_path: Union[str, Path],
    eval_ckpt_path: Optional[Union[str, Path]] = None,
    fp_bits_path: Optional[Union[str, Path]] = None,
    casmi_code_dir: Optional[Union[str, Path]] = None,
    device: str = "cpu",
) -> Optional[FPNetBundle]:
    """
    Load fpnet_fold0.pt cleanly:
      1. If casmi_code_dir is found and casmi.fpnet.ModelBank is importable, load via ModelBank([ckpt], device=device).
      2. Otherwise fall back to eval_ckpt.py via _safe_load_python_module (without skipping eval_* files).
    """
    if not checkpoint_path:
        return None
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required to load FPNet fold-0.")

    p_ckpt = Path(checkpoint_path)
    if not p_ckpt.is_file():
        raise FileNotFoundError(f"FPNet checkpoint not found: {p_ckpt}")

    p_bits = Path(fp_bits_path) if fp_bits_path else (p_ckpt.parent / "fp_bits.npy")
    fp_bits = np.load(str(p_bits)) if p_bits.is_file() else None

    p_eval = Path(eval_ckpt_path) if eval_ckpt_path else (p_ckpt.parent / "eval_ckpt.py")
    if not p_eval.is_file():
        hit = find_file("eval_ckpt.py", hint=str(p_ckpt.parent), required=False)
        p_eval = Path(hit) if hit else p_eval

    # 1. Try casmi.fpnet.ModelBank first if casmi_code_dir is available
    if casmi_code_dir and Path(casmi_code_dir).is_dir():
        if str(casmi_code_dir) not in sys.path:
            sys.path.insert(0, str(casmi_code_dir))
        try:
            from casmi import chem as casmi_chem, fpnet as casmi_fpnet  # type: ignore
            casmi_spectra = sys.modules.get("casmi.spectra")
            if hasattr(casmi_fpnet, "ModelBank"):
                bank = casmi_fpnet.ModelBank([str(p_ckpt)], device=device)
                nbits = int(getattr(bank, "nbits", len(fp_bits) if fp_bits is not None else 10226))
                return FPNetBundle(
                    model=bank,
                    nbits=nbits,
                    fp_bits=fp_bits,
                    eval_mod=None,
                    casmi_chem=casmi_chem,
                    casmi_fpnet=casmi_fpnet,
                    casmi_spectra=casmi_spectra,
                )
        except Exception as exc:
            print(f"  [Info] ModelBank load failed ({exc}); falling back to eval_ckpt.py")

    # 2. Fall back to eval_ckpt.py via _safe_load_python_module
    eval_mod: Optional[types.ModuleType] = None
    try:
        if not p_eval.is_file():
            raise FileNotFoundError(f"eval_ckpt.py not found near {p_ckpt}")

        extra_paths: List[Union[str, Path]] = []
        if casmi_code_dir and Path(casmi_code_dir).is_dir():
            extra_paths.append(casmi_code_dir)

        eval_mod = _safe_load_python_module(p_eval, "_fpnet_eval_ckpt", extra_sys_paths=extra_paths)

        ckpt = torch.load(p_ckpt, map_location=device, weights_only=False)
        if isinstance(ckpt, nn.Module):
            model = ckpt.to(device).eval()
            nbits = int(len(fp_bits)) if fp_bits is not None else 10226
        elif isinstance(ckpt, dict):
            if "model" in ckpt and isinstance(ckpt["model"], nn.Module):
                model = ckpt["model"].to(device).eval()
            else:
                model, _ = _instantiate_from_module(eval_mod, ckpt)
                model = model.to(device).eval()
            nbits = int(ckpt.get("nbits", len(fp_bits) if fp_bits is not None else 10226))
        else:
            raise TypeError(f"Unsupported FPNet checkpoint type: {type(ckpt).__name__}")

        casmi_chem = sys.modules.get("casmi.chem")
        casmi_fpnet = sys.modules.get("casmi.fpnet")
        casmi_spectra = sys.modules.get("casmi.spectra")
        return FPNetBundle(
            model=model,
            nbits=nbits,
            fp_bits=fp_bits,
            eval_mod=eval_mod,
            casmi_chem=casmi_chem,
            casmi_fpnet=casmi_fpnet,
            casmi_spectra=casmi_spectra,
        )
    except Exception:
        traceback.print_exc()
        print(f"  [FPNet Diagnostic] Discovered signatures in {p_eval}:\n{_describe_module_signatures(eval_mod, p_eval)}")
        raise


def _fpnet_candidate_fp_vec(
    smi: str,
    bundle: FPNetBundle,
) -> np.ndarray:
    """Compute candidate binary fingerprint matching FPNet output bits."""
    nbits = bundle.nbits
    # 1. Use eval_ckpt or casmi.chem raw_fingerprint + fp_bits if present
    raw_fn = getattr(bundle.eval_mod, "raw_fingerprint", None) or getattr(bundle.casmi_chem, "raw_fingerprint", None)
    if callable(raw_fn):
        raw = raw_fn(smi)
        if raw is not None:
            raw_arr = np.asarray(raw, dtype=np.float32)
            if bundle.fp_bits is not None:
                return raw_arr[bundle.fp_bits]
            return raw_arr[:nbits]

    struct_fn = getattr(bundle.eval_mod, "mol_to_fp", None) or getattr(bundle.eval_mod, "encode_smiles", None)
    if callable(struct_fn):
        vec = struct_fn(smi)
        if vec is not None:
            return np.asarray(vec, dtype=np.float32)[:nbits]

    # 2. Fallback: Morgan r=2 nBits=nbits
    arr = np.zeros((nbits,), dtype=np.float32)
    for b in _calc_cached_structure_fp(smi, nbits):
        if b < nbits:
            arr[b] = 1.0
    return arr


from collections import OrderedDict


class BoundedLRUCache(OrderedDict):
    """Bounded LRU dict for packed fingerprint bitvectors to keep RAM and GC overhead bounded."""

    def __init__(self, max_size: int = 150_000) -> None:
        super().__init__()
        self.max_size = int(max_size)

    def get(self, key: Any, default: Any = None) -> Any:
        if key in self:
            self.move_to_end(key)
            return self[key]
        return default

    def __setitem__(self, key: Any, value: Any) -> None:
        if key in self:
            self.move_to_end(key)
        super().__setitem__(key, value)
        while len(self) > self.max_size:
            self.popitem(last=False)


@_no_grad
def batch_score_fpnet(
    fpnet_bundle: Optional[Union[FPNetBundle, Any]],
    query_spectra: List[Dict[str, Any]],
    candidate_smiles: List[str],
    device: Optional[str] = None,
    fp_cache: Optional[Dict[Any, np.ndarray]] = None,
    cand_chunk_size: int = 2048,
    max_fp_cache_size: int = 150_000,
) -> Optional[np.ndarray]:
    """
    Score all candidates using FPNet fold-0 on GPU.
    Supports ModelBank.logits_el, eval_ckpt molecule_logits (when compatible),
    direct prep_peaks + model(**kwargs), or tensor peak fallback.
    """
    if fpnet_bundle is None or not candidate_smiles or not HAS_TORCH:
        return None
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

    if isinstance(fpnet_bundle, FPNetBundle):
        bundle = fpnet_bundle
    else:
        out_dim = 10226
        if hasattr(fpnet_bundle, "modules"):
            for m in fpnet_bundle.modules():
                if isinstance(m, nn.Linear):
                    out_dim = m.out_features
        bundle = FPNetBundle(model=fpnet_bundle, nbits=out_dim)

    model = bundle.model
    if hasattr(model, "eval"):
        model.eval()

    # 1. Predict fingerprint logits z_pred (nbits,) on GPU
    z_pred_t: Optional[torch.Tensor] = None
    prep_fn = getattr(bundle.eval_mod, "prep_peaks", None) or getattr(bundle.casmi_fpnet, "prep_peaks", None)
    add_fn = getattr(bundle.eval_mod, "adduct_index", None) or getattr(bundle.casmi_chem, "adduct_index", None)

    # 1a. ModelBank.logits_el path (when ModelBank is loaded from casmi.fpnet)
    if hasattr(model, "logits_el") and callable(prep_fn):
        try:
            items_s = []
            for sp in query_spectra:
                pmz = _safe_float(sp.get("precursor_mz"), 200.0)
                pm, pi = prep_fn(sp.get("mzs", []), sp.get("intensities", []), pmz)
                ce = sp.get("collision_energy")
                ce_ok = ce is not None and not (isinstance(ce, float) and math.isnan(ce))
                items_s.append({
                    "mz": pm, "it": pi, "prec": pmz,
                    "adduct_ix": int(add_fn(str(sp.get("adduct") or "[M+H]+"))) if callable(add_fn) else 0,
                    "ce": float(ce) if ce_ok else 0.0,
                    "ce_known": 1.0 if ce_ok else 0.0,
                    "n_merged": 1,
                    "mode": 1.0 if parse_polarity(sp.get("polarity", "positive")) == "positive" else -1.0,
                })
            if items_s:
                zs, _ = model.logits_el(items_s)
                z_pred_t = torch.as_tensor(zs, device=dev, dtype=torch.float32).mean(dim=0)
        except Exception as exc:
            print(f"  [FPNet Warn] ModelBank.logits_el failed ({exc}); falling back.")
            z_pred_t = None

    # 1b. eval_mod.molecule_logits path: only if model has .logits_el or first arg accepts raw model
    mol_logits_fn = getattr(bundle.eval_mod, "molecule_logits", None)
    if z_pred_t is None and callable(mol_logits_fn):
        first_p = next(iter(inspect.signature(mol_logits_fn).parameters.keys()), "")
        can_try_ml = hasattr(model, "logits_el") or (first_p not in ("bank", "model_bank"))
        if can_try_ml:
            formatted = [
                {
                    "mz": sp.get("mzs", []),
                    "it": sp.get("intensities", []),
                    "prec": _safe_float(sp.get("precursor_mz"), 200.0),
                    "adduct": str(sp.get("adduct") or "[M+H]+"),
                    "ce": _safe_float(sp.get("collision_energy"), 20.0),
                    "mode": 1 if parse_polarity(sp.get("polarity", "positive")) == "positive" else -1,
                }
                for sp in query_spectra
            ]
            try:
                out = mol_logits_fn(model, formatted)
                if out is not None:
                    z_pred_t = torch.as_tensor(out, device=dev, dtype=torch.float32)
            except Exception as exc:
                print(f"  [FPNet Warn] molecule_logits fallback ({exc}); trying direct forward.")
                z_pred_t = None

    # 1c. Direct prep_peaks + model(**kwargs) or tensor fallback
    if z_pred_t is None:
        fwd_target = model.forward if hasattr(model, "forward") else model
        fwd_params = set(inspect.signature(fwd_target).parameters.keys())
        use_amp = str(dev).startswith("cuda") and torch.cuda.is_available()
        if {"mz", "it", "prec"} & fwd_params and callable(prep_fn):
            mzs_l, its_l, precs_l, adds_l, ces_l, cek_l, nm_l, modes_l = [], [], [], [], [], [], [], []
            for sp in query_spectra:
                pmz = _safe_float(sp.get("precursor_mz"), 200.0)
                pm, pi = prep_fn(sp.get("mzs", []), sp.get("intensities", []), pmz)
                ce = sp.get("collision_energy")
                ce_ok = ce is not None and not (isinstance(ce, float) and math.isnan(ce))
                mzs_l.append(pm)
                its_l.append(pi)
                precs_l.append(pmz)
                adds_l.append(int(add_fn(str(sp.get("adduct") or "[M+H]+"))) if callable(add_fn) else 0)
                ces_l.append(float(ce) if ce_ok else 0.0)
                cek_l.append(1.0 if ce_ok else 0.0)
                nm_l.append(1)
                modes_l.append(1.0 if parse_polarity(sp.get("polarity", "positive")) == "positive" else -1.0)
            cand_args = {
                "mz": torch.tensor(np.stack(mzs_l), device=dev, dtype=torch.float32),
                "it": torch.tensor(np.stack(its_l), device=dev, dtype=torch.float32),
                "prec": torch.tensor(precs_l, device=dev, dtype=torch.float32),
                "adduct_ix": torch.tensor(adds_l, device=dev, dtype=torch.long),
                "ce": torch.tensor(ces_l, device=dev, dtype=torch.float32),
                "ce_known": torch.tensor(cek_l, device=dev, dtype=torch.float32),
                "n_merged": torch.tensor(nm_l, device=dev, dtype=torch.long),
                "mode": torch.tensor(modes_l, device=dev, dtype=torch.float32),
            }
            kwargs = {k: v for k, v in cand_args.items() if k in fwd_params}
            if use_amp:
                with torch.autocast("cuda", dtype=torch.float16):
                    preds = model(**kwargs)
            else:
                preds = model(**kwargs)
            if isinstance(preds, (tuple, list)):
                preds = preds[0]
            z_pred_t = preds.float().mean(dim=0)
        else:
            fh = FeatureHandler(fp_bits=2048)
            pk_list = []
            for sp in query_spectra:
                pmz = _safe_float(sp.get("precursor_mz"), 200.0)
                pk, _ = fh.peaks(sp.get("mzs", []), sp.get("intensities", []), pmz, max_peaks=60, min_peaks=1)
                pk_list.append(pk)
            pk_tensor = torch.tensor(np.stack(pk_list), device=dev, dtype=torch.float32)
            if use_amp:
                with torch.autocast("cuda", dtype=torch.float16):
                    try:
                        preds = model(pk_tensor)
                    except TypeError:
                        preds = model(pk_tensor, torch.tensor([len(pk_list[0])], device=dev))
            else:
                try:
                    preds = model(pk_tensor)
                except TypeError:
                    preds = model(pk_tensor, torch.tensor([len(pk_list[0])], device=dev))
            if isinstance(preds, (tuple, list)):
                preds = preds[0]
            z_pred_t = torch.sigmoid(preds.float()).mean(dim=0)

    out_dim = int(z_pred_t.shape[-1])
    z_vec_t = z_pred_t.float()
    n_bytes = (out_dim + 7) // 8
    out_scores = np.empty(len(candidate_smiles), dtype=float)
    step = max(1, int(cand_chunk_size))

    def _compute_fpnet_packed(s: str) -> np.ndarray:
        vec = _fpnet_candidate_fp_vec(s, bundle)[:out_dim]
        return np.packbits((vec > 0).astype(np.uint8), bitorder="little")

    def _classify_cached_fp(val: Any) -> Optional[Tuple[str, np.ndarray]]:
        if val is None:
            return None
        if isinstance(val, tuple) and len(val) == 2 and isinstance(val[0], np.ndarray):
            return ("packed", val[0])
        if isinstance(val, np.ndarray):
            if val.dtype == np.uint8 and len(val) != out_dim:
                return ("packed", val)
            if len(val) >= out_dim:
                return ("raw", val[:out_dim].astype(np.float32))
        return None

    for st in range(0, len(candidate_smiles), step):
        sub_smiles = candidate_smiles[st:st + step]
        uncached_indices: List[int] = []
        uncached_smiles: List[str] = []
        entry_list: List[Optional[Tuple[str, np.ndarray]]] = [None] * len(sub_smiles)

        for j, s in enumerate(sub_smiles):
            ck = ("fpnet", out_dim, s)
            cached = fp_cache.get(ck) if fp_cache is not None else None
            if cached is None and fp_cache is not None and s in fp_cache:
                cached = fp_cache.get(s)
            classified = _classify_cached_fp(cached)
            if classified is not None:
                entry_list[j] = classified
            else:
                uncached_indices.append(j)
                uncached_smiles.append(s)

        if uncached_smiles:
            if len(uncached_smiles) > 4:
                computed = list(_get_fp_executor().map(_compute_fpnet_packed, uncached_smiles))
            else:
                computed = [_compute_fpnet_packed(s) for s in uncached_smiles]
            for j, s, packed in zip(uncached_indices, uncached_smiles, computed):
                entry_list[j] = ("packed", packed)
                if fp_cache is not None:
                    if not isinstance(fp_cache, BoundedLRUCache) and len(fp_cache) >= max_fp_cache_size:
                        fp_cache.pop(next(iter(fp_cache)), None)
                    fp_cache[("fpnet", out_dim, s)] = packed

        if all(item is not None and item[0] == "packed" for item in entry_list):
            stacked_u8 = np.stack([item[1] for item in entry_list if item is not None])
            F_np = np.unpackbits(stacked_u8, axis=1, bitorder="little")[:, :out_dim].astype(np.float32)
        else:
            rows_f32: List[np.ndarray] = []
            for item in entry_list:
                assert item is not None
                kind_fp, arr_fp = item
                if kind_fp == "packed":
                    rows_f32.append(
                        np.unpackbits(arr_fp[None, :], axis=1, bitorder="little")[0, :out_dim].astype(np.float32)
                    )
                else:
                    rows_f32.append(arr_fp)
            F_np = np.stack(rows_f32)
        F_t = torch.tensor(F_np, device=dev, dtype=torch.float32)
        scores_t = F_t @ z_vec_t
        out_scores[st:st + len(sub_smiles)] = scores_t.cpu().numpy().astype(float)

    return out_scores


# ── 10. DreaMS Minimal Model & Fast kNN Scoring (Bug 5 Fix) ────────────────────
def load_dreams_model(
    dreams_model_py: Union[str, Path],
    state_dict_path: Union[str, Path],
    device: str = "cpu",
) -> Tuple[Any, types.ModuleType]:
    """
    Safely load dreams_minimal_model.py + embedding_model_state_dict.pt from the DreaMS directory.
    Prints traceback and discovered class __init__/forward signatures on failure before raising.
    """
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required to load DreaMS minimal model.")
    mod: Optional[types.ModuleType] = None
    try:
        mod = _safe_load_python_module(dreams_model_py, "_dreams_minimal_model")

        # 1) Prefer native dreams_minimal_model.load_model(state_dict_path, device=device) directly
        native_load = getattr(mod, "load_model", None)
        if callable(native_load):
            try:
                try:
                    m = native_load(str(state_dict_path), device=device)
                except TypeError:
                    m = native_load(str(state_dict_path))
                if m is not None:
                    if hasattr(m, "to"):
                        m = m.to(device)
                    if hasattr(m, "eval"):
                        m = m.eval()
                    return m, mod
            except Exception:
                pass

        raw_ckpt = torch.load(state_dict_path, map_location="cpu", weights_only=False)
        sd = raw_ckpt.get("state_dict", raw_ckpt.get("model", raw_ckpt)) if isinstance(raw_ckpt, dict) else raw_ckpt
        cleaned_sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}

        def _is_buffer_only_incompat(incompat_res: Any) -> bool:
            if incompat_res.missing_keys:
                return False
            return all(
                ("fourier" in k.lower() or "frequencies" in k.lower() or not k.endswith((".weight", ".bias")))
                for k in incompat_res.unexpected_keys
            )

        # 2) Fallback helper builders (0-arg)
        for fn_name in ["build_model", "load_model", "create_model", "get_model"]:
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                try:
                    m = fn()
                    if isinstance(m, nn.Module):
                        incompat = m.load_state_dict(cleaned_sd, strict=False)
                        if _is_buffer_only_incompat(incompat):
                            if incompat.unexpected_keys:
                                print(f"  [DreaMS Notice] Ignoring non-parameter unexpected keys in {fn_name}: {incompat.unexpected_keys}")
                            return m.to(device).eval(), mod
                except Exception:
                    pass

        candidates = [
            obj for _, obj in inspect.getmembers(mod, inspect.isclass)
            if issubclass(obj, nn.Module) and obj is not nn.Module
        ]
        candidates.sort(key=lambda c: (0 if c.__module__ == mod.__name__ else 1, c.__name__))

        sd_variants = [cleaned_sd]
        if any(k.startswith("backbone.") for k in cleaned_sd):
            sd_variants.append({(k[9:] if k.startswith("backbone.") else k): v for k, v in cleaned_sd.items()})

        errors = []
        for cls_ in candidates:
            try:
                m = cls_()
            except Exception as exc:
                errors.append(f"{cls_.__name__}(): {exc}")
                continue
            for sd_cand in sd_variants:
                try:
                    incompat = m.load_state_dict(sd_cand, strict=False)
                    if _is_buffer_only_incompat(incompat):
                        if incompat.unexpected_keys:
                            print(f"  [DreaMS Notice] Ignoring non-parameter unexpected keys on {cls_.__name__}: {incompat.unexpected_keys}")
                        return m.to(device).eval(), mod
                    errors.append(
                        f"{cls_.__name__}: missing={incompat.missing_keys[:2]}, unexpected={incompat.unexpected_keys[:2]}"
                    )
                except Exception as exc:
                    errors.append(f"{cls_.__name__}.load_state_dict: {exc}")

        raise RuntimeError(f"Failed to match embedding_model_state_dict.pt in {dreams_model_py}: {'; '.join(errors)}")
    except Exception:
        traceback.print_exc()
        print(f"  [DreaMS Diagnostic] Discovered signatures in {dreams_model_py}:\n{_describe_module_signatures(mod, dreams_model_py)}")
        raise


def _format_dreams_spectrum_batch(
    spectra: List[Dict[str, Any]],
    max_peaks: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:
    """Prepare (B, max_peaks, 2) DreaMS peak tensor with precursor peak at index 0."""
    B = len(spectra)
    arr = np.zeros((B, max_peaks, 2), dtype=np.float32)
    precs = np.zeros((B,), dtype=np.float32)
    for idx, sp in enumerate(spectra):
        pmz = _safe_float(sp.get("precursor_mz"), 200.0)
        precs[idx] = pmz
        arr[idx, 0, 0] = pmz
        arr[idx, 0, 1] = 1.1
        mzs = sp.get("mzs")
        ints = sp.get("intensities")
        if isinstance(mzs, (list, tuple, np.ndarray)) and len(mzs) > 0:
            pairs = []
            int_seq = ints if (isinstance(ints, (list, tuple, np.ndarray)) and len(ints) == len(mzs)) else [1.0] * len(mzs)
            for m, it in zip(mzs, int_seq):
                fm, fi = _safe_float(m, -1.0), _safe_float(it, 0.0)
                if 0.0 < fm <= pmz + 5.0 and fi > 0.0:
                    pairs.append((fm, fi))
            if pairs:
                pairs.sort(key=lambda x: -x[1])
                top = sorted(pairs[: max_peaks - 1], key=lambda x: x[0])
                mx = max(x[1] for x in top) or 1.0
                for j, (fm, fi) in enumerate(top, 1):
                    arr[idx, j, 0] = fm
                    arr[idx, j, 1] = fi / mx
    return arr, precs


@_no_grad
def embed_dreams_queries(
    queries_df: pd.DataFrame,
    dreams_model: Any,
    dreams_mod: types.ModuleType,
    device: str = "cpu",
    batch_size: int = 128,
) -> Dict[str, np.ndarray]:
    """
    Batch-embed all non-enveda-180 query molecules on GPU using dreams_minimal_model.py.
    Pools replicate spectra by averaging L2-normalized embeddings per molecule_id.
    """
    if queries_df.empty or dreams_model is None:
        return {}
    dreams_model.eval()

    flat_specs: List[Dict[str, Any]] = []
    mol_slices: List[Tuple[str, int, int]] = []
    for _, row in queries_df.iterrows():
        mid = str(row["molecule_id"])
        specs = row.get("spectra", [])
        if not specs:
            nm = _safe_float(row.get("neutral_mass"), 200.0)
            specs = [{"mzs": [100.0], "intensities": [1.0], "precursor_mz": nm + 1.007276}]
        st = len(flat_specs)
        flat_specs.extend(specs)
        mol_slices.append((mid, st, len(flat_specs)))

    # Check if dreams_minimal_model provides native preprocess_batch + embed_preprocessed or embed_spectra
    preprocess_fn = getattr(dreams_mod, "preprocess_batch", None)
    embed_pre_fn = getattr(dreams_mod, "embed_preprocessed", None)
    embed_fn = getattr(dreams_mod, "embed_spectra", None) or getattr(dreams_mod, "encode_spectra", None)
    fwd_params: Optional[List[str]] = None

    all_embs: List[np.ndarray] = []
    for st in range(0, len(flat_specs), batch_size):
        batch = flat_specs[st:st + batch_size]
        if callable(preprocess_fn) and callable(embed_pre_fn):
            raw_batch: List[Tuple[np.ndarray, np.ndarray, float]] = []
            for sp in batch:
                mzs = sp.get("mzs")
                ints = sp.get("intensities")
                pmz_f = _safe_float(sp.get("precursor_mz"), 200.0)
                if pmz_f <= 0.0:
                    pmz_f = 200.0
                if (
                    isinstance(mzs, (list, tuple, np.ndarray))
                    and isinstance(ints, (list, tuple, np.ndarray))
                    and len(mzs) > 0
                    and len(ints) > 0
                ):
                    m_arr = np.asarray(mzs, dtype=np.float32)
                    i_arr = np.asarray(ints, dtype=np.float32)
                    n_p = min(len(m_arr), len(i_arr))
                    m_arr = m_arr[:n_p]
                    i_arr = i_arr[:n_p]
                    valid = np.isfinite(m_arr) & np.isfinite(i_arr) & (m_arr > 0) & (m_arr <= pmz_f + 5.0) & (i_arr > 0)
                    m_arr = m_arr[valid]
                    i_arr = i_arr[valid]
                else:
                    m_arr = np.empty(0, dtype=np.float32)
                    i_arr = np.empty(0, dtype=np.float32)
                if len(m_arr) == 0:
                    m_arr = np.array([max(pmz_f, 100.0)], dtype=np.float32)
                    i_arr = np.array([1.0], dtype=np.float32)
                raw_batch.append((m_arr, i_arr, pmz_f))
            spec_arr = preprocess_fn(raw_batch)
            out = embed_pre_fn(dreams_model, spec_arr)
            if isinstance(out, (tuple, list)):
                out = out[0]
            emb_np = out.detach().float().cpu().numpy() if isinstance(out, torch.Tensor) else np.asarray(out, dtype=np.float32)
        elif callable(embed_fn):
            out = embed_fn(dreams_model, batch, device=device)
            emb_np = out.detach().cpu().numpy() if isinstance(out, torch.Tensor) else np.asarray(out, dtype=np.float32)
        else:
            if fwd_params is None:
                fwd_params = list(inspect.signature(dreams_model.forward).parameters.keys())
            spec_np, prec_np = _format_dreams_spectrum_batch(batch)
            spec_t = torch.tensor(spec_np, device=device, dtype=torch.float32)
            prec_t = torch.tensor(prec_np, device=device, dtype=torch.float32)
            out = dreams_model(spec_t, prec_t) if len(fwd_params) >= 2 else dreams_model(spec_t)
            if isinstance(out, (tuple, list)):
                out = out[0]
            emb_np = out.float().cpu().numpy()
        norms = np.linalg.norm(emb_np, axis=1, keepdims=True) + 1e-9
        all_embs.append(emb_np / norms)

    emb_mat = np.concatenate(all_embs, axis=0) if all_embs else np.zeros((0, 1024), dtype=np.float32)
    q_embs: Dict[str, np.ndarray] = {}
    for mid, st, en in mol_slices:
        vec = emb_mat[st:en].mean(axis=0)
        nrm = float(np.linalg.norm(vec))
        q_embs[mid] = (vec / nrm).astype(np.float32) if nrm > 1e-9 else vec.astype(np.float32)
    return q_embs


def build_dreams_ik_index(
    dreams_idx_df: pd.DataFrame,
    allowed_keys: Optional[Set[str]] = None,
) -> Dict[str, np.ndarray]:
    """
    Pre-index Enveda180_DreaMS_index.parquet by inchikey14 (storing embedding row indices
    and train_idx if present) for O(1) candidate lookup during kNN scoring.
    """
    ik_col = _resolve_col(dreams_idx_df.columns, ["inchikey14", "ik14", "scorer_key"])
    if ik_col is None:
        raise KeyError(f"Enveda180_DreaMS_index missing inchikey14 column: {list(dreams_idx_df.columns)}")

    keys_s = dreams_idx_df[ik_col].fillna("").astype(str).str[:14]
    if allowed_keys is not None:
        mask = keys_s.isin(allowed_keys).to_numpy()
        row_positions = np.where(mask)[0]
        filt_keys = keys_s.iloc[row_positions].to_numpy()
    else:
        row_positions = np.arange(len(dreams_idx_df), dtype=np.int64)
        filt_keys = keys_s.to_numpy()

    order = np.argsort(filt_keys)
    sorted_keys = filt_keys[order]
    sorted_rows = row_positions[order]

    ik_to_rows: Dict[str, np.ndarray] = {}
    if len(sorted_keys) > 0:
        uniq_keys, start_idx = np.unique(sorted_keys, return_index=True)
        for i, k in enumerate(uniq_keys):
            if not k:
                continue
            end = int(start_idx[i + 1]) if i + 1 < len(uniq_keys) else len(sorted_keys)
            ik_to_rows[str(k)] = sorted_rows[int(start_idx[i]):end]
    return ik_to_rows


def score_dreams_knn(
    dreams_index_df: Optional[pd.DataFrame],
    dreams_embeddings: Optional[np.ndarray],
    query_spectrum: Dict[str, Any],
    candidate_ik14s: List[str],
    query_ik14: Optional[str] = None,
    query_raw_ik14: Optional[str] = None,
    query_id: Optional[str] = None,
    query_embedding: Optional[np.ndarray] = None,
    ik_to_rows: Optional[Dict[str, np.ndarray]] = None,
    dreams_train_idx_arr: Optional[np.ndarray] = None,
    fold0_train_idxs: Optional[Set[int]] = None,
) -> Dict[str, float]:
    """
    Compute cosine kNN similarity between query embedding and DreaMS reference embeddings.
    LEAKAGE GUARD: Excludes only rows whose train_idx is in fold0_train_idxs (fold-0 train set)
    or equals q_train_idx (direct self-match by train row index). Does NOT blanket-exclude by ik14
    so that the true answer retains a positive score from held-out DreaMS rows.
    """
    scores = {k: 0.0 for k in candidate_ik14s}
    if dreams_embeddings is None or not candidate_ik14s:
        return scores

    q_emb = query_embedding
    if q_emb is None and isinstance(query_spectrum, dict):
        if query_spectrum.get("dreams_embedding") is not None:
            q_emb = np.asarray(query_spectrum["dreams_embedding"], dtype=np.float32)
        elif query_spectrum.get("embedding") is not None:
            q_emb = np.asarray(query_spectrum["embedding"], dtype=np.float32)

    if q_emb is None and dreams_index_df is not None and query_id:
        for col in ["molecule_id", "id", "inchikey14", "train_idx"]:
            if col in dreams_index_df.columns:
                matches = np.where(dreams_index_df[col].astype(str).values == str(query_id))[0]
                if len(matches) > 0:
                    q_emb = np.asarray(dreams_embeddings[matches[0]], dtype=np.float32)
                    break

    if q_emb is None:
        return scores
    q_norm = float(np.linalg.norm(q_emb))
    if q_norm < 1e-9:
        return scores
    q_vec = (q_emb / q_norm).astype(np.float32)

    q_train_idx = query_spectrum.get("train_idx") if isinstance(query_spectrum, dict) else None
    q_train_idx_int = _safe_int(q_train_idx)
    if dreams_train_idx_arr is None and dreams_index_df is not None and "train_idx" in dreams_index_df.columns:
        dreams_train_idx_arr = dreams_index_df["train_idx"].to_numpy()

    if ik_to_rows is None and dreams_index_df is not None:
        ik_to_rows = build_dreams_ik_index(dreams_index_df, allowed_keys=set(candidate_ik14s))

    if ik_to_rows is None:
        return scores

    gather_rows: List[int] = []
    gather_keys: List[str] = []
    for k in dict.fromkeys(candidate_ik14s):
        k14 = str(k)[:14]
        r_idx = ik_to_rows.get(k14)
        if r_idx is not None and len(r_idx) > 0:
            for r in r_idx:
                ri = int(r)
                # Exclude only rows from the fold-0 training set or direct self-match by train_idx
                if dreams_train_idx_arr is not None:
                    ti = _safe_int(dreams_train_idx_arr[ri]) if ri < len(dreams_train_idx_arr) else None
                    if ti is not None:
                        if fold0_train_idxs is not None and ti in fold0_train_idxs:
                            continue
                        if q_train_idx_int is not None and ti == q_train_idx_int:
                            continue
                gather_rows.append(ri)
                gather_keys.append(k)

    if not gather_rows:
        return scores

    ref_embs = np.asarray(dreams_embeddings[gather_rows], dtype=np.float32)
    ref_norms = np.linalg.norm(ref_embs, axis=1, keepdims=True) + 1e-9
    sims = (ref_embs / ref_norms) @ q_vec
    matched_best: Dict[str, float] = {}
    for k, sim in zip(gather_keys, sims):
        sf = float(sim)
        if k not in matched_best or sf > matched_best[k]:
            matched_best[k] = sf
    for k, val in matched_best.items():
        scores[k] = val
    return scores


# ── 11. Popularity Priors & Fixed pool_units (Bug 6 Fix) ───────────────────────
POP_FEATURE_COLS = [
    "pop",
    "log1p_substances",
    "log1p_pubmed",
    "log1p_patents",
    "log1p_mesh",
    "np_coconut",
    "np_lotus",
    "np_npatlas",
    "src_natural_product",
    "src_metabolite_pathway",
    "src_chemical_vendor",
]


def load_popularity_prior_table(
    pop_csv_path: Optional[Union[str, Path]],
    allowed_keys: Optional[Set[str]] = None,
    nat_prod_path: Optional[Union[str, Path]] = None,
    alias_map: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Load PubChem popularity prior CSV into compact numpy storage with both
    tautomer-canonical (scorer_key / ik14 alias) and raw (inchikey14) lookups.
    """
    aliases: Dict[str, str] = {}
    if alias_map:
        for k, v in alias_map.items():
            ks, vs = str(k)[:14], str(v)[:14]
            if ks and vs and ks != vs:
                aliases[ks] = vs
                aliases[vs] = ks
    if nat_prod_path:
        np_p = Path(nat_prod_path)
        if np_p.exists():
            try:
                if HAS_PYARROW:
                    cols_np = set(pq.ParquetFile(np_p).schema_arrow.names)
                else:
                    cols_np = set(pd.read_parquet(np_p).columns)
                if {"ik14", "scorer_key"}.issubset(cols_np):
                    ndf = pd.read_parquet(np_p, columns=["ik14", "scorer_key"]).dropna()
                    for k_raw, k_sc in zip(ndf["ik14"].astype(str), ndf["scorer_key"].astype(str)):
                        kr, ks = k_raw[:14], k_sc[:14]
                        if kr and ks and kr != ks:
                            aliases[kr] = ks
                            aliases[ks] = kr
            except Exception as exc:
                print(f"  [PopPrior Warn] Failed to load nat_prod aliases ({exc})")

    empty = {
        "raw_to_idx": {}, "canon_to_idx": {},
        "features": np.zeros((0, len(POP_FEATURE_COLS)), dtype=np.float32),
        "raw_pop": {}, "canon_pop": {}, "mesh": {}, "synonyms": {},
        "alias_map": aliases,
    }
    p = Path(pop_csv_path) if pop_csv_path else None
    if not p or not p.exists():
        return empty

    header = list(pd.read_csv(p, nrows=0).columns)
    raw_col = "inchikey14" if "inchikey14" in header else header[0]
    canon_col = "scorer_key" if "scorer_key" in header else raw_col
    extra_smi_col = "smiles" if (canon_col == raw_col and "smiles" in header) else None
    use_cols = list(dict.fromkeys(
        [raw_col, canon_col]
        + [c for c in POP_FEATURE_COLS if c in header]
        + ([extra_smi_col] if extra_smi_col else [])
    ))
    syn_col = "log1p_synonyms" if "log1p_synonyms" in header else ("synonym_count" if "synonym_count" in header else None)
    if syn_col and syn_col not in use_cols:
        use_cols.append(syn_col)

    key_set: Optional[Set[str]] = None
    if allowed_keys is not None:
        key_set = set(str(k)[:14] for k in allowed_keys)
        if aliases:
            key_set.update(aliases[k] for k in list(key_set) if k in aliases)
    chunks = []
    for chunk in pd.read_csv(p, usecols=use_cols, chunksize=500_000):
        if key_set is not None:
            r_s = chunk[raw_col].astype(str).str[:14]
            c_s = chunk[canon_col].astype(str).str[:14]
            chunk = chunk[r_s.isin(key_set) | c_s.isin(key_set)]
        if len(chunk) > 0:
            chunks.append(chunk)

    if not chunks:
        return empty

    df = pd.concat(chunks, ignore_index=True)
    del chunks
    gc.collect()

    feat_mat = np.zeros((len(df), len(POP_FEATURE_COLS)), dtype=np.float32)
    for j, col in enumerate(POP_FEATURE_COLS):
        if col in df.columns:
            feat_mat[:, j] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)

    raw_keys = df[raw_col].astype(str).str[:14].tolist()
    canon_keys = df[canon_col].astype(str).str[:14].tolist()
    raw_to_idx = {k: i for i, k in enumerate(raw_keys)}
    canon_to_idx = {k: i for i, k in enumerate(canon_keys)}

    # Populate aliased partner keys so tautomer mismatches still hit canon_to_idx
    for i, (rk, ck) in enumerate(zip(raw_keys, canon_keys)):
        ak_r = aliases.get(rk)
        if ak_r and ak_r not in canon_to_idx:
            canon_to_idx[ak_r] = i
        ak_c = aliases.get(ck)
        if ak_c and ak_c not in canon_to_idx:
            canon_to_idx[ak_c] = i
    if extra_smi_col and HAS_RDKIT and len(df) <= 50_000:
        for i, smi in enumerate(df[extra_smi_col].astype(str)):
            ck_rd = canon_ik14(smi)
            if ck_rd and ck_rd not in canon_to_idx:
                canon_to_idx[ck_rd] = i

    pop_vals = feat_mat[:, 0]
    mesh_vals = feat_mat[:, POP_FEATURE_COLS.index("log1p_mesh")]
    syn_vals = pd.to_numeric(df[syn_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32) if syn_col else np.zeros(len(df), dtype=np.float32)

    canon_pop = {k: float(pop_vals[i]) for k, i in canon_to_idx.items()}
    mesh_map = {k: float(mesh_vals[i]) for k, i in canon_to_idx.items()}
    syn_map = {k: float(syn_vals[i]) for k, i in canon_to_idx.items()}

    return {
        "raw_to_idx": raw_to_idx,
        "canon_to_idx": canon_to_idx,
        "features": feat_mat,
        "raw_pop": dict(zip(raw_keys, pop_vals.tolist())),
        "canon_pop": canon_pop,
        "mesh": mesh_map,
        "synonyms": syn_map,
        "alias_map": aliases,
    }


TRACKED_SUGAR_ACYL_UNITS = [
    {"unit": "hexose", "loss_da": 162.0528},
    {"unit": "deoxyhexose", "loss_da": 146.0579},
    {"unit": "pentose", "loss_da": 132.0423},
    {"unit": "uronic_acid", "loss_da": 176.0321},
    {"unit": "malonyl", "loss_da": 86.0004},
    {"unit": "galloyl", "loss_da": 152.0110},
    {"unit": "caffeoyl", "loss_da": 162.0317},
    {"unit": "feruloyl", "loss_da": 176.0473},
    {"unit": "sinapoyl", "loss_da": 206.0579},
]
_GLYCOSIDE_UNIT_SET = ("hexose", "deoxyhexose", "pentose", "uronic_acid")


def detect_neutral_losses(
    query_peaks_or_specs: Any,
    precursor_mz: Optional[float] = None,
    tol_da: float = 0.02,
    min_rel_int: float = 0.02,
    ppm_tol: Optional[float] = None,
) -> Dict[str, int]:
    """
    Detect sugar/acyl neutral losses across all spectra of a molecule using
    normalized relative intensity >= `min_rel_int` (2%) and ±`tol_da` (0.02 Da).
    Returns `{unit: spectrum_hit_count}` (only units with count > 0).
    Backward compatible with `(query_peaks, precursor_mz)` single-spectrum calls.
    """
    spec_items: List[Tuple[np.ndarray, np.ndarray, float]] = []

    if isinstance(query_peaks_or_specs, list) and (
        precursor_mz is None or (len(query_peaks_or_specs) > 0 and isinstance(query_peaks_or_specs[0], dict))
    ):
        for sp in query_peaks_or_specs:
            if not isinstance(sp, dict):
                continue
            pmz = _safe_float(sp.get("precursor_mz"), -1.0)
            mzs = sp.get("mzs")
            ints = sp.get("intensities")
            if pmz <= 0 or not isinstance(mzs, (list, tuple, np.ndarray)) or len(mzs) == 0:
                continue
            int_seq = ints if (isinstance(ints, (list, tuple, np.ndarray)) and len(ints) == len(mzs)) else [1.0] * len(mzs)
            m_arr = np.asarray([_safe_float(m, -1.0) for m in mzs], dtype=np.float64)
            i_arr = np.asarray([_safe_float(it, 0.0) for it in int_seq], dtype=np.float64)
            ok = np.isfinite(m_arr) & np.isfinite(i_arr) & (m_arr > 0) & (i_arr > 0)
            if ok.any():
                spec_items.append((m_arr[ok], i_arr[ok], pmz))
    elif isinstance(query_peaks_or_specs, (list, tuple, np.ndarray)) and len(query_peaks_or_specs) > 0:
        pmz = _safe_float(precursor_mz, -1.0)
        if pmz > 0:
            m_arr = np.asarray([_safe_float(m, -1.0) for m, _ in query_peaks_or_specs], dtype=np.float64)
            i_arr = np.asarray([_safe_float(it, 0.0) for _, it in query_peaks_or_specs], dtype=np.float64)
            ok = np.isfinite(m_arr) & np.isfinite(i_arr) & (m_arr > 0) & (i_arr > 0)
            if ok.any():
                spec_items.append((m_arr[ok], i_arr[ok], pmz))

    counts: Dict[str, int] = {}
    for m_arr, i_arr, pmz in spec_items:
        mx = float(np.max(i_arr))
        if mx <= 0.0:
            continue
        rel = i_arr / mx
        keep = rel >= float(min_rel_int)
        if not keep.any():
            continue
        nls = pmz - m_arr[keep]
        nls = nls[nls > 0.0]
        if len(nls) == 0:
            continue
        for u in TRACKED_SUGAR_ACYL_UNITS:
            target = float(u["loss_da"])
            if ppm_tol is not None:
                hit = any(ppm_diff(float(lv), target) <= float(ppm_tol) for lv in nls)
            else:
                hit = bool(np.any(np.abs(nls - target) <= float(tol_da)))
            if hit:
                uname = u["unit"]
                counts[uname] = counts.get(uname, 0) + 1
    return counts


def preindex_pool_units(
    pool_units_df: Optional[Union[pd.DataFrame, Dict[str, Set[str]]]],
) -> Dict[str, Set[str]]:
    """
    Pre-index pool_units.parquet into {key: set_of_active_units}.
    Bug 6 Fix: Explicitly excludes 'source_row' and 'valid_structure' from unit_cols.
    """
    if pool_units_df is None:
        return {}
    if isinstance(pool_units_df, dict):
        return pool_units_df
    if len(pool_units_df) == 0:
        return {}

    key_col = _resolve_col(pool_units_df.columns, KEY_ALIASES) or pool_units_df.columns[0]
    meta_cols = {
        key_col, "key", "ik14", "inchikey14", "scorer_key",
        "smiles", "mass", "mono_mass", "exact_mass", "src",
        "source_row", "valid_structure",
    }
    unit_cols = [c for c in pool_units_df.columns if c not in meta_cols]

    units_map: Dict[str, Set[str]] = {}
    keys_arr = pool_units_df[key_col].astype(str).str[:14].tolist()
    if not unit_cols:
        return units_map
    vals_mat = pool_units_df[unit_cols].fillna(0).to_numpy(dtype=np.float32) > 0
    for i, k in enumerate(keys_arr):
        active_idx = np.where(vals_mat[i])[0]
        if len(active_idx) > 0:
            units_map[k] = {unit_cols[j] for j in active_idx}
    return units_map


def score_sugar_and_acyl_units(
    query_peaks_or_specs: Any,
    precursor_mz: Optional[float] = None,
    candidate_keys: Optional[List[str]] = None,
    pool_units: Optional[Union[pd.DataFrame, Dict[str, Set[str]]]] = None,
    match_w: float = 0.15,
    sugar_miss_pen: float = 0.04,
    tol_da: float = 0.02,
    min_rel_int: float = 0.02,
    alias_map: Optional[Dict[str, str]] = None,
) -> Dict[str, float]:
    """Score candidates by MS/MS sugar/acyl neutral-loss consistency matching inference."""
    keys = list(candidate_keys or [])
    scores = {k: 0.0 for k in keys}
    losses = detect_neutral_losses(
        query_peaks_or_specs, precursor_mz=precursor_mz, tol_da=tol_da, min_rel_int=min_rel_int
    )
    if not losses or pool_units is None:
        return scores
    units_map = pool_units if isinstance(pool_units, dict) else preindex_pool_units(pool_units)
    has_strong_gly = any(losses.get(u, 0) >= 2 for u in _GLYCOSIDE_UNIT_SET)
    for k in keys:
        active = units_map.get(k)
        if active is None and alias_map and k in alias_map:
            active = units_map.get(alias_map[k])
        sc = 0.0
        if active:
            sc += sum(float(match_w) for u, cnt in losses.items() if cnt > 0 and u in active)
        if has_strong_gly and (active is None or not any(u in active for u in _GLYCOSIDE_UNIT_SET)):
            sc -= float(sugar_miss_pen)
        scores[k] = float(sc)
    return scores


# ── 12. Real Evaluation Orchestrator & Top-64 OOF Export ──────────────────────
OOF_REQUIRED_FEATURE_COLS = [
    "v1_score", "v80_score", "fpnet_f0_score", "dreams_knn_score",
    "mass_err_ppm", "pop", "log1p_substances", "log1p_pubmed",
    "log1p_patents", "log1p_mesh", "np_coconut", "np_lotus",
    "np_npatlas", "src_natural_product", "src_metabolite_pathway",
    "src_chemical_vendor", "rules_score", "in_v2_pool", "in_superpool",
    "is_enveda180_only", "is_np_verified", "ingest_lib",
]


def load_eval_context(
    assets: Dict[str, Optional[str]],
    candidate_pool: CandidatePool,
    queries_for_dreams: Optional[pd.DataFrame] = None,
    device: Optional[str] = None,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    """
    Load all models (v1, v80, fpnet_fold0, DreaMS), DreaMS index/embeddings,
    pool_units map, and shared fp_cache ONCE so fold0_np_all and np_panel_250 reuse them.
    FPNet and DreaMS model errors are caught with full traceback + signature diagnostics
    so v1/v80 evaluation continues cleanly.
    """
    dev = device or ("cuda" if HAS_TORCH and torch.cuda.is_available() else "cpu")

    # 1. Verify v1 vs v80 SHA-256 and load spectrum models
    v1_model, v1_feat, v1_cfg = None, None, {}
    v80_model, v80_feat, v80_cfg = None, None, {}
    v1_active, v80_active = False, False

    if assets.get("v1_model") and assets.get("v80_model"):
        verify_distinct_checkpoints(assets["v1_model"], assets["v80_model"])

    if assets.get("v1_model") and HAS_TORCH:
        v1_p = Path(assets["v1_model"]).parent
        v1_model, v1_feat, v1_cfg = load_spectrum_model(
            v1_p, checkpoint_name=Path(assets["v1_model"]).name, device=dev
        )
        v1_active = True
        print("  [LOADED] casmi_spectrum_model_v1")

    if assets.get("v80_model") and HAS_TORCH:
        v80_p = Path(assets["v80_model"]).parent
        v1_cb = Path(assets["v1_model"]).parent if assets.get("v1_model") else None
        v80_model, v80_feat, v80_cfg = load_spectrum_model(
            v80_p, checkpoint_name=Path(assets["v80_model"]).name, device=dev, code_bundle_path=v1_cb
        )
        v80_active = True
        print("  [LOADED] casmi_spectrum_model_ours_v80")

    if not smoke_test and not v1_active and not v80_active:
        raise RuntimeError("Neither v1_model nor v80_model loaded in non-smoke mode.")
    if smoke_test and HAS_TORCH:
        if not v1_active:
            v1_cfg = {"width": 192, "heads": 6, "layers": 3, "fp_bits": 2048, "temperature": 0.1, "fp_score_weight": 1.0}
            v1_model = SpectrumCandidateModel(v1_cfg).to(dev)
            v1_feat = FeatureHandler(fp_bits=2048)
            v1_active = True
        if not v80_active:
            v80_cfg = dict(v1_cfg)
            v80_model = SpectrumCandidateModel(v80_cfg).to(dev)
            v80_feat = FeatureHandler(fp_bits=2048)
            v80_active = True

    # 2. Load FPNet fold-0 (crash-proof: logs traceback + signatures and sets fpnet_active=False on error)
    fpnet_bundle: Optional[FPNetBundle] = None
    fpnet_active = False
    if assets.get("fpnet_f0") and HAS_TORCH:
        try:
            fpnet_bundle = load_fpnet_model(
                assets["fpnet_f0"],
                eval_ckpt_path=assets.get("fpnet_eval_ckpt"),
                fp_bits_path=assets.get("fp_bits"),
                casmi_code_dir=assets.get("casmi_code_dir"),
                device=dev,
            )
            fpnet_active = fpnet_bundle is not None
            if fpnet_active and fpnet_bundle is not None:
                print(f"  [LOADED] fpnet_fold0 (nbits={fpnet_bundle.nbits})")
        except Exception:
            traceback.print_exc()
            if assets.get("fpnet_eval_ckpt"):
                print(
                    "  [FPNet Diagnostic] Signatures in eval_ckpt.py:\n"
                    + _describe_module_signatures(None, assets["fpnet_eval_ckpt"])
                )
            print("  [WARN] fpnet_fold0 disabled for this run; continuing with remaining models.")
            fpnet_bundle = None
            fpnet_active = False

    # 3. Load DreaMS minimal model + index + embeddings (crash-proof)
    dreams_idx_df: Optional[pd.DataFrame] = None
    dreams_emb: Optional[np.ndarray] = None
    dreams_train_idx_arr: Optional[np.ndarray] = None
    ik_to_dreams_rows: Optional[Dict[str, np.ndarray]] = None
    query_dreams_embs: Dict[str, np.ndarray] = {}
    dreams_active = False

    if assets.get("dreams_idx") and assets.get("dreams_emb"):
        try:
            idx_cols = pq.ParquetFile(assets["dreams_idx"]).schema_arrow.names if HAS_PYARROW else None
            want_idx_cols = [c for c in ["inchikey14", "ik14", "train_idx"] if c in idx_cols] if idx_cols else None
            dreams_idx_df = pd.read_parquet(assets["dreams_idx"], columns=want_idx_cols or None)
            dreams_emb = np.load(assets["dreams_emb"], mmap_mode="r")
            dreams_train_idx_arr = dreams_idx_df["train_idx"].to_numpy() if "train_idx" in dreams_idx_df.columns else None
            ik_to_dreams_rows = build_dreams_ik_index(dreams_idx_df, allowed_keys=candidate_pool.key_set)
            dreams_active = True

            if assets.get("dreams_model_py") and assets.get("dreams_state_dict") and HAS_TORCH:
                try:
                    d_model, d_mod = load_dreams_model(assets["dreams_model_py"], assets["dreams_state_dict"], device=dev)
                    if queries_for_dreams is not None and len(queries_for_dreams) > 0:
                        query_dreams_embs = embed_dreams_queries(queries_for_dreams, d_model, d_mod, device=dev)
                    del d_model
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    print(f"  [LOADED] DreaMS minimal model + kNN index ({len(ik_to_dreams_rows)} matched keys, {len(query_dreams_embs)} embedded)")
                except Exception:
                    traceback.print_exc()
                    if assets.get("dreams_model_py"):
                        print(
                            "  [DreaMS Diagnostic] Signatures in dreams_minimal_model.py:\n"
                            + _describe_module_signatures(None, assets["dreams_model_py"])
                        )
                    print("  [WARN] DreaMS neural embedder failed; falling back to precomputed-index-only mode.")
            else:
                print(f"  [LOADED] DreaMS kNN index ({len(ik_to_dreams_rows)} matched keys; precomputed-index-only)")
        except Exception:
            traceback.print_exc()
            print("  [WARN] DreaMS index/embedding load failed; disabling dreams_knn.")
            dreams_active = False

    # 4. Pre-index pool_units (Bug 6 Fix: excludes source_row & valid_structure)
    pool_units_raw = pd.read_parquet(assets["units"]) if assets.get("units") else None
    pool_units_map = preindex_pool_units(pool_units_raw)
    del pool_units_raw
    gc.collect()

    v_fp_cache = BoundedLRUCache(max_size=200_000)
    fpnet_fp_cache = BoundedLRUCache(max_size=200_000)
    return {
        "device": dev,
        "v1_model": v1_model, "v1_feat": v1_feat, "v1_cfg": v1_cfg, "v1_active": v1_active,
        "v80_model": v80_model, "v80_feat": v80_feat, "v80_cfg": v80_cfg, "v80_active": v80_active,
        "fpnet_bundle": fpnet_bundle, "fpnet_active": fpnet_active,
        "dreams_idx_df": dreams_idx_df, "dreams_emb": dreams_emb,
        "dreams_train_idx_arr": dreams_train_idx_arr,
        "ik_to_dreams_rows": ik_to_dreams_rows,
        "query_dreams_embs": query_dreams_embs,
        "dreams_active": dreams_active,
        "pool_units_map": pool_units_map,
        "v_fp_cache": v_fp_cache,
        "fpnet_fp_cache": fpnet_fp_cache,
        # Legacy alias pointing to v_fp_cache
        "fp_cache": v_fp_cache,
    }


def _get_oof_arrow_schema() -> Any:
    """Explicit PyArrow schema for streamed chunked Level-2 OOF parquet export."""
    return pa.schema([
        ("molecule_id", pa.string()),
        ("smiles", pa.string()),
        ("ik14", pa.string()),
        ("is_true", pa.int64()),
        ("v1_score", pa.float64()),
        ("v80_score", pa.float64()),
        ("ens_score", pa.float64()),
        ("fpnet_f0_score", pa.float64()),
        ("dreams_knn_score", pa.float64()),
        ("mass_err_ppm", pa.float64()),
        ("pop", pa.float64()),
        ("log1p_substances", pa.float64()),
        ("log1p_pubmed", pa.float64()),
        ("log1p_patents", pa.float64()),
        ("log1p_mesh", pa.float64()),
        ("np_coconut", pa.float64()),
        ("np_lotus", pa.float64()),
        ("np_npatlas", pa.float64()),
        ("src_natural_product", pa.float64()),
        ("src_metabolite_pathway", pa.float64()),
        ("src_chemical_vendor", pa.float64()),
        ("rules_score", pa.float64()),
        ("in_v2_pool", pa.int64()),
        ("in_superpool", pa.int64()),
        ("is_enveda180_only", pa.int64()),
        ("is_np_verified", pa.int64()),
        ("ingest_lib", pa.string()),
        ("cand_source", pa.string()),
    ])


def run_np_channel_evaluations(
    queries_df: pd.DataFrame,
    candidate_pool: "CandidatePool",
    assets: Dict[str, Optional[str]],
    pop_table: Dict[str, Any],
    e180_only_keys: Optional[Set[str]] = None,
    np_aux_flags: Optional[Dict[str, Dict[str, float]]] = None,
    device: Optional[str] = None,
    smoke_test: bool = False,
    oof_top_k: int = 64,
    ppm: float = 10.0,
    eval_ctx: Optional[Dict[str, Any]] = None,
    fpnet_shortlist_k: int = 160,
    fold0_train_idxs: Optional[Set[int]] = None,
    oof_output_path: Optional[Union[str, Path]] = None,
    oof_flush_queries: int = 2000,
) -> Tuple[Dict[str, Dict[str, List[str]]], Dict[str, np.ndarray], Union[List[Dict[str, Any]], Dict[str, Any]]]:
    """
    Score NP queries across v1, v80, 0.2v1+0.8v80, fpnet_fold0, dreams_knn, priors, rules.
    - Sorts queries by neutral_mass so adjacent queries share ~85-95% of the ±10 ppm window.
    - Uses separate v_fp_cache (v1/v80, 2048-bit) and fpnet_fp_cache (10226-bit) so full-window
      v1/v80 scoring never evicts fpnet entries.
    - FPNet shortlisted on union(top-128 by v80, top-64 by v1) capped at fpnet_shortlist_k=160.
    - OOF top-64 built from union(top-32 by fpnet, top-32 by rules) padded from rules_final_score.
    - dreams_knn uses fold0_train_idxs for proper leakage guard (not blanket ik14 exclusion).
    - When oof_output_path is set, flushes OOF records every 2,000 queries via ParquetWriter.
    """
    if eval_ctx is None:
        eval_ctx = load_eval_context(
            assets, candidate_pool, queries_for_dreams=queries_df, device=device, smoke_test=smoke_test
        )

    dev = eval_ctx["device"]
    e180_set = e180_only_keys or set()
    aux_map = np_aux_flags or {}

    v1_model, v1_feat, v1_cfg, v1_active = eval_ctx["v1_model"], eval_ctx["v1_feat"], eval_ctx["v1_cfg"], eval_ctx["v1_active"]
    v80_model, v80_feat, v80_cfg, v80_active = eval_ctx["v80_model"], eval_ctx["v80_feat"], eval_ctx["v80_cfg"], eval_ctx["v80_active"]
    fpnet_bundle, fpnet_active = eval_ctx["fpnet_bundle"], eval_ctx["fpnet_active"]
    dreams_idx_df, dreams_emb = eval_ctx["dreams_idx_df"], eval_ctx["dreams_emb"]
    dreams_train_idx_arr = eval_ctx["dreams_train_idx_arr"]
    ik_to_dreams_rows = eval_ctx["ik_to_dreams_rows"]
    query_dreams_embs = eval_ctx["query_dreams_embs"]
    dreams_active = eval_ctx["dreams_active"]
    pool_units_map = eval_ctx["pool_units_map"]
    v_fp_cache: BoundedLRUCache = eval_ctx.get("v_fp_cache", eval_ctx.get("fp_cache", BoundedLRUCache(max_size=200_000)))
    fpnet_fp_cache: BoundedLRUCache = eval_ctx.get("fpnet_fp_cache", BoundedLRUCache(max_size=200_000))

    channel_preds: Dict[str, Dict[str, List[str]]] = {}
    if v1_active:
        channel_preds["casmi_spectrum_model_v1"] = {}
    if v80_active:
        channel_preds["casmi_spectrum_model_ours_v80"] = {}
    if v1_active and v80_active:
        channel_preds["ensemble_0.2v1+0.8v80"] = {}
    if fpnet_active:
        channel_preds["casmi26-fold-safe-fpnet"] = {}
    if dreams_active:
        channel_preds["dreams_knn"] = {}
    channel_preds["prior_raw_inchikey14"] = {}
    channel_preds["prior_tautomer_canon_ik14"] = {}
    channel_preds["prior_enhanced_mesh_synonyms"] = {}
    channel_preds["sugar_and_acyl_rules"] = {}

    channel_scores: Dict[str, List[float]] = {k: [] for k in channel_preds}
    oof_records: List[Dict[str, Any]] = []
    oof_writer = None
    oof_schema = _get_oof_arrow_schema() if (oof_output_path is not None and HAS_PYARROW) else None
    oof_rows_written = 0
    q_since_oof_flush = 0
    if oof_output_path is not None:
        if not HAS_PYARROW:
            raise RuntimeError("pyarrow is required when oof_output_path is specified.")
        Path(oof_output_path).parent.mkdir(parents=True, exist_ok=True)

    # Sort by neutral_mass ascending so adjacent queries share ~85-95% of ±ppm window (cache efficiency)
    sorted_df = queries_df.sort_values("neutral_mass", ascending=True, ignore_index=True)
    total_q = len(sorted_df)
    t_start = time.time()
    t_v1v80 = 0.0
    t_fpnet = 0.0
    t_dreams = 0.0
    t_priors = 0.0

    pop_feat_mat = pop_table.get("features", np.zeros((0, len(POP_FEATURE_COLS)), dtype=np.float32))
    canon_to_pop = pop_table.get("canon_to_idx", {})
    raw_to_pop = pop_table.get("raw_to_idx", {})
    syn_map = pop_table.get("synonyms", {})
    alias_map = pop_table.get("alias_map", {})

    idx_pop = POP_FEATURE_COLS.index("pop")
    idx_sub = POP_FEATURE_COLS.index("log1p_substances")
    idx_pub = POP_FEATURE_COLS.index("log1p_pubmed")
    idx_pat = POP_FEATURE_COLS.index("log1p_patents")
    idx_msh = POP_FEATURE_COLS.index("log1p_mesh")
    idx_coc = POP_FEATURE_COLS.index("np_coconut")
    idx_lot = POP_FEATURE_COLS.index("np_lotus")
    idx_npa = POP_FEATURE_COLS.index("np_npatlas")
    idx_snp = POP_FEATURE_COLS.index("src_natural_product")
    idx_smp = POP_FEATURE_COLS.index("src_metabolite_pathway")
    idx_scv = POP_FEATURE_COLS.index("src_chemical_vendor")

    try:
        for q_idx, (_, row) in enumerate(sorted_df.iterrows(), 1):
            mid = str(row["molecule_id"])
            nm = float(row.get("neutral_mass", 200.0))
            true_k = str(row.get("true_ik14", ""))[:14]
            raw_k = str(row.get("raw_ik14", ""))[:14]
            is_np_v = int(bool(row.get("is_np_verified", False)))
            ingest_lib = str(row.get("ingest_lib", "unknown"))
            specs = row.get("spectra", [])
            if not specs:
                specs = [{"mzs": [100.0, 150.0], "intensities": [0.5, 1.0], "precursor_mz": nm + 1.007276, "adduct": "[M+H]+", "polarity": "positive", "collision_energy": 20.0}]

            cands = candidate_pool.query(nm, ppm=ppm)
            c_smiles, c_keys, c_masses, c_srcs = cands["smiles"], cands["ik14s"], cands["masses"], cands["sources"]
            n_cands = len(c_smiles)
            if n_cands == 0:
                for ch in channel_preds:
                    channel_preds[ch][mid] = []
                if q_idx % 500 == 0 or q_idx == total_q:
                    print(
                        f"  Scored {q_idx}/{total_q} queries ({time.time() - t_start:.1f}s) | "
                        f"[TIMING] v1+v80={t_v1v80:.1f}s | fpnet={t_fpnet:.1f}s | dreams={t_dreams:.1f}s | priors+canon={t_priors:.1f}s",
                        flush=True,
                    )
                continue

            _t0 = time.time()
            v1_sc = batch_score_spectrum_model(v1_model, v1_feat, v1_cfg, specs, c_smiles, device=dev, fp_cache=v_fp_cache) if v1_active else None
            v80_sc = batch_score_spectrum_model(v80_model, v80_feat, v80_cfg, specs, c_smiles, device=dev, fp_cache=v_fp_cache) if v80_active else None
            # Ensemble: 0.2*v1 + 0.8*v80 (v80 strongly outperforms v1; used for shortlist & OOF ranking)
            if v1_sc is not None and v80_sc is not None:
                ens_sc = blend_z_scores(v1_sc, v80_sc, weight_a=0.2)
            elif v80_sc is not None:
                ens_sc = v80_sc
            elif v1_sc is not None:
                ens_sc = v1_sc
            else:
                ens_sc = np.zeros(n_cands, dtype=float)
            t_v1v80 += time.time() - _t0

            _t_priors_0 = time.time()
            cand_pop_feats = np.zeros((n_cands, len(POP_FEATURE_COLS)), dtype=np.float32)
            raw_pop_sc = np.zeros(n_cands, dtype=np.float32)
            syn_sc = np.zeros(n_cands, dtype=np.float32)

            for ci, (rk, src_s) in enumerate(zip(c_keys, c_srcs)):
                r_idx = raw_to_pop.get(rk)
                if r_idx is not None:
                    raw_pop_sc[ci] = pop_feat_mat[r_idx, idx_pop]
                p_idx = canon_to_pop.get(rk)
                if p_idx is None and rk in alias_map:
                    ak = alias_map[rk]
                    p_idx = canon_to_pop.get(ak)
                    if p_idx is None:
                        p_idx = raw_to_pop.get(ak)
                if p_idx is None:
                    p_idx = r_idx
                if p_idx is not None:
                    cand_pop_feats[ci] = pop_feat_mat[p_idx]
                else:
                    aux = aux_map.get(rk)
                    if aux:
                        cand_pop_feats[ci, idx_sub] = aux.get("log1p_substances", 0.0)
                        cand_pop_feats[ci, idx_pub] = aux.get("log1p_pubmed", 0.0)
                        cand_pop_feats[ci, idx_pat] = aux.get("log1p_patents", 0.0)
                        cand_pop_feats[ci, idx_coc] = aux.get("np_coconut", 0.0)
                        cand_pop_feats[ci, idx_lot] = aux.get("np_lotus", 0.0)
                        cand_pop_feats[ci, idx_npa] = aux.get("np_npatlas", 0.0)
                        cand_pop_feats[ci, idx_snp] = aux.get("src_natural_product", 0.0)
                    if "coconut" in src_s.lower():
                        cand_pop_feats[ci, idx_coc] = 1.0
                        cand_pop_feats[ci, idx_snp] = 1.0
                syn_val = syn_map.get(rk)
                if syn_val is None and rk in alias_map:
                    syn_val = syn_map.get(alias_map[rk], 0.0)
                syn_sc[ci] = float(syn_val or 0.0)

            canon_pop_sc = cand_pop_feats[:, idx_pop]
            mesh_sc = cand_pop_feats[:, idx_msh]

            rules_dict = score_sugar_and_acyl_units(
                specs, candidate_keys=c_keys, pool_units=pool_units_map, alias_map=alias_map
            )
            rules_sc = np.array([rules_dict.get(rk, 0.0) for rk in c_keys], dtype=float)

            prior_raw_score = ens_sc + 0.12 * (raw_pop_sc / 20.0)
            prior_canon_score = ens_sc + 0.12 * (canon_pop_sc / 20.0)
            prior_enh_score = ens_sc + 0.12 * (canon_pop_sc / 20.0) + 0.08 * (mesh_sc / 5.0) + 0.05 * syn_sc
            rules_final_score = prior_enh_score + rules_sc
            t_priors += time.time() - _t_priors_0

            fp_sc: Optional[np.ndarray] = None
            if fpnet_active and fpnet_bundle is not None:
                _t0 = time.time()
                try:
                    # Union shortlist: prioritize top-64 by rules_final_score first (guarantees 0 NaNs in OOF),
                    # then fill up to fpnet_shortlist_k=160 from top-128 by v80 ∪ top-64 by v1.
                    short_k = max(1, int(fpnet_shortlist_k)) if fpnet_shortlist_k else n_cands
                    if n_cands > short_k:
                        prioritized_rules = [int(i) for i in np.argsort(-rules_final_score)[:64]]
                        shortlist_set: Set[int] = set()
                        prioritized: List[int] = []
                        for ii in prioritized_rules:
                            if ii not in shortlist_set:
                                shortlist_set.add(ii)
                                prioritized.append(ii)
                                if len(prioritized) >= short_k:
                                    break
                        if len(prioritized) < short_k:
                            spec_pool: Set[int] = set()
                            if v80_sc is not None:
                                spec_pool.update(int(i) for i in np.argsort(-v80_sc)[:128])
                            if v1_sc is not None:
                                spec_pool.update(int(i) for i in np.argsort(-v1_sc)[:64])
                            remaining = sorted(
                                (i for i in spec_pool if i not in shortlist_set),
                                key=lambda i: -float(ens_sc[i]),
                            )
                            prioritized.extend(remaining[: short_k - len(prioritized)])
                        shortlist_idx = np.array(sorted(prioritized), dtype=np.intp)
                        shortlist_smiles = [c_smiles[i] for i in shortlist_idx]
                        short_scores = batch_score_fpnet(fpnet_bundle, specs, shortlist_smiles, device=dev, fp_cache=fpnet_fp_cache)
                        if short_scores is not None:
                            fp_sc = np.full(n_cands, np.nan, dtype=float)
                            fp_sc[shortlist_idx] = short_scores
                    else:
                        fp_sc = batch_score_fpnet(fpnet_bundle, specs, c_smiles, device=dev, fp_cache=fpnet_fp_cache)
                except Exception:
                    traceback.print_exc()
                    print(
                        "  [FPNet Diagnostic] batch_score_fpnet failed; disabling FPNet for remaining queries.\n"
                        + _describe_module_signatures(getattr(fpnet_bundle, "eval_mod", None), assets.get("fpnet_eval_ckpt"))
                    )
                    fp_sc = None
                    fpnet_active = False
                    eval_ctx["fpnet_active"] = False
                    channel_preds.pop("casmi26-fold-safe-fpnet", None)
                    channel_scores.pop("casmi26-fold-safe-fpnet", None)
                t_fpnet += time.time() - _t0

            if dreams_active:
                _t0 = time.time()
                d_dict = score_dreams_knn(
                    dreams_idx_df, dreams_emb, specs[0], c_keys,
                    query_ik14=true_k, query_raw_ik14=raw_k, query_id=mid,
                    query_embedding=query_dreams_embs.get(mid),
                    ik_to_rows=ik_to_dreams_rows,
                    dreams_train_idx_arr=dreams_train_idx_arr,
                    fold0_train_idxs=fold0_train_idxs,
                )
                dreams_sc = np.array([d_dict.get(k, 0.0) for k in c_keys], dtype=float)
                t_dreams += time.time() - _t0
            else:
                dreams_sc = None

            _t_canon_0 = time.time()
            canon_local_cache: Dict[int, str] = {}

            def _get_canon_at(idx_c: int) -> str:
                val = canon_local_cache.get(idx_c)
                if val is None:
                    val = canon_ik14(c_smiles[idx_c]) or c_keys[idx_c]
                    canon_local_cache[idx_c] = val
                return val

            def _top25_canon(sc_arr: np.ndarray) -> List[str]:
                # Fast-path: all-zero / constant non-positive channel (no signal) — skip RDKit calls
                if len(sc_arr) == 0:
                    return []
                if float(np.ptp(sc_arr)) <= 1e-12 and float(sc_arr.max()) <= 0.0:
                    return [str(k) for k in c_keys[:25]]
                order = np.argsort(-sc_arr)[:100]
                seen_k: Set[str] = set()
                res: List[str] = []
                for ii in order:
                    ck_i = _get_canon_at(int(ii))
                    if ck_i and ck_i not in seen_k:
                        seen_k.add(ck_i)
                        res.append(ck_i)
                        if len(res) >= 25:
                            break
                return res

            top_sample_idx = np.argsort(-rules_final_score)[:25]
            if v1_sc is not None:
                channel_preds["casmi_spectrum_model_v1"][mid] = _top25_canon(v1_sc)
                channel_scores["casmi_spectrum_model_v1"].append(v1_sc[top_sample_idx].astype(np.float32))
            if v80_sc is not None:
                channel_preds["casmi_spectrum_model_ours_v80"][mid] = _top25_canon(v80_sc)
                channel_scores["casmi_spectrum_model_ours_v80"].append(v80_sc[top_sample_idx].astype(np.float32))
            if v1_sc is not None and v80_sc is not None:
                channel_preds["ensemble_0.2v1+0.8v80"][mid] = _top25_canon(ens_sc)
                channel_scores["ensemble_0.2v1+0.8v80"].append(ens_sc[top_sample_idx].astype(np.float32))
            if fp_sc is not None and "casmi26-fold-safe-fpnet" in channel_preds:
                fp_rank_sc = np.where(np.isfinite(fp_sc), fp_sc, -1e9)
                channel_preds["casmi26-fold-safe-fpnet"][mid] = _top25_canon(fp_rank_sc)
                channel_scores["casmi26-fold-safe-fpnet"].append(fp_rank_sc[top_sample_idx].astype(np.float32))
            if dreams_sc is not None:
                if len(dreams_sc) > 0 and float(np.max(dreams_sc)) <= 0.0:
                    channel_preds["dreams_knn"][mid] = [str(k) for k in c_keys[:25]]
                else:
                    channel_preds["dreams_knn"][mid] = _top25_canon(dreams_sc)
                channel_scores["dreams_knn"].append(dreams_sc[top_sample_idx].astype(np.float32))

            channel_preds["prior_raw_inchikey14"][mid] = _top25_canon(prior_raw_score)
            channel_scores["prior_raw_inchikey14"].append(prior_raw_score[top_sample_idx].astype(np.float32))
            channel_preds["prior_tautomer_canon_ik14"][mid] = _top25_canon(prior_canon_score)
            channel_scores["prior_tautomer_canon_ik14"].append(prior_canon_score[top_sample_idx].astype(np.float32))
            channel_preds["prior_enhanced_mesh_synonyms"][mid] = _top25_canon(prior_enh_score)
            channel_scores["prior_enhanced_mesh_synonyms"].append(prior_enh_score[top_sample_idx].astype(np.float32))
            channel_preds["sugar_and_acyl_rules"][mid] = _top25_canon(rules_final_score)
            channel_scores["sugar_and_acyl_rules"].append(rules_final_score[top_sample_idx].astype(np.float32))

            # OOF top-64: union of top-32 by fpnet (when active) and top-32 by rules, padded from rules
            oof_list: List[int] = []
            oof_seen: Set[int] = set()
            if fp_sc is not None and fpnet_active:
                fp_finite = np.where(np.isfinite(fp_sc), fp_sc, -1e9)
                for i in np.argsort(-fp_finite)[:32]:
                    ii = int(i)
                    if ii not in oof_seen:
                        oof_seen.add(ii)
                        oof_list.append(ii)
            rules_ranked = [int(i) for i in np.argsort(-rules_final_score)]
            for ii in rules_ranked[:32]:
                if ii not in oof_seen:
                    oof_seen.add(ii)
                    oof_list.append(ii)
            for ii in rules_ranked:
                if len(oof_list) >= oof_top_k:
                    break
                if ii not in oof_seen:
                    oof_seen.add(ii)
                    oof_list.append(ii)
            oof_order = oof_list[:oof_top_k]

            for ci in oof_order:
                ck = _get_canon_at(ci)
                rk = c_keys[ci]
                rec = {
                    "molecule_id": mid,
                    "smiles": c_smiles[ci],
                    "ik14": ck,
                    "is_true": int(bool(true_k and (ck == true_k or rk == true_k or (raw_k and rk == raw_k)))),
                    "v1_score": float(v1_sc[ci]) if v1_sc is not None else np.nan,
                    "v80_score": float(v80_sc[ci]) if v80_sc is not None else np.nan,
                    "ens_score": float(ens_sc[ci]),
                    "fpnet_f0_score": float(fp_sc[ci]) if fp_sc is not None else np.nan,
                    "dreams_knn_score": float(dreams_sc[ci]) if dreams_sc is not None else np.nan,
                    "mass_err_ppm": float(ppm_diff(c_masses[ci], nm)),
                    "pop": float(cand_pop_feats[ci, idx_pop]),
                    "log1p_substances": float(cand_pop_feats[ci, idx_sub]),
                    "log1p_pubmed": float(cand_pop_feats[ci, idx_pub]),
                    "log1p_patents": float(cand_pop_feats[ci, idx_pat]),
                    "log1p_mesh": float(cand_pop_feats[ci, idx_msh]),
                    "np_coconut": float(cand_pop_feats[ci, idx_coc]),
                    "np_lotus": float(cand_pop_feats[ci, idx_lot]),
                    "np_npatlas": float(cand_pop_feats[ci, idx_npa]),
                    "src_natural_product": float(cand_pop_feats[ci, idx_snp]),
                    "src_metabolite_pathway": float(cand_pop_feats[ci, idx_smp]),
                    "src_chemical_vendor": float(cand_pop_feats[ci, idx_scv]),
                    "rules_score": float(rules_sc[ci]),
                    "in_v2_pool": int(ck in candidate_pool.v2_key_set or rk in candidate_pool.v2_key_set),
                    "in_superpool": int(ck in candidate_pool.key_set or rk in candidate_pool.key_set),
                    "is_enveda180_only": int(ck in e180_set or rk in e180_set),
                    "is_np_verified": is_np_v,
                    "ingest_lib": ingest_lib,
                    "cand_source": str(c_srcs[ci]),
                }
                oof_records.append(rec)

            # Streamed OOF parquet flush every oof_flush_queries (default 2,000 queries)
            q_since_oof_flush += 1
            if oof_output_path is not None and oof_records and q_since_oof_flush >= max(1, int(oof_flush_queries)):
                batch_df = pd.DataFrame(oof_records)
                tbl = pa.Table.from_pandas(batch_df, schema=oof_schema, preserve_index=False)
                if oof_writer is None:
                    oof_writer = pq.ParquetWriter(str(oof_output_path), oof_schema)
                oof_writer.write_table(tbl)
                oof_rows_written += len(oof_records)
                oof_records.clear()
                q_since_oof_flush = 0

            t_priors += time.time() - _t_canon_0
            if q_idx % 500 == 0 or q_idx == total_q:
                print(
                    f"  Scored {q_idx}/{total_q} queries ({time.time() - t_start:.1f}s) | "
                    f"[TIMING] v1+v80={t_v1v80:.1f}s | fpnet={t_fpnet:.1f}s | dreams={t_dreams:.1f}s | priors+canon={t_priors:.1f}s",
                    flush=True,
                )
    finally:
        # Final crash-safe OOF flush & ParquetWriter close
        if oof_output_path is not None:
            try:
                if oof_records:
                    batch_df = pd.DataFrame(oof_records)
                    tbl = pa.Table.from_pandas(batch_df, schema=oof_schema, preserve_index=False)
                    if oof_writer is None:
                        oof_writer = pq.ParquetWriter(str(oof_output_path), oof_schema)
                    oof_writer.write_table(tbl)
                    oof_rows_written += len(oof_records)
                    oof_records.clear()
                elif oof_writer is None:
                    empty_tbl = pa.Table.from_pylist([], schema=oof_schema)
                    oof_writer = pq.ParquetWriter(str(oof_output_path), oof_schema)
                    oof_writer.write_table(empty_tbl)
            finally:
                if oof_writer is not None:
                    oof_writer.close()

    final_scores = {k: np.concatenate(v).astype(np.float32) for k, v in channel_scores.items() if v}
    if oof_output_path is not None:
        return channel_preds, final_scores, {"oof_path": str(oof_output_path), "rows_written": oof_rows_written}
    return channel_preds, final_scores, oof_records


def compile_scorecard_table(
    channel_preds: Dict[str, Dict[str, List[str]]],
    truths: Dict[str, str],
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Compile evaluation scorecard with 95% bootstrap CIs and Win/Loss/Tie."""
    query_order = sorted(truths.keys())
    v1_preds = channel_preds.get("casmi_spectrum_model_v1", {})
    v1_eval = evaluate_predictions(v1_preds, truths) if v1_preds else {"mrr25": 0.0, "per_query_rr": {}}
    v1_rrs = v1_eval["per_query_rr"]

    base_preds = channel_preds.get("prior_raw_inchikey14", channel_preds.get("ensemble_0.2v1+0.8v80", v1_preds))
    base_eval = evaluate_predictions(base_preds, truths) if base_preds else {"mrr25": 0.0, "per_query_rr": {}}

    rows = []
    for ch_name, preds in channel_preds.items():
        if not preds:
            continue
        sub_preds = {mid: preds[mid] for mid in query_order if mid in preds}
        ev = evaluate_predictions(sub_preds, truths)
        rrs = ev["per_query_rr"]
        ci_v1 = paired_bootstrap_ci(rrs, v1_rrs, n_boot=n_boot, seed=seed, query_order=query_order) if v1_rrs else {"ci_a": (0.0, 0.0)}
        wlt_v1 = compute_win_loss_tie(rrs, v1_rrs, query_order=query_order) if v1_rrs else {"win": 0, "loss": 0, "tie": 0}
        rows.append({
            "Channel / Ablation": ch_name,
            "Queries": len(truths),
            "MRR@25": round(ev["mrr25"], 4),
            "95% CI (MRR)": f"[{ci_v1['ci_a'][0]:.4f}, {ci_v1['ci_a'][1]:.4f}]",
            "Top-1": round(ev["top1"], 4),
            "Top-5": round(ev["top5"], 4),
            "Top-25": round(ev["top25"], 4),
            "R1 W/L/T vs v1": f"{wlt_v1['win']}/{wlt_v1['loss']}/{wlt_v1['tie']}",
            "Delta MRR vs v1": f"{ev['mrr25'] - v1_eval['mrr25']:+.4f}",
            "Delta MRR vs Base": f"{ev['mrr25'] - base_eval['mrr25']:+.4f}",
        })
    return pd.DataFrame(rows)


def export_oof_feature_table(
    candidate_records: List[Dict[str, Any]],
    output_path: Union[str, Path],
) -> pd.DataFrame:
    """Export top-64 Level-2 OOF candidate features to cv_oof_features_np_fold0.parquet."""
    base_cols = ["molecule_id", "smiles", "ik14", "is_true"] + OOF_REQUIRED_FEATURE_COLS + ["ens_score", "cand_source"]
    df = pd.DataFrame(candidate_records) if candidate_records else pd.DataFrame(columns=base_cols)
    for col in base_cols:
        if col not in df.columns:
            df[col] = np.nan
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_p, index=False)
    return df


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively convert NumPy/Path types and replace NaN/Inf with None."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_json(x) for x in obj.tolist()]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(x) for x in obj]
    return obj


def generate_cv_report(
    env_info: Dict[str, Any],
    slice_summaries: Dict[str, Any],
    pool_recalls: Dict[str, Any],
    scorecards: Dict[str, pd.DataFrame],
    complementarity_df: pd.DataFrame,
    spearman_df: pd.DataFrame,
    output_json_path: Union[str, Path],
) -> Dict[str, Any]:
    """Generate and serialize leak-free NP CV report."""
    compact_recalls = {
        k: ({sk: sv for sk, sv in v.items() if sk != "per_query_hits"} if isinstance(v, dict) else v)
        for k, v in pool_recalls.items()
    }
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "environment": env_info,
        "evaluation_slices": slice_summaries,
        "candidate_pool_recall_ceilings": compact_recalls,
        "scorecards": {k: df.to_dict(orient="records") for k, df in scorecards.items()},
        "top25_complementarity_matrix": complementarity_df.to_dict(orient="split"),
        "spearman_rank_correlation_matrix": spearman_df.to_dict(orient="split"),
    }
    clean = _sanitize_for_json(report)
    out_p = Path(output_json_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(clean, indent=2), encoding="utf-8")
    return clean
