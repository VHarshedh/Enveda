"""
Evaluation and Cross-Validation Benchmarking Harness for Strategy 2 (Enveda CASMI 2026).
Provides modular, leak-free fold evaluation, candidate pool recall auditing,
real batched GPU neural scoring for spectrum models and FPNet, knowledge/prior ablations,
and Level-2 OOF feature export.
"""
from __future__ import annotations

import gc
import glob
import importlib.util
import json
import math
import os
import sys
import time
import types
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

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

# PyTorch
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F_nn
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False
    nn = object  # type: ignore

# RDKit Initialization & Tautomer Canonicalization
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


# ── 1. Tautomer Canonicalization Cache ─────────────────────────────────────────
_TE_INSTANCE: Optional[Any] = None

def get_tautomer_enumerator():
    """Retrieve or lazily construct a standardized TautomerEnumerator."""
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
    """
    Compute RDKit tautomer-canonical InChIKey14.
    Matches competition match rule: TautomerEnumerator(50, 100) -> MolToInchiKey[:14].
    """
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


# ── 2. Mass & Adduct Chemistry Calculations ────────────────────────────────────
ADDUCT_SPECS: Dict[str, Tuple[int, float]] = {
    "[M+H]+": (1, 1.007276),
    "[M-H]-": (1, -1.007276),
    "[M+Na]+": (1, 22.989218),
    "[M+NH4]+": (1, 18.033823),
    "[M+K]+": (1, 38.963158),
    "[M+H-H2O]+": (1, -17.002740),
    "[M-H-H2O]-": (1, -19.018317),
    "[M+FA-H]-": (1, 44.998201),
    "[M+HCOO]-": (1, 44.998201),
    "[M+Cl]-": (1, 34.969402),
    "[M+Br]-": (1, 78.918886),
    "[M+2H]2+": (2, 2.014552),
    "[M-2H]2-": (2, -2.014552),
    "[M+H+Na]2+": (2, 23.996494),
    "[M+2Na]2+": (2, 45.978436),
    "[M+H-2H2O]+": (1, -35.013305),
    "[M+ACN+H]+": (1, 42.033823),
    "[M+CH3COO]-": (1, 59.013851),
    "[M+CH3COOH-H]-": (1, 59.013851),
    "[M+AcO]-": (1, 59.013851),
}
CARRIER_MASSES: Dict[str, float] = {k: v[1] for k, v in ADDUCT_SPECS.items()}

def parse_polarity(val: Any) -> str:
    """
    Normalize polarity value to 'positive' or 'negative'.
    Supports +1/-1, 'pos'/'neg', 'positive'/'negative', 'ESI-POS'/'ESI-NEG', booleans, and None/NaN.
    """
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
    if "pos" in s or s.startswith("+"):
        return "positive"
    return "positive"


def parse_collision_energy(val: Any, default: float = 20.0) -> float:
    """
    Parse collision_energy_ev safely across None/NaN, scalars, strings,
    and list/ndarray values (taking float(np.nanmean(val)) for arrays, defaulting to default).
    """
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
                import ast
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
    """Safely convert value to finite float, coalescing None, NaN, Inf, and non-convertibles to default."""
    if val is None:
        return float(default)
    try:
        if np.isscalar(val) and pd.isna(val):
            return float(default)
        f = float(val)
        return float(default) if (math.isnan(f) or math.isinf(f)) else f
    except (ValueError, TypeError):
        return float(default)


def calc_neutral_mass(precursor_mz: float, adduct: Any, polarity: str = "positive", pol: Optional[str] = None) -> float:
    """
    Compute neutral monoisotopic mass from precursor m/z, adduct, and polarity.
    Uses explicit ADDUCT_SPECS mapping adduct -> (z, delta_m):
      neutral_mass = z * precursor_mz - delta_m
    NEVER assigns z=2 merely because '2' appears in the adduct string (e.g. H2O).
    """
    add_clean = str(adduct).strip() if adduct is not None else ""
    pol_str = pol if pol is not None else polarity
    is_pos = parse_polarity(pol_str) == "positive"
    mz = float(precursor_mz) if precursor_mz is not None and not (isinstance(precursor_mz, float) and np.isnan(precursor_mz)) else 200.0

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
    """Relative ppm deviation between two masses."""
    if mass1 <= 0:
        return 999999.0
    return abs(mass1 - mass2) / mass1 * 1e6


# ── 3. Dynamic Dataset & Model File Discovery ───────────────────────────────────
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
    required: bool = True,
    roots: Optional[List[str]] = None,
) -> Optional[Path]:
    """Dynamically discover datasets/models across Kaggle input directories."""
    search_dirs = [Path(r) for r in (roots or DEFAULT_SEARCH_ROOTS)]
    matches: List[Path] = []
    for sdir in search_dirs:
        if not sdir.exists():
            continue
        try:
            for hit in sdir.glob(f"**/{pattern}"):
                if hit.is_file():
                    matches.append(hit)
        except Exception:
            continue
    if not matches:
        if required:
            raise FileNotFoundError(
                f"Required asset matching '{pattern}' (hint='{hint}') not found in {search_dirs}"
            )
        return None
    if hint:
        h_lower = hint.lower()
        hinted = [p for p in matches if h_lower in str(p).lower()]
        if hinted:
            matches = hinted
    return sorted(matches, key=lambda p: (len(str(p)), -p.stat().st_mtime))[0]


def discover_checkpoint(
    pattern: str = "final_model.pt",
    hint: Optional[str] = None,
    roots: Optional[List[str]] = None,
) -> Optional[Path]:
    """Discover PyTorch model checkpoint (.pt/.pth) preferentially matching hint."""
    return find_file(pattern, hint=hint, required=False, roots=roots)


def discover_all_assets(roots: Optional[List[str]] = None) -> Dict[str, Optional[str]]:
    """Scan and resolve all known Strategy 2 assets."""
    asset_patterns = {
        "train": ("train.parquet", None),
        "folds": ("*fold*.parquet", None),
        "splits": ("*split*.parquet", "split"),
        "panel": ("*panel*.parquet", "panel"),
        "v2_pool": ("pool_meta.parquet", None),
        "nat_prod": ("natural_products.parquet", None),
        "coconut": ("coconut_index*.parquet", None),
        "ext_mass": ("ext_mass.parquet", None),
        "delta_pc": ("delta_pubchem_tier.parquet", None),
        "growth_pc": ("growth_pubchem_tier.parquet", None),
        "pc_mass": ("pc_mass.npy", None),
        "pc_keys": ("pc_keys.npy", None),
        "popularity": ("pool_popularity.csv", None),
        "rules": ("selected_rules.json", None),
        "units": ("pool_units.parquet", None),
        "v1_model": ("final_model.pt", "v1"),
        "v80_model": ("final_model.pt", "v80"),
        "fpnet_f0": ("fpnet_fold0.pt", "fold"),
        "dreams_emb": ("*DreaMS_embeddings*.npy", "dreams"),
        "dreams_idx": ("*DreaMS_index*.parquet", "dreams"),
        "spec2mol": ("*spec2mol*.pt", "spec2mol"),
    }
    resolved = {}
    for key, (pat, hint) in asset_patterns.items():
        if key in ["v1_model", "v80_model", "fpnet_f0", "spec2mol"]:
            hit = discover_checkpoint(pat, hint=hint, roots=roots)
        elif key == "train":
            hit = find_file("train.parquet", hint=None, required=False, roots=roots)
            if not hit:
                hit = find_file("*train*.parquet", hint=None, required=False, roots=roots)
        elif key == "folds":
            hit = find_file("*fold*.parquet", hint=None, required=False, roots=roots)
            if not hit:
                hit = find_file("*fold*.csv", hint=None, required=False, roots=roots)
        elif key == "pc_keys":
            hit = find_file("pc_keys.npy", hint=None, required=False, roots=roots)
            if not hit:
                hit = find_file("pc_ik14.npy", hint=None, required=False, roots=roots)
            if not hit:
                hit = find_file("pc_smiles.npy", hint=None, required=False, roots=roots)
        else:
            hit = find_file(pat, hint=hint, required=False, roots=roots)
        resolved[key] = str(hit) if hit else None
    return resolved


# ── 4. Leak-Free Evaluation Slices & Molecule-Level Grouping ──────────────────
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
    """
    Derive molecule_id cleanly if absent: use molecule_id if present,
    else inchikey14 / identity_key if present, else tautomer-canonical canon_ik14(smiles)
    (computed on unique SMILES only, then mapped back via dict).
    """
    if "smiles" not in df.columns and "normalized_smiles" in df.columns:
        df["smiles"] = df["normalized_smiles"]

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


def load_fold0_train_streamed(
    train_path: Union[str, Path],
    folds_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Stream row-groups from train.parquet to project and filter only fold-0 records.
    Prevents ~14-18 GB host RAM spike by pre-filtering row-groups against fold-0 join keys
    before converting pyarrow tables to pandas.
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
            f"folds_df cols: {list(folds_df.columns) if folds_df is not None else None}, "
            f"train schema: {schema_names}"
        )

    # Filter folds_df to fold 0 first and detect join key
    priority_keys = ["spectrum_id", "molecule_id", "inchikey14", "identity_key", "smiles"]
    join_key = None
    fold0_keys = None

    if folds_df is not None and fold_col in folds_df.columns:
        f0_mask = folds_df[fold_col].astype(str).str.strip().str.lower().isin(["0", "fold0", "val_model", "0.0"]) | (folds_df[fold_col] == 0)
        folds_f0 = folds_df[f0_mask]
        for k in priority_keys:
            if k in folds_f0.columns and k in schema_names:
                join_key = k
                break
        if join_key is None:
            common = [c for c in folds_f0.columns if c in schema_names and c != fold_col]
            if common:
                join_key = common[0]
            else:
                raise KeyError(
                    f"No join key found between folds_df ({list(folds_f0.columns)}) and train schema ({schema_names}) across {priority_keys}"
                )
        fold0_keys = set(folds_f0[join_key].dropna().unique())
    elif fold_col in schema_names:
        join_key = fold_col
        fold0_keys = {0, "0", "fold0", "val_model", "0.0"}

    # Project only required metadata/spectra columns (skipping unused columns)
    required_candidates = [
        join_key,
        "spectrum_id", "molecule_id", "inchikey14", "identity_key",
        "smiles", "normalized_smiles", "true_ik14",
        "precursor_mz", "adduct", "polarity", "ionization_mode", "ion_mode",
        "collision_energy_ev", "collision_energy",
        "instrument_type", "instrument", "neutral_mass", "mass_bin", "polarity_bin",
        "ms2_mzs", "peaks_mz", "mz",
        "ms2_normalized_intensities", "peaks_intensity", "inten",
        fold_col,
    ]
    cols_to_read = [c for c in dict.fromkeys(required_candidates) if c and c in schema_names]

    # Stream batch by batch filtering each batch to fold-0 join keys
    matching_dfs: List[pd.DataFrame] = []
    if fold0_keys is not None and len(fold0_keys) > 0 and join_key is not None:
        key_list = list(fold0_keys)
        key_set_str = set(str(k) for k in key_list)
        try:
            val_set = pa.array(key_list)
        except Exception:
            val_set = pa.array(list(key_set_str), type=pa.string())

        for batch in pf.iter_batches(batch_size=32768, columns=cols_to_read):
            tbl = pa.Table.from_batches([batch])
            col_data = tbl[join_key]
            try:
                mask = pc.is_in(col_data, value_set=val_set)
                filt_table = tbl.filter(mask)
            except Exception:
                try:
                    str_col = pc.cast(col_data, pa.string())
                    str_val_set = pa.array(list(key_set_str), type=pa.string())
                    mask = pc.is_in(str_col, value_set=str_val_set)
                    filt_table = tbl.filter(mask)
                except Exception:
                    col_series = col_data.to_pandas().astype(str)
                    mask_np = col_series.isin(key_set_str).values
                    filt_table = tbl.filter(pa.array(mask_np))

            if filt_table.num_rows > 0:
                matching_dfs.append(filt_table.to_pandas())
    else:
        for batch in pf.iter_batches(batch_size=32768, columns=cols_to_read):
            tbl = pa.Table.from_batches([batch])
            matching_dfs.append(tbl.to_pandas())

    if matching_dfs:
        train_f0 = pd.concat(matching_dfs, ignore_index=True)
    else:
        train_f0 = pd.DataFrame(columns=cols_to_read)

    return train_f0


def load_evaluation_slices(
    train_df: pd.DataFrame,
    folds_df: Optional[pd.DataFrame] = None,
    panel_df: Optional[pd.DataFrame] = None,
    max_queries: Optional[int] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Construct leak-free evaluation slices with molecule-level grouping.
    Groups all replicate spectra by molecule_id before scoring, pooling replicate
    spectra properties without peeking at smiles.
    """
    # 1. Print discovered column names before merging
    print(f"  [load_evaluation_slices] train_df columns: {list(train_df.columns)}")
    print(f"  [load_evaluation_slices] folds_df columns: {list(folds_df.columns) if folds_df is not None else None}")
    if panel_df is not None:
        print(f"  [load_evaluation_slices] panel_df columns: {list(panel_df.columns)}")

    # 2. Detect the fold column dynamically across candidate names (folds_df first, then train_df)
    candidate_fold_cols = ["fold_identity", "fold", "fold_id", "split3", "split"]
    fold_col = None
    fold_source = None
    if folds_df is not None:
        for c in candidate_fold_cols:
            if c in folds_df.columns:
                fold_col = c
                fold_source = "folds_df"
                break
    if fold_col is None:
        for c in candidate_fold_cols:
            if c in train_df.columns:
                fold_col = c
                fold_source = "train_df"
                break
    if fold_col is None:
        raise KeyError(
            f"Fold column not found across {candidate_fold_cols}. "
            f"folds_df cols: {list(folds_df.columns) if folds_df is not None else None}, "
            f"train_df cols: {list(train_df.columns)}"
        )
    print(f"  [load_evaluation_slices] Detected fold column '{fold_col}' in {fold_source}")

    # 3. Filter folds_df to fold 0 BEFORE joining with train_df
    # 4. Detect join key dynamically in priority order: spectrum_id -> molecule_id -> inchikey14 -> identity_key -> smiles
    # Join train_df against pre-filtered fold-0 table without train_df.copy() first
    if fold_source == "folds_df" and folds_df is not None:
        f0_mask = folds_df[fold_col].astype(str).str.strip().str.lower().isin(["0", "fold0", "val_model", "0.0"]) | (folds_df[fold_col] == 0)
        folds_f0 = folds_df[f0_mask]

        priority_keys = ["spectrum_id", "molecule_id", "inchikey14", "identity_key", "smiles"]
        join_key = None
        for k in priority_keys:
            if k in folds_f0.columns and k in train_df.columns:
                join_key = k
                break
        if join_key is None:
            common = [c for c in folds_f0.columns if c in train_df.columns and c != fold_col]
            if common:
                join_key = common[0]
            else:
                raise KeyError(
                    f"No join key found between folds_df ({list(folds_f0.columns)}) and train_df ({list(train_df.columns)}) "
                    f"across {priority_keys}"
                )
        print(f"  [load_evaluation_slices] Filtered folds_df to {len(folds_f0)} fold-0 rows; joining on '{join_key}'")
        folds_f0_sub = folds_f0.drop_duplicates(subset=[join_key])
        if folds_f0_sub[join_key].dtype != train_df[join_key].dtype:
            folds_f0_sub = folds_f0_sub.assign(**{join_key: folds_f0_sub[join_key].astype(str)})
            train_df = train_df.assign(**{join_key: train_df[join_key].astype(str)})
        if fold_col in train_df.columns and fold_col != join_key:
            train_cols = [c for c in train_df.columns if c != fold_col]
            merged = folds_f0_sub[[join_key, fold_col]].merge(train_df[train_cols], on=join_key, how="inner")
        else:
            merged = folds_f0_sub[[join_key, fold_col]].merge(train_df, on=join_key, how="inner")
    else:
        f0_mask = train_df[fold_col].astype(str).str.strip().str.lower().isin(["0", "fold0", "val_model", "0.0"]) | (train_df[fold_col] == 0)
        merged = train_df[f0_mask].copy()
        print(f"  [load_evaluation_slices] Filtered train_df directly to {len(merged)} fold-0 rows using column '{fold_col}'")

    # Map normalized_smiles -> smiles if smiles absent so true_ik14 is computed via canon_ik14
    if "smiles" not in merged.columns and "normalized_smiles" in merged.columns:
        merged["smiles"] = merged["normalized_smiles"]

    # 5. Derive molecule_id cleanly if absent
    merged = ensure_molecule_id(merged)

    # Detect and standardize polarity from 'polarity' -> 'ionization_mode' -> 'ion_mode' -> 'positive'
    pol_source_col = None
    for c in ["polarity", "ionization_mode", "ion_mode"]:
        if c in merged.columns:
            pol_source_col = c
            break
    if pol_source_col is not None:
        merged["polarity"] = merged[pol_source_col].apply(parse_polarity)
    else:
        merged["polarity"] = "positive"
    merged["polarity_bin"] = merged["polarity"]

    # Add neutral_mass if missing
    if "neutral_mass" not in merged.columns:
        prec = merged.get("precursor_mz", 200.0)
        adduct = merged.get("adduct", "[M+H]+")
        pol = merged["polarity"]
        merged["neutral_mass"] = [
            calc_neutral_mass(p, a, pol=pl) for p, a, pl in zip(prec, adduct, pol)
        ]

    # Precompute tautomer-canonical truth keys (unique SMILES map)
    if "smiles" in merged.columns and "true_ik14" not in merged.columns:
        unique_smiles = merged["smiles"].dropna().unique()
        smi_map = {s: canon_ik14(s) for s in unique_smiles}
        merged["true_ik14"] = merged["smiles"].map(smi_map).fillna("").astype(str)
    elif "true_ik14" not in merged.columns:
        if "inchikey14" in merged.columns:
            merged["true_ik14"] = merged["inchikey14"].astype(str)
        elif "identity_key" in merged.columns:
            merged["true_ik14"] = merged["identity_key"].astype(str)
        elif "molecule_id" in merged.columns:
            merged["true_ik14"] = merged["molecule_id"].astype(str)

    merged["mass_bin"] = merged["neutral_mass"].apply(categorize_mass_bin)

    # Molecule-level grouping
    def group_molecule_spectra(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        rows = []
        for mid, grp in df.groupby("molecule_id", sort=False):
            first = grp.iloc[0]
            specs = []
            def_pmz = float(first["neutral_mass"]) + 1.007 if "neutral_mass" in first and not pd.isna(first["neutral_mass"]) else 200.0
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
                })
            f_val = first.get(fold_col, 0)
            try:
                f_id = int(f_val) if not pd.isna(f_val) else 0
            except (ValueError, TypeError):
                f_id = str(f_val)

            rows.append({
                "molecule_id": mid,
                "smiles": first.get("smiles", ""),
                "true_ik14": first.get("true_ik14", ""),
                "neutral_mass": float(first["neutral_mass"]),
                "mass_bin": first["mass_bin"],
                "polarity_bin": first["polarity_bin"],
                "instrument_type": first.get("instrument_type", first.get("instrument", "unknown")),
                "fold_identity": f_id,
                "n_replicates": len(grp),
                "spectra": specs,
            })
        return pd.DataFrame(rows)

    fold0_all_raw = merged
    inst_col = "instrument_type" if "instrument_type" in fold0_all_raw.columns else "instrument"
    if inst_col in fold0_all_raw.columns:
        timstof_mask = fold0_all_raw[inst_col].astype(str).str.contains("timstof", case=False, na=False)
        fold0_timstof_raw = fold0_all_raw[timstof_mask].copy() if timstof_mask.any() else fold0_all_raw.copy()
    else:
        fold0_timstof_raw = fold0_all_raw.copy()

    f0_timstof = group_molecule_spectra(fold0_timstof_raw)
    f0_all = group_molecule_spectra(fold0_all_raw)

    # Slice 3: np_panel_250
    if panel_df is not None:
        np_panel_raw = panel_df.copy()
        if "smiles" not in np_panel_raw.columns and "normalized_smiles" in np_panel_raw.columns:
            np_panel_raw["smiles"] = np_panel_raw["normalized_smiles"]
        np_panel_raw = ensure_molecule_id(np_panel_raw)
        pol_col_p = None
        for c in ["polarity", "ionization_mode", "ion_mode"]:
            if c in np_panel_raw.columns:
                pol_col_p = c
                break
        if pol_col_p is not None:
            np_panel_raw["polarity"] = np_panel_raw[pol_col_p].apply(parse_polarity)
        else:
            np_panel_raw["polarity"] = "positive"
        np_panel_raw["polarity_bin"] = np_panel_raw["polarity"]

        if "smiles" in np_panel_raw.columns and "true_ik14" not in np_panel_raw.columns:
            unique_smiles = np_panel_raw["smiles"].dropna().unique()
            smi_map = {s: canon_ik14(s) for s in unique_smiles}
            np_panel_raw["true_ik14"] = np_panel_raw["smiles"].map(smi_map).fillna("").astype(str)
        elif "true_ik14" not in np_panel_raw.columns and "inchikey14" in np_panel_raw.columns:
            np_panel_raw["true_ik14"] = np_panel_raw["inchikey14"].astype(str)
        if "neutral_mass" not in np_panel_raw.columns:
            np_panel_raw["neutral_mass"] = 350.0
        np_panel_raw["mass_bin"] = np_panel_raw["neutral_mass"].apply(categorize_mass_bin)
        np_panel = group_molecule_spectra(np_panel_raw)
    else:
        np_panel = pd.DataFrame()

    if max_queries is not None and max_queries > 0:
        f0_timstof = f0_timstof.head(max_queries).copy()
        f0_all = f0_all.head(max_queries).copy()

    return {
        "fold0_timstof": f0_timstof,
        "fold0_all": f0_all,
        "np_panel_250": np_panel,
    }


def load_fpnet_train_keys(fpnet_dir_or_file: Optional[Union[str, Path]]) -> Set[str]:
    """Extract training keys for fold 0 from casmi26-fold-safe-fpnet."""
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
            f"[LEAKAGE ALARM] FPNet fold-0 leaks {len(overlap)} molecules into fold-0 queries: {list(overlap)[:5]}"
        )
    print(f"  [VERIFIED] FPNet fold-0 is strictly leak-free against fold-0 queries (0 / {len(query_keys)} overlap).")


# ── 5. Candidate Pool Architecture & 3-Tier Recall ─────────────────────────────
class CandidatePool:
    """High-performance candidate pool indexed by float64 monoisotopic mass."""

    def __init__(self, masses: np.ndarray, ik14s: List[str], smiles: List[str], sources: List[str]):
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

    def query(self, target_mass: float, ppm: float = 10.0) -> Dict[str, Any]:
        """Binary search candidates within +-ppm tolerance."""
        if self.size == 0:
            return {"ik14s": [], "smiles": [], "sources": [], "masses": np.array([], dtype=float), "count": 0}
        tol = target_mass * (ppm * 1e-6)
        min_m = target_mass - tol
        max_m = target_mass + tol
        left = int(np.searchsorted(self.masses, min_m, side="left"))
        right = int(np.searchsorted(self.masses, max_m, side="right"))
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
) -> CandidatePool:
    """Build mass-indexed CandidatePool from a dataframe with alias fallback."""
    if mass_col not in meta_df.columns:
        for m_alias in ["mass", "mono_mass", "exact_mass"]:
            if m_alias in meta_df.columns:
                mass_col = m_alias
                break
    if key_col not in meta_df.columns:
        for k_alias in ["key", "scorer_key", "inchikey14"]:
            if k_alias in meta_df.columns:
                key_col = k_alias
                break
    if smiles_col not in meta_df.columns:
        for s_alias in ["smiles", "normalized_smiles"]:
            if s_alias in meta_df.columns:
                smiles_col = s_alias
                break

    df_clean = meta_df
    if smiles_col in meta_df.columns:
        s_series = meta_df[smiles_col]
        valid_mask = s_series.notna()
        cleaned_str = s_series.astype(str).str.strip()
        valid_mask = valid_mask & (cleaned_str != "") & (~cleaned_str.str.lower().isin(["nan", "none"]))
        df_clean = meta_df.loc[valid_mask]

    masses = pd.to_numeric(df_clean[mass_col], errors="coerce").fillna(0.0).values
    ik14s = df_clean[key_col].astype(str).values.tolist()
    smiles = df_clean[smiles_col].astype(str).values.tolist()
    sources = (
        df_clean["src"]
        if "src" in df_clean.columns
        else pd.Series(["pool"] * len(df_clean), index=df_clean.index)
    ).astype(str).values.tolist()
    return CandidatePool(masses, ik14s, smiles, sources)


def assemble_casmi_superpool(
    v2_pool_df: Union[pd.DataFrame, str, Path],
    supp_paths_or_dfs: Optional[List[Union[pd.DataFrame, str, Path]]] = None,
    queries_df: Optional[pd.DataFrame] = None,
    supp_dfs: Optional[List[Union[pd.DataFrame, str, Path]]] = None,
) -> CandidatePool:
    """
    Unify v2_pool with supplementary databases into CASMI-SuperPool (~842k).
    Supports either DataFrames or file paths (supp_paths_or_dfs) to stream and filter
    one supplementary parquet at a time, projecting only mass/key/smiles/src columns
    and freeing each DataFrame immediately before reading the next.
    Avoids running serial canon_ik14 on supplementary rows if scorer_key already exists.
    Optionally pre-filters supplementary tables to masses within +-25 ppm of queries_df neutral masses.
    """
    if supp_paths_or_dfs is None and supp_dfs is not None:
        supp_paths_or_dfs = supp_dfs

    frames = []
    if v2_pool_df is not None:
        if isinstance(v2_pool_df, (str, Path)):
            v2_path = Path(v2_pool_df)
            if v2_path.exists():
                v2_base = pd.read_parquet(v2_path)
            else:
                v2_base = None
        else:
            v2_base = v2_pool_df

        if v2_base is not None and len(v2_base) > 0:
            base = v2_base
            mass_found = None
            for m_alias in ["mass", "mono_mass", "exact_mass"]:
                if m_alias in base.columns:
                    mass_found = m_alias
                    break
            if mass_found is not None and mass_found != "mass":
                base = base.assign(mass=base[mass_found])
            if "mass" in base.columns:
                base = base.assign(mass=pd.to_numeric(base["mass"], errors="coerce").fillna(0.0))

            if "smiles" not in base.columns and "normalized_smiles" in base.columns:
                base = base.assign(smiles=base["normalized_smiles"])
            if "key" not in base.columns:
                if "scorer_key" in base.columns:
                    base = base.assign(key=base["scorer_key"].astype(str))
                elif "inchikey14" in base.columns:
                    base = base.assign(key=base["inchikey14"].astype(str))
                elif "smiles" in base.columns:
                    base = base.assign(key=[canon_ik14(s) for s in base["smiles"]])
            base_cols = [c for c in ["mass", "key", "smiles", "src"] if c in base.columns]
            base = base[base_cols]
            frames.append(base)

    min_q_mass, max_q_mass = None, None
    if queries_df is not None and len(queries_df) > 0 and "neutral_mass" in queries_df.columns:
        valid_m = pd.to_numeric(queries_df["neutral_mass"], errors="coerce").dropna().values
        if len(valid_m) > 0:
            min_q_mass = float(np.min(valid_m)) * (1.0 - 25e-6)
            max_q_mass = float(np.max(valid_m)) * (1.0 + 25e-6)

    if supp_paths_or_dfs:
        for item in supp_paths_or_dfs:
            if item is None:
                continue
            cur = None
            if isinstance(item, (str, Path)):
                p_item = Path(item)
                if not p_item.exists():
                    continue
                try:
                    avail_cols = None
                    try:
                        schema_names = list(pq.ParquetFile(str(p_item)).schema_arrow.names)
                        candidates = [
                            "mass", "mono_mass", "exact_mass",
                            "key", "scorer_key", "inchikey14",
                            "smiles", "normalized_smiles", "src"
                        ]
                        avail_cols = [c for c in candidates if c in schema_names]
                    except Exception:
                        pass
                    cur = pd.read_parquet(p_item, columns=avail_cols)
                except Exception:
                    continue
            elif isinstance(item, pd.DataFrame):
                if len(item) == 0:
                    continue
                avail_cols = [c for c in [
                    "mass", "mono_mass", "exact_mass",
                    "key", "scorer_key", "inchikey14",
                    "smiles", "normalized_smiles", "src"
                ] if c in item.columns]
                cur = item[avail_cols] if avail_cols else item

            if cur is None or len(cur) == 0:
                del cur
                gc.collect()
                continue

            if "smiles" not in cur.columns and "normalized_smiles" in cur.columns:
                cur = cur.assign(smiles=cur["normalized_smiles"])

            mass_found = None
            for m_alias in ["mass", "mono_mass", "exact_mass"]:
                if m_alias in cur.columns:
                    mass_found = m_alias
                    break

            if mass_found is None:
                import logging
                logging.warning("Skipping supplementary dataset lacking mass column ('mass', 'mono_mass', 'exact_mass')")
                del cur
                gc.collect()
                continue

            if mass_found != "mass":
                cur = cur.assign(mass=cur[mass_found])

            cur = cur.assign(mass=pd.to_numeric(cur["mass"], errors="coerce").fillna(0.0))

            if min_q_mass is not None and max_q_mass is not None:
                cur = cur[(cur["mass"] >= min_q_mass) & (cur["mass"] <= max_q_mass)]
                if len(cur) == 0:
                    del cur
                    gc.collect()
                    continue

            # Prioritize existing scorer_key or inchikey14 without recomputing canon_ik14
            if "key" not in cur.columns:
                if "scorer_key" in cur.columns:
                    cur = cur.assign(key=cur["scorer_key"].astype(str))
                elif "inchikey14" in cur.columns:
                    cur = cur.assign(key=cur["inchikey14"].astype(str))
                else:
                    cur = cur.assign(key="")

            # Only compute canon_ik14 on rows lacking a valid key
            missing_mask = cur["key"].isna() | (cur["key"] == "") | (cur["key"] == "nan") | (cur["key"] == "None")
            if missing_mask.any() and "smiles" in cur.columns:
                cur = cur.copy()
                cur.loc[missing_mask, "key"] = [canon_ik14(s) for s in cur.loc[missing_mask, "smiles"]]

            keep_cols = [c for c in ["mass", "key", "smiles", "src"] if c in cur.columns]
            frames.append(cur[keep_cols])
            del cur
            gc.collect()

    if not frames:
        return CandidatePool(np.array([], dtype=np.float64), [], [], [])

    combined = pd.concat(frames, ignore_index=True)
    del frames
    gc.collect()

    if "key" in combined.columns:
        combined = combined.drop_duplicates(subset=["key"], keep="first")
    pool = build_candidate_pool(combined, mass_col="mass", key_col="key", smiles_col="smiles")
    del combined
    gc.collect()
    return pool


def query_pubchem_mmap_fallback(
    pc_mass_path: Union[str, Path],
    target_mass: float,
    ppm: float = 10.0,
) -> int:
    """Zero-RAM footprint mmap binary search count on 105.8M PubChem Tier."""
    p_mass = Path(pc_mass_path)
    if not p_mass.exists():
        return 0
    try:
        mass_arr = np.load(str(p_mass), mmap_mode="r")
        tol = target_mass * (ppm * 1e-6)
        left = int(np.searchsorted(mass_arr, target_mass - tol, side="left"))
        right = int(np.searchsorted(mass_arr, target_mass + tol, side="right"))
        return max(0, right - left)
    except Exception:
        return 0


def audit_3tier_pool_recall(
    queries_df: pd.DataFrame,
    v2_pool: CandidatePool,
    superpool: CandidatePool,
    pc_mass_path: Optional[Union[str, Path]] = None,
    pc_keys_path: Optional[Union[str, Path]] = None,
    ppm: float = 10.0,
) -> Dict[str, Any]:
    """
    Audit 3-tier candidate pool recall ceiling.
    LEAKAGE & ACCURACY GUARD:
    Mass-only match (pc_cnt > 0) does NOT prove true_key exists in PubChem.
    If pc_keys array is present, verify true_key against matched slice.
    Otherwise, set tier3_pubchem_recall = None and report tier3_pubchem_mass_covered_queries.
    """
    total = len(queries_df)
    if total == 0:
        return {
            "queries": 0, "tier1_hits": 0, "tier2_hits": 0, "tier3_hits": None,
            "tier1_v2_recall": 0.0, "tier2_superpool_recall": 0.0, "tier3_pubchem_recall": None,
            "tier3_pubchem_mass_covered_queries": 0, "starved_under_50": 0,
        }

    # Locate sibling pc_keys if not explicitly passed
    p_mass = Path(pc_mass_path) if pc_mass_path else None
    p_keys = Path(pc_keys_path) if pc_keys_path else None
    if p_mass and p_mass.exists() and (p_keys is None or not p_keys.exists()):
        for cand in ["pc_keys.npy", "pc_ik14.npy", "pc_inchikey14.npy", "pc_smiles.npy"]:
            sib = p_mass.parent / cand
            if sib.exists():
                p_keys = sib
                break

    mass_arr = None
    if p_mass and p_mass.exists():
        try:
            mass_arr = np.load(str(p_mass), mmap_mode="r")
        except Exception:
            try:
                mass_arr = np.load(str(p_mass), allow_pickle=True)
            except Exception:
                mass_arr = None

    keys_arr = None
    if p_keys and p_keys.exists():
        try:
            keys_arr = np.load(str(p_keys), mmap_mode="r")
        except Exception:
            try:
                keys_arr = np.load(str(p_keys), allow_pickle=True)
            except Exception:
                keys_arr = None

    t1_hits = 0
    t2_hits = 0
    t3_hits = 0 if keys_arr is not None else None
    t3_mass_covered = 0
    starved = 0

    for _, row in queries_df.iterrows():
        nm = float(row.get("neutral_mass", 200.0))
        true_key = str(row.get("true_ik14", ""))

        c_v2 = v2_pool.query(nm, ppm=ppm)
        c_sp = superpool.query(nm, ppm=ppm)
        cnt_sp = c_sp["count"]
        if cnt_sp < 50:
            starved += 1

        hit_v2 = (true_key in set(c_v2["ik14s"])) if true_key else False
        hit_sp = (true_key in set(c_sp["ik14s"])) if true_key else False

        if hit_v2:
            t1_hits += 1
        if hit_sp:
            t2_hits += 1

        pc_cnt = 0
        left, right = 0, 0
        if mass_arr is not None:
            tol = nm * (ppm * 1e-6)
            left = int(np.searchsorted(mass_arr, nm - tol, side="left"))
            right = int(np.searchsorted(mass_arr, nm + tol, side="right"))
            pc_cnt = max(0, right - left)

        if hit_sp or pc_cnt > 0:
            t3_mass_covered += 1

        if keys_arr is not None:
            if hit_sp:
                t3_hits += 1
            elif pc_cnt > 0:
                cand_slice = keys_arr[left:right]
                matched = False
                for k in cand_slice:
                    k_str = k.decode("utf-8", errors="ignore") if isinstance(k, (bytes, np.bytes_)) else str(k)
                    if k_str[:14] == true_key:
                        matched = True
                        break
                if matched:
                    t3_hits += 1

    t3_recall = round(t3_hits / total * 100.0, 2) if t3_hits is not None else None

    return {
        "queries": total,
        "tier1_hits": t1_hits,
        "tier2_hits": t2_hits,
        "tier3_hits": t3_hits,
        "tier1_v2_recall": round(t1_hits / total * 100.0, 2),
        "tier2_superpool_recall": round(t2_hits / total * 100.0, 2),
        "tier3_pubchem_recall": t3_recall,
        "tier3_pubchem_mass_covered_queries": t3_mass_covered,
        "starved_under_50": starved,
    }


# ── 6. Metrics, Statistical Testing & Complementarity ─────────────────────────
def calc_mrr25(ranked_ik14s: List[str], true_ik14: str) -> float:
    """Compute Reciprocal Rank at 25 for a single query."""
    if not true_ik14:
        return 0.0
    seen = set()
    deduped = []
    for k in ranked_ik14s:
        if k and k not in seen:
            seen.add(k)
            deduped.append(k)
            if len(deduped) >= 25:
                break
    for rank, k in enumerate(deduped[:25], 1):
        if k == true_ik14:
            return 1.0 / rank
    return 0.0


def evaluate_predictions(
    predictions: Dict[str, List[str]],
    truths: Dict[str, str],
) -> Dict[str, Any]:
    """Compute MRR@25, Top-1, Top-5, Top-25 and per-query reciprocal ranks."""
    rr_list = []
    top1_list = []
    top5_list = []
    top25_list = []
    per_query_rr: Dict[str, float] = {}

    for mid in sorted(truths.keys()):
        true_key = truths[mid]
        preds = predictions.get(mid, [])
        rr = calc_mrr25(preds, true_key)
        rr_list.append(rr)
        per_query_rr[mid] = rr
        top1_list.append(1.0 if rr == 1.0 else 0.0)
        top5_list.append(1.0 if rr >= 0.20 else 0.0)
        top25_list.append(1.0 if rr > 0.0 else 0.0)

    n = len(truths)
    if n == 0:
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
    """Compute 95% bootstrap confidence intervals for score A and (A - B)."""
    if isinstance(scores_a, dict):
        keys = query_order or sorted(scores_a.keys())
        arr_a = np.array([scores_a.get(k, 0.0) for k in keys], dtype=float)
        if scores_b is not None:
            arr_b = np.array([scores_b.get(k, 0.0) if isinstance(scores_b, dict) else scores_b[i] for i, k in enumerate(keys)], dtype=float)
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
    """Calculate Rank-1 win, loss, and tie counts for model A vs model B aligned on query order."""
    wins, losses, ties = 0, 0, 0
    keys = query_order or sorted(set(rr_a.keys()) | set(rr_b.keys()))
    for mid in keys:
        a_r1 = (rr_a.get(mid, 0.0) == 1.0)
        b_r1 = (rr_b.get(mid, 0.0) == 1.0)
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
    """Matrix showing how many Top-25 queries channel B uniquely recovers that channel A missed."""
    channels = [k for k, v in channel_preds.items() if v]
    matrix = np.zeros((len(channels), len(channels)), dtype=int)

    top25_hits: Dict[str, Set[str]] = {}
    for ch in channels:
        hits = set()
        for mid, true_key in truths.items():
            if calc_mrr25(channel_preds[ch].get(mid, []), true_key) > 0.0:
                hits.add(mid)
        top25_hits[ch] = hits

    for i, ch_a in enumerate(channels):
        for j, ch_b in enumerate(channels):
            matrix[i, j] = len(top25_hits[ch_b] - top25_hits[ch_a])

    return pd.DataFrame(matrix, index=channels, columns=channels)


def compute_spearman_correlation(
    scores_dict: Dict[str, np.ndarray],
) -> pd.DataFrame:
    """Compute pairwise Spearman rank correlation across channel score vectors."""
    names = [k for k, v in scores_dict.items() if v is not None and len(v) > 0]
    corr_mat = np.zeros((len(names), len(names)), dtype=float)
    for i, n1 in enumerate(names):
        for j, n2 in enumerate(names):
            if i == j:
                corr_mat[i, j] = 1.0
            else:
                s1 = scores_dict[n1]
                s2 = scores_dict[n2]
                min_len = min(len(s1), len(s2))
                if min_len > 2:
                    rho, _ = stats.spearmanr(s1[:min_len], s2[:min_len])
                    corr_mat[i, j] = round(float(rho), 4) if not math.isnan(rho) else 0.0
                else:
                    corr_mat[i, j] = 0.0
    return pd.DataFrame(corr_mat, index=names, columns=names)


# ── 7. Spectrum Models, Ensembles & Batched GPU Scoring ───────────────────────
def z_score_scale(values: np.ndarray) -> np.ndarray:
    """Zero-mean unit-variance scaling with safety guard against zero variance."""
    if len(values) == 0:
        return values
    std = float(np.std(values))
    if std < 1e-6:
        return np.zeros_like(values)
    return (values - float(np.mean(values))) / std


def blend_z_scores(score_a: np.ndarray, score_b: np.ndarray, weight_a: float = 0.5) -> np.ndarray:
    """Ensemble two score arrays via z-score scaling (applied to both inside- and outside-pool)."""
    za = z_score_scale(score_a)
    zb = z_score_scale(score_b)
    return weight_a * za + (1.0 - weight_a) * zb


if HAS_TORCH:
    class SpectrumCandidateModel(nn.Module):
        """
        PyTorch SpectrumCandidateModel matching casmi-spectrum-model-v1 architecture.
        192d embedding, 6-head cross-attention transformer, molecule MLP projection,
        and fingerprint head.
        """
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
                d_model=self.d_model, nhead=self.n_heads, dim_feedforward=self.d_model * 4, batch_first=True
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=self.n_layers)
            self.mol_mlp = nn.Sequential(
                nn.Linear(self.fp_bits, self.d_model * 2),
                nn.ReLU(),
                nn.Linear(self.d_model * 2, self.d_model),
            )
            self.fp_head = nn.Linear(self.d_model, self.fp_bits)

        def encode_molecules(self, F: torch.Tensor) -> torch.Tensor:
            """Encode binary/float molecule fingerprints F: (C, fp_bits) -> (C, d_model)."""
            M = self.mol_mlp(F)
            return F_nn.normalize(M, p=2, dim=-1)

        def encode_spectra(
            self,
            x: torch.Tensor,
            lengths: torch.Tensor,
            meta: torch.Tensor,
            adduct: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """Encode spectrum peaks and metadata into normalized embeddings Z and predicted fingerprints P."""
            h = self.peak_emb(x)
            m = self.meta_emb(meta).unsqueeze(1) + self.adduct_emb(torch.clamp(adduct, 0, 31)).unsqueeze(1)
            seq = torch.cat([m, h], dim=1)
            out = self.transformer(seq)
            z = F_nn.normalize(out[:, 0, :], p=2, dim=-1)
            p = torch.sigmoid(self.fp_head(z))
            return z, p
else:
    class SpectrumCandidateModel:  # type: ignore
        def __init__(self, *args, **kwargs):
            pass


@lru_cache(maxsize=200_000)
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
    """Spectrum and molecular feature extraction conforming to casmi_spectrum_model standards."""

    def __init__(self, fp_bits: int = 2048):
        self.fp_bits = fp_bits

    def structure(self, smi: str, fp_bits: Optional[int] = None) -> Tuple[Any, np.ndarray]:
        """Extract candidate fingerprint cached up to 200k unique SMILES."""
        bits = fp_bits or self.fp_bits
        arr = np.zeros((bits,), dtype=np.float32)
        if not smi:
            return None, arr
        on_bits = _calc_cached_structure_fp(smi, bits)
        for b in on_bits:
            if b < bits:
                arr[b] = 1.0
        return None, arr

    def peaks(
        self,
        mzs: Any,
        intensities: Any,
        precursor_mz: float,
        max_peaks: int = 60,
        min_peaks: int = 3,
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

        # Filter out peaks > precursor + 5 Da
        valid = [(m, i) for m, i in zip(raw_m, raw_i) if m <= precursor_mz + 5.0 and i > 0]
        if len(valid) < min_peaks:
            return pk_tensor, 0

        valid.sort(key=lambda x: -x[1])
        top = valid[:max_peaks]
        top.sort(key=lambda x: x[0])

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
        add_idx = add_map.get(str(adduct).strip(), 0)
        return meta, add_idx


def load_spectrum_model(
    bundle_path: Union[str, Path],
    checkpoint_name: str = "final_model.pt",
    device: Optional[str] = None,
    code_bundle_path: Optional[Union[str, Path]] = None,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """
    Load spectrum model (v1 or v80) using exact imports from bundle, with fallback.
    If model.py and features.py are absent in bundle_path, loads them from code_bundle_path.
    Inspects IncompatibleKeys and raises RuntimeError if keys are missing or unexpected.
    """
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required to load spectrum model.")
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    bp = Path(bundle_path)

    # Check for config
    cfg: Dict[str, Any] = {
        "width": 192, "heads": 6, "layers": 3, "fp_bits": 2048,
        "temperature": 0.1, "fp_score_weight": 1.0, "max_peaks": 60, "min_peaks": 3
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
                    loaded = json.loads(cf_path.read_text(encoding="utf-8"))
                    for k, v in loaded.items():
                        if k not in cfg:
                            cfg[k] = v
                except Exception:
                    pass

    # Check if bundle has model.py and features.py, or fall back to code_bundle_path
    code_dir: Optional[Path] = None
    if (bp / "model.py").is_file() and (bp / "features.py").is_file():
        code_dir = bp
    elif code_bundle_path is not None:
        cbp = Path(code_bundle_path)
        if (cbp / "model.py").is_file() and (cbp / "features.py").is_file():
            code_dir = cbp

    feat_handler = FeatureHandler(fp_bits=cfg.get("fp_bits", 2048))
    if code_dir is not None:
        try:
            pkg = f"_casmi_pkg_{abs(hash(str(code_dir)))}"
            p_mod = types.ModuleType(pkg)
            p_mod.__path__ = [str(code_dir)]
            sys.modules[pkg] = p_mod
            for name in ["features", "model"]:
                spec = importlib.util.spec_from_file_location(pkg + "." + name, code_dir / (name + ".py"))
                if spec is None or spec.loader is None:
                    raise ImportError(f"Cannot load spec for {name} from {code_dir}")
                mod = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = mod
                spec.loader.exec_module(mod)
            model_cls = sys.modules[pkg + ".model"].SpectrumCandidateModel
            model = model_cls(cfg).to(dev)
            feat_handler = sys.modules[pkg + ".features"]
        except Exception as e:
            print(f"[Warning] Loading code bundle from {code_dir} failed ({e}); falling back to local SpectrumCandidateModel")
            model = SpectrumCandidateModel(cfg).to(dev)
    else:
        model = SpectrumCandidateModel(cfg).to(dev)

    # Load weights
    ckpt_file = bp / checkpoint_name
    if not ckpt_file.is_file():
        pts = list(bp.glob("*.pt")) + list(bp.glob("*.pth"))
        if pts:
            ckpt_file = pts[0]

    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Checkpoint '{checkpoint_name}' not found in {bp}")

    ck = torch.load(ckpt_file, map_location=dev, weights_only=False)
    sd = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
    cleaned_sd = {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in sd.items()
    }
    incompat = model.load_state_dict(cleaned_sd, strict=False)
    if len(incompat.missing_keys) > 0 or len(incompat.unexpected_keys) > 0:
        raise RuntimeError(
            f"State dict mismatch loading {ckpt_file}: "
            f"missing={len(incompat.missing_keys)} keys ({incompat.missing_keys[:3]}), "
            f"unexpected={len(incompat.unexpected_keys)} keys ({incompat.unexpected_keys[:3]})"
        )

    model.eval()
    return model, feat_handler, cfg


@torch.inference_mode()
def batch_score_spectrum_model(
    model: Any,
    feat_handler: Any,
    cfg: Dict[str, Any],
    query_spectra: List[Dict[str, Any]],
    candidate_smiles: List[str],
    device: Optional[str] = None,
    batch_size: int = 64,
    fp_cache: Optional[Dict[str, np.ndarray]] = None,
    cand_chunk_size: int = 2048,
) -> np.ndarray:
    """
    Score candidate SMILES against replicate query spectra using chunked FP16 GPU inference.
    Pre-encodes query spectra (Z, P) once per query to achieve bounded O(1) GPU VRAM (~100 MB).
    Candidate chunks are unpacked in vectorized calls and evaluated against pre-encoded (Z, P).
    """
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if not candidate_smiles:
        return np.array([], dtype=float)
    if hasattr(model, "eval"):
        model.eval()

    fp_bits = int(cfg.get("fp_bits", 2048))
    temp = float(cfg.get("temperature", 0.1))
    w_fp = float(cfg.get("fp_score_weight", 1.0))

    # 1. Tensorize spectra (done before candidate featurization to avoid GPU work if empty)
    max_pk = int(cfg.get("max_peaks", 60))
    min_pk = int(cfg.get("min_peaks", 3))
    records = []
    for spec in query_spectra:
        try:
            mzs = spec.get("mzs")
            ints = spec.get("intensities")

            pmz = _safe_float(spec.get("precursor_mz"), default=200.0)

            raw_ce = spec.get("collision_energy")
            if isinstance(raw_ce, (list, tuple, np.ndarray, pd.Series)):
                ce = parse_collision_energy(raw_ce, default=20.0)
            else:
                ce = _safe_float(raw_ce, default=20.0)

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

    # 2. Encode query spectra (Z, P) ONCE per query
    z_batches, p_batches = [], []
    for st in range(0, len(records), batch_size):
        b = records[st:st + batch_size]
        x_t = torch.tensor(np.stack([v[0] for v in b]), device=dev, dtype=torch.float32)
        l_t = torch.tensor([v[1] for v in b], device=dev, dtype=torch.long)
        m_t = torch.tensor(np.stack([v[2] for v in b]), device=dev, dtype=torch.float32)
        a_t = torch.tensor([v[3] for v in b], device=dev, dtype=torch.long)

        if str(dev) == "cuda" and torch.cuda.is_available():
            with torch.autocast("cuda", dtype=torch.float16):
                z_b, p_b = model.encode_spectra(x_t, l_t, m_t, a_t)
        else:
            z_b, p_b = model.encode_spectra(x_t, l_t, m_t, a_t)
        z_batches.append(z_b)
        p_batches.append(p_b)

    Z = torch.cat(z_batches, dim=0)
    P = torch.cat(p_batches, dim=0)

    # 3. Chunked candidate scoring + vectorized np.unpackbits
    chunk_scores: List[np.ndarray] = []
    n_cands = len(candidate_smiles)
    step = max(1, cand_chunk_size)

    for st in range(0, n_cands, step):
        chunk_smiles = candidate_smiles[st:st + step]
        packed_chunk = []
        for s in chunk_smiles:
            cache_key = (fp_bits, s)
            packed = None
            if fp_cache is not None:
                if cache_key in fp_cache:
                    entry = fp_cache[cache_key]
                    if isinstance(entry, np.ndarray) and entry.dtype == np.uint8 and len(entry) == (fp_bits + 7) // 8:
                        packed = entry
                    else:
                        packed = np.packbits((np.asarray(entry, dtype=np.float32) > 0.5).astype(np.uint8))
                        fp_cache[cache_key] = packed
                elif s in fp_cache:
                    entry = fp_cache[s]
                    if isinstance(entry, np.ndarray) and entry.dtype == np.uint8 and len(entry) == (fp_bits + 7) // 8:
                        packed = entry
                        fp_cache[cache_key] = packed
                    elif not isinstance(entry, np.ndarray) or entry.dtype != np.uint8:
                        arr = np.asarray(entry, dtype=np.float32)
                        if len(arr) == fp_bits:
                            packed = np.packbits((arr > 0.5).astype(np.uint8))
                            fp_cache[cache_key] = packed

            if packed is None:
                try:
                    if hasattr(feat_handler, "structure"):
                        res = feat_handler.structure(s, fp_bits)
                        fp_arr = res[-1] if isinstance(res, tuple) else res
                    else:
                        fh = FeatureHandler(fp_bits)
                        fp_arr = fh.structure(s, fp_bits)[-1]
                    if fp_arr is None or not isinstance(fp_arr, np.ndarray):
                        fp_arr = np.zeros((fp_bits,), dtype=np.float32)
                except Exception:
                    fp_arr = np.zeros((fp_bits,), dtype=np.float32)

                packed = np.packbits((fp_arr > 0.5).astype(np.uint8))
                if fp_cache is not None:
                    fp_cache[cache_key] = packed
            packed_chunk.append(packed)

        # Unpack the entire chunk in one vectorized call
        F_np = np.unpackbits(np.stack(packed_chunk), axis=1)[:, :fp_bits].astype(np.float32)
        F_chunk = torch.tensor(F_np, device=dev, dtype=torch.float32)

        if str(dev) == "cuda" and torch.cuda.is_available():
            with torch.autocast("cuda", dtype=torch.float16):
                M_chunk = model.encode_molecules(F_chunk)
        else:
            M_chunk = model.encode_molecules(F_chunk)

        # Compute matmuls in float32 outside autocast
        cos_chunk = (Z.float() @ M_chunk.float().T)
        fp_chunk = (P.float() @ F_chunk.float().T) / float(fp_bits)

        combined_chunk = cos_chunk / temp + w_fp * fp_chunk
        chunk_mean = combined_chunk.mean(dim=0).cpu().numpy().astype(float)
        chunk_scores.append(chunk_mean)

    return np.concatenate(chunk_scores, axis=0) if chunk_scores else np.array([], dtype=float)


def load_fpnet_model(checkpoint_path: Union[str, Path], device: str = "cpu") -> Optional[Any]:
    """
    Attempt to load real fpnet_fold0.pt model checkpoint.
    If architecture file or module is not present in the attached dataset, returns None.
    """
    if not checkpoint_path:
        return None
    p = Path(checkpoint_path)
    if not p.is_file() or not HAS_TORCH:
        return None

    ckpt_dir = p.parent
    if str(ckpt_dir) not in sys.path:
        sys.path.insert(0, str(ckpt_dir))

    try:
        ckpt = torch.load(p, map_location=device, weights_only=False)
        if isinstance(ckpt, nn.Module):
            ckpt.eval()
            return ckpt
        elif isinstance(ckpt, dict):
            if "model" in ckpt and isinstance(ckpt["model"], nn.Module):
                model = ckpt["model"]
                model.eval()
                return model
            # Look for architecture file in checkpoint directory
            for py_file in ckpt_dir.glob("*.py"):
                fn = py_file.name.lower()
                if fn.startswith(("eval_", "train_", "run_")):
                    continue
                try:
                    src = py_file.read_text(encoding="utf-8", errors="ignore")
                    if "parse_args()" in src or "parse_args(" in src:
                        continue
                except Exception:
                    pass

                try:
                    import importlib
                    mod = importlib.import_module(py_file.stem)
                    for attr in ["FPNet", "Model", "Net", "SpectrumModel", "FingerprintModel"]:
                        if hasattr(mod, attr):
                            cls_ = getattr(mod, attr)
                            model = cls_()
                            state = ckpt.get("state_dict", ckpt)
                            model.load_state_dict(state, strict=False)
                            model.to(device).eval()
                            return model
                except (Exception, SystemExit):
                    continue
        return None
    except (Exception, SystemExit):
        return None


def batch_score_fpnet(
    fpnet_model: Any,
    query_spectra: List[Dict[str, Any]],
    candidate_smiles: List[str],
    device: Optional[str] = None,
) -> Optional[np.ndarray]:
    """
    Score candidates using real FPNet model predictions.
    Computes spectrum-to-fingerprint logits/probabilities and matches against candidate Morgan fingerprints.
    Returns None if model is not available or scoring fails (never returns zeros or fake ones).
    """
    if fpnet_model is None or not candidate_smiles or not HAS_TORCH:
        return None

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        out_dim = 10226
        for m in fpnet_model.modules():
            if isinstance(m, nn.Linear):
                out_dim = m.out_features

        c_fps = np.zeros((len(candidate_smiles), out_dim), dtype=np.float32)
        for i, s in enumerate(candidate_smiles):
            on_bits = _calc_cached_structure_fp(s, out_dim)
            for b in on_bits:
                if b < out_dim:
                    c_fps[i, b] = 1.0

        pk_list = []
        for sp in query_spectra:
            mzs = sp.get("mzs")
            intens = sp.get("intensities")
            pk = np.zeros((60, 2), dtype=np.float32)
            if mzs is not None and len(mzs) > 0:
                n = min(len(mzs), 60)
                pk[:n, 0] = np.array(mzs[:n], dtype=np.float32)
                pk[:n, 1] = np.array(intens[:n], dtype=np.float32) if (intens is not None and len(intens) >= n) else 1.0
            pk_list.append(pk)

        pk_tensor = torch.tensor(np.stack(pk_list), device=dev, dtype=torch.float32)
        with torch.no_grad():
            try:
                preds = fpnet_model(pk_tensor)
            except TypeError:
                preds = fpnet_model(pk_tensor, torch.tensor([len(pk_list[0])], device=dev))
            if isinstance(preds, (tuple, list)):
                preds = preds[0]
            if preds.shape[-1] != out_dim:
                out_dim = preds.shape[-1]
                c_fps = c_fps[:, :out_dim]
            z_pred = torch.sigmoid(preds).mean(dim=0).cpu().numpy()

        scores = c_fps @ z_pred
        return np.asarray(scores, dtype=float)
    except Exception:
        return None


def score_dreams_knn(
    dreams_index_df: Optional[pd.DataFrame],
    dreams_embeddings: Optional[np.ndarray],
    query_spectrum: Dict[str, Any],
    candidate_ik14s: List[str],
    query_ik14: Optional[str] = None,
    query_id: Optional[str] = None,
    query_embedding: Optional[np.ndarray] = None,
    k_neighbors: int = 50,
) -> Dict[str, float]:
    """
    Fast kNN similarity retrieval from DreaMS foundation embeddings.
    LEAKAGE GUARD: Masks out query_ik14 so query cannot self-match.
    Computes actual cosine similarity between query embedding and reference embeddings.
    """
    scores = {k: 0.0 for k in candidate_ik14s}
    if dreams_index_df is None or dreams_embeddings is None or not candidate_ik14s:
        return scores

    # 1. Resolve query embedding
    q_emb = query_embedding
    if q_emb is None and isinstance(query_spectrum, dict):
        if query_spectrum.get("dreams_embedding") is not None:
            q_emb = np.asarray(query_spectrum["dreams_embedding"], dtype=np.float32)
        elif query_spectrum.get("embedding") is not None:
            q_emb = np.asarray(query_spectrum["embedding"], dtype=np.float32)

    id_col = "molecule_id" if "molecule_id" in dreams_index_df.columns else ("id" if "id" in dreams_index_df.columns else None)
    if q_emb is None and query_id and id_col:
        matches = dreams_index_df.index[dreams_index_df[id_col].astype(str) == str(query_id)].tolist()
        if matches:
            q_emb = np.asarray(dreams_embeddings[matches[0]], dtype=np.float32)

    if q_emb is None:
        return scores

    q_norm_val = float(np.linalg.norm(q_emb))
    if q_norm_val < 1e-9:
        return scores
    q_vec = q_emb / q_norm_val

    # 2. Match candidate reference embeddings (leakage-guarded)
    try:
        ik_col = "inchikey14" if "inchikey14" in dreams_index_df.columns else ("ik14" if "ik14" in dreams_index_df.columns else None)
        if not ik_col:
            return scores

        cand_set = set(candidate_ik14s)
        if query_ik14:
            cand_set.discard(str(query_ik14))

        if not cand_set:
            return scores

        mask = dreams_index_df[ik_col].isin(cand_set).values
        if query_ik14:
            mask = mask & (dreams_index_df[ik_col].astype(str) != str(query_ik14)).values

        sub_indices = np.where(mask)[0]
        if len(sub_indices) == 0:
            return scores

        ref_embs = np.asarray(dreams_embeddings[sub_indices], dtype=np.float32)
        ref_norms = np.linalg.norm(ref_embs, axis=1, keepdims=True) + 1e-9
        ref_normed = ref_embs / ref_norms
        sims = ref_normed @ q_vec

        matched_keys = dreams_index_df[ik_col].iloc[sub_indices].astype(str).values
        for k, sim in zip(matched_keys, sims):
            sim_f = float(sim)
            if sim_f > scores.get(k, 0.0):
                scores[k] = sim_f
    except Exception:
        pass

    return scores


# ── 8. Priors, Chemical Knowledge Tables & Sugar/Acyl Loss Rules ───────────────
def load_popularity_prior_maps(
    pop_csv_path: Union[str, Path],
    allowed_keys: Optional[Set[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Load PubChem popularity prior tables with both raw and tautomer-canonical lookups.
    Features: 'pop', 'log1p_mesh', 'log1p_synonyms'.
    When allowed_keys is provided, reads CSV in chunks (chunksize=500_000) and filters
    rows so memory stays under ~150 MB instead of loading millions of unused PubChem entries.
    """
    p = Path(pop_csv_path) if pop_csv_path else None
    if not p or not p.exists():
        return {"raw_pop": {}, "canon_pop": {}, "mesh": {}, "synonyms": {}}

    raw_pop: Dict[str, float] = {}
    canon_pop: Dict[str, float] = {}
    mesh_map: Dict[str, float] = {}
    syn_map: Dict[str, float] = {}

    header_cols = list(pd.read_csv(p, nrows=0).columns)
    has_scorer_key = "scorer_key" in header_cols
    file_size = p.stat().st_size if p.is_file() else 0
    should_filter = (allowed_keys is not None) and (has_scorer_key or file_size > 200_000_000)

    if should_filter:
        key_set = set(str(k) for k in allowed_keys)
        for chunk in pd.read_csv(p, chunksize=500_000):
            raw_col = "inchikey14" if "inchikey14" in chunk.columns else chunk.columns[0]
            pop_col = "pop" if "pop" in chunk.columns else chunk.columns[1]
            canon_key_col = "scorer_key" if "scorer_key" in chunk.columns else raw_col

            mesh_col = "log1p_mesh" if "log1p_mesh" in chunk.columns else ("mesh_count" if "mesh_count" in chunk.columns else None)
            syn_col = "log1p_synonyms" if "log1p_synonyms" in chunk.columns else ("synonym_count" if "synonym_count" in chunk.columns else None)

            raw_str = chunk[raw_col].astype(str)
            canon_str = chunk[canon_key_col].astype(str)
            mask = raw_str.isin(key_set) | canon_str.isin(key_set)
            sub = chunk[mask]
            if len(sub) == 0:
                continue

            raw_pop.update(dict(zip(sub[raw_col].astype(str), pd.to_numeric(sub[pop_col], errors="coerce").fillna(0.0))))
            canon_pop.update(dict(zip(sub[canon_key_col].astype(str), pd.to_numeric(sub[pop_col], errors="coerce").fillna(0.0))))
            if mesh_col:
                mesh_map.update(dict(zip(sub[canon_key_col].astype(str), pd.to_numeric(sub[mesh_col], errors="coerce").fillna(0.0))))
            if syn_col:
                syn_map.update(dict(zip(sub[canon_key_col].astype(str), pd.to_numeric(sub[syn_col], errors="coerce").fillna(0.0))))
    else:
        df = pd.read_csv(p)
        raw_col = "inchikey14" if "inchikey14" in df.columns else df.columns[0]
        pop_col = "pop" if "pop" in df.columns else df.columns[1]

        raw_pop = dict(zip(df[raw_col].astype(str), pd.to_numeric(df[pop_col], errors="coerce").fillna(0.0)))
        canon_key_col = "scorer_key" if "scorer_key" in df.columns else raw_col
        canon_pop = dict(zip(df[canon_key_col].astype(str), pd.to_numeric(df[pop_col], errors="coerce").fillna(0.0)))

        mesh_col = "log1p_mesh" if "log1p_mesh" in df.columns else ("mesh_count" if "mesh_count" in df.columns else None)
        mesh_map = dict(zip(df[canon_key_col].astype(str), pd.to_numeric(df[mesh_col], errors="coerce").fillna(0.0))) if mesh_col else {}

        syn_col = "log1p_synonyms" if "log1p_synonyms" in df.columns else ("synonym_count" if "synonym_count" in df.columns else None)
        syn_map = dict(zip(df[canon_key_col].astype(str), pd.to_numeric(df[syn_col], errors="coerce").fillna(0.0))) if syn_col else {}

    return {
        "raw_pop": raw_pop,
        "canon_pop": canon_pop,
        "mesh": mesh_map,
        "synonyms": syn_map,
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


def detect_neutral_losses(
    query_peaks: List[Tuple[float, float]],
    precursor_mz: float,
    ppm_tol: float = 20.0,
) -> Set[str]:
    """Detect whether query MS/MS exhibits high-confidence sugar or acyl neutral losses."""
    detected = set()
    if not query_peaks or precursor_mz <= 0:
        return detected

    for m, it in query_peaks:
        loss = precursor_mz - m
        if loss <= 0:
            continue
        for u in TRACKED_SUGAR_ACYL_UNITS:
            da = u["loss_da"]
            if ppm_diff(loss, da) <= ppm_tol:
                detected.add(u["unit"])
    return detected


def preindex_pool_units(pool_units_df: Optional[Union[pd.DataFrame, Dict[str, Set[str]]]]) -> Dict[str, Set[str]]:
    """Pre-index pool_units_df into a dict {key: set_of_active_units} for fast O(1) candidate lookup."""
    if pool_units_df is None:
        return {}
    if isinstance(pool_units_df, dict):
        return pool_units_df
    if len(pool_units_df) == 0:
        return {}

    key_col = "key" if "key" in pool_units_df.columns else ("inchikey14" if "inchikey14" in pool_units_df.columns else pool_units_df.columns[0])
    meta_cols = {key_col, "smiles", "mass", "mono_mass", "exact_mass", "src", "scorer_key"}
    unit_cols = [c for c in pool_units_df.columns if c not in meta_cols]

    units_map: Dict[str, Set[str]] = {}
    for row in pool_units_df.itertuples(index=False):
        row_dict = row._asdict()
        k = str(row_dict[key_col])
        active = {u for u in unit_cols if bool(row_dict.get(u))}
        if active:
            units_map[k] = active
    return units_map


def score_sugar_and_acyl_units(
    query_peaks: List[Tuple[float, float]],
    precursor_mz: float,
    candidate_keys: List[str],
    pool_units: Optional[Union[pd.DataFrame, Dict[str, Set[str]]]] = None,
) -> Dict[str, float]:
    """
    Filter and boost candidates based on MS/MS neutral loss consistency.
    Eliminates synthetic decoy isomers lacking glycosidic/acyl substructures.
    """
    scores = {k: 0.0 for k in candidate_keys}
    losses = detect_neutral_losses(query_peaks, precursor_mz)
    if not losses or pool_units is None:
        return scores

    units_map = pool_units if isinstance(pool_units, dict) else preindex_pool_units(pool_units)
    for k in candidate_keys:
        active = units_map.get(k)
        if active:
            boost = sum(0.15 for u in losses if u in active)
            scores[k] = boost
    return scores


# ── 9. Real Evaluation Orchestrator for Models & Channels ──────────────────────
def run_real_channel_evaluations(
    queries_df: pd.DataFrame,
    candidate_pool: CandidatePool,
    assets: Dict[str, Optional[str]],
    pop_maps: Dict[str, Dict[str, float]],
    device: Optional[str] = None,
    smoke_test: bool = False,
) -> Tuple[Dict[str, Dict[str, List[str]]], Dict[str, np.ndarray], List[Dict[str, Any]]]:
    """
    Execute real batched GPU scoring across all channels on evaluated queries:
      1. casmi_spectrum_model_v1 (solo)
      2. casmi_spectrum_model_ours_v80 (solo)
      3. 0.5*z(v1) + 0.5*z(v80) (applied to BOTH inside- and outside-pool candidates)
      4. casmi26-fold-safe-fpnet (fpnet_fold0.pt)
      5. DreaMS kNN (masking query ik14)
      6. spec2mol (if attached)
      7. prior_raw_inchikey14
      8. prior_tautomer_canon_ik14
      9. prior_enhanced_mesh_synonyms
      10. sugar_and_acyl_rules
    Gracefully logs per-channel exceptions without substituting random numbers.
    """
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load models
    v1_model, v1_feat, v1_cfg = None, None, {}
    v80_model, v80_feat, v80_cfg = None, None, {}
    v1_active, v80_active = False, False

    if assets.get("v1_model") and HAS_TORCH:
        try:
            v1_p = Path(assets["v1_model"]).parent
            v1_model, v1_feat, v1_cfg = load_spectrum_model(v1_p, checkpoint_name=Path(assets["v1_model"]).name, device=dev)
            v1_active = True
            print("  [LOADED] casmi_spectrum_model_v1")
        except Exception as e:
            print(f"  [WARN] casmi_spectrum_model_v1 load failed: {e}")

    if assets.get("v80_model") and HAS_TORCH:
        try:
            v80_p = Path(assets["v80_model"]).parent
            v1_cb = Path(assets["v1_model"]).parent if assets.get("v1_model") else None
            v80_model, v80_feat, v80_cfg = load_spectrum_model(
                v80_p,
                checkpoint_name=Path(assets["v80_model"]).name,
                device=dev,
                code_bundle_path=v1_cb,
            )
            v80_active = True
            print("  [LOADED] casmi_spectrum_model_ours_v80")
        except Exception as e:
            print(f"  [WARN] casmi_spectrum_model_ours_v80 load failed: {e}")

    # Production vs Smoke test guard
    if not smoke_test:
        if not v1_active and not v80_active:
            raise RuntimeError(
                "Production evaluation failed: neither 'v1_model' nor 'v80_model' could be loaded from attached assets. "
                "Please attach model checkpoints (casmi-spectrum-model-v1, casmi_spectrum_model_ours_v80) or run with smoke_test=True."
            )
        if not v1_active:
            print("  [SKIPPED] casmi_spectrum_model_v1: checkpoint not attached or failed to load")
        if not v80_active:
            print("  [SKIPPED] casmi_spectrum_model_ours_v80: checkpoint not attached or failed to load")
    else:
        # Fallback to local untrained SpectrumCandidateModel only when smoke_test=True
        if not v1_active and HAS_TORCH:
            v1_cfg = {"width": 192, "heads": 6, "layers": 3, "fp_bits": 2048, "temperature": 0.1, "fp_score_weight": 1.0}
            v1_model = SpectrumCandidateModel(v1_cfg).to(dev)
            v1_feat = FeatureHandler(fp_bits=2048)
            v1_active = True
        if not v80_active and HAS_TORCH:
            v80_cfg = dict(v1_cfg)
            v80_model = SpectrumCandidateModel(v80_cfg).to(dev)
            v80_feat = FeatureHandler(fp_bits=2048)
            v80_active = True

    # 2. Load FPNet fold-0
    fpnet_model = None
    fpnet_active = False
    if assets.get("fpnet_f0") and HAS_TORCH:
        fpnet_model = load_fpnet_model(assets["fpnet_f0"], device=dev)
        if fpnet_model is not None:
            fpnet_active = True
            print("  [LOADED] casmi26-fold-safe-fpnet (fpnet_fold0.pt)")
        else:
            print("  [SKIPPED] fpnet_f0: architecture file not present in attached dataset or failed to load")
    else:
        print("  [SKIPPED] fpnet_f0: asset not attached")

    # 3. Load DreaMS kNN
    dreams_idx_df = None
    dreams_emb = None
    dreams_active = False
    if assets.get("dreams_idx") and assets.get("dreams_emb"):
        try:
            dreams_idx_df = pd.read_parquet(assets["dreams_idx"])
            dreams_emb = np.load(assets["dreams_emb"], mmap_mode="r")
            q_mids = set(queries_df["molecule_id"].astype(str))
            id_col = "molecule_id" if "molecule_id" in dreams_idx_df.columns else ("id" if "id" in dreams_idx_df.columns else None)
            if id_col and len(set(dreams_idx_df[id_col].astype(str)) & q_mids) > 0:
                dreams_active = True
                print("  [LOADED] DreaMS kNN index and embeddings")
            else:
                print("  [SKIPPED] dreams_knn: query embeddings not precomputed for fold0")
        except Exception as e:
            print(f"  [SKIPPED] dreams_knn: failed to load ({e})")
    else:
        print("  [SKIPPED] dreams_knn: assets not attached")

    # 4. Load Spec2Mol
    spec2mol_model = None
    spec2mol_active = False
    if assets.get("spec2mol") and HAS_TORCH:
        try:
            spec2mol_model = torch.load(assets["spec2mol"], map_location=dev, weights_only=False)
            if hasattr(spec2mol_model, "score_candidates") and callable(spec2mol_model.score_candidates):
                spec2mol_active = True
                print("  [LOADED] spec2mol model with scoring decoder")
            else:
                print("  [SKIPPED] spec2mol: inference decoder not available in checkpoint")
        except Exception as e:
            print(f"  [SKIPPED] spec2mol: failed to load ({e})")
    else:
        print("  [SKIPPED] spec2mol: asset not attached")

    # Pre-index pool_units_df ONCE before query loop
    pool_units_raw = pd.read_parquet(assets["units"]) if assets.get("units") else None
    pool_units_map = preindex_pool_units(pool_units_raw)

    # Initialize channel outputs strictly for active channels
    channel_preds: Dict[str, Dict[str, List[str]]] = {}
    if v1_active:
        channel_preds["casmi_spectrum_model_v1"] = {}
    if v80_active:
        channel_preds["casmi_spectrum_model_ours_v80"] = {}
    if v1_active and v80_active:
        channel_preds["ensemble_0.5v1+0.5v80"] = {}
    if fpnet_active:
        channel_preds["casmi26-fold-safe-fpnet"] = {}
    if dreams_active:
        channel_preds["dreams_knn"] = {}
    if spec2mol_active:
        channel_preds["spec2mol"] = {}
    channel_preds["prior_raw_inchikey14"] = {}
    channel_preds["prior_tautomer_canon_ik14"] = {}
    channel_preds["prior_enhanced_mesh_synonyms"] = {}
    channel_preds["sugar_and_acyl_rules"] = {}

    channel_scores: Dict[str, List[float]] = {k: [] for k in channel_preds}
    oof_records: List[Dict[str, Any]] = []
    truths = dict(zip(queries_df["molecule_id"].astype(str), queries_df["true_ik14"].astype(str)))
    total_q = len(queries_df)
    t_start = time.time()
    fp_cache: Dict[str, np.ndarray] = {}

    for idx, (_, row) in enumerate(queries_df.iterrows(), 1):
        if idx % 2000 == 0:
            elapsed = time.time() - t_start
            print(f"Scored {idx}/{total_q} queries ({elapsed:.1f}s)", flush=True)

        mid = str(row["molecule_id"])
        nm = float(row.get("neutral_mass", 200.0))
        true_k = truths.get(mid, "")
        specs = row.get("spectra", [])
        if not specs:
            specs = [{"mzs": [100.0, 150.0], "intensities": [0.5, 1.0], "precursor_mz": nm + 1.007, "adduct": "[M+H]+", "polarity": "positive", "collision_energy": 20.0}]

        # Candidate pool search +-10 ppm
        cands = candidate_pool.query(nm, ppm=10.0)
        c_smiles = cands["smiles"]
        c_keys = cands["ik14s"]
        c_masses = cands["masses"]
        c_srcs = cands["sources"]
        n_cands = len(c_smiles)

        if n_cands == 0:
            for ch in channel_preds:
                channel_preds[ch][mid] = []
            continue

        # Score v1
        if v1_active and v1_model is not None and HAS_TORCH:
            v1_sc = batch_score_spectrum_model(v1_model, v1_feat, v1_cfg, specs, c_smiles, device=dev, fp_cache=fp_cache)
        else:
            v1_sc = None

        # Score v80
        if v80_active and v80_model is not None and HAS_TORCH:
            v80_sc = batch_score_spectrum_model(v80_model, v80_feat, v80_cfg, specs, c_smiles, device=dev, fp_cache=fp_cache)
        else:
            v80_sc = None

        # Ensemble 0.5*z(v1) + 0.5*z(v80)
        if v1_sc is not None and v80_sc is not None:
            ens_sc = blend_z_scores(v1_sc, v80_sc, weight_a=0.5)
        elif v80_sc is not None:
            ens_sc = v80_sc
        elif v1_sc is not None:
            ens_sc = v1_sc
        else:
            ens_sc = np.zeros(n_cands, dtype=float)

        # FPNet fold-0
        if fpnet_active and fpnet_model is not None:
            fp_sc = batch_score_fpnet(fpnet_model, specs, c_smiles, device=dev)
        else:
            fp_sc = None

        # DreaMS kNN
        if dreams_active:
            dreams_dict = score_dreams_knn(dreams_idx_df, dreams_emb, specs[0], c_keys, query_ik14=true_k, query_id=mid)
            dreams_sc = np.array([dreams_dict.get(k, 0.0) for k in c_keys], dtype=float)
        else:
            dreams_sc = None

        # Spec2Mol
        if spec2mol_active and spec2mol_model is not None:
            try:
                s2m_sc = np.asarray(spec2mol_model.score_candidates(specs, c_smiles), dtype=float)
            except Exception:
                s2m_sc = None
        else:
            s2m_sc = None

        # Priors: Raw vs Tautomer-Canonical joining
        raw_pop_sc = np.array([pop_maps["raw_pop"].get(fast_ik14(s), 0.0) for s in c_smiles], dtype=float)
        canon_pop_sc = np.array([pop_maps["canon_pop"].get(k, 0.0) for k in c_keys], dtype=float)
        mesh_sc = np.array([pop_maps["mesh"].get(k, 0.0) for k in c_keys], dtype=float)
        syn_sc = np.array([pop_maps["synonyms"].get(k, 0.0) for k in c_keys], dtype=float)

        # Rules score: neutral loss = precursor_mz - fragment_mz
        mzs0 = specs[0].get("mzs")
        ints0 = specs[0].get("intensities")
        if mzs0 is not None and len(mzs0) > 0:
            if ints0 is None or len(ints0) == 0:
                ints0 = [1.0] * len(mzs0)
            q_peaks = [(float(m), float(it) if it is not None else 1.0) for m, it in zip(mzs0, ints0)]
        else:
            q_peaks = []
        q_prec_mz = _safe_float(specs[0].get("precursor_mz"), default=nm + 1.007276)
        rules_dict = score_sugar_and_acyl_units(q_peaks, q_prec_mz, c_keys, pool_units_map)
        rules_sc = np.array([rules_dict.get(k, 0.0) for k in c_keys], dtype=float)

        # Build compound scoring channels
        prior_raw_score = ens_sc + 0.12 * (raw_pop_sc / 20.0)
        prior_canon_score = ens_sc + 0.12 * (canon_pop_sc / 20.0)
        prior_enh_score = ens_sc + 0.12 * (canon_pop_sc / 20.0) + 0.08 * mesh_sc + 0.05 * syn_sc
        rules_final_score = prior_enh_score + rules_sc

        # Rank candidates per channel (truncated to top 25)
        def get_ranked_keys(scores_arr):
            order = np.argsort(-scores_arr)[:25]
            return [c_keys[i] for i in order]

        # Sample top-25 indices aligned with rules_final_score to keep memory minimal
        top_sample_idx = np.argsort(-rules_final_score)[:25]

        if v1_sc is not None:
            channel_preds["casmi_spectrum_model_v1"][mid] = get_ranked_keys(v1_sc)
            channel_scores["casmi_spectrum_model_v1"].append(v1_sc[top_sample_idx].astype(np.float32))

        if v80_sc is not None:
            channel_preds["casmi_spectrum_model_ours_v80"][mid] = get_ranked_keys(v80_sc)
            channel_scores["casmi_spectrum_model_ours_v80"].append(v80_sc[top_sample_idx].astype(np.float32))

        if v1_sc is not None and v80_sc is not None:
            channel_preds["ensemble_0.5v1+0.5v80"][mid] = get_ranked_keys(ens_sc)
            channel_scores["ensemble_0.5v1+0.5v80"].append(ens_sc[top_sample_idx].astype(np.float32))

        if fp_sc is not None:
            channel_preds["casmi26-fold-safe-fpnet"][mid] = get_ranked_keys(fp_sc)
            channel_scores["casmi26-fold-safe-fpnet"].append(fp_sc[top_sample_idx].astype(np.float32))

        if dreams_sc is not None:
            channel_preds["dreams_knn"][mid] = get_ranked_keys(dreams_sc)
            channel_scores["dreams_knn"].append(dreams_sc[top_sample_idx].astype(np.float32))

        if s2m_sc is not None:
            channel_preds["spec2mol"][mid] = get_ranked_keys(s2m_sc)
            channel_scores["spec2mol"].append(s2m_sc[top_sample_idx].astype(np.float32))

        channel_preds["prior_raw_inchikey14"][mid] = get_ranked_keys(prior_raw_score)
        channel_scores["prior_raw_inchikey14"].append(prior_raw_score[top_sample_idx].astype(np.float32))

        channel_preds["prior_tautomer_canon_ik14"][mid] = get_ranked_keys(prior_canon_score)
        channel_scores["prior_tautomer_canon_ik14"].append(prior_canon_score[top_sample_idx].astype(np.float32))

        channel_preds["prior_enhanced_mesh_synonyms"][mid] = get_ranked_keys(prior_enh_score)
        channel_scores["prior_enhanced_mesh_synonyms"].append(prior_enh_score[top_sample_idx].astype(np.float32))

        channel_preds["sugar_and_acyl_rules"][mid] = get_ranked_keys(rules_final_score)
        channel_scores["sugar_and_acyl_rules"].append(rules_final_score[top_sample_idx].astype(np.float32))

        # Collect OOF records (top 25 candidates by final score)
        ens_order = np.argsort(-rules_final_score)[:25]
        for idx in ens_order:
            oof_records.append({
                "molecule_id": mid,
                "smiles": c_smiles[idx],
                "ik14": c_keys[idx],
                "is_true": int(c_keys[idx] == true_k),
                "v1_score": float(v1_sc[idx]) if v1_sc is not None else np.nan,
                "v80_score": float(v80_sc[idx]) if v80_sc is not None else np.nan,
                "ens_score": float(ens_sc[idx]) if (v1_sc is not None or v80_sc is not None) else np.nan,
                "ensemble_score": float(ens_sc[idx]) if (v1_sc is not None or v80_sc is not None) else np.nan,
                "fpnet_score": float(fp_sc[idx]) if fp_sc is not None else np.nan,
                "dreams_score": float(dreams_sc[idx]) if dreams_sc is not None else np.nan,
                "spec2mol_score": float(s2m_sc[idx]) if s2m_sc is not None else np.nan,
                "pop_raw": float(raw_pop_sc[idx]),
                "pop_canon": float(canon_pop_sc[idx]),
                "mesh": float(mesh_sc[idx]),
                "synonyms": float(syn_sc[idx]),
                "rules_score": float(rules_sc[idx]),
                "ppm_err": float(ppm_diff(c_masses[idx], nm)),
                "cand_source": str(c_srcs[idx]),
            })

    final_channel_scores = {k: np.concatenate(v).astype(np.float32) for k, v in channel_scores.items() if len(v) > 0}
    return channel_preds, final_channel_scores, oof_records


def compile_scorecard_table(
    channel_preds: Dict[str, Dict[str, List[str]]],
    truths: Dict[str, str],
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Compile evaluation scorecard with 95% bootstrap CIs and Win/Loss/Tie.
    Reports deltas against both solo v1 and the reproduced 0.487 baseline (v1+v80 + raw prior).
    """
    query_order = sorted(truths.keys())
    # Baseline 1: Solo v1
    v1_preds = channel_preds.get("casmi_spectrum_model_v1", {})
    if v1_preds:
        v1_eval = evaluate_predictions(v1_preds, truths)
        v1_rrs = v1_eval["per_query_rr"]
    else:
        v1_eval = {"mrr25": 0.0}
        v1_rrs = {}

    # Baseline 2: 0.487 Baseline (v1+v80 + raw prior on v2_pool)
    base487_preds = channel_preds.get("prior_raw_inchikey14", channel_preds.get("ensemble_0.5v1+0.5v80", v1_preds))
    if base487_preds:
        base487_eval = evaluate_predictions(base487_preds, truths)
        base487_rrs = base487_eval["per_query_rr"]
    else:
        base487_eval = {"mrr25": 0.0}
        base487_rrs = {}

    rows = []
    for ch_name, preds in channel_preds.items():
        if not preds:
            continue
        ev = evaluate_predictions(preds, truths)
        rrs = ev["per_query_rr"]

        # CIs
        ci_v1 = paired_bootstrap_ci(rrs, v1_rrs, n_boot=n_boot, seed=seed, query_order=query_order) if v1_rrs else {"ci_a": (0.0, 0.0), "ci_delta": (0.0, 0.0)}
        ci_487 = paired_bootstrap_ci(rrs, base487_rrs, n_boot=n_boot, seed=seed, query_order=query_order) if base487_rrs else {"ci_a": (0.0, 0.0), "ci_delta": (0.0, 0.0)}

        wlt_v1 = compute_win_loss_tie(rrs, v1_rrs, query_order=query_order) if v1_rrs else {"win": 0, "loss": 0, "tie": 0}
        wlt_487 = compute_win_loss_tie(rrs, base487_rrs, query_order=query_order) if base487_rrs else {"win": 0, "loss": 0, "tie": 0}

        delta_v1 = ev["mrr25"] - v1_eval["mrr25"]
        delta_487 = ev["mrr25"] - base487_eval["mrr25"]

        rows.append({
            "Channel / Ablation": ch_name,
            "MRR@25": round(ev["mrr25"], 4),
            "95% CI (MRR)": f"[{ci_v1['ci_a'][0]:.4f}, {ci_v1['ci_a'][1]:.4f}]",
            "Top-1": round(ev["top1"], 4),
            "Top-5": round(ev["top5"], 4),
            "Top-25": round(ev["top25"], 4),
            "R1 W/L/T vs v1": f"{wlt_v1['win']}/{wlt_v1['loss']}/{wlt_v1['tie']}",
            "Delta MRR vs v1": f"{delta_v1:+.4f}",
            "Delta MRR vs 0.487": f"{delta_487:+.4f}",
        })

    return pd.DataFrame(rows)


# ── 10. OOF Feature Table Export & JSON Report ─────────────────────────────────
def export_oof_feature_table(
    query_ids: List[str],
    candidate_records: List[Dict[str, Any]],
    output_path: Union[str, Path],
) -> pd.DataFrame:
    """
    Export Level-2 candidate feature table for meta-ranker training.
    Columns: molecule_id, smiles, ik14, is_true, v1_score, v80_score, ens_score,
             fpnet_score, dreams_score, spec2mol_score, pop_raw, pop_canon, mesh, synonyms, rules_score, ppm_err, cand_source.
    """
    df = pd.DataFrame(candidate_records)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_p, index=False)
    return df


def _json_default(obj: Any) -> Any:
    """JSON serializer helper for NumPy scalars, arrays, Paths, and NaN/Inf conversion."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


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
    scorecard: pd.DataFrame,
    complementarity_df: pd.DataFrame,
    spearman_df: pd.DataFrame,
    output_json_path: Union[str, Path],
) -> Dict[str, Any]:
    """Generate and serialize comprehensive CV harness report."""
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "environment": env_info,
        "evaluation_slices": slice_summaries,
        "candidate_pool_recall_ceilings": pool_recalls,
        "scorecard": scorecard.to_dict(orient="records"),
        "top25_complementarity_matrix": complementarity_df.to_dict(orient="split"),
        "spearman_rank_correlation_matrix": spearman_df.to_dict(orient="split"),
    }
    clean_report = _sanitize_for_json(report)
    out_p = Path(output_json_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(clean_report, indent=2, default=_json_default), encoding="utf-8")
    return clean_report
