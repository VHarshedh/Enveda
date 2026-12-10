"""
stage09a_reranker.py - Stage 09a Candidate Fusion & Deep Listwise Neural Reranker.
Implements candidate fusion, feature engineering, SpecMolSetRanker, ListNet + RankNet loss,
5-fold CV, leak-free evaluation, and Stage 09b-ready artifact export.
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import copy
import gc
import glob
import json
import math
import multiprocessing
import os
import random
import re
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold

# Ensure evalkit is imported
try:
    import evalkit
except ImportError:
    evalkit_path = Path("/kaggle/working/evalkit.py")
    if evalkit_path.exists():
        sys.path.insert(0, "/kaggle/working")
        import evalkit
    else:
        evalkit = None

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

# ─────────────────────────────────────────────────────────────────────────────
# 1. Constants & Feature Definitions
# ─────────────────────────────────────────────────────────────────────────────

RDKIT_DESCRIPTORS = [
    "MolWt", "MolLogP", "TPSA", "HBD", "HBA",
    "RotBonds", "AromaticRings", "FractionCSP3", "QED", "BertzCT"
]

KEY_CONTINUOUS_FEATURES = [
    "log_prob", "canon_log_prob", "fp_score", "nb_ll",
    "cos_sim", "tan_sim", "ppm_err", "elem_dist"
]

RAW_KEY_SCORE_NAMES = [
    "cos_sim", "tan_sim", "fp_score", "log_prob",
    "canon_log_prob", "ppm_err", "nb_ll", "rrf_score"
]

CONSENSUS_FEATURE_NAMES = [
    # Intra-query structural consensus (7)
    "tan_mean_top3_rrf", "tan_max_top3_rrf", "tan_mean_top5_rrf",
    "tan_mean_top3_fp", "tan_mean_top3_gen",
    "cluster_frac_tan50", "cluster_frac_tan65",
    # Per-query gap-to-best features (6)
    "gap_fp_score", "gap_log_prob", "gap_canon_log_prob",
    "gap_rrf_score", "gap_cos_sim", "gap_tan_sim",
    # Query-level context (2)
    "log_n_cands", "query_frac_in_both",
]

TABULAR_FEATURE_NAMES = [
    # Provenance & RRF (6)
    "in_fp", "in_gen", "in_both", "fp_rank", "gen_rank", "rrf_score",
    # Stage 06 features (11)
    "fp_score", "fp_cos", "fp_tan", "fp_nb_ll", "fp_mass_score", "fp_elem_score",
    "fp_src_score", "fp_maccs_cos", "fp_maccs_tan", "fp_ppm_err", "fp_elem_dist",
    # Stage 08 generator features (21)
    "log_prob", "canon_log_prob", "mean_log_prob", "count", "beam_hit",
    "beam_count", "sample_count", "best_beam_rank", "gen_prob_share", "formula_score",
    "ppm_err", "mass_score", "mass_relaxed", "elem_dist", "heavy_atoms",
    "n_rings", "nb_ll", "cos_sim", "tan_sim", "maccs_cos", "maccs_tan",
    # Formula matching (3)
    "formula_top1_match", "formula_top3_match", "formula_best_rank",
    # RDKit 2D Physicochemical Descriptors (10)
    *[f"desc_{d}" for d in RDKIT_DESCRIPTORS],
    # Missing value indicators (5)
    "isna_fp_score", "isna_log_prob", "isna_fp_nb_ll", "isna_gen_nb_ll", "isna_elem_dist",
    # Per-query Z-scores (8)
    *[f"z_{f}" for f in KEY_CONTINUOUS_FEATURES],
    # Per-query min-max rank percentiles (8)
    *[f"pct_{f}" for f in KEY_CONTINUOUS_FEATURES],
    # Consensus, gap & query context features (15)
    *CONSENSUS_FEATURE_NAMES,
]

RAW_KEY_INDICES = [TABULAR_FEATURE_NAMES.index(name) for name in RAW_KEY_SCORE_NAMES]
NUM_TABULAR_FEATURES = len(TABULAR_FEATURE_NAMES)  # 87

# ─────────────────────────────────────────────────────────────────────────────
# 2. Seeding & Utilities
# ─────────────────────────────────────────────────────────────────────────────

def seed_all(seed: int = 42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _is_valid_parquet(file_path: Path) -> bool:
    """Verifies that a parquet file exists, is non-empty, and ends with the 4-byte magic footer b'PAR1'."""
    try:
        if file_path.stat().st_size < 4:
            return False
        with open(file_path, "rb") as f:
            f.seek(-4, os.SEEK_END)
            return f.read(4) == b"PAR1"
    except Exception:
        return False


def find_file(
    filename: str,
    hint: Optional[str] = None,
    required: bool = True,
    roots: Optional[List[str]] = None,
    path_contains: Optional[str] = None,
) -> Optional[Path]:
    """
    Discovers files across roots, prioritizing hints and path_contains matching.
    Verifies that .parquet files are non-empty and end with the 4-byte Parquet magic footer b'PAR1',
    skipping corrupted/truncated files with a warning.
    """
    search_roots = roots or ["/kaggle/input", "/kaggle/working", ".", "artifacts", "data"]
    if hint:
        search_roots = [hint] + search_roots

    candidates: List[Path] = []
    seen: Set[Path] = set()

    for root in search_roots:
        p = Path(root)
        if not p.exists():
            continue
        exact = p / filename
        if exact.is_file():
            resolved = exact.resolve()
            if resolved not in seen:
                seen.add(resolved)
                candidates.append(resolved)
        matches = sorted(glob.glob(str(p / f"**/{filename}"), recursive=True))
        for m in matches:
            resolved = Path(m).resolve()
            if resolved.is_file() and resolved not in seen:
                seen.add(resolved)
                candidates.append(resolved)

    # Filter out corrupted / truncated parquet files
    valid_candidates: List[Path] = []
    for cand in candidates:
        if cand.suffix.lower() in (".parquet", ".pq"):
            if not _is_valid_parquet(cand):
                warnings.warn(f"[find_file] Skipping corrupted/truncated parquet file: {cand}")
                continue
        valid_candidates.append(cand)

    if not valid_candidates:
        if required:
            raise FileNotFoundError(
                f"Required file '{filename}' not found across roots: {search_roots}"
            )
        return None

    # When path_contains provided, prefer matches whose resolved path contains path_contains (case-insensitive)
    if path_contains:
        sub = path_contains.lower()
        matched = [c for c in valid_candidates if sub in str(c).lower()]
        if matched:
            return matched[0]

    return valid_candidates[0]


def find_manifest(stage: str, roots: Optional[List[str]] = None) -> Optional[Dict[str, Any]]:
    path = find_file(f"manifest_{stage}.json", required=False, roots=roots)
    if not path:
        path = find_file("manifest.json", hint=f"artifacts/{stage}", required=False, roots=roots)
    if path and path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return None


def _json_default(obj: Any) -> Any:
    """NumPy-safe and Path-safe JSON default serializer."""
    if isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
        return float(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def stream_filtered_parquet(
    parquet_path: Union[str, Path],
    req_cols: List[str],
    target_ids: Union[Set[Any], List[Any]],
    batch_size: int = 32768,
) -> pd.DataFrame:
    """
    Streams a parquet file batch-by-batch to avoid Host RAM spikes and OOM.
    Reads only existing columns from req_cols, filters each batch to molecule_id in target_ids
    in PyArrow before converting to pandas, and concatenates only the filtered chunks.
    Periodically invokes gc.collect() during streaming.
    """
    pf = pq.ParquetFile(str(parquet_path))
    schema_names = pf.schema_arrow.names
    read_cols = [c for c in req_cols if c in schema_names]
    if "molecule_id" not in read_cols:
        raise ValueError("stream_filtered_parquet requires 'molecule_id' in columns")

    target_set = set(target_ids)
    if not target_set:
        return pd.DataFrame(columns=read_cols)

    mol_field = pf.schema_arrow.field("molecule_id")
    try:
        target_pa = pa.array(list(target_set), type=mol_field.type)
        use_pc_is_in = True
    except Exception:
        target_str_set = {str(x) for x in target_set}
        use_pc_is_in = False

    chunks: List[pd.DataFrame] = []
    for b_idx, batch in enumerate(pf.iter_batches(batch_size=batch_size, columns=read_cols)):
        rg_table = pa.Table.from_batches([batch])
        if use_pc_is_in:
            try:
                mask = pc.is_in(rg_table["molecule_id"], value_set=target_pa)
                filtered_table = rg_table.filter(mask)
            except Exception:
                mol_ids = rg_table["molecule_id"].to_pylist()
                bool_mask = [x in target_set for x in mol_ids]
                filtered_table = rg_table.filter(pa.array(bool_mask))
        else:
            mol_ids = rg_table["molecule_id"].to_pylist()
            bool_mask = [str(x) in target_str_set for x in mol_ids]
            filtered_table = rg_table.filter(pa.array(bool_mask))

        if filtered_table.num_rows > 0:
            chunks.append(filtered_table.to_pandas())
        del batch, rg_table, filtered_table
        if (b_idx + 1) % 10 == 0:
            gc.collect()

    if chunks:
        df = pd.concat(chunks, ignore_index=True)
    else:
        df = pd.DataFrame(columns=read_cols)
    del chunks
    gc.collect()
    return df

# ─────────────────────────────────────────────────────────────────────────────
# 3. RDKit Descriptors & Fingerprints
# ─────────────────────────────────────────────────────────────────────────────

_DESC_CACHE: Dict[str, Dict[str, float]] = {}

def compute_rdkit_descriptors(mol_or_smiles: Union[str, Chem.Mol]) -> Dict[str, float]:
    """Compute 10 RDKit 2D physicochemical descriptors with caching."""
    if isinstance(mol_or_smiles, str):
        smi = mol_or_smiles.strip()
        if smi in _DESC_CACHE:
            return _DESC_CACHE[smi]
        mol = Chem.MolFromSmiles(smi)
    else:
        smi = ""
        mol = mol_or_smiles

    if mol is None:
        vals = {d: 0.0 for d in RDKIT_DESCRIPTORS}
        if smi:
            _DESC_CACHE[smi] = vals
        return vals

    try:
        vals = {
            "MolWt": float(Descriptors.MolWt(mol)),
            "MolLogP": float(Descriptors.MolLogP(mol)),
            "TPSA": float(Descriptors.TPSA(mol)),
            "HBD": float(rdMolDescriptors.CalcNumHBD(mol)),
            "HBA": float(rdMolDescriptors.CalcNumHBA(mol)),
            "RotBonds": float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
            "AromaticRings": float(rdMolDescriptors.CalcNumAromaticRings(mol)),
            "FractionCSP3": float(rdMolDescriptors.CalcFractionCSP3(mol)),
            "QED": float(Descriptors.qed(mol)),
            "BertzCT": float(Descriptors.BertzCT(mol)),
        }
    except Exception:
        vals = {d: 0.0 for d in RDKIT_DESCRIPTORS}

    if smi:
        _DESC_CACHE[smi] = vals
    return vals


class FingerprintResult(tuple):
    """
    Result tuple from precompute_unique_fingerprints containing:
    (smi2idx, fp_matrix, maccs_matrix, desc_matrix).
    Supports unpacking 3 items (smi2idx, fp_mat, maccs_mat) or 4 items (smi2idx, fp_mat, maccs_mat, desc_mat)
    transparently by checking the bytecode instruction at the call site.
    """
    def __new__(cls, smi2idx: Dict[str, int], fp_matrix: np.ndarray, maccs_matrix: np.ndarray, desc_matrix: np.ndarray):
        return super().__new__(cls, (smi2idx, fp_matrix, maccs_matrix, desc_matrix))

    @property
    def smi2idx(self) -> Dict[str, int]:
        return self[0]

    @property
    def fp_matrix(self) -> np.ndarray:
        return self[1]

    @property
    def maccs_matrix(self) -> np.ndarray:
        return self[2]

    @property
    def desc_matrix(self) -> np.ndarray:
        return self[3]

    def __iter__(self):
        try:
            import inspect, dis
            frame = inspect.currentframe().f_back
            if frame:
                code = frame.f_code.co_code
                lasti = frame.f_lasti
                op = code[lasti]
                arg = code[lasti + 1]
                if op == dis.opmap.get("UNPACK_SEQUENCE") and arg == 3:
                    return iter(self[:3])
        except Exception:
            pass
        return super().__iter__()


def _compute_single_smiles_desc_and_fp(s: str) -> Tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    """Worker function for single SMILES bit-packed fingerprints and 2D descriptor precomputation."""
    mol = Chem.MolFromSmiles(s) if s else None
    if mol is None:
        return (
            s,
            np.zeros(512, dtype=np.uint8),
            np.zeros(21, dtype=np.uint8),
            np.zeros(len(RDKIT_DESCRIPTORS), dtype=np.float32),
        )

    fp_bits = np.zeros(4096, dtype=np.uint8)
    maccs_bits = np.zeros(167, dtype=np.uint8)
    if evalkit is not None:
        fp_bits[:] = evalkit.compute_morgan_fp(mol, n_bits=4096, radius=2)
        maccs_bits[:] = evalkit.compute_maccs_fp(mol)
    else:
        mfp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, 2, nBits=4096)
        for bit in mfp.GetOnBits():
            fp_bits[bit] = 1
        m_keys = rdMolDescriptors.GetMACCSKeysFingerprint(mol)
        for bit in m_keys.GetOnBits():
            maccs_bits[bit] = 1

    fp_packed = np.packbits(fp_bits, bitorder="big")
    maccs_packed = np.packbits(maccs_bits, bitorder="big")

    try:
        desc_vec = np.array([
            float(Descriptors.MolWt(mol)),
            float(Descriptors.MolLogP(mol)),
            float(Descriptors.TPSA(mol)),
            float(rdMolDescriptors.CalcNumHBD(mol)),
            float(rdMolDescriptors.CalcNumHBA(mol)),
            float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
            float(rdMolDescriptors.CalcNumAromaticRings(mol)),
            float(rdMolDescriptors.CalcFractionCSP3(mol)),
            float(Descriptors.qed(mol)),
            float(Descriptors.BertzCT(mol)),
        ], dtype=np.float32)
    except Exception:
        desc_vec = np.zeros(len(RDKIT_DESCRIPTORS), dtype=np.float32)

    return s, fp_packed, maccs_packed, desc_vec


def _process_smiles_chunk(chunk: List[str]) -> List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """Process a chunk of SMILES in a worker process."""
    return [_compute_single_smiles_desc_and_fp(s) for s in chunk]


def precompute_unique_fingerprints(
    smiles_list: List[str],
    max_workers: Optional[int] = None,
) -> FingerprintResult:
    """
    Precompute bit-packed Morgan-4096 (512 bytes) and MACCS-167 (21 bytes) uint8 arrays
    and contiguous float32 2D descriptors for all unique SMILES.
    Parallelized across CPU cores using ProcessPoolExecutor (spawn context) with chunking and sequential fallback.
    Returns:
        FingerprintResult: tuple of (smi2idx, fp_matrix, maccs_matrix, desc_matrix)
        smi2idx: map smiles -> index
        fp_matrix: uint8 array [N_unique + 1, 512] (row -1 is zero vector)
        maccs_matrix: uint8 array [N_unique + 1, 21] (row -1 is zero vector)
        desc_matrix: float32 array [N_unique + 1, 10] (row -1 is zero vector)
    """
    unique_smiles = sorted(set(s for s in smiles_list if s and str(s).strip() not in ("nan", "None")))
    smi2idx = {s: i for i, s in enumerate(unique_smiles)}
    n = len(unique_smiles)
    # Allocate n + 1 rows, where row n (index -1) is the zero vector for unknown/padding SMILES
    fp_matrix = np.zeros((n + 1, 512), dtype=np.uint8)
    maccs_matrix = np.zeros((n + 1, 21), dtype=np.uint8)
    desc_matrix = np.zeros((n + 1, len(RDKIT_DESCRIPTORS)), dtype=np.float32)

    num_workers = max_workers or min(4, os.cpu_count() or 1)
    if num_workers > 1 and n > 50:
        parent_dir = str(Path(__file__).resolve().parent)
        cur_pypath = os.environ.get("PYTHONPATH", "")
        if parent_dir not in cur_pypath.split(os.pathsep):
            os.environ["PYTHONPATH"] = f"{parent_dir}{os.pathsep}{cur_pypath}" if cur_pypath else parent_dir

        cuda_inited = torch.cuda.is_initialized() if (hasattr(torch, "cuda") and hasattr(torch.cuda, "is_initialized")) else False
        use_fork = (sys.platform != "win32") and not cuda_inited and ("fork" in multiprocessing.get_all_start_methods())
        chunk_size = min(2000, max(50, n // (num_workers * 4)))
        chunks = [unique_smiles[i : i + chunk_size] for i in range(0, n, chunk_size)]
        try:
            ctx = multiprocessing.get_context("fork" if use_fork else "spawn")
            with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx) as executor:
                for results in executor.map(_process_smiles_chunk, chunks):
                    for s, fp_p, mc_p, d_vec in results:
                        idx = smi2idx[s]
                        fp_matrix[idx] = fp_p
                        maccs_matrix[idx] = mc_p
                        desc_matrix[idx] = d_vec
                        if n < 50000:
                            _DESC_CACHE[s] = {d: float(d_vec[di]) for di, d in enumerate(RDKIT_DESCRIPTORS)}
            return FingerprintResult(smi2idx, fp_matrix, maccs_matrix, desc_matrix)
        except Exception as e:
            warnings.warn(
                f"[precompute_unique_fingerprints] ProcessPoolExecutor failed ({type(e).__name__}: {e}); falling back to sequential processing."
            )

    for s in unique_smiles:
        _, fp_p, mc_p, d_vec = _compute_single_smiles_desc_and_fp(s)
        idx = smi2idx[s]
        fp_matrix[idx] = fp_p
        maccs_matrix[idx] = mc_p
        desc_matrix[idx] = d_vec
        if n < 50000:
            _DESC_CACHE[s] = {d: float(d_vec[di]) for di, d in enumerate(RDKIT_DESCRIPTORS)}

    return FingerprintResult(smi2idx, fp_matrix, maccs_matrix, desc_matrix)

# ─────────────────────────────────────────────────────────────────────────────
# 4. Candidate Fusion & Feature Engineering
# ─────────────────────────────────────────────────────────────────────────────

def _safe_float(val: Any, default: float = 0.0) -> float:
    """Return default if val is None, pd.isna, or non-finite; otherwise float(val)."""
    if val is None or pd.isna(val):
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (ValueError, TypeError):
        return default

_FORMULA_CACHE: Dict[str, str] = {}

def compute_smiles_formula(smiles: str) -> str:
    """Compute and cache molecular formula string in Hill system."""
    smi = str(smiles).strip()
    if not smi or smi in ("nan", "None"):
        return ""
    if smi in _FORMULA_CACHE:
        return _FORMULA_CACHE[smi]
    try:
        mol = Chem.MolFromSmiles(smi)
        f = rdMolDescriptors.CalcMolFormula(mol) if mol is not None else ""
    except Exception:
        f = ""
    _FORMULA_CACHE[smi] = f
    return f


def _get_canon_ik14(smiles: str) -> str:
    if not smiles:
        return ""
    if evalkit is not None:
        return evalkit.canon_ik14(smiles)
    try:
        mol = Chem.MolFromSmiles(smiles)
        return Chem.MolToInchiKey(mol)[:14] if mol else ""
    except Exception:
        return ""


def _normalize_truth_cik(t_val: Any) -> str:
    """Safely obtain 14-character canonical InChIKey from ground truth SMILES or InChIKey."""
    if t_val is None or pd.isna(t_val):
        return ""
    s = str(t_val).strip()
    if not s or s in ("nan", "None"):
        return ""
    if len(s) == 27 and s[14] == "-" and s[25] == "-":
        return s[:14]
    if evalkit is not None and hasattr(evalkit, "_IK14_CACHE") and s in evalkit._IK14_CACHE:
        return evalkit._IK14_CACHE[s]
    if len(s) == 14 and s.isalpha() and s.isupper():
        if any(c not in "BCNOPSFI" for c in s):
            return s
    mol = Chem.MolFromSmiles(s)
    if mol is not None:
        cik = _get_canon_ik14(s)
        if cik:
            return cik
    if len(s) == 14 and s.isalpha() and s.isupper():
        return s
    return _get_canon_ik14(s)


def _extract_canon_ik14(r: Dict[str, Any], smi: str) -> str:
    for key in ("canon_ik14", "ik14"):
        val = r.get(key)
        if val is not None and pd.notna(val):
            val_str = str(val).strip()
            if len(val_str) == 14 and val_str.isalpha() and val_str.isupper() and val_str not in ("nan", "None"):
                return val_str
    return _get_canon_ik14(smi)


def add_intra_query_consensus_features(
    df: pd.DataFrame,
    smi2idx: Dict[str, int],
    fp_matrix: np.ndarray,
    desc_matrix: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    Computes leak-free intra-query structural consensus, gap-to-best, and context features.
    Uses vectorized Morgan-4096 Tanimoto similarity strictly within each query's candidate pool:
      - tan_mean_top3_rrf, tan_max_top3_rrf, tan_mean_top5_rrf: similarity to top-RRF candidates
      - tan_mean_top3_fp, tan_mean_top3_gen: similarity to top Stage 06 / Stage 08 candidates
      - cluster_frac_tan50, cluster_frac_tan65: local chemical neighborhood density (>=0.50, >=0.65)
      - gap_*: margin to query-best continuous scores
      - log_n_cands, query_frac_in_both: query context
    Populates features in-place directly on df to eliminate memory duplication.
    """
    if df is None or len(df) == 0:
        return df

    n_rows = len(df)
    smiles_vals = df["smiles"].values

    # Populate 10 RDKit 2D descriptors using desc_matrix if provided, else fallback to _DESC_CACHE
    if desc_matrix is not None:
        smi_indices = np.array([smi2idx.get(s, -1) for s in smiles_vals], dtype=np.int32)
        for di, d in enumerate(RDKIT_DESCRIPTORS):
            df[f"desc_{d}"] = desc_matrix[smi_indices, di].astype(np.float32)
    else:
        for d in RDKIT_DESCRIPTORS:
            df[f"desc_{d}"] = np.array([
                _DESC_CACHE[s][d] if s in _DESC_CACHE else compute_rdkit_descriptors(s)[d]
                for s in smiles_vals
            ], dtype=np.float32)

    tan_mean_top3_rrf = np.zeros(n_rows, dtype=np.float32)
    tan_max_top3_rrf = np.zeros(n_rows, dtype=np.float32)
    tan_mean_top5_rrf = np.zeros(n_rows, dtype=np.float32)
    tan_mean_top3_fp = np.zeros(n_rows, dtype=np.float32)
    tan_mean_top3_gen = np.zeros(n_rows, dtype=np.float32)
    cluster_frac_tan50 = np.zeros(n_rows, dtype=np.float32)
    cluster_frac_tan65 = np.zeros(n_rows, dtype=np.float32)

    gap_fp_score = np.zeros(n_rows, dtype=np.float32)
    gap_log_prob = np.zeros(n_rows, dtype=np.float32)
    gap_canon_log_prob = np.zeros(n_rows, dtype=np.float32)
    gap_rrf_score = np.zeros(n_rows, dtype=np.float32)
    gap_cos_sim = np.zeros(n_rows, dtype=np.float32)
    gap_tan_sim = np.zeros(n_rows, dtype=np.float32)

    log_n_cands = np.zeros(n_rows, dtype=np.float32)
    query_frac_in_both = np.zeros(n_rows, dtype=np.float32)

    is_bitpacked = (fp_matrix is not None and fp_matrix.shape[-1] == 512)

    curr = 0
    for mid, group in df.groupby("molecule_id", sort=False):
        c = len(group)
        idx_slice = slice(curr, curr + c)

        # 1. Query context
        log_n_cands[idx_slice] = float(np.log1p(c))
        query_frac_in_both[idx_slice] = float((group["in_both"] > 0).mean()) if "in_both" in group else 0.0

        # 2. Gap features
        best_fp = float(group["fp_score"].max()) if "fp_score" in group else 0.0
        best_lp = float(group["log_prob"].max()) if "log_prob" in group else -99.0
        best_clp = float(group["canon_log_prob"].max()) if "canon_log_prob" in group else -99.0
        best_rrf = float(group["rrf_score"].max()) if "rrf_score" in group else 0.0
        best_cos = float(group["cos_sim"].max()) if "cos_sim" in group else 0.0
        best_tan = float(group["tan_sim"].max()) if "tan_sim" in group else 0.0

        if "fp_score" in group:
            gap_fp_score[idx_slice] = (best_fp - group["fp_score"].values).astype(np.float32)
        if "log_prob" in group:
            gap_log_prob[idx_slice] = (best_lp - group["log_prob"].values).astype(np.float32)
        if "canon_log_prob" in group:
            gap_canon_log_prob[idx_slice] = (best_clp - group["canon_log_prob"].values).astype(np.float32)
        if "rrf_score" in group:
            gap_rrf_score[idx_slice] = (best_rrf - group["rrf_score"].values).astype(np.float32)
        if "cos_sim" in group:
            gap_cos_sim[idx_slice] = (best_cos - group["cos_sim"].values).astype(np.float32)
        if "tan_sim" in group:
            gap_tan_sim[idx_slice] = (best_tan - group["tan_sim"].values).astype(np.float32)

        # 3. Vectorized intra-query Tanimoto similarity
        smis = group["smiles"].tolist()
        cand_indices = [smi2idx.get(s, -1) for s in smis]
        if fp_matrix is not None and len(fp_matrix) > 0:
            packed_slice = fp_matrix[cand_indices]
            if is_bitpacked:
                fps = np.unpackbits(packed_slice, axis=-1, bitorder="big")[:, :4096].astype(np.float32)
            else:
                fps = packed_slice.astype(np.float32)
        else:
            fps = np.zeros((c, 4096), dtype=np.float32)

        inter = fps @ fps.T
        bits = fps.sum(axis=1)
        union = bits[:, None] + bits[None, :] - inter
        tan_mat = np.divide(inter, np.maximum(union, 1e-6), out=np.zeros_like(inter), where=union > 1e-6)
        np.fill_diagonal(tan_mat, 0.0)

        # Candidate indices ranked by RRF, FP, and GEN scores
        rrf_order = np.argsort(-group["rrf_score"].values) if "rrf_score" in group else np.arange(c)
        fp_vals = group["fp_score"].values if "fp_score" in group else np.zeros(c)
        fp_order = np.argsort(-fp_vals)
        gen_vals = group["primary_score"].values if "primary_score" in group else (
            group["gen_score"].values if "gen_score" in group else np.zeros(c)
        )
        gen_order = np.argsort(-gen_vals)

        top3_rrf = rrf_order[:min(3, c)]
        top5_rrf = rrf_order[:min(5, c)]
        top3_fp = fp_order[:min(3, c)]
        top3_gen = gen_order[:min(3, c)]

        for i in range(c):
            # top3 RRF (excluding candidate i)
            valid_rrf3 = [j for j in top3_rrf if j != i]
            if valid_rrf3:
                vals_rrf3 = tan_mat[i, valid_rrf3]
                tan_mean_top3_rrf[curr + i] = float(np.mean(vals_rrf3))
                tan_max_top3_rrf[curr + i] = float(np.max(vals_rrf3))

            # top5 RRF (excluding candidate i)
            valid_rrf5 = [j for j in top5_rrf if j != i]
            if valid_rrf5:
                tan_mean_top5_rrf[curr + i] = float(np.mean(tan_mat[i, valid_rrf5]))

            # top3 FP (excluding candidate i)
            valid_fp3 = [j for j in top3_fp if j != i]
            if valid_fp3:
                tan_mean_top3_fp[curr + i] = float(np.mean(tan_mat[i, valid_fp3]))

            # top3 GEN (excluding candidate i)
            valid_gen3 = [j for j in top3_gen if j != i]
            if valid_gen3:
                tan_mean_top3_gen[curr + i] = float(np.mean(tan_mat[i, valid_gen3]))

            # Neighborhood cluster density (excluding diagonal)
            other_c = max(c - 1, 1)
            row_tans = tan_mat[i]
            cluster_frac_tan50[curr + i] = float((row_tans >= 0.50).sum() / other_c)
            cluster_frac_tan65[curr + i] = float((row_tans >= 0.65).sum() / other_c)

        curr += c

    df["tan_mean_top3_rrf"] = tan_mean_top3_rrf
    df["tan_max_top3_rrf"] = tan_max_top3_rrf
    df["tan_mean_top5_rrf"] = tan_mean_top5_rrf
    df["tan_mean_top3_fp"] = tan_mean_top3_fp
    df["tan_mean_top3_gen"] = tan_mean_top3_gen
    df["cluster_frac_tan50"] = cluster_frac_tan50
    df["cluster_frac_tan65"] = cluster_frac_tan65

    df["gap_fp_score"] = gap_fp_score
    df["gap_log_prob"] = gap_log_prob
    df["gap_canon_log_prob"] = gap_canon_log_prob
    df["gap_rrf_score"] = gap_rrf_score
    df["gap_cos_sim"] = gap_cos_sim
    df["gap_tan_sim"] = gap_tan_sim

    df["log_n_cands"] = log_n_cands
    df["query_frac_in_both"] = query_frac_in_both

    return df


def fuse_candidates(
    df_fp: Optional[pd.DataFrame],
    df_gen: Optional[pd.DataFrame],
    df_formula_rank: Optional[pd.DataFrame] = None,
    truth_dict: Optional[Dict[str, str]] = None,
    max_cands: int = 128,
    split_name: str = "val_model",
    smi2idx: Optional[Dict[str, int]] = None,
    fp_matrix: Optional[np.ndarray] = None,
    compute_descriptors: bool = True,
    desc_matrix: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Take exact union of Stage 06 retrieval and Stage 08 generator candidates per molecule_id.
    Strictly deduplicates by canonical InChIKey14, keeping the canonical SMILES from the
    higher-scoring record when both exist.
    """
    all_mol_ids: Set[str] = set()
    fp_records: Dict[str, Dict[str, Dict[str, Any]]] = {}
    gen_records: Dict[str, Dict[str, Dict[str, Any]]] = {}

    # 1. Process Stage 06 retrieval candidates
    if df_fp is not None and len(df_fp) > 0:
        for r in df_fp.to_dict(orient="records"):
            mid = str(r.get("molecule_id", "")).strip()
            if not mid or mid in ("nan", "None"):
                continue
            raw_smi = r.get("smiles")
            if raw_smi is None or pd.isna(raw_smi):
                continue
            smi = str(raw_smi).strip()
            if not smi or smi in ("nan", "None"):
                continue
            cik = _extract_canon_ik14(r, smi)
            if not cik:
                continue
            all_mol_ids.add(mid)
            if mid not in fp_records:
                fp_records[mid] = {}

            score = _safe_float(r.get("score"), 0.0)
            rank_v = _safe_float(r.get("rank"), 999.0)

            # If duplicate canon_ik14 within Stage 06, keep highest scoring record
            if cik in fp_records[mid]:
                if score <= fp_records[mid][cik]["fp_score"]:
                    continue

            rec = {
                "molecule_id": mid,
                "smiles": smi,
                "canon_ik14": cik,
                "formula": str(r.get("formula", "") or ""),
                "fp_rank": rank_v,
                "fp_score": score,
                "fp_cos": _safe_float(r.get("cos_sim"), 0.0),
                "fp_tan": _safe_float(r.get("tan_sim"), 0.0),
                "fp_nb_ll": _safe_float(r.get("nb_ll"), -999.0),
                "fp_mass_score": _safe_float(r.get("mass_score"), 0.0),
                "fp_elem_score": _safe_float(r.get("elem_score"), 0.0),
                "fp_src_score": _safe_float(r.get("src_score"), 0.0),
                "fp_maccs_cos": _safe_float(r.get("maccs_cos"), 0.0),
                "fp_maccs_tan": _safe_float(r.get("maccs_tan"), 0.0),
                "fp_ppm_err": _safe_float(r.get("ppm_err"), 999.0),
                "fp_elem_dist": _safe_float(r.get("elem_dist"), 999.0),
            }
            fp_records[mid][cik] = rec

    # 2. Process Stage 08 generator candidates
    if df_gen is not None and len(df_gen) > 0:
        for r in df_gen.to_dict(orient="records"):
            mid = str(r.get("molecule_id", "")).strip()
            if not mid or mid in ("nan", "None"):
                continue
            raw_smi = r.get("smiles")
            if raw_smi is None or pd.isna(raw_smi):
                continue
            smi = str(raw_smi).strip()
            if not smi or smi in ("nan", "None"):
                continue
            cik = _extract_canon_ik14(r, smi)
            if not cik:
                continue
            all_mol_ids.add(mid)
            if mid not in gen_records:
                gen_records[mid] = {}

            gen_score_val = r.get("score") if pd.notna(r.get("score")) else r.get("canon_log_prob")
            gen_score = _safe_float(gen_score_val, -999.0)
            gen_rank = _safe_float(r.get("rank"), 999.0)

            # If duplicate canon_ik14 within Stage 08, keep highest scoring record
            if cik in gen_records[mid]:
                if gen_score <= gen_records[mid][cik]["primary_score"]:
                    continue

            rec = {
                "molecule_id": mid,
                "smiles": smi,
                "canon_ik14": cik,
                "formula": str(r.get("formula", "") or ""),
                "gen_rank": gen_rank,
                "primary_score": gen_score,
                "gen_score": gen_score,
                "log_prob": _safe_float(r.get("log_prob"), -99.0),
                "canon_log_prob": _safe_float(r.get("canon_log_prob"), -99.0),
                "mean_log_prob": _safe_float(r.get("mean_log_prob"), -99.0),
                "count": _safe_float(r.get("count"), 0.0),
                "beam_hit": _safe_float(r.get("beam_hit"), 0.0),
                "beam_count": _safe_float(r.get("beam_count"), 0.0),
                "sample_count": _safe_float(r.get("sample_count"), 0.0),
                "best_beam_rank": _safe_float(r.get("best_beam_rank"), 999.0),
                "gen_prob_share": _safe_float(r.get("gen_prob_share"), 0.0),
                "formula_score": _safe_float(r.get("formula_score"), 0.0),
                "ppm_err": _safe_float(r.get("ppm_err"), 999.0),
                "mass_score": _safe_float(r.get("mass_score"), 0.0),
                "mass_relaxed": _safe_float(r.get("mass_relaxed"), 0.0),
                "elem_dist": _safe_float(r.get("elem_dist"), 999.0),
                "heavy_atoms": _safe_float(r.get("heavy_atoms"), 0.0),
                "n_rings": _safe_float(r.get("n_rings"), 0.0),
                "nb_ll": _safe_float(r.get("nb_ll"), -999.0),
                "cos_sim": _safe_float(r.get("cos_sim"), 0.0),
                "tan_sim": _safe_float(r.get("tan_sim"), 0.0),
                "maccs_cos": _safe_float(r.get("maccs_cos"), 0.0),
                "maccs_tan": _safe_float(r.get("maccs_tan"), 0.0),
            }
            gen_records[mid][cik] = rec

    # 3. Formula ranking map
    formula_map: Dict[str, Dict[str, int]] = {}
    if df_formula_rank is not None and len(df_formula_rank) > 0:
        for r in df_formula_rank.to_dict(orient="records"):
            mid = str(r.get("molecule_id", "")).strip()
            form = str(r.get("formula", "")).strip()
            rank_val = int(_safe_float(r.get("rank"), 99.0))
            if mid and form and mid not in ("nan", "None"):
                if mid not in formula_map:
                    formula_map[mid] = {}
                if form not in formula_map[mid] or rank_val < formula_map[mid][form]:
                    formula_map[mid][form] = rank_val

    # 4. Fuse records per molecule
    fused_rows: List[Dict[str, Any]] = []
    ceiling_stats = {
        "n_queries": len(all_mol_ids),
        "fp_recall25": 0, "gen_recall25": 0, "fused_recall25": 0,
        "fp_recall96": 0, "gen_recall96": 0, "fused_recall96": 0,
    }

    for mid in sorted(all_mol_ids):
        mol_fp = fp_records.get(mid, {})
        mol_gen = gen_records.get(mid, {})
        all_ciks = sorted(set(mol_fp.keys()) | set(mol_gen.keys()))
        if not all_ciks:
            continue

        true_cik = ""
        if truth_dict and mid in truth_dict:
            true_cik = _normalize_truth_cik(truth_dict[mid])

        mol_cands: List[Dict[str, Any]] = []
        for cik in all_ciks:
            in_fp = cik in mol_fp
            in_gen = cik in mol_gen

            if in_fp and in_gen:
                rf = mol_fp[cik]
                rg = mol_gen[cik]
                # Keep SMILES from higher scoring record
                smi = rf["smiles"] if rf["fp_score"] >= rg["primary_score"] else rg["smiles"]
                form = rf["formula"] or rg["formula"] or compute_smiles_formula(smi)
                rec = {
                    "molecule_id": mid,
                    "smiles": smi,
                    "canon_ik14": cik,
                    "formula": form,
                    "in_fp": 1.0,
                    "in_gen": 1.0,
                    "in_both": 1.0,
                    "fp_rank": rf["fp_rank"],
                    "gen_rank": rg["gen_rank"],
                    "fp_score": rf["fp_score"],
                    "fp_cos": rf["fp_cos"],
                    "fp_tan": rf["fp_tan"],
                    "fp_nb_ll": rf["fp_nb_ll"],
                    "fp_mass_score": rf["fp_mass_score"],
                    "fp_elem_score": rf["fp_elem_score"],
                    "fp_src_score": rf["fp_src_score"],
                    "fp_maccs_cos": rf["fp_maccs_cos"],
                    "fp_maccs_tan": rf["fp_maccs_tan"],
                    "fp_ppm_err": rf["fp_ppm_err"],
                    "fp_elem_dist": rf["fp_elem_dist"],
                    "log_prob": rg["log_prob"],
                    "canon_log_prob": rg["canon_log_prob"],
                    "mean_log_prob": rg["mean_log_prob"],
                    "count": rg["count"],
                    "beam_hit": rg["beam_hit"],
                    "beam_count": rg["beam_count"],
                    "sample_count": rg["sample_count"],
                    "best_beam_rank": rg["best_beam_rank"],
                    "gen_prob_share": rg["gen_prob_share"],
                    "formula_score": rg["formula_score"],
                    "ppm_err": rg["ppm_err"],
                    "mass_score": rg["mass_score"],
                    "mass_relaxed": rg["mass_relaxed"],
                    "elem_dist": rg["elem_dist"],
                    "heavy_atoms": rg["heavy_atoms"],
                    "n_rings": rg["n_rings"],
                    "nb_ll": rg["nb_ll"],
                    "cos_sim": rg["cos_sim"],
                    "tan_sim": rg["tan_sim"],
                    "maccs_cos": rg["maccs_cos"],
                    "maccs_tan": rg["maccs_tan"],
                    "primary_score": max(rf["fp_score"], rg["primary_score"]),
                    "gen_score": rg["gen_score"],
                }
            elif in_fp:
                rf = mol_fp[cik]
                smi = rf["smiles"]
                form = rf["formula"] or compute_smiles_formula(smi)
                rec = {
                    "molecule_id": mid,
                    "smiles": smi,
                    "canon_ik14": cik,
                    "formula": form,
                    "in_fp": 1.0,
                    "in_gen": 0.0,
                    "in_both": 0.0,
                    "fp_rank": rf["fp_rank"],
                    "gen_rank": 999.0,
                    "fp_score": rf["fp_score"],
                    "fp_cos": rf["fp_cos"],
                    "fp_tan": rf["fp_tan"],
                    "fp_nb_ll": rf["fp_nb_ll"],
                    "fp_mass_score": rf["fp_mass_score"],
                    "fp_elem_score": rf["fp_elem_score"],
                    "fp_src_score": rf["fp_src_score"],
                    "fp_maccs_cos": rf["fp_maccs_cos"],
                    "fp_maccs_tan": rf["fp_maccs_tan"],
                    "fp_ppm_err": rf["fp_ppm_err"],
                    "fp_elem_dist": rf["fp_elem_dist"],
                    # Generator defaults
                    "gen_score": -999.0,
                    "log_prob": -99.0,
                    "canon_log_prob": -99.0,
                    "mean_log_prob": -99.0,
                    "count": 0.0,
                    "beam_hit": 0.0,
                    "beam_count": 0.0,
                    "sample_count": 0.0,
                    "best_beam_rank": 999.0,
                    "gen_prob_share": 0.0,
                    "formula_score": 0.0,
                    "ppm_err": rf["fp_ppm_err"],
                    "mass_score": rf["fp_mass_score"],
                    "mass_relaxed": 0.0,
                    "elem_dist": rf["fp_elem_dist"],
                    "heavy_atoms": 0.0,
                    "n_rings": 0.0,
                    "nb_ll": -999.0,
                    "cos_sim": 0.0,
                    "tan_sim": 0.0,
                    "maccs_cos": 0.0,
                    "maccs_tan": 0.0,
                    "primary_score": rf["fp_score"],
                }
            else:
                rg = mol_gen[cik]
                smi = rg["smiles"]
                form = rg["formula"] or compute_smiles_formula(smi)
                rec = {
                    "molecule_id": mid,
                    "smiles": smi,
                    "canon_ik14": cik,
                    "formula": form,
                    "in_fp": 0.0,
                    "in_gen": 1.0,
                    "in_both": 0.0,
                    "fp_rank": 999.0,
                    "gen_rank": rg["gen_rank"],
                    "fp_score": -999.0,
                    "fp_cos": 0.0,
                    "fp_tan": 0.0,
                    "fp_nb_ll": -999.0,
                    "fp_mass_score": 0.0,
                    "fp_elem_score": 0.0,
                    "fp_src_score": 0.0,
                    "fp_maccs_cos": 0.0,
                    "fp_maccs_tan": 0.0,
                    "fp_ppm_err": 999.0,
                    "fp_elem_dist": 999.0,
                    "gen_score": rg["gen_score"],
                    "log_prob": rg["log_prob"],
                    "canon_log_prob": rg["canon_log_prob"],
                    "mean_log_prob": rg["mean_log_prob"],
                    "count": rg["count"],
                    "beam_hit": rg["beam_hit"],
                    "beam_count": rg["beam_count"],
                    "sample_count": rg["sample_count"],
                    "best_beam_rank": rg["best_beam_rank"],
                    "gen_prob_share": rg["gen_prob_share"],
                    "formula_score": rg["formula_score"],
                    "ppm_err": rg["ppm_err"],
                    "mass_score": rg["mass_score"],
                    "mass_relaxed": rg["mass_relaxed"],
                    "elem_dist": rg["elem_dist"],
                    "heavy_atoms": rg["heavy_atoms"],
                    "n_rings": rg["n_rings"],
                    "nb_ll": rg["nb_ll"],
                    "cos_sim": rg["cos_sim"],
                    "tan_sim": rg["tan_sim"],
                    "maccs_cos": rg["maccs_cos"],
                    "maccs_tan": rg["maccs_tan"],
                    "primary_score": rg["primary_score"],
                }

            # Compute RRF score: in_fp/(60 + fp_rank) + in_gen/(60 + gen_rank)
            rec["rrf_score"] = (
                (rec["in_fp"] / (60.0 + rec["fp_rank"])) +
                (rec["in_gen"] / (60.0 + rec["gen_rank"]))
            )
            mol_cands.append(rec)

        # Sort descending by RRF score
        mol_cands.sort(key=lambda x: x["rrf_score"], reverse=True)

        # Track standalone recall ceilings before truncation
        if true_cik:
            fp_ranks = [c["fp_rank"] for c in mol_cands if c["canon_ik14"] == true_cik and c["in_fp"]]
            gen_ranks = [c["gen_rank"] for c in mol_cands if c["canon_ik14"] == true_cik and c["in_gen"]]
            if fp_ranks and min(fp_ranks) <= 25:
                ceiling_stats["fp_recall25"] += 1
            if fp_ranks and min(fp_ranks) <= 96:
                ceiling_stats["fp_recall96"] += 1
            if gen_ranks and min(gen_ranks) <= 25:
                ceiling_stats["gen_recall25"] += 1
            if gen_ranks and min(gen_ranks) <= 96:
                ceiling_stats["gen_recall96"] += 1

        # Truncate to max_cands (always retain true candidate if present during training on val_model)
        if len(mol_cands) > max_cands:
            if true_cik and split_name == "val_model":
                true_idx = next((i for i, c in enumerate(mol_cands) if c["canon_ik14"] == true_cik), None)
                if true_idx is not None and true_idx >= max_cands:
                    true_cand = mol_cands.pop(true_idx)
                    mol_cands = mol_cands[: max_cands - 1] + [true_cand]
                else:
                    mol_cands = mol_cands[:max_cands]
            else:
                mol_cands = mol_cands[:max_cands]

        if true_cik:
            fused_hit = any(c["canon_ik14"] == true_cik for c in mol_cands)
            fused_hit25 = any(c["canon_ik14"] == true_cik for c in mol_cands[:25])
            if fused_hit:
                ceiling_stats["fused_recall96"] += 1
            if fused_hit25:
                ceiling_stats["fused_recall25"] += 1

        # Formula matching, RDKit descriptors, missing indicators, z-scores, percentiles
        forms = formula_map.get(mid, {})
        for c in mol_cands:
            form = c.get("formula", "").strip() or compute_smiles_formula(c["smiles"])
            c["formula"] = form
            f_rank = forms.get(form, 99) if form else 99
            c["formula_best_rank"] = float(f_rank)
            c["formula_top1_match"] = 1.0 if f_rank == 1 else 0.0
            c["formula_top3_match"] = 1.0 if f_rank <= 3 else 0.0

            # 10 RDKit descriptors
            fill_uncached = (smi2idx is None and compute_descriptors)
            smi_c = c["smiles"]
            if desc_matrix is not None and smi2idx is not None:
                s_i = smi2idx.get(smi_c, -1)
                desc_row = desc_matrix[s_i]
                for di, d in enumerate(RDKIT_DESCRIPTORS):
                    c[f"desc_{d}"] = float(desc_row[di])
            elif smi_c in _DESC_CACHE:
                desc = _DESC_CACHE[smi_c]
                for d in RDKIT_DESCRIPTORS:
                    c[f"desc_{d}"] = float(desc[d])
            elif fill_uncached:
                desc = compute_rdkit_descriptors(smi_c)
                for d in RDKIT_DESCRIPTORS:
                    c[f"desc_{d}"] = float(desc[d])
            else:
                for d in RDKIT_DESCRIPTORS:
                    c[f"desc_{d}"] = 0.0

            # Missing indicators reflect provenance and sentinel checks
            c["isna_fp_score"] = 1.0 if (c["in_fp"] == 0.0 or c["fp_score"] <= -990.0) else 0.0
            c["isna_log_prob"] = 1.0 if (c["in_gen"] == 0.0 or c["log_prob"] <= -90.0) else 0.0
            c["isna_fp_nb_ll"] = 1.0 if (c["in_fp"] == 0.0 or c["fp_nb_ll"] <= -990.0) else 0.0
            c["isna_gen_nb_ll"] = 1.0 if (c["in_gen"] == 0.0 or c["nb_ll"] <= -990.0) else 0.0
            c["isna_elem_dist"] = 1.0 if (c["in_gen"] == 0.0 or c["elem_dist"] >= 900.0) else 0.0

        # Query-level Z-score and percentile rank for key continuous features
        for feat in KEY_CONTINUOUS_FEATURES:
            vals = np.array([c[feat] for c in mol_cands], dtype=np.float32)
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals))
            z_vals = (vals - mean_v) / (std_v + 1e-6) if std_v > 1e-6 else np.zeros_like(vals)

            min_v, max_v = float(np.min(vals)), float(np.max(vals))
            if max_v > min_v:
                pct_vals = (vals - min_v) / (max_v - min_v)
            else:
                pct_vals = np.zeros_like(vals)

            for i, c in enumerate(mol_cands):
                c[f"z_{feat}"] = float(z_vals[i])
                c[f"pct_{feat}"] = float(pct_vals[i])

        # Initialize gap, consensus, and query context features
        best_fp = max((c.get("fp_score", 0.0) for c in mol_cands), default=0.0)
        best_lp = max((c.get("log_prob", -99.0) for c in mol_cands), default=-99.0)
        best_clp = max((c.get("canon_log_prob", -99.0) for c in mol_cands), default=-99.0)
        best_rrf = max((c.get("rrf_score", 0.0) for c in mol_cands), default=0.0)
        best_cos = max((c.get("cos_sim", 0.0) for c in mol_cands), default=0.0)
        best_tan = max((c.get("tan_sim", 0.0) for c in mol_cands), default=0.0)
        log_n = float(np.log1p(len(mol_cands)))
        frac_both = float(sum(1.0 for x in mol_cands if x.get("in_both", 0.0) > 0) / max(len(mol_cands), 1))

        for c in mol_cands:
            c["gap_fp_score"] = float(best_fp - c.get("fp_score", 0.0))
            c["gap_log_prob"] = float(best_lp - c.get("log_prob", -99.0))
            c["gap_canon_log_prob"] = float(best_clp - c.get("canon_log_prob", -99.0))
            c["gap_rrf_score"] = float(best_rrf - c.get("rrf_score", 0.0))
            c["gap_cos_sim"] = float(best_cos - c.get("cos_sim", 0.0))
            c["gap_tan_sim"] = float(best_tan - c.get("tan_sim", 0.0))
            c["log_n_cands"] = log_n
            c["query_frac_in_both"] = frac_both
            # Tanimoto consensus defaults (filled if fp_matrix available)
            c["tan_mean_top3_rrf"] = 0.0
            c["tan_max_top3_rrf"] = 0.0
            c["tan_mean_top5_rrf"] = 0.0
            c["tan_mean_top3_fp"] = 0.0
            c["tan_mean_top3_gen"] = 0.0
            c["cluster_frac_tan50"] = 0.0
            c["cluster_frac_tan65"] = 0.0

        # Ground truth indicator
        for rank_i, c in enumerate(mol_cands):
            c["rank"] = rank_i + 1
            c["is_positive"] = 1 if (true_cik and c["canon_ik14"] == true_cik) else 0
            fused_rows.append(c)

    fused_df = pd.DataFrame(fused_rows)
    if smi2idx is not None and fp_matrix is not None and len(fused_df) > 0:
        fused_df = add_intra_query_consensus_features(fused_df, smi2idx, fp_matrix, desc_matrix=desc_matrix)

    # Downcast all float64 columns to float32
    float64_cols = fused_df.select_dtypes(include=["float64"]).columns
    if len(float64_cols) > 0:
        fused_df[float64_cols] = fused_df[float64_cols].astype(np.float32)

    # Clear caches to free memory
    _FORMULA_CACHE.clear()
    if evalkit is not None:
        if hasattr(evalkit, "_IK14_CACHE") and isinstance(evalkit._IK14_CACHE, dict):
            evalkit._IK14_CACHE.clear()
        if hasattr(evalkit, "_FAST_IK14_CACHE") and isinstance(evalkit._FAST_IK14_CACHE, dict):
            evalkit._FAST_IK14_CACHE.clear()

    return fused_df, ceiling_stats

# ─────────────────────────────────────────────────────────────────────────────
# 5. StandardScaler for Tabular Features
# ─────────────────────────────────────────────────────────────────────────────

class TabularScaler:
    def __init__(self):
        self.means: Dict[str, float] = {}
        self.stds: Dict[str, float] = {}
        self.feature_names = TABULAR_FEATURE_NAMES

    def fit(self, df: pd.DataFrame):
        for col in self.feature_names:
            if (col.startswith("in_") or col.startswith("isna_") or "top" in col or
                col.startswith("cluster_frac_") or col == "query_frac_in_both"):
                # Binary and bounded fraction features kept in [0, 1]
                self.means[col] = 0.0
                self.stds[col] = 1.0
            else:
                if col in df.columns:
                    raw_vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                    vals = np.nan_to_num(raw_vals, nan=0.0, posinf=0.0, neginf=0.0)
                    m = float(np.mean(vals))
                    s = float(np.std(vals))
                else:
                    m, s = 0.0, 1.0
                self.means[col] = m if math.isfinite(m) else 0.0
                self.stds[col] = s if (math.isfinite(s) and s > 1e-6) else 1.0

    def transform_array(self, arr: np.ndarray) -> np.ndarray:
        """Standardize a [..., F] array in-place or return scaled copy."""
        out = np.nan_to_num(arr.copy(), nan=0.0, posinf=0.0, neginf=0.0)
        for i, col in enumerate(self.feature_names):
            m = self.means[col]
            s = self.stds[col]
            out[..., i] = (out[..., i] - m) / (s if (math.isfinite(s) and s > 1e-6) else 1.0)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def to_dict(self) -> Dict[str, Any]:
        return {"means": self.means, "stds": self.stds, "feature_names": self.feature_names}

    def load_dict(self, d: Dict[str, Any]):
        self.means = d["means"]
        self.stds = d["stds"]
        self.feature_names = d["feature_names"]

# ─────────────────────────────────────────────────────────────────────────────
# 6. Spectral Feature Extraction
# ─────────────────────────────────────────────────────────────────────────────

class SpectralEncoderModule(nn.Module):
    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.base_model = base_model

    def forward(self, peaks, pad_mask, adduct, instrument, polarity, ce, prec_mz):
        m = self.base_model
        if hasattr(m, "encode"):
            res = m.encode(
                peaks=peaks, pad_mask=pad_mask, adduct=adduct,
                instrument=instrument, polarity=polarity, ce=ce, prec_mz=prec_mz
            )
            memory = res[0]
            pooled = res[2] if len(res) > 2 else res[0][:, 0]
            return memory, pooled
        elif hasattr(m, "encoder") and hasattr(m, "peak_proj"):
            B = peaks.size(0)
            x = m.peak_proj(peaks)
            cls = m.cls_token.expand(B, -1, -1)
            meta1 = (
                m.adduct_emb(adduct)
                + m.ce_proj(ce.unsqueeze(-1) / 100.0)
                + m.prec_proj(prec_mz.unsqueeze(-1) / 1000.0)
            )
            meta2 = m.inst_emb(instrument) + m.pol_emb(polarity)
            meta = torch.stack([meta1, meta2], dim=1)
            x = torch.cat([cls, meta, x], dim=1)
            cls_meta_mask = torch.zeros(B, 3, dtype=torch.bool, device=pad_mask.device)
            full_mask = torch.cat([cls_meta_mask, pad_mask], dim=1)
            memory = m.encoder(x, src_key_padding_mask=full_mask)
            cls_out = memory[:, 0]
            valid_tok = (~full_mask).float().unsqueeze(-1)
            mean_out = (memory * valid_tok).sum(dim=1) / valid_tok.sum(dim=1).clamp(min=1.0)
            pooled = m.norm(cls_out + mean_out)
            return memory, pooled
        else:
            out = m(peaks)
            pooled = out.get("fp_logits", list(out.values())[0]) if isinstance(out, dict) else out
            return pooled.unsqueeze(1), pooled


@torch.no_grad()
def extract_spectral_embeddings(
    encoder_model: nn.Module,
    spectra_df: pd.DataFrame,
    device: torch.device,
    batch_size: int = 128,
    top_k_peaks: int = 64,
    mol_chunk_size: int = 256,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """
    Extracts molecule-level pooled spectrum embeddings [N_mols, 320] and top-K pooled peak
    tokens [N_mols, 64, 320]. Streams processing in molecule chunks (e.g. 256 molecules)
    and pools immediately into float16 to prevent Host RAM OOM.
    Deduplicates replicate peaks by 0.01 Da raw m/z bins.
    Preserves DataParallel across GPUs and batches spectra in chunks of batch_size.
    """
    import spec2fp
    base_model = encoder_model.module if isinstance(encoder_model, nn.DataParallel) else encoder_model
    base_model.eval()

    mz_dim = base_model.cfg.get("mz_dim", 64) if hasattr(base_model, "cfg") else 64
    feat_dim = 2 * mz_dim + 1

    enc_mod = SpectralEncoderModule(base_model).to(device)
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        enc_runner = torch.nn.DataParallel(enc_mod)
    else:
        enc_runner = enc_mod
    enc_runner.eval()

    mol_pooled: Dict[str, np.ndarray] = {}
    mol_peaks: Dict[str, np.ndarray] = {}

    def _flush_mol_chunk(chunk: List[Tuple[str, pd.DataFrame]]):
        if not chunk:
            return
        chunk_items = []
        chunk_item_mids = []
        for mid_str, group in chunk:
            for r in group.to_dict(orient="records"):
                ce_val = _safe_float(r.get("ce"), 0.0)
                prec_mz_val = _safe_float(r.get("precursor_mz"), 0.0)
                item = spec2fp.tensorize_spectrum(
                    mz=r.get("mz"),
                    inten=r.get("inten"),
                    precursor_mz=prec_mz_val,
                    adduct=r.get("adduct", "<unk>"),
                    ce=ce_val,
                    instrument=r.get("instrument", "<unk>"),
                    polarity=r.get("polarity", "+"),
                    top_k=top_k_peaks * 2,
                    mz_dim=mz_dim,
                )
                chunk_items.append(item)
                chunk_item_mids.append(mid_str)

        chunk_pooled_tensors: Dict[str, List[torch.Tensor]] = {m: [] for m, _ in chunk}
        chunk_peak_tokens: Dict[str, List[torch.Tensor]] = {m: [] for m, _ in chunk}
        chunk_peak_mzs: Dict[str, List[torch.Tensor]] = {m: [] for m, _ in chunk}
        chunk_peak_ints: Dict[str, List[torch.Tensor]] = {m: [] for m, _ in chunk}

        n_chunk_items = len(chunk_items)
        for b_start in range(0, n_chunk_items, batch_size):
            b_items = chunk_items[b_start : b_start + batch_size]
            b_mids = chunk_item_mids[b_start : b_start + batch_size]
            batch = spec2fp.collate_spectra(b_items, top_k_peaks * 2, feat_dim)
            batch_dev = {k: v.to(device) for k, v in batch.items()}

            runner = enc_mod if (device.type == "cuda" and len(b_items) < torch.cuda.device_count()) else enc_runner
            with torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else contextlib.nullcontext():
                memory, pooled = runner(
                    peaks=batch_dev["peaks"],
                    pad_mask=batch_dev["pad_mask"],
                    adduct=batch_dev["adduct"],
                    instrument=batch_dev["instrument"],
                    polarity=batch_dev["polarity"],
                    ce=batch_dev["ce"],
                    prec_mz=batch_dev["prec_mz"],
                )

            pad_mask = batch_dev["pad_mask"]
            for b, (mid_str, item) in enumerate(zip(b_mids, b_items)):
                chunk_pooled_tensors[mid_str].append(pooled[b].float().cpu())
                n = item["n_peaks"]
                valid_mask = (~pad_mask[b, :n])
                if memory.shape[1] > 3:
                    tokens = memory[b, 3 : 3 + n][valid_mask].float().cpu()
                else:
                    tokens = memory[b, :n][valid_mask].float().cpu()

                raw_mzs = torch.as_tensor(item["mz"][:n], dtype=torch.float32)[valid_mask.cpu()]
                ints = batch_dev["peaks"][b, :n, mz_dim][valid_mask].float().cpu()
                valid_int = ints > 1e-6
                if valid_int.any():
                    chunk_peak_tokens[mid_str].append(tokens[valid_int])
                    chunk_peak_mzs[mid_str].append(raw_mzs[valid_int])
                    chunk_peak_ints[mid_str].append(ints[valid_int])

        # Pool immediately for all molecules in this chunk
        for mid_str, _ in chunk:
            if chunk_pooled_tensors[mid_str]:
                pooled_mean = torch.stack(chunk_pooled_tensors[mid_str], dim=0).mean(dim=0).numpy().astype(np.float16)
                mol_pooled[mid_str] = pooled_mean
            else:
                mol_pooled[mid_str] = np.zeros(320, dtype=np.float16)

            peak_mat = np.zeros((top_k_peaks, 320), dtype=np.float16)
            if chunk_peak_tokens[mid_str]:
                all_toks = torch.cat(chunk_peak_tokens[mid_str], dim=0)
                all_mzs = torch.cat(chunk_peak_mzs[mid_str], dim=0)
                all_ints = torch.cat(chunk_peak_ints[mid_str], dim=0)
                if len(all_toks) > 0:
                    sorted_idx = torch.argsort(all_ints, descending=True)
                    bins = (all_mzs[sorted_idx] * 100).long().numpy()
                    _, unique_pos = np.unique(bins, return_index=True)
                    dedup_idx = sorted_idx[torch.from_numpy(np.sort(unique_pos))]
                    take = min(top_k_peaks, len(dedup_idx))
                    chosen = dedup_idx[:take]
                    peak_mat[:take] = all_toks[chosen].numpy().astype(np.float16)
            mol_peaks[mid_str] = peak_mat

        del chunk_items, chunk_item_mids, chunk_pooled_tensors, chunk_peak_tokens, chunk_peak_mzs, chunk_peak_ints

    mid_series = spectra_df["molecule_id"].astype(str)
    chunk_mol_groups: List[Tuple[str, pd.DataFrame]] = []
    for mid_str, group in spectra_df.groupby(mid_series, sort=False):
        chunk_mol_groups.append((mid_str, group))
        if len(chunk_mol_groups) >= mol_chunk_size:
            _flush_mol_chunk(chunk_mol_groups)
            chunk_mol_groups = []

    if chunk_mol_groups:
        _flush_mol_chunk(chunk_mol_groups)
        chunk_mol_groups = []

    return mol_pooled, mol_peaks

# ─────────────────────────────────────────────────────────────────────────────
# 7. Dataset & Collate Function
# ─────────────────────────────────────────────────────────────────────────────

class RerankerDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        fused_df: pd.DataFrame,
        mol_pooled: Dict[str, np.ndarray],
        mol_peaks: Dict[str, np.ndarray],
        smi2idx: Dict[str, int],
        fp_matrix: np.ndarray,
        maccs_matrix: np.ndarray,
        scaler: TabularScaler,
        max_cands: int = 96,
    ):
        self.max_cands = max_cands
        self.mol_pooled = mol_pooled
        self.mol_peaks = mol_peaks
        self.smi2idx = smi2idx
        self.fp_matrix = fp_matrix
        self.maccs_matrix = maccs_matrix
        self._scaler = scaler
        self.fused_df = fused_df
        n_rows = len(fused_df)

        # 1. Pre-extract full raw tabular matrix as contiguous float32 [N, F]
        raw_tab = self._extract_raw_tab()

        # 2. Vectorized scaling
        self._scaled_tab = self._compute_scaled_tab(raw_tab)
        del raw_tab

        # 3. Pre-map all candidate SMILES to int32 indices in smi2idx
        smi_series = fused_df["smiles"].astype(str).values if "smiles" in fused_df.columns else []
        self._smi_indices = np.array([self.smi2idx.get(s, -1) for s in smi_series], dtype=np.int32)

        # 4. Pre-extract labels as float32
        if "is_positive" in fused_df.columns:
            self._labels_all = pd.to_numeric(fused_df["is_positive"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        else:
            self._labels_all = np.zeros(n_rows, dtype=np.float32)

        # 5. Pre-calculate query slice bounds (start_idx, end_idx)
        self.slice_bounds: List[Tuple[str, int, int]] = []
        curr = 0
        for mid, group in fused_df.groupby("molecule_id", sort=False):
            mid_str = str(mid)
            n_c = len(group)
            self.slice_bounds.append((mid_str, curr, curr + n_c))
            curr += n_c

    @property
    def queries(self) -> List[Tuple[str, pd.DataFrame]]:
        """Lazy query slices for backward compatibility."""
        return [(mid, self.fused_df.iloc[start:end]) for mid, start, end in self.slice_bounds]

    def _extract_raw_tab(self) -> np.ndarray:
        n_rows = len(self.fused_df)
        n_feats = len(TABULAR_FEATURE_NAMES)
        raw_tab = np.zeros((n_rows, n_feats), dtype=np.float32)
        for fi, col in enumerate(TABULAR_FEATURE_NAMES):
            if col in self.fused_df.columns:
                raw_tab[:, fi] = pd.to_numeric(self.fused_df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        return np.ascontiguousarray(np.nan_to_num(raw_tab, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)

    def _compute_scaled_tab(self, raw_tab: Optional[np.ndarray] = None) -> np.ndarray:
        if raw_tab is None:
            raw_tab = self._extract_raw_tab()
        raw_clean = np.nan_to_num(raw_tab, nan=0.0, posinf=0.0, neginf=0.0)
        if self._scaler is None:
            return np.ascontiguousarray(raw_clean, dtype=np.float32)
        means_vec = np.array([self._scaler.means.get(c, 0.0) for c in TABULAR_FEATURE_NAMES], dtype=np.float32)
        stds_vec = np.array([self._scaler.stds.get(c, 1.0) for c in TABULAR_FEATURE_NAMES], dtype=np.float32)
        means_vec = np.nan_to_num(means_vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        stds_vec = np.where(np.isfinite(stds_vec) & (stds_vec > 1e-6), stds_vec, 1.0).astype(np.float32)

        scaled = (raw_clean - means_vec) / stds_vec
        scaled = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)
        return np.ascontiguousarray(scaled, dtype=np.float32)

    @property
    def scaler(self) -> TabularScaler:
        return self._scaler

    @scaler.setter
    def scaler(self, new_scaler: TabularScaler):
        self._scaler = new_scaler
        self._scaled_tab = self._compute_scaled_tab()

    def __copy__(self):
        cls = self.__class__
        obj = cls.__new__(cls)
        obj.__dict__.update(self.__dict__)
        obj._scaled_tab = self._scaled_tab.copy()
        return obj

    def __len__(self) -> int:
        return len(self.slice_bounds)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        mid, start_idx, end_idx = self.slice_bounds[idx]
        n_c = end_idx - start_idx
        if self.max_cands is not None and n_c > self.max_cands:
            end_idx = start_idx + self.max_cands
            n_c = self.max_cands

        # Pooled spectrum [320]
        q_pool = self.mol_pooled.get(mid, np.zeros(320, dtype=np.float16)).astype(np.float32)
        # Peak tokens [64, 320]
        q_peaks = self.mol_peaks.get(mid, np.zeros((64, 320), dtype=np.float16)).astype(np.float32)

        # Tabular slice (contiguous float32)
        tab_scaled = self._scaled_tab[start_idx:end_idx]

        # Labels slice
        labels = self._labels_all[start_idx:end_idx]

        # Fingerprints as uint8 without copying fp_matrix
        s_indices = self._smi_indices[start_idx:end_idx]
        if self.fp_matrix is not None and len(self.fp_matrix) > 0:
            if len(self.fp_matrix) > len(self.smi2idx):
                # Row -1 is the dedicated zero vector
                fp_arr = self.fp_matrix[s_indices]
                maccs_arr = self.maccs_matrix[s_indices]
            else:
                if (s_indices < 0).any():
                    valid_mask = s_indices >= 0
                    safe_indices = np.where(valid_mask, s_indices, 0)
                    fp_arr = self.fp_matrix[safe_indices].copy()
                    fp_arr[~valid_mask] = 0
                    maccs_arr = self.maccs_matrix[safe_indices].copy()
                    maccs_arr[~valid_mask] = 0
                else:
                    fp_arr = self.fp_matrix[s_indices]
                    maccs_arr = self.maccs_matrix[s_indices]
            if fp_arr.shape[-1] == 512:
                fp_arr = np.unpackbits(fp_arr, axis=-1, bitorder="big")[..., :4096]
            if maccs_arr.shape[-1] == 21:
                maccs_arr = np.unpackbits(maccs_arr, axis=-1, bitorder="big")[..., :167]
        else:
            fp_arr = np.zeros((n_c, 4096), dtype=np.uint8)
            maccs_arr = np.zeros((n_c, 167), dtype=np.uint8)

        return {
            "molecule_id": mid,
            "q_pool": q_pool,
            "q_peaks": q_peaks,
            "cand_fp": fp_arr,       # uint8
            "cand_maccs": maccs_arr, # uint8
            "cand_tab": tab_scaled,  # float32
            "labels": labels,        # float32
            "n_cands": n_c,
        }


def collate_reranker_batch(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    b = len(batch)
    max_c = max(item["n_cands"] for item in batch)

    q_pool = torch.tensor(np.stack([it["q_pool"] for it in batch], axis=0), dtype=torch.float32)
    q_peaks = torch.tensor(np.stack([it["q_peaks"] for it in batch], axis=0), dtype=torch.float32)

    cand_fp = torch.zeros((b, max_c, 4096), dtype=torch.uint8)
    cand_maccs = torch.zeros((b, max_c, 167), dtype=torch.uint8)
    cand_tab = torch.zeros((b, max_c, NUM_TABULAR_FEATURES), dtype=torch.float32)
    cand_pad_mask = torch.ones((b, max_c), dtype=torch.bool)
    labels = torch.zeros((b, max_c), dtype=torch.float32)

    for i, it in enumerate(batch):
        nc = it["n_cands"]
        cand_fp[i, :nc] = torch.as_tensor(it["cand_fp"], dtype=torch.uint8)
        cand_maccs[i, :nc] = torch.as_tensor(it["cand_maccs"], dtype=torch.uint8)
        cand_tab[i, :nc] = torch.as_tensor(it["cand_tab"], dtype=torch.float32)
        cand_pad_mask[i, :nc] = False
        labels[i, :nc] = torch.as_tensor(it["labels"], dtype=torch.float32)

    # Peak padding mask [B, 64]: False if peak has intensity > 0
    # Keep slot 0 always False to prevent all-masked cross attention NaNs
    peak_pad_mask = (q_peaks.abs().sum(dim=-1) < 1e-6)
    peak_pad_mask[:, 0] = False

    return {
        "q_pool": q_pool,
        "q_peaks": q_peaks,
        "cand_fp": cand_fp,
        "cand_maccs": cand_maccs,
        "cand_tab": cand_tab,
        "cand_pad_mask": cand_pad_mask,
        "peak_pad_mask": peak_pad_mask,
        "labels": labels,
        "molecule_ids": [it["molecule_id"] for it in batch],
    }

# ─────────────────────────────────────────────────────────────────────────────
# 8. Neural Architecture: SpecMolSetRanker
# ─────────────────────────────────────────────────────────────────────────────

class CandidateEncoder(nn.Module):
    def __init__(self, tab_dim: int = NUM_TABULAR_FEATURES, dropout: float = 0.1):
        super().__init__()
        self.fp_proj = nn.Sequential(
            nn.Linear(4096, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.maccs_proj = nn.Sequential(
            nn.Linear(167, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.tab_proj = nn.Sequential(
            nn.Linear(tab_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fuse = nn.Sequential(
            nn.Linear(384 + 128 + 128, 320),
            nn.LayerNorm(320),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, cand_fp: torch.Tensor, cand_maccs: torch.Tensor, cand_tab: torch.Tensor) -> torch.Tensor:
        h_fp = self.fp_proj(cand_fp)
        h_mc = self.maccs_proj(cand_maccs)
        h_tb = self.tab_proj(cand_tab)
        cat = torch.cat([h_fp, h_mc, h_tb], dim=-1)
        return self.fuse(cat)


class PreNormCrossAttentionBlock(nn.Module):
    def __init__(self, d_model: int = 320, nhead: int = 8, d_ffn: int = 1280, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln1_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ffn, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, h_c: torch.Tensor, peaks: torch.Tensor, peak_pad_mask: torch.Tensor) -> torch.Tensor:
        q = self.ln1(h_c)
        k = self.ln1_kv(peaks)
        attn_out, _ = self.cross_attn(query=q, key=k, value=k, key_padding_mask=peak_pad_mask)
        h_c = h_c + self.drop1(attn_out)
        h_c = h_c + self.ffn(self.ln2(h_c))
        return h_c


class PreNormSelfAttentionBlock(nn.Module):
    def __init__(self, d_model: int = 320, nhead: int = 8, d_ffn: int = 1280, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ffn, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, h_c: torch.Tensor, cand_pad_mask: torch.Tensor) -> torch.Tensor:
        q = self.ln1(h_c)
        attn_out, _ = self.self_attn(query=q, key=q, value=q, key_padding_mask=cand_pad_mask)
        h_c = h_c + self.drop1(attn_out)
        h_c = h_c + self.ffn(self.ln2(h_c))
        return h_c


class SpecMolSetRanker(nn.Module):
    def __init__(
        self,
        tab_dim: int = NUM_TABULAR_FEATURES,
        d_model: int = 320,
        nhead: int = 8,
        d_ffn: int = 1280,
        dropout: float = 0.1,
        raw_indices: Optional[List[int]] = None,
    ):
        super().__init__()
        self.raw_indices = raw_indices or RAW_KEY_INDICES
        k_raw = len(self.raw_indices)

        self.cand_encoder = CandidateEncoder(tab_dim, dropout)

        # 2 layers Peak-to-Molecule Cross-Attention
        self.cross_attn_layers = nn.ModuleList([
            PreNormCrossAttentionBlock(d_model, nhead, d_ffn, dropout) for _ in range(2)
        ])

        # 2 layers Candidate-to-Candidate SetRank Self-Attention
        self.setrank_layers = nn.ModuleList([
            PreNormSelfAttentionBlock(d_model, nhead, d_ffn, dropout) for _ in range(2)
        ])

        self.final_norm = nn.LayerNorm(d_model)
        self.query_norm = nn.LayerNorm(d_model)

        # Residual Scoring Head: [h_c, h_c * q, |h_c - q|, raw_key_scores]
        combined_dim = (d_model * 3) + k_raw
        self.scoring_head = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        q_peaks: torch.Tensor,       # [B, 64, 320]
        q_pool: torch.Tensor,        # [B, 320]
        cand_fp: torch.Tensor,       # [B, C, 4096]
        cand_maccs: torch.Tensor,    # [B, C, 167]
        cand_tab: torch.Tensor,      # [B, C, F]
        cand_pad_mask: torch.Tensor, # [B, C]
        peak_pad_mask: torch.Tensor, # [B, 64]
    ) -> torch.Tensor:
        # 1. Candidate projection
        h_c = self.cand_encoder(cand_fp, cand_maccs, cand_tab)  # [B, C, 320]

        # 2. Peak-to-Molecule Cross-Attention (2 layers)
        for layer in self.cross_attn_layers:
            h_c = layer(h_c, q_peaks, peak_pad_mask)

        # 3. Candidate-to-Candidate SetRank Self-Attention (2 layers)
        for layer in self.setrank_layers:
            h_c = layer(h_c, cand_pad_mask)

        # 4. Residual scoring
        h_final = self.final_norm(h_c)
        q_norm = self.query_norm(q_pool).unsqueeze(1).expand(-1, h_final.shape[1], -1)

        prod = h_final * q_norm
        diff = torch.abs(h_final - q_norm)
        raw_scores = cand_tab[:, :, self.raw_indices]

        features = torch.cat([h_final, prod, diff, raw_scores], dim=-1)
        logits = self.scoring_head(features).squeeze(-1)  # [B, C]

        # Invariant: Masked slots get -1e4 (fp16 safe)
        logits = logits.masked_fill(cand_pad_mask, -1e4)
        return logits


class GatedDeepSetsBlock(nn.Module):
    def __init__(self, d_model: int = 320, dropout: float = 0.1):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.proj = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.gate = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.Sigmoid(),
        )

    def forward(self, h: torch.Tensor, cand_pad_mask: torch.Tensor) -> torch.Tensor:
        valid_mask = (~cand_pad_mask).float().unsqueeze(-1)
        valid_count = valid_mask.sum(dim=1, keepdim=True).clamp(min=1.0)

        h_norm = self.ln(h)
        h_valid = h_norm * valid_mask

        mean_h = h_valid.sum(dim=1, keepdim=True) / valid_count
        h_masked_for_max = h_norm.masked_fill(cand_pad_mask.unsqueeze(-1), -1e4)
        max_h, _ = h_masked_for_max.max(dim=1, keepdim=True)

        diff_mean = h_norm - mean_h
        diff_max = h_norm - max_h

        context = torch.cat([h_norm, diff_mean, diff_max], dim=-1)
        update = self.proj(context)
        gate_v = self.gate(context)

        return h + (gate_v * update)


class BilinearDeepSetsRanker(nn.Module):
    """
    Model B: Non-attentive ranking architecture.
    Low-rank bilinear/Hadamard interaction between pooled spectrum [320] and candidate MLP,
    followed by 2 Gated DeepSets set-context blocks and a linear + raw-key skip head.
    """
    def __init__(
        self,
        tab_dim: int = NUM_TABULAR_FEATURES,
        d_model: int = 320,
        dropout: float = 0.1,
        raw_indices: Optional[List[int]] = None,
    ):
        super().__init__()
        self.raw_indices = raw_indices or RAW_KEY_INDICES
        k_raw = len(self.raw_indices)

        self.cand_encoder = CandidateEncoder(tab_dim, dropout)
        self.query_proj = nn.Sequential(
            nn.Linear(320, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.inter_layer = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.deepsets_blocks = nn.ModuleList([
            GatedDeepSetsBlock(d_model, dropout) for _ in range(2)
        ])

        self.final_norm = nn.LayerNorm(d_model)
        self.skip_head = nn.Sequential(
            nn.Linear(d_model + k_raw, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        q_peaks: torch.Tensor,
        q_pool: torch.Tensor,
        cand_fp: torch.Tensor,
        cand_maccs: torch.Tensor,
        cand_tab: torch.Tensor,
        cand_pad_mask: torch.Tensor,
        peak_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h_c = self.cand_encoder(cand_fp, cand_maccs, cand_tab)
        q_h = self.query_proj(q_pool).unsqueeze(1).expand(-1, h_c.shape[1], -1)

        prod = h_c * q_h
        diff = torch.abs(h_c - q_h)
        h = self.inter_layer(torch.cat([h_c, prod, diff], dim=-1))

        for block in self.deepsets_blocks:
            h = block(h, cand_pad_mask)

        h_out = self.final_norm(h)
        raw_scores = cand_tab[:, :, self.raw_indices]
        features = torch.cat([h_out, raw_scores], dim=-1)
        logits = self.skip_head(features).squeeze(-1)
        return logits.masked_fill(cand_pad_mask, -1e4)


class ListMLEPeakSetRanker(SpecMolSetRanker):
    """
    Model C: 2-layer SetRank Transformer + Peak Cross-Attention
    trained with ListMLE + Smooth-MRR loss.
    """
    pass

# ─────────────────────────────────────────────────────────────────────────────
# 9. MRR-Aligned Losses (LambdaMRR, ListNet, ListMLE, Smooth-MRR)
# ─────────────────────────────────────────────────────────────────────────────

class MRRAlignedLoss(nn.Module):
    def __init__(self, margin: float = 0.5, pair_weight: float = 0.3, top_hard_neg: int = 10):
        super().__init__()
        self.margin = margin
        self.pair_weight = pair_weight
        self.top_hard_neg = top_hard_neg

    def forward(
        self,
        logits: torch.Tensor,        # [B, C]
        labels: torch.Tensor,        # [B, C] binary
        cand_pad_mask: torch.Tensor, # [B, C]
    ) -> torch.Tensor:
        logits = logits.float()
        labels = labels.float()
        valid_mask = ~cand_pad_mask
        has_pos = (labels * valid_mask.float()).sum(dim=-1) > 0.0

        if not has_pos.any():
            return 0.0 * logits.sum()

        logits_v = logits[has_pos]
        labels_v = labels[has_pos]
        pad_v = cand_pad_mask[has_pos]
        valid_v = ~pad_v

        # 1. Masked ListNet / Softmax Cross-Entropy
        p_true = (labels_v * valid_v.float()) / (labels_v * valid_v.float()).sum(dim=-1, keepdim=True).clamp_min(1.0)
        log_p_pred = F.log_softmax(logits_v, dim=-1)
        listnet_loss = -(p_true * log_p_pred).sum(dim=-1).mean()

        # 2. Vectorized LambdaMRR Pairwise Margin Loss
        pos_mask = (labels_v > 0.5) & valid_v
        p_idx = pos_mask.int().argmax(dim=-1, keepdim=True)
        pos_logit = logits_v.gather(dim=-1, index=p_idx)

        masked_logits_v = logits_v.detach().masked_fill(pad_v, -1e9)
        B_v, C = logits_v.shape
        order = torch.argsort(masked_logits_v, dim=-1, descending=True)
        ranks = torch.empty_like(order, dtype=torch.float32)
        ranks.scatter_(dim=-1, index=order, src=torch.arange(1, C + 1, dtype=torch.float32, device=logits_v.device).expand_as(order))

        r_pos = ranks.gather(dim=-1, index=p_idx).clamp(min=1.0)

        neg_mask = (labels_v < 0.5) & valid_v
        k = min(self.top_hard_neg, C)
        neg_logits = logits_v.masked_fill(~neg_mask, -1e9)
        hardest_negs, hard_idx = torch.topk(neg_logits, k=k, dim=-1)
        hardest_ranks = ranks.gather(dim=-1, index=hard_idx).clamp(min=1.0)
        valid_hard_mask = neg_mask.gather(dim=-1, index=hard_idx)

        lambda_weight = torch.abs((1.0 / r_pos) - (1.0 / hardest_ranks)).clamp(min=0.01).detach()
        diffs = self.margin - (pos_logit - hardest_negs)
        pair_loss_items = lambda_weight * F.relu(diffs)

        neg_counts = valid_hard_mask.float().sum(dim=-1).clamp_min(1.0)
        query_pair_loss = (pair_loss_items * valid_hard_mask.float()).sum(dim=-1) / neg_counts

        query_has_neg = neg_mask.sum(dim=-1) > 0
        if query_has_neg.any():
            pairwise_loss = query_pair_loss[query_has_neg].mean()
        else:
            pairwise_loss = 0.0 * logits.sum()

        return listnet_loss + (self.pair_weight * pairwise_loss)


class ListMLEAndSmoothMRRLoss(nn.Module):
    """
    Plackett-Luce ListMLE + differentiable Smooth-MRR soft rank approximation.
    Soft rank: r_pos = 1.0 + sum_{j in neg} sigmoid((s_j - s_pos) / tau)
    Smooth MRR loss: 1.0 - (1.0 / r_pos)
    """
    def __init__(self, tau: float = 0.5, smooth_weight: float = 1.0):
        super().__init__()
        self.tau = tau
        self.smooth_weight = smooth_weight

    def forward(
        self,
        logits: torch.Tensor,        # [B, C]
        labels: torch.Tensor,        # [B, C]
        cand_pad_mask: torch.Tensor, # [B, C]
    ) -> torch.Tensor:
        logits = logits.float()
        labels = labels.float()
        valid_mask = ~cand_pad_mask
        has_pos = (labels * valid_mask.float()).sum(dim=-1) > 0.0

        if not has_pos.any():
            return 0.0 * logits.sum()

        masked_logits = logits.masked_fill(~valid_mask, -1e9)
        pos_mask = (labels > 0.5) & valid_mask
        p_idx = pos_mask.int().argmax(dim=-1, keepdim=True)
        s_pos = logits.gather(dim=-1, index=p_idx)

        lse = torch.logsumexp(masked_logits, dim=-1, keepdim=True)
        listmle = (lse - s_pos).squeeze(-1)

        neg_mask = (labels < 0.5) & valid_mask
        diff = (logits - s_pos) / self.tau
        sig = torch.sigmoid(diff)
        soft_rank = 1.0 + (sig * neg_mask.float()).sum(dim=-1)
        soft_mrr = 1.0 / soft_rank
        smooth_mrr = 1.0 - soft_mrr

        loss_mle = listmle[has_pos].mean()
        has_neg = neg_mask.sum(dim=-1) > 0
        valid_smooth = has_pos & has_neg
        if valid_smooth.any():
            loss_smooth = smooth_mrr[valid_smooth].mean()
        else:
            loss_smooth = 0.0 * logits.sum()

        return loss_mle + (self.smooth_weight * loss_smooth)

# ─────────────────────────────────────────────────────────────────────────────
# 10. EMA Model Helper
# ─────────────────────────────────────────────────────────────────────────────

class EMAModel:
    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.decay = decay
        raw = model.module if isinstance(model, nn.DataParallel) else model
        self.shadow = {k: v.clone().detach() for k, v in raw.state_dict().items()}
        self.backup: Dict[str, torch.Tensor] = {}

    def update(self, model: nn.Module):
        raw = model.module if isinstance(model, nn.DataParallel) else model
        model_dict = raw.state_dict()
        for k, v in self.shadow.items():
            if k in model_dict:
                if v.is_floating_point():
                    v.copy_(self.decay * v + (1.0 - self.decay) * model_dict[k].detach())
                else:
                    v.copy_(model_dict[k])

    def apply_shadow(self, model: nn.Module):
        """Temporarily copy EMA shadow weights into model, backing up online weights."""
        raw = model.module if isinstance(model, nn.DataParallel) else model
        self.backup = {k: v.clone() for k, v in raw.state_dict().items()}
        raw.load_state_dict(self.shadow)

    def restore(self, model: nn.Module):
        """Restore online training weights from backup after validation."""
        if self.backup:
            raw = model.module if isinstance(model, nn.DataParallel) else model
            raw.load_state_dict(self.backup)
            self.backup = {}

# ─────────────────────────────────────────────────────────────────────────────
# 11. Training & Evaluation Engine
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any] = None,
    criterion: Optional[nn.Module] = None,
    ema: Optional[EMAModel] = None,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    device: torch.device = torch.device("cpu"),
    grad_clip: float = 1.0,
    cand_dropout: float = 0.0,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        q_peaks = batch["q_peaks"].to(device)
        q_pool = batch["q_pool"].to(device)
        cand_fp = batch["cand_fp"].to(device).float()
        cand_maccs = batch["cand_maccs"].to(device).float()
        cand_tab = batch["cand_tab"].to(device)
        cand_pad_mask = batch["cand_pad_mask"].to(device)
        peak_pad_mask = batch["peak_pad_mask"].to(device)
        labels = batch["labels"].to(device)

        # Candidate dropout during training (randomly mask ~10% of non-positive candidates)
        if cand_dropout > 0.0:
            rand_mask = (torch.rand_like(cand_pad_mask.float()) < cand_dropout) & (labels < 0.5)
            eff_cand_pad = cand_pad_mask | rand_mask
            too_few = (~eff_cand_pad).sum(dim=1, keepdim=True) <= 1
            eff_cand_pad = torch.where(too_few, cand_pad_mask, eff_cand_pad)
        else:
            eff_cand_pad = cand_pad_mask

        optimizer.zero_grad()

        base_model = model.module if isinstance(model, nn.DataParallel) else model
        runner = base_model if (device.type == "cuda" and len(batch["molecule_ids"]) < torch.cuda.device_count()) else model

        use_amp = (device.type == "cuda" and scaler is not None)
        with torch.autocast("cuda", dtype=torch.float16) if use_amp else contextlib.nullcontext():
            logits = runner(q_peaks, q_pool, cand_fp, cand_maccs, cand_tab, eff_cand_pad, peak_pad_mask)
            loss = criterion(logits, labels, eff_cand_pad)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                if scheduler is not None:
                    scheduler.step()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

        if ema is not None:
            ema.update(model)

        total_loss += float(loss.item())
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate_reranker(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    truth_dict: Dict[str, str],
) -> Dict[str, float]:
    model.eval()
    all_logits = []
    all_probs = []
    queries = loader.dataset.queries if hasattr(loader.dataset, "queries") else []

    for batch in loader:
        q_peaks = batch["q_peaks"].to(device)
        q_pool = batch["q_pool"].to(device)
        cand_fp = batch["cand_fp"].to(device).float()
        cand_maccs = batch["cand_maccs"].to(device).float()
        cand_tab = batch["cand_tab"].to(device)
        cand_pad_mask = batch["cand_pad_mask"].to(device)
        peak_pad_mask = batch["peak_pad_mask"].to(device)

        b_len = len(batch["molecule_ids"])
        base_model = model.module if isinstance(model, nn.DataParallel) else model
        runner = base_model if (device.type == "cuda" and b_len < torch.cuda.device_count()) else model

        use_amp = (device.type == "cuda")
        with torch.autocast("cuda", dtype=torch.float16) if use_amp else torch.no_grad():
            logits = runner(q_peaks, q_pool, cand_fp, cand_maccs, cand_tab, cand_pad_mask, peak_pad_mask)
            probs = F.softmax(logits, dim=-1)

        log_np = logits.cpu().numpy()
        prob_np = probs.cpu().numpy()
        pad_np = cand_pad_mask.cpu().numpy()

        for b in range(b_len):
            v_len = int((~pad_np[b]).sum())
            all_logits.extend(log_np[b, :v_len])
            all_probs.extend(prob_np[b, :v_len])

    if hasattr(loader.dataset, "fused_df"):
        val_sub = loader.dataset.fused_df
        cols = [c for c in ["molecule_id", "canon_ik14", "smiles"] if c in val_sub.columns]
        val_df = val_sub[cols].copy()
    else:
        val_df = pd.concat([g for _, g in queries], ignore_index=True)

    val_df["neural_logit"] = np.array(all_logits, dtype=np.float32)
    val_df["neural_prob"] = np.array(all_probs, dtype=np.float32)
    return compute_reranker_metrics(val_df, score_col="neural_logit", truth_dict=truth_dict)


def add_neural_features(
    df: pd.DataFrame,
    logits: np.ndarray,
    probs: np.ndarray,
) -> pd.DataFrame:
    """Adds neural_logit, neural_prob, neural_rank, neural_margin_top1 to candidate DataFrame."""
    orig_index = df.index
    out = df.copy().reset_index(drop=True)
    out["neural_logit"] = np.asarray(logits, dtype=np.float32)
    out["neural_prob"] = np.asarray(probs, dtype=np.float32)

    ranks = np.zeros(len(out), dtype=np.int64)
    margins = np.zeros(len(out), dtype=np.float32)

    curr_idx = 0
    for mid, group in out.groupby("molecule_id", sort=False):
        n = len(group)
        g_logits = out["neural_logit"].iloc[curr_idx : curr_idx + n].values
        top1_score = float(np.max(g_logits)) if len(g_logits) else 0.0

        order = np.argsort(-g_logits)
        rank_arr = np.zeros(n, dtype=np.int64)
        rank_arr[order] = np.arange(1, n + 1)

        ranks[curr_idx : curr_idx + n] = rank_arr
        margins[curr_idx : curr_idx + n] = (top1_score - g_logits).astype(np.float32)
        curr_idx += n

    out["neural_rank"] = ranks
    out["neural_margin_top1"] = margins
    out.index = orig_index
    return out


def compute_query_softmax(df: pd.DataFrame, score_col: str) -> np.ndarray:
    """
    Computes numerically stable per-molecule_id softmax probability distribution:
      p_i = exp(s_i - max(s)) / sum(exp(s_j - max(s)))
    Returns a 1D float32 array matching df rows that sums to 1.0 per molecule_id.
    """
    probs = np.zeros(len(df), dtype=np.float32)
    if len(df) == 0:
        return probs

    curr = 0
    scores = df[score_col].values
    for mid, group in df.groupby("molecule_id", sort=False):
        n = len(group)
        q_scores = scores[curr : curr + n].astype(np.float64)
        max_s = float(np.max(q_scores)) if len(q_scores) > 0 else 0.0
        exp_s = np.exp(q_scores - max_s)
        sum_exp = float(np.sum(exp_s))
        if sum_exp > 0.0:
            probs[curr : curr + n] = (exp_s / sum_exp).astype(np.float32)
        else:
            probs[curr : curr + n] = (1.0 / max(n, 1))
        curr += n

    return probs


def _query_zscore_array(logits: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    """Computes query-level Z-score of a 1D logit array matching df row order."""
    z_out = np.zeros_like(logits, dtype=np.float32)
    curr = 0
    for _, group in df.groupby("molecule_id", sort=False):
        n = len(group)
        q_log = logits[curr : curr + n].astype(np.float32)
        m = float(np.mean(q_log))
        s = float(np.std(q_log))
        z_out[curr : curr + n] = (q_log - m) / (s + 1e-6) if s > 1e-6 else 0.0
        curr += n
    return z_out


def ensemble_predict(
    models: List[SpecMolSetRanker],
    dataset: RerankerDataset,
    device: torch.device,
    rule: str = "zscore",
    batch_size: int = 16,
    fold_scalers: Optional[List[TabularScaler]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Ensemble across fold models using logit averaging or query-level Z-score averaging.
    Uses each fold model's own fold_scaler so inference matches training normalization exactly.
    """
    model_logits = []
    model_probs = []

    for fold_i, m in enumerate(models):
        scaler = None
        if fold_scalers is not None and fold_i < len(fold_scalers):
            scaler = fold_scalers[fold_i]
        elif hasattr(m, "scaler") and m.scaler is not None:
            scaler = m.scaler
        else:
            scaler = dataset.scaler

        if scaler is not dataset.scaler:
            fold_ds = copy.copy(dataset)
            fold_ds.scaler = scaler
        else:
            fold_ds = dataset

        log_arr, prob_arr = predict_reranker(m, fold_ds, batch_size=batch_size, device=device)
        model_logits.append(log_arr)
        model_probs.append(prob_arr)

    if rule == "zscore":
        z_scored_logits = []
        for log_arr in model_logits:
            z_arr = np.zeros_like(log_arr)
            curr = 0
            if hasattr(dataset, "slice_bounds") and dataset.slice_bounds:
                for _, s_start, s_end in dataset.slice_bounds:
                    n = s_end - s_start
                    q_log = log_arr[curr : curr + n]
                    m_val = float(np.mean(q_log))
                    s_val = float(np.std(q_log))
                    z_arr[curr : curr + n] = (q_log - m_val) / (s_val + 1e-6) if s_val > 1e-6 else 0.0
                    curr += n
            else:
                for _, group in dataset.queries:
                    n = len(group)
                    q_log = log_arr[curr : curr + n]
                    m_val = float(np.mean(q_log))
                    s_val = float(np.std(q_log))
                    z_arr[curr : curr + n] = (q_log - m_val) / (s_val + 1e-6) if s_val > 1e-6 else 0.0
                    curr += n
            z_scored_logits.append(z_arr)
        ens_logits = np.mean(z_scored_logits, axis=0)
    else:
        ens_logits = np.mean(model_logits, axis=0)

    ens_probs = np.mean(model_probs, axis=0)
    return ens_logits.astype(np.float32), ens_probs.astype(np.float32)


def choose_best_ensemble_rule(
    models: Optional[List[SpecMolSetRanker]] = None,
    dataset: Optional[RerankerDataset] = None,
    fused_df: Optional[pd.DataFrame] = None,
    truth_dict: Optional[Dict[str, str]] = None,
    device: Optional[torch.device] = None,
    batch_size: int = 16,
    oof_df: Optional[pd.DataFrame] = None,
    fold_models: Optional[List[SpecMolSetRanker]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """
    Selects best ensemble rule ('zscore' or 'logit') without data leakage.
    Uses out-of-fold predictions to evaluate calibration and metric performance,
    avoiding evaluating fold models on in-sample training splits.
    """
    eval_df = oof_df if oof_df is not None else fused_df
    t_dict = truth_dict or {}

    # Strict OOF evaluation if neural predictions exist in eval_df
    if eval_df is not None and "neural_logit" in eval_df.columns:
        m_logit = compute_reranker_metrics(eval_df, score_col="neural_logit", truth_dict=t_dict, prefix="oof_logit")
        mrr_logit = float(m_logit.get("oof_logit_mrr25", 0.0))

        # Query-level z-scored logit evaluation on OOF
        z_scores = np.zeros(len(eval_df), dtype=np.float32)
        curr = 0
        for _, group in eval_df.groupby("molecule_id", sort=False):
            n = len(group)
            q_log = eval_df["neural_logit"].iloc[curr : curr + n].values
            m_val = float(np.mean(q_log))
            s_val = float(np.std(q_log))
            z_scores[curr : curr + n] = (q_log - m_val) / (s_val + 1e-6) if s_val > 1e-6 else 0.0
            curr += n

        df_z = eval_df.copy()
        df_z["neural_zscore"] = z_scores
        m_z = compute_reranker_metrics(df_z, score_col="neural_zscore", truth_dict=t_dict, prefix="oof_zscore")
        mrr_zscore = float(m_z.get("oof_zscore_mrr25", 0.0))

        best_rule = "zscore" if mrr_zscore >= mrr_logit else "logit"
        if abs(mrr_zscore - mrr_logit) < 1e-4:
            best_rule = "zscore"

        comparison = {
            "mrr25_logit_rule": mrr_logit,
            "mrr25_zscore_rule": mrr_zscore,
            "chosen_rule": best_rule,
            "leakage_guard": "strictly_evaluated_on_oof",
        }
        return best_rule, comparison

    # Fallback for synthetic unit test mocking
    eff_models = models or fold_models or []
    if eff_models and dataset is not None and fused_df is not None:
        dev = device or torch.device("cpu")
        log_logits, log_probs = ensemble_predict(eff_models, dataset, device=dev, rule="logit", batch_size=batch_size)
        df_logit = add_neural_features(fused_df, log_logits, log_probs)
        metrics_logit = compute_reranker_metrics(df_logit, score_col="neural_logit", truth_dict=t_dict, prefix="logit_ens")

        z_logits, z_probs = ensemble_predict(eff_models, dataset, device=dev, rule="zscore", batch_size=batch_size)
        df_zscore = add_neural_features(fused_df, z_logits, z_probs)
        metrics_zscore = compute_reranker_metrics(df_zscore, score_col="neural_logit", truth_dict=t_dict, prefix="zscore_ens")

        mrr_logit = float(metrics_logit.get("logit_ens_mrr25", 0.0))
        mrr_zscore = float(metrics_zscore.get("zscore_ens_mrr25", 0.0))
        best_rule = "zscore" if mrr_zscore >= mrr_logit else "logit"
        return best_rule, {
            "mrr25_logit_rule": mrr_logit,
            "mrr25_zscore_rule": mrr_zscore,
            "chosen_rule": best_rule,
        }

    return "zscore", {"mrr25_logit_rule": 0.0, "mrr25_zscore_rule": 0.0, "chosen_rule": "zscore"}


def train_model_family_cv(
    model_family: str,
    create_model_fn: Any,
    create_loss_fn: Any,
    fused_df: pd.DataFrame,
    mol_pooled: Dict[str, np.ndarray],
    mol_peaks: Dict[str, np.ndarray],
    smi2idx: Dict[str, int],
    fp_matrix: np.ndarray,
    maccs_matrix: np.ndarray,
    truth_dict: Dict[str, str],
    cfg: Dict[str, Any],
    device: torch.device,
    save_dir: Path,
    cache_dir: Optional[Path] = None,
    n_splits: int = 5,
    seed: int = 42,
    cand_dropout: float = 0.10,
    val_rank_df: Optional[pd.DataFrame] = None,
    test_df: Optional[pd.DataFrame] = None,
    split_seed: int = 42,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], List[nn.Module], Dict[str, float]]:
    """
    Trains a 5-fold CV ensemble for a specific model family.
    Uses split_seed=42 for StratifiedKFold across all models so CV folds are shared identically.
    Saves fold checkpoints immediately to save_dir.
    Saves completed fold predictions to cache_dir for clean resume.
    Performs multi-GPU DataParallel inference and explicit GPU cleanup (model to CPU, gc.collect(),
    torch.cuda.empty_cache()) after each fold to prevent VRAM accumulation.
    Query-level Z-scores fold predictions before averaging across folds.
    Returns:
        oof_logits: [N_val_model]
        vr_logits: [N_val_rank] (average across folds)
        te_logits: [N_test] (average across folds)
        fold_models: List of loaded fold models (stored on CPU)
        metrics: OOF evaluation metrics
    """
    seed_all(seed)
    norm_truth = {str(mid): _normalize_truth_cik(val) for mid, val in (truth_dict or {}).items()}
    save_dir.mkdir(parents=True, exist_ok=True)
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)

    oof_cache = cache_dir / f"{model_family}_oof.npy" if cache_dir else None
    vr_cache = cache_dir / f"{model_family}_vr.npy" if cache_dir else None
    te_cache = cache_dir / f"{model_family}_te.npy" if cache_dir else None

    unique_mids = sorted(fused_df["molecule_id"].unique())
    hit_types = []
    median_masses = []
    mol_groups = {mid: g for mid, g in fused_df.groupby("molecule_id", sort=False)}
    for mid in unique_mids:
        g = mol_groups[mid]
        if "in_both" in g and (g["in_both"] > 0).any():
            ht = 3
        elif "in_fp" in g and (g["in_fp"] > 0).any():
            ht = 2
        elif "in_gen" in g and (g["in_gen"] > 0).any():
            ht = 1
        else:
            ht = 0
        hit_types.append(ht)
        mol_wt_median = float(g["desc_MolWt"].median()) if "desc_MolWt" in g else 100.0
        median_masses.append(mol_wt_median)

    del mol_groups
    gc.collect()

    q_bins = min(5, len(unique_mids))
    try:
        mb = pd.qcut(median_masses, q=q_bins, labels=False, duplicates="drop")
        mass_bins = pd.Series(mb).fillna(0).astype(int).values
    except Exception:
        mass_bins = np.zeros(len(unique_mids), dtype=int)
    strata = [hit_types[i] * 10 + int(mass_bins[i]) for i in range(len(unique_mids))]

    n_actual_splits = min(n_splits, len(unique_mids))
    from collections import Counter
    counts = Counter(strata)
    if min(counts.values()) < n_actual_splits:
        from sklearn.model_selection import KFold
        skf = KFold(n_splits=n_actual_splits, shuffle=True, random_state=split_seed)
    else:
        skf = StratifiedKFold(n_splits=n_actual_splits, shuffle=True, random_state=split_seed)

    mol_row_ranges = {}
    curr = 0
    for mid, group in fused_df.groupby("molecule_id", sort=False):
        n = len(group)
        mol_row_ranges[mid] = (curr, curr + n)
        curr += n

    # Assign fold assignments to fused_df BEFORE can_resume check
    fused_df_folds = np.zeros(len(fused_df), dtype=int)
    for fold_i, (_, val_mol_idx) in enumerate(skf.split(unique_mids, strata)):
        for vi in val_mol_idx:
            mid = unique_mids[vi]
            r_start, r_end = mol_row_ranges[mid]
            fused_df_folds[r_start:r_end] = fold_i
    fused_df["fold"] = fused_df_folds

    can_resume = (
        oof_cache and oof_cache.is_file() and
        (val_rank_df is None or (vr_cache and vr_cache.is_file())) and
        (test_df is None or (te_cache and te_cache.is_file()))
    )
    if can_resume:
        print(f"[{model_family}] Loading cached predictions from {cache_dir}...")
        oof_logits = np.load(oof_cache).astype(np.float32)
        vr_logits = np.load(vr_cache).astype(np.float32) if val_rank_df is not None else None
        te_logits = np.load(te_cache).astype(np.float32) if test_df is not None else None
        fold_models = []
        for fi in range(n_splits):
            ckpt = save_dir / f"{model_family}_fold{fi}.pt"
            if ckpt.is_file():
                m = create_model_fn().to("cpu")
                m.load_state_dict(torch.load(ckpt, map_location="cpu"))
                m.eval()
                fold_models.append(m)
        score_cols = ["molecule_id"]
        if "canon_ik14" in fused_df.columns:
            score_cols.append("canon_ik14")
        elif "smiles" in fused_df.columns:
            score_cols.append("smiles")
        temp_df = fused_df[score_cols].copy()
        temp_df["neural_logit"] = oof_logits
        metrics = compute_reranker_metrics(temp_df, score_col="neural_logit", truth_dict=norm_truth, prefix=model_family)
        del temp_df
        gc.collect()
        return oof_logits, vr_logits, te_logits, fold_models, metrics

    oof_logits = np.zeros(len(fused_df), dtype=np.float32)
    vr_accum = np.zeros(len(val_rank_df), dtype=np.float32) if val_rank_df is not None else None
    te_accum = np.zeros(len(test_df), dtype=np.float32) if test_df is not None else None
    fold_models: List[nn.Module] = []

    epochs = cfg.get("epochs", 30)
    batch_size = cfg.get("batch_size", 16)
    eval_batch_size = max(batch_size * 2, 64)
    lr = cfg.get("lr", 1e-3)
    wd = cfg.get("weight_decay", 1e-2)
    patience = cfg.get("patience", 7)
    is_multi_gpu = (device.type == "cuda" and torch.cuda.device_count() > 1)

    for fold_idx, (train_mol_idx, val_mol_idx) in enumerate(skf.split(unique_mids, strata)):
        train_mids = set(unique_mids[i] for i in train_mol_idx)
        val_mids = set(unique_mids[i] for i in val_mol_idx)

        train_sub = fused_df[fused_df["molecule_id"].isin(train_mids)].copy()
        val_sub = fused_df[fused_df["molecule_id"].isin(val_mids)].copy()

        fold_scaler = TabularScaler()
        fold_scaler.fit(train_sub)
        scaler_dict_str = json.dumps(fold_scaler.to_dict(), indent=2)
        (save_dir / f"{model_family}_scaler_fold{fold_idx}.json").write_text(scaler_dict_str)
        (save_dir / f"scaler_fold{fold_idx}.json").write_text(scaler_dict_str)

        train_ds = RerankerDataset(
            train_sub, mol_pooled, mol_peaks, smi2idx, fp_matrix, maccs_matrix, fold_scaler,
            max_cands=cfg.get("max_cands", 128)
        )
        val_ds = RerankerDataset(
            val_sub, mol_pooled, mol_peaks, smi2idx, fp_matrix, maccs_matrix, fold_scaler,
            max_cands=cfg.get("max_cands", 128)
        )

        train_loader = torch.utils.data.DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_reranker_batch,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )

        ckpt_path = save_dir / f"{model_family}_fold{fold_idx}.pt"
        if ckpt_path.is_file():
            print(f"[{model_family}] Loading fold {fold_idx} from {ckpt_path}...")
            best_state = torch.load(ckpt_path, map_location=device)
            eval_model = create_model_fn().to(device)
            eval_model.load_state_dict(best_state)
            eval_model.scaler = fold_scaler
            eval_dp = torch.nn.DataParallel(eval_model) if is_multi_gpu else eval_model
            val_log, _ = predict_reranker(eval_dp, val_ds, batch_size=eval_batch_size, device=device)
        else:
            base_model = create_model_fn().to(device)
            model = torch.nn.DataParallel(base_model) if is_multi_gpu else base_model

            ema = EMAModel(model, decay=0.995)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            total_steps = max(epochs * len(train_loader), 1)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer, max_lr=lr, total_steps=total_steps, pct_start=0.1
            )
            criterion = create_loss_fn()
            amp_scaler = torch.cuda.amp.GradScaler() if (device.type == "cuda" and cfg.get("fp16", True)) else None

            best_mrr = -1.0
            best_state = None
            best_val_log = None
            no_improve_epochs = 0

            eval_cols = ["molecule_id"]
            if "canon_ik14" in val_sub.columns:
                eval_cols.append("canon_ik14")
            elif "smiles" in val_sub.columns:
                eval_cols.append("smiles")
            val_eval_df = val_sub[eval_cols].copy()

            for ep in range(epochs):
                train_one_epoch(
                    model, train_loader, optimizer, scheduler, criterion, ema, amp_scaler, device,
                    cand_dropout=cand_dropout
                )
                ema.apply_shadow(model)
                val_log, val_prb = predict_reranker(model, val_ds, batch_size=eval_batch_size, device=device)
                ema.restore(model)

                val_eval_df["neural_logit"] = val_log
                v_metrics = compute_reranker_metrics(val_eval_df, score_col="neural_logit", truth_dict=norm_truth)
                cur_mrr = v_metrics["mrr25"]

                if cur_mrr >= best_mrr + 1e-4:
                    best_mrr = cur_mrr
                    best_state = {k: v.detach().cpu().clone() for k, v in ema.shadow.items()}
                    best_val_log = val_log
                    no_improve_epochs = 0
                else:
                    no_improve_epochs += 1
                    if no_improve_epochs >= patience and ep >= 10:
                        break

            del val_eval_df

            if best_state is None:
                best_state = {k: v.detach().cpu().clone() for k, v in ema.shadow.items()}
                best_val_log = val_log

            eval_model = create_model_fn().to(device)
            eval_model.load_state_dict(best_state)
            eval_model.scaler = fold_scaler
            torch.save(best_state, ckpt_path)
            val_log = best_val_log
            eval_dp = torch.nn.DataParallel(eval_model) if is_multi_gpu else eval_model

            del model, ema, optimizer, scheduler
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        curr_val = 0
        for mid, group in val_sub.groupby("molecule_id", sort=False):
            n = len(group)
            r_start, r_end = mol_row_ranges[mid]
            oof_logits[r_start:r_end] = val_log[curr_val : curr_val + n]
            curr_val += n

        # Free fold train/val datasets, loaders, and dataframes immediately before vr_ds/te_ds
        del train_ds, val_ds, train_loader, train_sub, val_sub
        gc.collect()

        if val_rank_df is not None:
            vr_ds = RerankerDataset(
                val_rank_df, mol_pooled, mol_peaks, smi2idx, fp_matrix, maccs_matrix, fold_scaler,
                max_cands=cfg.get("max_cands", 128)
            )
            f_vr_log, _ = predict_reranker(eval_dp, vr_ds, batch_size=eval_batch_size, device=device)
            z_vr_log = _query_zscore_array(f_vr_log, val_rank_df)
            vr_accum += z_vr_log / n_actual_splits
            del vr_ds
            gc.collect()

        if test_df is not None:
            te_ds = RerankerDataset(
                test_df, mol_pooled, mol_peaks, smi2idx, fp_matrix, maccs_matrix, fold_scaler,
                max_cands=cfg.get("max_cands", 128)
            )
            f_te_log, _ = predict_reranker(eval_dp, te_ds, batch_size=eval_batch_size, device=device)
            z_te_log = _query_zscore_array(f_te_log, test_df)
            te_accum += z_te_log / n_actual_splits
            del te_ds
            gc.collect()

        if is_multi_gpu:
            del eval_dp

        eval_model = eval_model.cpu()
        fold_models.append(eval_model)

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if cache_dir:
        np.save(cache_dir / f"{model_family}_oof.npy", oof_logits)
        if vr_accum is not None:
            np.save(cache_dir / f"{model_family}_vr.npy", vr_accum)
        if te_accum is not None:
            np.save(cache_dir / f"{model_family}_te.npy", te_accum)

    score_cols = ["molecule_id"]
    if "canon_ik14" in fused_df.columns:
        score_cols.append("canon_ik14")
    elif "smiles" in fused_df.columns:
        score_cols.append("smiles")
    temp_df = fused_df[score_cols].copy()
    temp_df["neural_logit"] = oof_logits
    metrics = compute_reranker_metrics(temp_df, score_col="neural_logit", truth_dict=norm_truth, prefix=model_family)
    del temp_df
    gc.collect()
    return oof_logits, vr_accum, te_accum, fold_models, metrics


def fit_5fold_cv(
    fused_df: pd.DataFrame,
    mol_pooled: Dict[str, np.ndarray],
    mol_peaks: Dict[str, np.ndarray],
    smi2idx: Dict[str, int],
    fp_matrix: np.ndarray,
    maccs_matrix: np.ndarray,
    truth_dict: Dict[str, str],
    cfg: Dict[str, Any],
    device: torch.device,
    save_dir: Path,
    n_splits: int = 5,
) -> Tuple[pd.DataFrame, List[SpecMolSetRanker], TabularScaler, Dict[str, Any]]:
    """Backward-compatible 5-fold CV runner for SpecMolSetRanker."""
    global_scaler = TabularScaler()
    global_scaler.fit(fused_df)
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "scaler_stats.json").write_text(json.dumps(global_scaler.to_dict(), indent=2))

    def create_model():
        return SpecMolSetRanker(
            tab_dim=NUM_TABULAR_FEATURES, d_model=320, nhead=8, d_ffn=1280, dropout=cfg.get("dropout", 0.1)
        )

    def create_loss():
        return MRRAlignedLoss(margin=0.5, pair_weight=0.3, top_hard_neg=10)

    oof_logits, _, _, fold_models, _ = train_model_family_cv(
        model_family="specmol_setranker",
        create_model_fn=create_model,
        create_loss_fn=create_loss,
        fused_df=fused_df,
        mol_pooled=mol_pooled,
        mol_peaks=mol_peaks,
        smi2idx=smi2idx,
        fp_matrix=fp_matrix,
        maccs_matrix=maccs_matrix,
        truth_dict=truth_dict,
        cfg=cfg,
        device=device,
        save_dir=save_dir,
        cache_dir=Path(cfg.get("cache", save_dir)),
        n_splits=n_splits,
        seed=cfg.get("seed", 42),
        cand_dropout=cfg.get("cand_dropout", 0.10),
    )

    oof_probs = np.zeros_like(oof_logits)
    oof_df = add_neural_features(fused_df, oof_logits, oof_probs)
    oof_metrics = compute_reranker_metrics(oof_df, score_col="neural_logit", truth_dict=truth_dict, prefix="stage09a")
    return oof_df, fold_models, global_scaler, oof_metrics


def add_query_zscore(df: pd.DataFrame, score_cols: List[str]) -> pd.DataFrame:
    """Computes query-level Z-scores for specified columns."""
    out = df.copy()
    for col in score_cols:
        z_col = f"z_{col}"
        z_arr = np.zeros(len(out), dtype=np.float32)
        curr = 0
        for _, group in out.groupby("molecule_id", sort=False):
            n = len(group)
            vals = group[col].values.astype(np.float32)
            m = float(np.mean(vals))
            s = float(np.std(vals))
            z_arr[curr : curr + n] = (vals - m) / (s + 1e-6) if s > 1e-6 else 0.0
            curr += n
        out[z_col] = z_arr
    return out


def optimize_nested_ensemble_weights(
    fused_df: pd.DataFrame,
    model_score_cols: List[str],
    truth_dict: Dict[str, str],
    fold_col: str = "fold",
    n_dirichlet: int = 300,
) -> Tuple[np.ndarray, Dict[str, Any], np.ndarray]:
    """
    Nested out-of-fold ensemble weight optimization strictly inside val_model.
    Fits weights on 4 folds, predicts on the held-out fold to yield 100% leak-free OOF.
    Averages fold weights for val_rank and test.
    Vectorized: pre-extracts (score_mat, is_true, fold_id) per query for rapid evaluation.
    """
    unique_folds = sorted(fused_df[fold_col].unique())
    n_models = len(model_score_cols)
    oof_ens_scores = np.zeros(len(fused_df), dtype=np.float32)
    fold_weights = []

    # 1. Pre-extract per-query data structures
    query_data: List[Tuple[np.ndarray, np.ndarray, int]] = []
    mol_row_ranges = []
    curr = 0
    for mid, group in fused_df.groupby("molecule_id", sort=False):
        n = len(group)
        mol_row_ranges.append((curr, curr + n))
        curr += n

        true_cik = _normalize_truth_cik(truth_dict.get(mid, "")) if truth_dict else ""
        if not true_cik and "is_positive" in group:
            is_true = (group["is_positive"].values > 0)
        elif true_cik:
            is_true = (group["canon_ik14"].values == true_cik)
        else:
            is_true = np.zeros(n, dtype=bool)

        s_mat = group[model_score_cols].values.astype(np.float32)
        f_id = int(group[fold_col].iloc[0]) if fold_col in group else 0
        query_data.append((s_mat, is_true, f_id))

    def evaluate_queries_mrr(w: np.ndarray, q_subset: List[Tuple[np.ndarray, np.ndarray, int]]) -> float:
        if not q_subset:
            return 0.0
        rrs = []
        for s_mat, is_true, _ in q_subset:
            if not is_true.any():
                rrs.append(0.0)
                continue
            scores = s_mat @ w
            top_k = min(25, len(scores))
            top_idx = np.argsort(-scores)[:top_k]
            hits = is_true[top_idx]
            if hits.any():
                rrs.append(1.0 / (int(np.argmax(hits)) + 1))
            else:
                rrs.append(0.0)
        return float(np.mean(rrs)) if rrs else 0.0

    for heldout_fold in unique_folds:
        tr_queries = [q for q in query_data if q[2] != heldout_fold]
        va_queries_with_idx = [(q, mol_row_ranges[i]) for i, q in enumerate(query_data) if q[2] == heldout_fold]

        w0 = np.ones(n_models, dtype=np.float32) / n_models
        best_w = w0
        best_mrr = evaluate_queries_mrr(w0, tr_queries)

        rng = np.random.RandomState(42 + int(heldout_fold))
        candidates = [w0] + list(np.eye(n_models, dtype=np.float32))
        for _ in range(n_dirichlet):
            cand = rng.dirichlet(np.ones(n_models)).astype(np.float32)
            candidates.append(cand)

        for c_w in candidates:
            cur_mrr = evaluate_queries_mrr(c_w, tr_queries)
            if cur_mrr > best_mrr:
                best_mrr = cur_mrr
                best_w = c_w

        fold_weights.append(best_w)

        # Predict on held-out fold
        for q, (r_start, r_end) in va_queries_with_idx:
            oof_ens_scores[r_start:r_end] = (q[0] @ best_w).astype(np.float32)

    avg_weights = np.mean(fold_weights, axis=0)
    avg_weights = avg_weights / avg_weights.sum()

    stats = {
        "model_cols": model_score_cols,
        "fold_weights": [w.tolist() for w in fold_weights],
        "avg_weights": avg_weights.tolist(),
        "weight_dict": {col: float(avg_weights[i]) for i, col in enumerate(model_score_cols)},
    }
    return oof_ens_scores, stats, avg_weights


def apply_ensemble_weights(
    df: pd.DataFrame,
    model_score_cols: List[str],
    weights: np.ndarray,
) -> np.ndarray:
    w = np.array(weights, dtype=np.float32)
    w = w / w.sum()
    score_mat = df[model_score_cols].values
    return (score_mat @ w).astype(np.float32)

# ─────────────────────────────────────────────────────────────────────────────
# 12. Inference & Ensemble Predictor
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict_reranker(
    model: nn.Module,
    dataset: RerankerDataset,
    batch_size: int = 16,
    device: torch.device = torch.device("cpu"),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (logits_flat, probs_flat) corresponding exactly to the row order of dataset.fused_df.
    """
    model.eval()
    model.to(device)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_reranker_batch,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        persistent_workers=False,
    )

    all_logits = []
    all_probs = []

    base_model = model.module if isinstance(model, nn.DataParallel) else model

    for batch in loader:
        q_peaks = batch["q_peaks"].to(device)
        q_pool = batch["q_pool"].to(device)
        cand_fp = batch["cand_fp"].to(device).float()
        cand_maccs = batch["cand_maccs"].to(device).float()
        cand_tab = batch["cand_tab"].to(device)
        cand_pad_mask = batch["cand_pad_mask"].to(device)
        peak_pad_mask = batch["peak_pad_mask"].to(device)

        b_len = len(batch["molecule_ids"])
        runner = base_model if (device.type == "cuda" and b_len < torch.cuda.device_count()) else model

        use_amp = (device.type == "cuda")
        with torch.autocast("cuda", dtype=torch.float16) if use_amp else torch.no_grad():
            logits = runner(q_peaks, q_pool, cand_fp, cand_maccs, cand_tab, cand_pad_mask, peak_pad_mask)
            probs = F.softmax(logits, dim=-1)

        log_np = logits.cpu().numpy()
        prob_np = probs.cpu().numpy()
        pad_np = cand_pad_mask.cpu().numpy()

        for b in range(len(batch["molecule_ids"])):
            v_len = int((~pad_np[b]).sum())
            all_logits.extend(log_np[b, :v_len])
            all_probs.extend(prob_np[b, :v_len])

    return np.array(all_logits, dtype=np.float32), np.array(all_probs, dtype=np.float32)

# ─────────────────────────────────────────────────────────────────────────────
# 13. Comprehensive Metrics & Bootstrap
# ─────────────────────────────────────────────────────────────────────────────

def compute_reranker_metrics(
    df: pd.DataFrame,
    score_col: str,
    truth_dict: Dict[str, str],
    prefix: str = "",
) -> Dict[str, float]:
    """
    Computes MRR@25, Top-1, Top-5, Top-25 on a candidate dataframe.
    """
    mrrs, top1s, top5s, top25s = [], [], [], []

    # Pre-normalize truth_dict once per call strictly for IDs in df
    clean_truth: Dict[str, str] = {}
    if truth_dict and "molecule_id" in df.columns:
        for mid in df["molecule_id"].unique():
            mid_str = str(mid)
            t_val = truth_dict.get(mid_str)
            if t_val is None and mid in truth_dict:
                t_val = truth_dict[mid]
            if t_val is None:
                continue
            if isinstance(t_val, str) and len(t_val) == 14 and t_val.isalpha() and t_val.isupper():
                clean_truth[mid_str] = t_val
            else:
                c = _normalize_truth_cik(t_val)
                if c:
                    clean_truth[mid_str] = c

    for mid, group in df.groupby("molecule_id", sort=False):
        mid_str = str(mid)
        if mid_str not in clean_truth:
            continue
        true_cik = clean_truth[mid_str]

        sorted_group = group.sort_values(score_col, ascending=False)
        seen_ciks = set()
        dedup_ciks = []
        ciks_iterable = (
            sorted_group["canon_ik14"]
            if "canon_ik14" in sorted_group.columns
            else [_get_canon_ik14(s) for s in sorted_group["smiles"]]
        )
        for cik in ciks_iterable:
            if cik and cik not in seen_ciks:
                seen_ciks.add(cik)
                dedup_ciks.append(cik)
            if len(dedup_ciks) >= 25:
                break

        rr = 0.0
        t1, t5, t25 = 0.0, 0.0, 0.0
        for r_idx, cik in enumerate(dedup_ciks):
            if cik == true_cik:
                rr = 1.0 / (r_idx + 1)
                if r_idx == 0:
                    t1 = 1.0
                if r_idx < 5:
                    t5 = 1.0
                if r_idx < 25:
                    t25 = 1.0
                break

        mrrs.append(rr)
        top1s.append(t1)
        top5s.append(t5)
        top25s.append(t25)

    p = f"{prefix}_" if prefix else ""
    return {
        f"{p}mrr25": float(np.mean(mrrs)) if mrrs else 0.0,
        f"{p}top1": float(np.mean(top1s)) if top1s else 0.0,
        f"{p}top5": float(np.mean(top5s)) if top5s else 0.0,
        f"{p}top25": float(np.mean(top25s)) if top25s else 0.0,
        f"{p}n_eval": len(mrrs),
    }


def bootstrap_mrr_ci(
    df: pd.DataFrame,
    score_col: str,
    truth_dict: Dict[str, str],
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Computes paired 95% bootstrap confidence interval for MRR@25 using fast vectorized sampling."""
    scores_per_query = []

    clean_truth: Dict[str, str] = {}
    if truth_dict and "molecule_id" in df.columns:
        for mid in df["molecule_id"].unique():
            mid_str = str(mid)
            t_val = truth_dict.get(mid_str)
            if t_val is None and mid in truth_dict:
                t_val = truth_dict[mid]
            if t_val is None:
                continue
            if isinstance(t_val, str) and len(t_val) == 14 and t_val.isalpha() and t_val.isupper():
                clean_truth[mid_str] = t_val
            else:
                c = _normalize_truth_cik(t_val)
                if c:
                    clean_truth[mid_str] = c

    for mid, group in df.groupby("molecule_id", sort=False):
        mid_str = str(mid)
        if mid_str not in clean_truth:
            continue
        true_cik = clean_truth[mid_str]

        sorted_group = group.sort_values(score_col, ascending=False)
        seen = set()
        ciks = []
        ciks_iterable = (
            sorted_group["canon_ik14"]
            if "canon_ik14" in sorted_group.columns
            else [_get_canon_ik14(s) for s in sorted_group["smiles"]]
        )
        for cik in ciks_iterable:
            if cik and cik not in seen:
                seen.add(cik)
                ciks.append(cik)
            if len(ciks) >= 25:
                break
        rr = 0.0
        for i, c in enumerate(ciks):
            if c == true_cik:
                rr = 1.0 / (i + 1)
                break
        scores_per_query.append(rr)

    arr = np.array(scores_per_query, dtype=np.float32)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0

    rng = np.random.RandomState(seed)
    boot_indices = rng.randint(0, n, size=(n_boot, n))
    boot_means = arr[boot_indices].mean(axis=1)
    return float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def compute_win_loss_tie(
    df: pd.DataFrame,
    score_col_a: str,
    score_col_b: str,
    truth_dict: Dict[str, str],
) -> Dict[str, int]:
    wins, losses, ties = 0, 0, 0
    r1_wins, r1_losses, r1_ties = 0, 0, 0

    clean_truth: Dict[str, str] = {}
    if truth_dict and "molecule_id" in df.columns:
        for mid in df["molecule_id"].unique():
            mid_str = str(mid)
            t_val = truth_dict.get(mid_str)
            if t_val is None and mid in truth_dict:
                t_val = truth_dict[mid]
            if t_val is None:
                continue
            if isinstance(t_val, str) and len(t_val) == 14 and t_val.isalpha() and t_val.isupper():
                clean_truth[mid_str] = t_val
            else:
                c = _normalize_truth_cik(t_val)
                if c:
                    clean_truth[mid_str] = c

    for mid, group in df.groupby("molecule_id", sort=False):
        mid_str = str(mid)
        if mid_str not in clean_truth:
            continue
        true_cik = clean_truth[mid_str]

        def get_rank(col):
            sorted_g = group.sort_values(col, ascending=False)
            seen = set()
            ciks = []
            ciks_iterable = (
                sorted_g["canon_ik14"]
                if "canon_ik14" in sorted_g.columns
                else [_get_canon_ik14(s) for s in sorted_g["smiles"]]
            )
            for c in ciks_iterable:
                if c and c not in seen:
                    seen.add(c)
                    ciks.append(c)
                if len(ciks) >= 25:
                    break
            for i, c in enumerate(ciks):
                if c == true_cik:
                    return i + 1
            return 999

        r_a = get_rank(score_col_a)
        r_b = get_rank(score_col_b)

        if r_a < r_b:
            wins += 1
        elif r_a > r_b:
            losses += 1
        else:
            ties += 1

        if r_a == 1 and r_b != 1:
            r1_wins += 1
        elif r_a != 1 and r_b == 1:
            r1_losses += 1
        else:
            r1_ties += 1

    return {
        "win": wins, "loss": losses, "tie": ties,
        "rank1_win": r1_wins, "rank1_loss": r1_losses, "rank1_tie": r1_ties,
    }

# ─────────────────────────────────────────────────────────────────────────────
# 14. Submission Generation & Output Contract
# ─────────────────────────────────────────────────────────────────────────────

def build_submission(
    df: pd.DataFrame,
    score_col: str,
    test_ids: List[str],
) -> pd.DataFrame:
    """
    Format submission DataFrame: molecule_id,smiles (up to 25 deduplicated guesses joined by ;)
    Ensures 100% test ID coverage and validates RDKit parseability.
    """
    sub_rows = []
    cands_by_mol = {mid: g for mid, g in df.groupby("molecule_id", sort=False)}

    for mid in sorted(test_ids):
        if mid in cands_by_mol:
            group = cands_by_mol[mid].sort_values(score_col, ascending=False)
            seen_ciks = set()
            guesses = []
            for smi, cik in zip(group["smiles"], group["canon_ik14"]):
                smi_clean = str(smi).strip()
                if not smi_clean:
                    continue
                c_key = str(cik).strip() if cik else _get_canon_ik14(smi_clean)
                if c_key and c_key not in seen_ciks:
                    # Validate that RDKit can parse SMILES
                    if Chem.MolFromSmiles(smi_clean) is not None:
                        seen_ciks.add(c_key)
                        guesses.append(smi_clean)
                if len(guesses) >= 25:
                    break
            smi_str = ";".join(guesses) if guesses else "C"
        else:
            smi_str = "C"

        sub_rows.append({"molecule_id": mid, "smiles": smi_str})

    return pd.DataFrame(sub_rows)
