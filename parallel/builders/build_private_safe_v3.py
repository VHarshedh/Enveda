"""Deterministically build parallel/casmi26_private_safe_v3.ipynb from the immutable 0.531 anchor.

Preserves the exact 0.531 Rank-1 Spine (V1+V80 Stage 2, Parallax, pxm_merge, e160 vanilla_fc,
NPF, STRAT, capped C2 arm='a' cap=15), and adds 5 private-LB-safe upgrades via private_safe_v3:
1. Calibrated Spec2FP scorer (pw_shift, 3x peak-budget TTA [96,128,192], SNR logit pooling,
   all structural heads including scaled heteroatom loss & presence L1, z_s2fp_nb_within_formula).
2. Subprocess-isolated Stage 07 Spec2Smiles scorer & de novo generator (deterministic 5x TTA
   via rootedAtAtom + RenumberAtoms, zero-cost encoder FP NB-LL, KV-cached beam=12 on lib < 0.70).
3. Multi-replicate DreaMS pooling across all replicate spectra per molecule (mean + max, max >= 0.70).
4. Late-stage awareness in rerank_post_c2_keep1: Rank 2-4 protection for strong ICEBERG/GLACIER/V10
   candidates + formula-gated SuperPool/denovo outsider rescue into Ranks 2-10 on unanimous consensus.
5. Optional unanimous confirmatory arm='b' Rank-1 swap gate (ENABLE_CONFIRMATORY_ARM_B = False default).

Uses /kaggle/input/** module staging for Cell 3 (keeping notebook source < 1 MB Kaggle limit),
never modifies donor notebooks, and validates every cell via ast.parse + nbformat.validate.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import lzma
import re
import zlib
from pathlib import Path
from typing import Any, Dict, Tuple

import nbformat


ROOT_DIR = Path(__file__).resolve().parents[2]
DONOR_NB = ROOT_DIR / "notebooks" / "casmi26-0531-anchor.ipynb"
GUARDED_NB = ROOT_DIR / "notebooks" / "casmi26-0514-guarded.ipynb"
PSV3_SRC_PATH = ROOT_DIR / "parallel" / "src" / "private_safe_v3.py"
OUT_NB = ROOT_DIR / "parallel" / "casmi26_private_safe_v3.ipynb"
KAGGLE_MAX_SRC_BYTES = 1_048_576

_LZMA_RE = re.compile(
    r"(?P<prefix>.*?_v66ag_body\s*=\s*_v66ag_lz\.decompress\(_v66ag_b64\.b85decode\(')"
    r"(?P<b85>[^']+)"
    r"(?P<mid>'\)\)\nassert _v66ag_hash\.sha256\(_v66ag_body\)\.hexdigest\(\)\s*==\s*')"
    r"(?P<sha>[0-9a-f]{64})"
    r"(?P<suffix>'\nexec\(compile\(_v66ag_body,\s*'[^']+',\s*'exec'\),\s*globals\(\)\)\s*)$",
    re.DOTALL,
)

_ZLIB_RE = re.compile(
    r"(?P<prefix>.*?_E160_CELL35_Z\s*=\s*')"
    r"(?P<b64>[^']+)"
    r"(?P<suffix>'\nexec\(compile\(_e160_z\.decompress\(_e160_b64\.b64decode\(_E160_CELL35_Z\)\)\.decode\('utf-8'\),\s*'[^']+',\s*'exec'\),\s*globals\(\)\)\s*)$",
    re.DOTALL,
)


def patch_unique(text: str, anchor: str, replacement: str, label: str) -> str:
    """Replace an exact literal anchor that must appear once and only once."""
    cnt = text.count(anchor)
    if cnt != 1:
        raise AssertionError(
            f"[{label}] Anchor uniqueness check failed (count={cnt}) for:\n{anchor[:240]}"
        )
    return text.replace(anchor, replacement, 1)


def decode_cell_source(src: str) -> Tuple[str, str, Dict[str, Any]]:
    """Decode plain, lzma+b85, or zlib+b64 cell source into Python text."""
    m_lz = _LZMA_RE.match(src)
    if m_lz:
        raw_bytes = lzma.decompress(base64.b85decode(m_lz.group("b85")))
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        assert actual_sha == m_lz.group("sha"), "Donor lzma SHA mismatch"
        return "lzma_b85", raw_bytes.decode("utf-8"), {"match": m_lz}

    m_zl = _ZLIB_RE.match(src)
    if m_zl:
        raw_bytes = zlib.decompress(base64.b64decode(m_zl.group("b64")))
        return "zlib_b64", raw_bytes.decode("utf-8"), {"match": m_zl}

    return "plain", src, {}


def encode_cell_source(kind: str, decoded: str, meta: Dict[str, Any]) -> str:
    """Re-encode modified Python text into its container format and verify round-trip + AST."""
    ast.parse(decoded)
    if kind == "plain":
        return decoded
    raw_bytes = decoded.encode("utf-8")
    m = meta["match"]
    if kind == "lzma_b85":
        b85 = base64.b85encode(lzma.compress(raw_bytes, preset=6)).decode("ascii")
        sha = hashlib.sha256(raw_bytes).hexdigest()
        packed = f"{m.group('prefix')}{b85}{m.group('mid')}{sha}{m.group('suffix')}"
        ast.parse(packed)
        rt_kind, rt_body, _ = decode_cell_source(packed)
        assert rt_kind == "lzma_b85" and rt_body == decoded
        return packed
    if kind == "zlib_b64":
        b64 = base64.b64encode(zlib.compress(raw_bytes, level=9)).decode("ascii")
        packed = f"{m.group('prefix')}{b64}{m.group('suffix')}"
        ast.parse(packed)
        rt_kind, rt_body, _ = decode_cell_source(packed)
        assert rt_kind == "zlib_b64" and rt_body == decoded
        return packed
    raise ValueError(f"Unknown cell container kind: {kind}")


def find_cell_by_signature(nb: nbformat.NotebookNode, signature: str, label: str) -> Tuple[int, str, str, Dict[str, Any]]:
    """Locate the unique notebook cell matching `signature` in plain or decoded form."""
    matches = []
    for idx, cell in enumerate(nb.cells):
        src = cell["source"]
        kind, body, meta = decode_cell_source(src) if cell["cell_type"] == "code" else ("markdown", src, {})
        if signature in body:
            matches.append((idx, kind, body, meta))
    assert len(matches) == 1, f"[{label}] Expected 1 cell matching signature {signature!r}, got {len(matches)}"
    return matches[0]


def _patch_banner(nb: nbformat.NotebookNode) -> None:
    idx, _, _, _ = find_cell_by_signature(nb, "Public LB **0.531**", "Cell0 Banner")
    assert idx == 0
    nb.cells[idx]["source"] = (
        "# CASMI26 · Private-Safe v3 (0.531 Rank-1 Spine + Spec2Smiles/Spec2FP-Calibrated `KEEP1` Meta-Reranker)\n\n"
        "Built cleanly from the 0.531 anchor (`private_safe_v3.py`, notebook source `< 1 MB`):\n\n"
        "1. **Exact 0.531 Rank-1 Spine Preserved (`V1_WEIGHT=0.50`, `OVERWRITE_NEURAL_SCORE=False`, `E160_W_SPEC_FC=0.0`, `C2_CAP=15`, `ENABLE_CONFIRMATORY_ARM_B=False`)**.\n"
        "2. **Calibrated Spec2FP Worker (`spec2fp_model.pt`)**: `TOP_K_PEAKS` from config, `pw_shift` prior correction, 3x peak-budget TTA `[96,128,192]` with `sqrt(valid_peaks)` logit pooling, NB-LL, `s2fp_elem_scaled_loss`, `s2fp_elem_pres_l1`, and within-formula z-scores.\n"
        "3. **Subprocess-Isolated Stage 07 Spec2Smiles (`spec2smiles_model.pt`)**: deterministic 5x Multi-SMILES TTA (`s2s_tta_lse_lp06`), zero-cost encoder FP NB-LL, and KV-cached `decode_beam` (`beam=12`) on starved/novel molecules (`library_max < 0.70`, `<= 10 ppm`) injected as `s2s_denovo`.\n"
        "4. **Multi-Replicate DreaMS Pooling**: embeds up to 16 replicates per molecule (`0.5*max + 0.5*mean`, gated at `max >= 0.70`).\n"
        "5. **Late-Stage Awareness (`rerank_post_c2_keep1`)**: protects strong ICEBERG/GLACIER/V10 Ranks 2–4 against blind GBDT demotion and rescues formula-gated `SuperPool`/`s2s_denovo` outsiders into Ranks 2–10 on unanimous orthogonal consensus.\n\n"
        "**Kaggle settings**: GPU `T4 x2` · Internet `OFF` · Runtime `<= 8.5h`. Attach `private_safe_v3.py` (and optionally `spec2smiles_model.pt`, `spec2fp_model.pt`, `hengck23-dreams-enveda-casmi26`).\n"
    )


def _patch_config_and_stage_module(nb: nbformat.NotebookNode) -> None:
    idx, kind, body, meta = find_cell_by_signature(nb, "V28_PARITY_ROLLBACK = False", "Cell2 Config")
    assert kind == "plain"
    anchor = "    ENABLE_E180X = False"
    extra_cfg = """    ENABLE_E180X = False

# ── Private-Safe v3 Knobs (0.531 Rank-1 Spine + Spec2Smiles/Spec2FP-Calibrated KEEP1 Reranker) ──
V1_WEIGHT = 0.50                  # Restored 0.50*z(v1) + 0.50*z(v80) for Stage 2->3->Parallax parity
W_V80 = 0.35                      # v80 weight in confirmatory v80+FPNet5 score
W_FPNET5 = 0.65                   # 5-fold fold-safe FPNet weight
OVERWRITE_NEURAL_SCORE = False    # Keep Stage 2 neural_score untouched; expose fpnet5 as sidecar
ENABLE_FPNET5 = True              # Subprocess-isolated 5-fold FPNet (fpnet_fold0..4.pt)
ENABLE_SUPERPOOL_OUTSIDERS = True # Bounded SuperPool expansion for starved/tail rescue
SUPERPOOL_TOPK = 25
SUPERPOOL_PRERANK_K = 64
SUPERPOOL_THIN_POOL_THRESHOLD = 30
OUTSIDERS_PER_MOLECULE = 35
ENABLE_POOL_UNITS = True          # Sugar/acyl neutral-loss matching via pool_units.parquet (in post-C2 ranker)
ENABLE_NPF = True                 # Keep 0.531 Ranks 2-25 biosynthetic pathway prior
NPF_LAM = 0.35
E160_W_SPEC_FC = 0.0              # Exact 0.531 vanilla formula_consensus (never demotes Rank 1)
E160_LOCK_R1 = True               # Defensive lock if E160_W_SPEC_FC is raised
STRAT_PRESERVE_RANKS_2_25 = True  # Preserve AN2 + 6P ranks 2-25 on weak molecules while keeping R1
C2_ARMS = ('a',)                  # Match 0.531 anchor arm ('a',)
C2_CAP = 15                       # Restore 0.531 top-15 consensus margin cap
C2_MIN_AGREED_A = 0.0             # Match 0.531 arm 'a' (all 4 agree, top-15 sorted by agreed)
C2_MIN_FUSED_B = 0.40
C2_MIN_V80FP_MARGIN_A = -0.05     # Soft veto only when v80+FPNet5 actively disagrees with swap
C2_MIN_V80FP_MARGIN_B = 0.15

# Post-C2 strictly KEEP1 Ranks 2-25 Meta-Reranker + v3 Late-Stage Awareness
ENABLE_META_RANK2_25 = True
META_POS_ALPHA = 0.55
META_GBDT_W = 0.85
META_SPEC2FP_W = 0.25
META_S2FP_NB_W = 0.25
META_S2S_W = 0.25
META_DREAMS_W = 0.20
META_ISOMER_PEN_W = 0.05
META_TAIL_RESCUE_SLOTS = 2
META_TAIL_MIN_Z_GBDT = 0.75
ENABLE_OPT_SPEC2FP = True         # Auto-discovered Stage 05b Spec2FP (gracefully skipped if absent)
ENABLE_OPT_SPEC2SMILES = True     # Auto-discovered Stage 07 Spec2Smiles (gracefully skipped if absent)
ENABLE_OPT_DREAMS = True          # Auto-discovered DreaMS cos >= 0.70 gated kNN (skipped if absent)
SPEC2SMILES_BEAM_SIZE = 12        # KV-cached beam search size on library_max < 0.70 queries
GUARD_RANKS_2_4 = True            # Protect strong ICEBERG/GLACIER/V10 Ranks 2-4 unless all scorers dissent
E160_STRONG_Z = 0.50
UPPER_RESCUE_CAP = 3              # Formula-gated unanimous SuperPool/denovo rescue into Ranks 2-10
MAX_OUTSIDER_PPM = 8.0
OUTSIDER_MAX_ELEM_SCALED_LOSS = 0.35
ENABLE_CONFIRMATORY_ARM_B = False # Default OFF: preserves exact 0.531 Rank-1 spine until 08b CV calibration
C2_CAP_B = 10
C2_LIB_GUARD_B = 0.80
"""
    nb.cells[idx]["source"] = encode_cell_source(
        kind, patch_unique(body, anchor, extra_cfg, "Cell2 Config"), meta
    )

    stage_cell = nbformat.v4.new_code_cell(
        "# ── Stage private_safe_v3.py (and optional v3 worker modules) from /kaggle/input/ into /kaggle/working/ ──\n"
        "import glob as _st_glob, shutil as _st_shutil\n"
        "from pathlib import Path as _st_Path\n\n"
        "_st_work = _st_Path('/kaggle/working')\n"
        "_st_work.mkdir(parents=True, exist_ok=True)\n"
        "for _st_fname, _st_req in (\n"
        "    ('private_safe_v3.py', True),\n"
        "    ('spec2fp.py', False),\n"
        "    ('spec2smiles.py', False),\n"
        "    ('spec2smiles_infer.py', False),\n"
        "    ('evalkit.py', False),\n"
        "):\n"
        "    _st_hits = sorted(\n"
        "        [p for p in _st_glob.glob(f'/kaggle/input/**/{_st_fname}', recursive=True) if 'kit_staged' not in p],\n"
        "        key=lambda p: (len(p), p),\n"
        "    )\n"
        "    if _st_hits:\n"
        "        _st_dst = _st_work / _st_fname\n"
        "        if _st_Path(_st_hits[0]).resolve() != _st_dst.resolve():\n"
        "            _st_shutil.copyfile(_st_hits[0], _st_dst)\n"
        "        print(f'[stage-mod] {_st_fname} <- {_st_hits[0]}', flush=True)\n"
        "    elif (_st_work / _st_fname).is_file():\n"
        "        print(f'[stage-mod] {_st_fname} already in {_st_work}', flush=True)\n"
        "    elif _st_req:\n"
        "        raise FileNotFoundError(f'Required module {_st_fname} not found under /kaggle/input/ or /kaggle/working/')\n"
        "    else:\n"
        "        print(f'[stage-mod] optional {_st_fname} not attached; worker will skip cleanly if needed', flush=True)\n"
    )
    path_cell = nbformat.v4.new_code_cell(
        "import sys as _ps_sys\n"
        "if '/kaggle/working' not in _ps_sys.path:\n"
        "    _ps_sys.path.insert(0, '/kaggle/working')\n"
        "import private_safe_v3 as _psv3_check\n"
        "_rk_chk = _psv3_check.load_meta_ranker_v2()\n"
        "assert hasattr(_psv3_check, 'collect_v3_enrichments') and hasattr(_psv3_check, 'score_spec2smiles_subprocess')\n"
        "print('private_safe_v3 ready:', len(dir(_psv3_check)), 'symbols | HAS_RDKIT=', _psv3_check.HAS_RDKIT, "
        "'| boosters=', len(_rk_chk.get('boosters', [])), flush=True)\n"
    )
    nb.cells.insert(idx + 1, path_cell)
    nb.cells.insert(idx + 1, stage_cell)


def _patch_cell10_neural_and_superpool(nb: nbformat.NotebookNode) -> None:
    idx, kind, body, meta = find_cell_by_signature(nb, "PUB_OK = score_final_lists()", "Cell10 Neural")
    anchor = """BUNDLE = PUB_BUNDLE
PUB_OK = score_final_lists()
NEURAL_OK = PUB_OK
if PUB_OK:
    shutil.copyfile(ROOT / 'neural_candidate_features.parquet', ROOT / 'neural_public.parquet')
else:
    raise RuntimeError('The 0.468 V2 neural checkpoint is required; refusing silent 0.465 fallback')

def _z_norm(s):
    g = s.groupby(level=0)
    return (s - g.transform('mean')) / g.transform(lambda x: x.std(ddof=0)).clip(lower=1e-6)

BUNDLE = OURS_BUNDLE
OURS_OK = score_final_lists() if OURS_BUNDLE != PUB_BUNDLE else False
if OURS_OK:
    shutil.copyfile(ROOT / 'neural_candidate_features.parquet', ROOT / 'neural_ours.parquet')
    import pandas as _pd
    _a = _pd.read_parquet(ROOT / 'neural_public.parquet').set_index(['molecule_id', 'smiles'])
    _b = _pd.read_parquet(ROOT / 'neural_ours.parquet').set_index(['molecule_id', 'smiles']).reindex(_a.index)
    _a['neural_score'] = 0.5 * _z_norm(_a['neural_score'].astype(float).fillna(0.0)) + 0.5 * _z_norm(_b['neural_score'].astype(float).fillna(0.0))
    _a['neural_cos'] = 0.5 * _a['neural_cos'] + 0.5 * _b['neural_cos'].fillna(0.0)
    _a['neural_fp'] = 0.5 * _a['neural_fp'] + 0.5 * _b['neural_fp'].fillna(0.0)
    _a['neural_std'] = 0.5 * _a['neural_std'] + 0.5 * _b['neural_std'].fillna(0.0)
    _a['neural_ok'] = _a['neural_ok'].astype(bool) & _b['neural_ok'].fillna(False).astype(bool)
    _a.reset_index().to_parquet(ROOT / 'neural_candidate_features.parquet', index=False)
    print('ENSEMBLE primary neural = 0.5*z(public) + 0.5*z(ours)', flush=True)

BUNDLE = OURS_BUNDLE
OUTSIDERS_OK = score_outside_candidates(needed=True)
if OUTSIDERS_OK and OURS_OK and (ROOT / 'outsider_neural_features.parquet').is_file():
    shutil.copyfile(ROOT / 'outsider_neural_features.parquet', ROOT / 'outsider_ours.parquet')
    try:
        run_stage([sys.executable, CODE / 'neural_scores.py', PUB_BUNDLE, 'final_model.pt',
                   ROOT / 'outsider_evidence.parquet', ROOT / 'effective_query_spectra.parquet',
                   ROOT / 'outsider_public.parquet', 'cuda'],
                  ROOT / 'outsiders_neural_pub.log', 'Neural scorer · outside candidates (public)', quiet=True)
        import pandas as _pd
        _oa = _pd.read_parquet(ROOT / 'outsider_public.parquet').set_index(['molecule_id', 'smiles'])
        _ob = _pd.read_parquet(ROOT / 'outsider_ours.parquet').set_index(['molecule_id', 'smiles']).reindex(_oa.index)
        _oa['neural_score'] = 0.5 * _z_norm(_oa['neural_score'].astype(float).fillna(0.0)) + 0.5 * _z_norm(_ob['neural_score'].astype(float).fillna(0.0))
        _oa['neural_cos'] = 0.5 * _oa['neural_cos'] + 0.5 * _ob['neural_cos'].fillna(0.0)
        _oa['neural_fp'] = 0.5 * _oa['neural_fp'] + 0.5 * _ob['neural_fp'].fillna(0.0)
        _oa['neural_std'] = 0.5 * _oa['neural_std'] + 0.5 * _ob['neural_std'].fillna(0.0)
        _oa['neural_ok'] = _oa['neural_ok'].astype(bool) & _ob['neural_ok'].fillna(False).astype(bool)
        _oa.reset_index().to_parquet(ROOT / 'outsider_neural_features.parquet', index=False)
        print('ENSEMBLE outsider neural = 0.5*z(public) + 0.5*z(ours)', flush=True)
    except Exception as _e:
        print(f'Note: outsider ensemble fallback ({_e}); keeping ours outsider features', flush=True)"""

    replacement = """import pandas as _pd
if '/kaggle/working' not in sys.path:
    sys.path.insert(0, '/kaggle/working')
import private_safe_v3 as _psv3

def _z_norm(s):
    g = s.groupby(level=0)
    return (s - g.transform('mean')) / g.transform(lambda x: x.std(ddof=0)).clip(lower=1e-6)

_v1_w = float(globals().get('V1_WEIGHT', 0.50))
BUNDLE = OURS_BUNDLE
OURS_OK = score_final_lists()
if OURS_OK:
    shutil.copyfile(ROOT / 'neural_candidate_features.parquet', ROOT / 'neural_ours.parquet')
NEURAL_OK = OURS_OK
PUB_OK = False
if _v1_w > 0.0:
    BUNDLE = PUB_BUNDLE
    PUB_OK = score_final_lists()
    if not PUB_OK:
        raise RuntimeError('PUB_BUNDLE scoring requested (V1_WEIGHT > 0) and failed')
    shutil.copyfile(ROOT / 'neural_candidate_features.parquet', ROOT / 'neural_public.parquet')
    _a = _pd.read_parquet(ROOT / 'neural_public.parquet').set_index(['molecule_id', 'smiles'])
    _b = _pd.read_parquet(ROOT / 'neural_ours.parquet').set_index(['molecule_id', 'smiles']).reindex(_a.index)
    _a['v1_score'] = _a['neural_score'].astype(float)
    _a['v80_score'] = _b['neural_score'].astype(float)
    _a['neural_score'] = _v1_w * _z_norm(_a['v1_score'].fillna(0.0)) + (1.0 - _v1_w) * _z_norm(_a['v80_score'].fillna(0.0))
    _a['neural_cos'] = _v1_w * _a['neural_cos'] + (1.0 - _v1_w) * _b['neural_cos'].fillna(0.0)
    _a['neural_fp'] = _v1_w * _a['neural_fp'] + (1.0 - _v1_w) * _b['neural_fp'].fillna(0.0)
    _a['neural_std'] = _v1_w * _a['neural_std'] + (1.0 - _v1_w) * _b['neural_std'].fillna(0.0)
    _a['neural_ok'] = _a['neural_ok'].astype(bool) & _b['neural_ok'].fillna(False).astype(bool)
    _a.reset_index().to_parquet(ROOT / 'neural_candidate_features.parquet', index=False)
    print(f'ENSEMBLE primary neural = {_v1_w:.2f}*z(public) + {1.0 - _v1_w:.2f}*z(ours) (0.531 spine preserved)', flush=True)
else:
    if not OURS_OK:
        raise RuntimeError('Primary v80 (OURS_BUNDLE) scoring failed')
    _ao = _pd.read_parquet(ROOT / 'neural_candidate_features.parquet')
    _ao['v80_score'] = _ao['neural_score'].astype(float)
    _ao.to_parquet(ROOT / 'neural_candidate_features.parquet', index=False)
    print('v1 (PUB_BUNDLE) skipped cleanly (V1_WEIGHT=0.0): using v80 primary backbone', flush=True)

_fp5_info = _psv3.discover_fpnet_5fold(INPUT)
_ow_ns = bool(globals().get('OVERWRITE_NEURAL_SCORE', False))
if globals().get('ENABLE_FPNET5', True) and _fp5_info.get('fold_paths') and _fp5_info.get('fp_bits_path') and _fp5_info.get('casmi_code_dir'):
    try:
        _fp5_rep = _psv3.run_fpnet5_subprocess(
            ROOT, INPUT,
            ROOT / 'neural_candidate_features.parquet',
            ROOT / 'effective_query_spectra.parquet',
            ROOT / 'neural_candidate_features.parquet',
            weight_v80=float(globals().get('W_V80', 0.35)),
            weight_fpnet5=float(globals().get('W_FPNET5', 0.65)),
            device='cuda',
            timeout_s=min(1200.0, max(120.0, float(TIME_GUARD_HOURS) * 3600.0 - (time.time() - NB_T0))),
            overwrite_neural_score=_ow_ns,
        )
        print('FPNET5 primary scored (subprocess CUDA freed):', _fp5_rep, flush=True)
    except Exception as _fp5_exc:
        if not IS_RERUN:
            raise
        print(f'Warning: FPNET5 primary failed closed ({_fp5_exc}); keeping Stage-2 scores', flush=True)

BUNDLE = OURS_BUNDLE
OUTSIDERS_OK = False
_elapsed_h = (time.time() - NB_T0) / 3600.0
if _elapsed_h < float(TIME_GUARD_HOURS):
    try:
        try:
            run_stage([sys.executable, CODE / 'outsiders.py', FROZEN, ROOT, ROOT / 'frozen_candidate_evidence.parquet',
                       ROOT / 'outsider_evidence.parquet', OUTSIDERS_PER_MOLECULE],
                      ROOT / 'outsiders.log', 'Outside candidates · collect')
        except Exception as _oe_exc:
            print(f'Note: standard outsiders collection skipped ({_oe_exc})', flush=True)
        if globals().get('ENABLE_SUPERPOOL_OUTSIDERS', True):
            _sp_rep = _psv3.run_superpool_outsiders_subprocess(
                ROOT, INPUT,
                ROOT / 'frozen_candidate_evidence.parquet',
                ROOT / 'outsider_evidence.parquet',
                ROOT / 'effective_query_spectra.parquet',
                bundle_dir=OURS_BUNDLE,
                topk=int(globals().get('SUPERPOOL_TOPK', 25)),
                prerank_k=int(globals().get('SUPERPOOL_PRERANK_K', 64)),
                thin_pool_threshold=int(globals().get('SUPERPOOL_THIN_POOL_THRESHOLD', 30)),
                device='cuda',
                timeout_s=min(900.0, max(120.0, float(TIME_GUARD_HOURS) * 3600.0 - (time.time() - NB_T0))),
            )
            print('SuperPool outsiders:', _sp_rep, flush=True)
        if (ROOT / 'outsider_evidence.parquet').is_file():
            _oe_df = _pd.read_parquet(ROOT / 'outsider_evidence.parquet')
            if len(_oe_df):
                _oe_df = _oe_df.sort_values(['molecule_id', 'baseline_rank'], kind='stable').reset_index(drop=True)
                _oe_df.to_parquet(ROOT / 'outsider_evidence.parquet', index=False)
                run_stage([sys.executable, CODE / 'neural_scores.py', OURS_BUNDLE, 'final_model.pt',
                           ROOT / 'outsider_evidence.parquet', ROOT / 'effective_query_spectra.parquet',
                           ROOT / 'outsider_neural_features.parquet', 'cuda'],
                          ROOT / 'outsiders_neural.log', 'Neural scorer · outside candidates (ours)', quiet=True)
                shutil.copyfile(ROOT / 'outsider_neural_features.parquet', ROOT / 'outsider_ours.parquet')
                if _v1_w > 0.0:
                    run_stage([sys.executable, CODE / 'neural_scores.py', PUB_BUNDLE, 'final_model.pt',
                               ROOT / 'outsider_evidence.parquet', ROOT / 'effective_query_spectra.parquet',
                               ROOT / 'outsider_public.parquet', 'cuda'],
                              ROOT / 'outsiders_neural_pub.log', 'Neural scorer · outside candidates (public)', quiet=True)
                    _oa = _pd.read_parquet(ROOT / 'outsider_public.parquet').set_index(['molecule_id', 'smiles'])
                    _ob = _pd.read_parquet(ROOT / 'outsider_ours.parquet').set_index(['molecule_id', 'smiles']).reindex(_oa.index)
                    _oa['v1_score'] = _oa['neural_score'].astype(float)
                    _oa['v80_score'] = _ob['neural_score'].astype(float)
                    _oa['neural_score'] = _v1_w * _z_norm(_oa['v1_score'].fillna(0.0)) + (1.0 - _v1_w) * _z_norm(_oa['v80_score'].fillna(0.0))
                    _oa['neural_cos'] = _v1_w * _oa['neural_cos'] + (1.0 - _v1_w) * _ob['neural_cos'].fillna(0.0)
                    _oa['neural_fp'] = _v1_w * _oa['neural_fp'] + (1.0 - _v1_w) * _ob['neural_fp'].fillna(0.0)
                    _oa['neural_std'] = _v1_w * _oa['neural_std'] + (1.0 - _v1_w) * _ob['neural_std'].fillna(0.0)
                    _oa['neural_ok'] = _oa['neural_ok'].astype(bool) & _ob['neural_ok'].fillna(False).astype(bool)
                    _oa.reset_index().to_parquet(ROOT / 'outsider_neural_features.parquet', index=False)
                else:
                    _oa = _pd.read_parquet(ROOT / 'outsider_neural_features.parquet')
                    _oa['v80_score'] = _oa['neural_score'].astype(float)
                    _oa.to_parquet(ROOT / 'outsider_neural_features.parquet', index=False)
                if globals().get('ENABLE_FPNET5', True) and _fp5_info.get('fold_paths') and _fp5_info.get('fp_bits_path') and _fp5_info.get('casmi_code_dir'):
                    _fp5_out_rep = _psv3.run_fpnet5_subprocess(
                        ROOT, INPUT,
                        ROOT / 'outsider_neural_features.parquet',
                        ROOT / 'effective_query_spectra.parquet',
                        ROOT / 'outsider_neural_features.parquet',
                        weight_v80=float(globals().get('W_V80', 0.35)),
                        weight_fpnet5=float(globals().get('W_FPNET5', 0.65)),
                        device='cuda',
                        timeout_s=min(900.0, max(120.0, float(TIME_GUARD_HOURS) * 3600.0 - (time.time() - NB_T0))),
                        overwrite_neural_score=_ow_ns,
                    )
                    print('FPNET5 outsiders scored (subprocess CUDA freed):', _fp5_out_rep, flush=True)
                OUTSIDERS_OK = True
    except Exception as _out_exc:
        print(f'Note: outsider/SuperPool tail failed closed ({_out_exc})', flush=True)
else:
    print(f'Tail rescue skipped: session {_elapsed_h:.1f} h >= {TIME_GUARD_HOURS} h', flush=True)"""

    nb.cells[idx]["source"] = encode_cell_source(
        kind, patch_unique(body, anchor, replacement, "Cell10 Neural"), meta
    )


def _patch_cell14_starved_fill_and_keying(nb: nbformat.NotebookNode) -> None:
    """Preserve exact 0.531 DocPrior weights in Stage 5 while dropping dummy tokens when rescued."""
    idx, kind, body, meta = find_cell_by_signature(nb, "def _load_pop_prior(", "Cell14 DocPrior")

    anchor_ctx = "    pop_map, spec_map, np_map = _load_pop_prior(ROOT, INPUT)"
    repl_ctx = """    import sys as _p14_sys
    if '/kaggle/working' not in _p14_sys.path:
        _p14_sys.path.insert(0, '/kaggle/working')
    try:
        import private_safe_v3 as _psv3
        _ps_priors = _psv3.load_enriched_priors(INPUT)
        pop_map, spec_map, np_map = _ps_priors['pop'], _ps_priors['spec'], _ps_priors['np']
        print(f'DocPrior tautomer-aligned: pop={len(pop_map)}, np={len(np_map)}, alias={len(_ps_priors["alias"])}', flush=True)
    except Exception as _p14_exc:
        print(f'Note: enriched priors fallback ({_p14_exc})', flush=True)
        pop_map, spec_map, np_map = _load_pop_prior(ROOT, INPUT)"""
    body = patch_unique(body, anchor_ctx, repl_ctx, "Cell14 tautomer-aligned DocPrior")

    anchor_starved = """        for mid, prim_s, c_s, v_s in zip(new_df.molecule_id, new_df.smiles, frames[2].smiles, frames[1].smiles):
            prim_list = prim_s.split(';')
            seen_k = set()
            res = []
            for s in prim_list:
                if not s:
                    continue
                k = _to_k14(s)
                if not k or k not in seen_k:
                    if k:
                        seen_k.add(k)
                    res.append(s)
                    if len(res) >= 25:
                        break
            if len(res) < 25:
                for extra in (c_s, v_s):
                    for s in extra.split(';'):
                        if not s or s in res:
                            continue
                        k = _to_k14(s)
                        if not k or k not in seen_k:
                            if k:
                                seen_k.add(k)
                            res.append(s)
                            dedup_swaps += 1
                            if len(res) >= 25:
                                break
                    if len(res) >= 25:
                        break
            if len(res) < 25:
                for s in out_by_mid.get(str(mid), []):
                    if not s or s in res:
                        continue
                    k = _to_k14(s)
                    if not k or k in seen_k:
                        continue
                    seen_k.add(k)
                    res.append(s)
                    outsider_fills += 1
                    if len(res) >= 25:
                        break
            if len(res) < 25 and lotus_by_mid:
                for s in lotus_by_mid.get(str(mid), []):
                    if not s or s in res:
                        continue
                    k = _to_k14(s)
                    if not k or k in seen_k:
                        continue
                    seen_k.add(k)
                    res.append(s)
                    lotus_fills += 1
                    if len(res) >= 25:
                        break
            if len(res) < 25:
                for extra in (prim_list, c_s.split(';'), v_s.split(';')):
                    for s in extra:
                        if s and s not in res:
                            res.append(s)
                            if len(res) >= 25:
                                break
                    if len(res) >= 25:
                        break
            reclaimed_smiles.append(';'.join(res[:25]))"""

    repl_starved = """        _dummy_tokens = {'', 'C', 'CC', 'CCC'}
        for mid, prim_s, c_s, v_s in zip(new_df.molecule_id, new_df.smiles, frames[2].smiles, frames[1].smiles):
            prim_list = prim_s.split(';')
            _has_rescue = bool(out_by_mid.get(str(mid)) or lotus_by_mid.get(str(mid)))
            _real_prim = [t for t in prim_list if t not in _dummy_tokens]
            _drop_dummies = _has_rescue and len(_real_prim) < 5
            seen_k = set()
            res = []
            for s in prim_list:
                if not s or (_drop_dummies and s in _dummy_tokens):
                    continue
                k = _to_k14(s)
                if not k or k not in seen_k:
                    if k:
                        seen_k.add(k)
                    res.append(s)
                    if len(res) >= 25:
                        break
            if len(res) < 25:
                for extra in (c_s, v_s):
                    for s in extra.split(';'):
                        if not s or s in res or (_drop_dummies and s in _dummy_tokens):
                            continue
                        k = _to_k14(s)
                        if not k or k not in seen_k:
                            if k:
                                seen_k.add(k)
                            res.append(s)
                            dedup_swaps += 1
                            if len(res) >= 25:
                                break
                    if len(res) >= 25:
                        break
            if len(res) < 25:
                for s in out_by_mid.get(str(mid), []):
                    if not s or s in res:
                        continue
                    k = _to_k14(s)
                    if not k or k in seen_k:
                        continue
                    seen_k.add(k)
                    res.append(s)
                    outsider_fills += 1
                    if len(res) >= 25:
                        break
            if len(res) < 25 and lotus_by_mid:
                for s in lotus_by_mid.get(str(mid), []):
                    if not s or s in res:
                        continue
                    k = _to_k14(s)
                    if not k or k in seen_k:
                        continue
                    seen_k.add(k)
                    res.append(s)
                    lotus_fills += 1
                    if len(res) >= 25:
                        break
            if len(res) < 25:
                for extra in (prim_list, c_s.split(';'), v_s.split(';')):
                    for s in extra:
                        if s and s not in res and not (_drop_dummies and s in _dummy_tokens):
                            res.append(s)
                            if len(res) >= 25:
                                break
                    if len(res) >= 25:
                        break
            if not res:
                res = [t for t in prim_list if t][:25]
            reclaimed_smiles.append(';'.join(res[:25]))"""

    body = patch_unique(body, anchor_starved, repl_starved, "Cell14 StarvedFill")
    nb.cells[idx]["source"] = encode_cell_source(kind, body, meta)


def _patch_cell18_extlib(nb: nbformat.NotebookNode) -> None:
    idx, kind, body, meta = find_cell_by_signature(nb, "# Source A: Provenance-preserving GNPS rebuild", "Cell18 ExtLib2")

    anchor_src_a = """      mass_path = os.path.join(os.path.dirname(meta_hits[0]), 'ext_mass.parquet')
      mass_df = pd.read_parquet(mass_path) if os.path.isfile(mass_path) else None
      if mass_df is not None and 'exact_mass' in mass_df.columns and len(mass_df) == len(meta_df):
        meta_df['exact_mass'] = mass_df['exact_mass'].values"""

    repl_src_a = """      import sys as _e18_sys
      if '/kaggle/working' not in _e18_sys.path:
        _e18_sys.path.insert(0, '/kaggle/working')
      import private_safe_v3 as _psv3
      mass_path = os.path.join(os.path.dirname(meta_hits[0]), 'ext_mass.parquet')
      mass_df = pd.read_parquet(mass_path) if os.path.isfile(mass_path) else None
      _ext_mcol = _psv3.resolve_mass_column(mass_df.columns) if mass_df is not None else None
      if mass_df is not None and _ext_mcol is not None and len(mass_df) == len(meta_df):
        meta_df['exact_mass'] = mass_df[_ext_mcol].values"""

    body = patch_unique(body, anchor_src_a, repl_src_a, "Cell18 SourceA")

    anchor_src_b = """      print(f'[apex-extlib] Loading Source B (MassBank harmonized) from {mb_hits[0]}...')
      mb_df = pd.read_parquet(
          mb_hits[0],
          columns=['smiles', 'exact_mass', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset'],
      )
      mb_df = mb_df[(~mb_df.is_casmi_subset.astype(bool)) & mb_df.smiles.notna()]
      for row in mb_df.itertuples(index=False):
        try:
          mode = 1 if 'pos' in str(row.ion_mode).lower() else -1
          adduct = '[M+H]+' if mode == 1 else '[M-H]-'
          nm = float(row.exact_mass)
          prec = nm + (1.007276 * mode)
          smi = str(row.smiles)
          mz_p = np.asarray(row.mzs, dtype=np.float64)
          it_p = np.asarray(row.intensities, dtype=np.float64)
          mask = (mz_p > 0) & (it_p > 0)
          mz_p, it_p = mz_p[mask], it_p[mask]
          if len(mz_p) < 3:
            continue
          o = np.argsort(mz_p)
          refs.append((mode, prec, nm, adduct, mz_p[o], it_p[o], '', smi))
        except Exception:
          continue
      print(f'[apex-extlib] Total references after Source B: {len(refs)} spectra.')"""

    repl_src_b = """      print(f'[apex-extlib] Loading Source B (MassBank harmonized) from {mb_hits[0]}...')
      import sys as _e18b_sys
      import pyarrow.parquet as _e18_pq
      if '/kaggle/working' not in _e18b_sys.path:
        _e18b_sys.path.insert(0, '/kaggle/working')
      import private_safe_v3 as _psv3
      _mb_schema = set(_e18_pq.read_schema(mb_hits[0]).names)
      _mb_want = ['smiles', 'exact_mass', 'mono_mass', 'ion_mode', 'adduct', 'precursor_mz', 'mzs', 'intensities', 'is_casmi_subset']
      mb_df = pd.read_parquet(mb_hits[0], columns=[c for c in _mb_want if c in _mb_schema])
      if 'is_casmi_subset' in mb_df.columns:
        mb_df = mb_df[~mb_df.is_casmi_subset.astype(bool)]
      mb_df = mb_df[mb_df.smiles.notna()]
      _sb_non_mh = 0
      for row in mb_df.itertuples(index=False):
        try:
          _parsed = _psv3.parse_extlib_source_b_row(row, ADDUCT_DELTA)
          if _parsed is None:
            continue
          if _parsed[3] not in ('[M+H]+', '[M-H]-'):
            _sb_non_mh += 1
          refs.append(_parsed)
        except Exception:
          continue
      print(f'[apex-extlib] Total references after Source B: {len(refs)} spectra (non-[M+H]+/[M-H]- recovered={_sb_non_mh}).')"""

    body = patch_unique(body, anchor_src_b, repl_src_b, "Cell18 SourceB")
    nb.cells[idx]["source"] = encode_cell_source(kind, body, meta)


def _patch_cell22_uniq_and_keyers(nb: nbformat.NotebookNode) -> None:
    """Keep UNIQ's 0.531 checkpoints intact while upgrading all keyers to tautomer canon_k14."""
    idx, kind, body, meta = find_cell_by_signature(nb, "def _uniq_keys(lists):", "Cell22 UNIQ")

    anchor_runner_path = """def main():
    code_dir, models_dir, fold0, pool_dir, test_path, req_path, lists_path, out_path = sys.argv[1:9]
    sys.path.insert(0, code_dir)"""
    repl_runner_path = """def main():
    code_dir, models_dir, fold0, pool_dir, test_path, req_path, lists_path, out_path = sys.argv[1:9]
    from pathlib import Path as _UPath
    for _up in ('/kaggle/working', str(_UPath(__file__).resolve().parent), code_dir):
        if _up not in sys.path:
            sys.path.insert(0, _up)"""
    body = patch_unique(body, anchor_runner_path, repl_runner_path, "Cell22 UNIQ_FP_RUNNER sys.path")

    anchor_keyof = """    def key_of(s):
        if s not in keycache:
            try:
                keycache[s] = chem.score_key(s)
            except Exception:
                keycache[s] = None
        return keycache[s]"""
    repl_keyof = """    try:
        import private_safe_v3 as _psv3_runner
    except Exception:
        _psv3_runner = None

    def key_of(s):
        if s not in keycache:
            try:
                k = _psv3_runner.canon_k14(s) if _psv3_runner is not None else None
                keycache[s] = k or chem.score_key(s)
            except Exception:
                keycache[s] = None
        return keycache[s]"""
    body = patch_unique(body, anchor_keyof, repl_keyof, "Cell22 UNIQ_FP_RUNNER key_of")

    anchor_ukeys = """def _uniq_keys(lists):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    cache = {}

    def key(smiles):
        if smiles not in cache:
            try:
                mol = Chem.MolFromSmiles(smiles)
                cache[smiles] = Chem.MolToInchiKey(mol)[:14] if mol is not None else None
            except Exception:
                cache[smiles] = None
            if not cache[smiles]:
                cache[smiles] = None
        return cache[smiles]
    return {mid: [key(s) for s in candidates] for mid, candidates in lists.items()}"""

    repl_ukeys = """def _uniq_keys(lists):
    import sys as _uq_sys
    if '/kaggle/working' not in _uq_sys.path:
        _uq_sys.path.insert(0, '/kaggle/working')
    import private_safe_v3 as _psv3
    return {mid: [_psv3.canon_k14(s) for s in candidates] for mid, candidates in lists.items()}"""
    body = patch_unique(body, anchor_ukeys, repl_ukeys, "Cell22 _uniq_keys")
    nb.cells[idx]["source"] = encode_cell_source(kind, body, meta)

    idx23, kind23, body23, meta23 = find_cell_by_signature(nb, "def npx_keyer():", "Cell23 NPX")
    anchor23 = """def npx_keyer():
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog('rdApp.*')
    cache = {}

    def key(smi):
        if smi not in cache:
            k = None
            try:
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    k = Chem.MolToInchiKey(mol)[:14] or None
            except Exception:
                k = None
            cache[smi] = k
        return cache[smi]

    return key"""
    repl23 = """def npx_keyer():
    import sys as _nx_sys
    if '/kaggle/working' not in _nx_sys.path:
        _nx_sys.path.insert(0, '/kaggle/working')
    import private_safe_v3 as _psv3
    return _psv3.canon_k14"""
    nb.cells[idx23]["source"] = encode_cell_source(kind23, patch_unique(body23, anchor23, repl23, "Cell23 npx_keyer"), meta23)

    idx24, kind24, body24, meta24 = find_cell_by_signature(nb, "def npf_family(v):", "Cell24 NPF")
    body24 = patch_unique(
        body24,
        "_NPF_ON = True\n_NPF_LAM, _NPF_GAMMA, _NPF_CLIP = 0.35, 1.5, 2.0",
        "_NPF_ON = bool(globals().get('ENABLE_NPF', True))\n_NPF_LAM, _NPF_GAMMA, _NPF_CLIP = float(globals().get('NPF_LAM', 0.35)), 1.5, 2.0",
        "Cell24 NPF globals",
    )
    anchor24_key = """                def key(s):
                    if s not in kc:
                        try:
                            m = Chem.MolFromSmiles(s); kc[s] = Chem.MolToInchiKey(m)[:14] if m else None
                        except Exception:
                            kc[s] = None
                    return kc[s]"""
    repl24_key = """                import sys as _nf_sys
                if '/kaggle/working' not in _nf_sys.path:
                    _nf_sys.path.insert(0, '/kaggle/working')
                import private_safe_v3 as _psv3
                key = _psv3.canon_k14"""
    body24 = patch_unique(body24, anchor24_key, repl24_key, "Cell24 NPF key")
    nb.cells[idx24]["source"] = encode_cell_source(kind24, body24, meta24)

    idx25, kind25, body25, meta25 = find_cell_by_signature(nb, "def ex_keyer():", "Cell25 E180X")
    anchor25 = """def ex_keyer():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    cache = {}

    def key(smi):
        if smi not in cache:
            k = None
            try:
                m = Chem.MolFromSmiles(smi)
                if m is not None:
                    k = Chem.MolToInchiKey(m)[:14] or None
            except Exception:
                k = None
            cache[smi] = k
        return cache[smi]
    return key"""
    repl25 = """def ex_keyer():
    import sys as _ex_sys
    if '/kaggle/working' not in _ex_sys.path:
        _ex_sys.path.insert(0, '/kaggle/working')
    import private_safe_v3 as _psv3
    return _psv3.canon_k14"""
    nb.cells[idx25]["source"] = encode_cell_source(kind25, patch_unique(body25, anchor25, repl25, "Cell25 ex_keyer"), meta25)


def _patch_cell37_e160(nb: nbformat.NotebookNode) -> None:
    """Keep e160 at exact 0.531 vanilla_fc=True (w_spec=0.0, lock_r1=True) + export _v80_fp_out for C2."""
    idx, kind, body, meta = find_cell_by_signature(nb, "def _fc_evidence_order(", "Cell37 e160")

    body = patch_unique(
        body,
        "'w_spec_fc': 0.0, 'vanilla_fc': True, 'strat_0524': True,",
        "'w_spec_fc': float(globals().get('E160_W_SPEC_FC', 0.0)), 'vanilla_fc': float(globals().get('E160_W_SPEC_FC', 0.0)) == 0.0, 'strat_0524': True,",
        "Cell37 audit w_spec_fc",
    )

    anchor_v80_load = "        _priors = _fc_catalogue(_pool_p, _annot_p, _keys)\n        _fc_cands_by_mid, _fms_by_mid, _ice_cands_by_mid = {}, {}, {}"
    repl_v80_load = """        _priors = _fc_catalogue(_pool_p, _annot_p, _keys)
        if '/kaggle/working' not in _ig_sys.path:
            _ig_sys.path.insert(0, '/kaggle/working')
        import private_safe_v3 as _psv3_e160
        _v80_fp_out = _psv3_e160.build_joint_v80_fp_scores(
            _root / 'neural_candidate_features.parquet',
            _root / 'outsider_neural_features.parquet',
            weight_v80=float(globals().get('W_V80', 0.35)),
            weight_fpnet5=float(globals().get('W_FPNET5', 0.65)),
        )
        _fc_cands_by_mid, _fms_by_mid, _ice_cands_by_mid = {}, {}, {}"""
    body = patch_unique(body, anchor_v80_load, repl_v80_load, "Cell37 load _v80_fp_out")

    anchor_fc = """            _z_trinity = (0.40 * _zscore_dict(_top25, _v10_out.get(_mid, {}))
                          + 0.30 * _zscore_dict(_top25, _v9_out.get(_mid, {}))
                          + 0.30 * _zscore_dict(_top25, _cp_out.get(_mid, {})))
            # True-Benchmark Verified: 100% exact 0.522/0.524 vanilla formula_consensus (ZERO SpecFC, ZERO virtual imputation!)
            _ord_fc = _fc_evidence_order(_rows_fc, _neutral_masses.get(_mid), None, lock_r1=False, is_virt=None, w_spec=0.0)"""

    repl_fc = """            _z_trinity = (0.40 * _zscore_dict(_top25, _v10_out.get(_mid, {}))
                          + 0.30 * _zscore_dict(_top25, _v9_out.get(_mid, {}))
                          + 0.30 * _zscore_dict(_top25, _cp_out.get(_mid, {})))
            _w_spec_fc = float(globals().get('E160_W_SPEC_FC', 0.0))
            _lock_fc_r1 = bool(globals().get('E160_LOCK_R1', True)) if _w_spec_fc > 0.0 else False
            _z_spec_fc = None
            if _w_spec_fc > 0.0:
                _z_v80_fp5 = _zscore_dict(_top25, _v80_fp_out.get(_mid, {}))
                _v80fp_share = float(globals().get('E160_SPEC_V80FP_SHARE', 0.35))
                _z_spec_fc = (1.0 - _v80fp_share) * _z_trinity + _v80fp_share * _z_v80_fp5
            _ord_fc = _fc_evidence_order(_rows_fc, _neutral_masses.get(_mid), _z_spec_fc, lock_r1=_lock_fc_r1, is_virt=None, w_spec=_w_spec_fc)"""
    body = patch_unique(body, anchor_fc, repl_fc, "Cell37 Safe SpectralFC")

    anchor_state = "('_is_rerun', '_audit', '_v10_out', '_v9_out', '_cp_out', '_v11_out', '_ice_out', '_gl_out', '_ice_cands_by_mid', '_top25_by_mid')"
    repl_state = "('_is_rerun', '_audit', '_v10_out', '_v9_out', '_cp_out', '_v11_out', '_ice_out', '_gl_out', '_v80_fp_out', '_ice_cands_by_mid', '_top25_by_mid')"
    body = patch_unique(body, anchor_state, repl_state, "Cell37 _C2_E160_STATE export")

    nb.cells[idx]["source"] = encode_cell_source(kind, body, meta)


def _patch_cell39_strat(nb: nbformat.NotebookNode) -> None:
    idx, kind, body, meta = find_cell_by_signature(nb, "STRAT_SNAPSHOT = 'submission_pre_overlay.csv'", "Cell39 STRAT")
    anchor = """        if m in pick:
            s = snap.get(m)
            lst = [t for t in (s or '').split(';') if t][:25]
            if lst:
                y = ';'.join(lst)
            else:
                missing += 1"""

    repl = """        if m in pick:
            s = snap.get(m)
            lst = [t for t in (s or '').split(';') if t][:25]
            if lst:
                if globals().get('STRAT_PRESERVE_RANKS_2_25', True):
                    import sys as _st_sys
                    if '/kaggle/working' not in _st_sys.path:
                        _st_sys.path.insert(0, '/kaggle/working')
                    import private_safe_v3 as _psv3
                    cur_lst = [t for t in (x or '').split(';') if t]
                    lst = _psv3.strat_preserve_ranks_2_25(lst, cur_lst, max_len=25)
                y = ';'.join(lst)
            else:
                missing += 1"""
    nb.cells[idx]["source"] = encode_cell_source(
        kind, patch_unique(body, anchor, repl, "Cell39 STRAT"), meta
    )


def _patch_cell41_c2_and_append_v3_rerank(nb: nbformat.NotebookNode) -> None:
    idx, kind, body, meta = find_cell_by_signature(nb, "def _c2_run(work='/kaggle/working', g=None):", "Cell41 C2")
    anchor_hdr = """C2_ARM = 'a'
C2_CAP = {'a': 15, 'b': 15, 'c': 25}.get(C2_ARM, 25)   # molecules probed at most (of 400; ~1/3 public); b capped lower: covered-list leaders are right more often (decode needs slot-1 hits <= 3)
C2_LIB_GUARD = 0.825        # arms a/b skip lists with a library match >= this (the e160 cell's _LIB_GUARD); None = no guard"""
    repl_hdr = """C2_ARMS = tuple(globals().get('C2_ARMS', ('a',)))
C2_ARM = C2_ARMS[0] if len(C2_ARMS) == 1 else '+'.join(C2_ARMS)
C2_CAP = globals().get('C2_CAP', 15)                    # Restored 0.531 anchor cap=15
C2_LIB_GUARD = 0.825"""
    body = patch_unique(body, anchor_hdr, repl_hdr, "Cell41 header")

    anchor_run = """def _c2_run(work='/kaggle/working', g=None):
    g = globals() if g is None else g
    rerun = bool(g.get('IS_RERUN'))
    t0 = _c2t.time()
    el = (t0 - float(g['NB_T0'])) / 3600
    sub_path = _c2o.path.join(work, 'submission.csv')
    sub = _c2pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles'], list(sub.columns)
    ids = [str(m) for m in sub.molecule_id]
    audit = dict(arm=C2_ARM, rerun=rerun, session_h=round(el, 3), cap=C2_CAP, lib_guard=C2_LIB_GUARD, molecules=len(ids))
    picks, reason = {}, None
    try:
        assert C2_ARM in ('a', 'b', 'c'), C2_ARM
        if rerun and el > C2_START_MAX_H:
            raise _C2Abort(f'session {el:.2f} h > {C2_START_MAX_H} h')
        deadline = float(g['NB_T0']) + C2_ABORT_H * 3600 if rerun else float('inf')
        S = g.get('_C2_E160_STATE')
        if not isinstance(S, dict):
            raise RuntimeError('e160 state not exported (_C2_E160_STATE missing)')
        ea = S.get('_audit') or {}
        audit['e160'] = {k: ea.get(k) for k in ('status', 'n_v10_scored', 'n_v9_scored', 'n_cp_scored', 'n_v11_scored', 'n_ice_scored',
                                                'n_gl_scored', 'n_pos_fused', 'n_neg_fused', 'n_5p_reranked')}
        final = {m: [t for t in x.split(';') if t] for m, x in zip(ids, sub.smiles)}
        formula, key = _c2_chem()
        lib = _c2_libmax(work, g)
        guard = C2_LIB_GUARD if rerun else None                    # commit: the visible molecules are library-matched
        neural_ok = ea.get('status') == 'applied' and all(isinstance(S.get(n), dict) for n in _C2_NEURAL)
        fires, stats = {}, {}
        for arm in ('a', 'b', 'c'):
            try:
                if arm == 'c':
                    e, s = _c2_layer20(final, work, key, S, deadline)
                elif neural_ok:
                    e, s = _c2_neural(arm, final, S, lib, guard, formula, key, deadline)
                else:
                    raise RuntimeError(f"e160 member scores unusable (status {ea.get('status')!r})")
            except Exception as ex:
                if arm == C2_ARM or not rerun:
                    raise
                e, s = [], {'error': repr(ex)[:200]}                # another arm's failure: audit only
            fires[arm], stats[arm] = e[:C2_CAP], dict(s, eligible=len(e), fired=min(len(e), C2_CAP))
        try:
            wk = set(g['_weak_group'](work)) if callable(g.get('_weak_group')) else None
        except Exception as ex:
            if not rerun:
                raise
            wk = None
        bvt = _c2_lists(_c2o.path.join(work, 'submission_before_vt.csv'))
        sets = {a: {e['mid'] for e in fires[a]} for a in fires}
        audit.update(stats=stats, overlap=dict(ab=len(sets['a'] & sets['b']), ac=len(sets['a'] & sets['c']), bc=len(sets['b'] & sets['c'])))
        for a in fires:
            for e in fires[a]:
                e['weak'] = None if wk is None else e['mid'] in wk
                e['vt_new'] = [t for t in (e['lead'], e['chal']) if bvt and t not in (bvt.get(e['mid']) or [])]   # G10 (folded)
        sel = fires[C2_ARM]
        audit['fired'] = [dict(e) for e in sel]
        audit['fired_weak'] = sum(bool(e.get('weak')) for e in sel)
        audit['fired_vt_new'] = sum(bool(e.get('vt_new')) for e in sel)
        if not sel:
            raise _C2Abort(f'arm {C2_ARM}: no molecule fired')
        for e in sel:
            assert e['lead'] != e['chal'] and key(e['lead']) != key(e['chal']) and not ({e['lead'], e['chal']} & _C2_BAD), e
            picks[e['mid']] = (e['lead'], e['chal'])
    except _C2Abort as ex:
        reason = str(ex)
    except Exception:
        if not rerun:
            raise
        reason = 'error: ' + _c2tb.format_exc()[-1500:]
    if reason is not None:
        picks = {}
    def _c2_swap(m, x):
        if m not in picks:
            return x
        L = [t for t in x.split(';') if t]
        lead, chal = picks[m]
        assert L and L[0] == lead and chal in L[1:], (m, lead, chal)
        return ';'.join([chal, lead] + [t for t in L[1:] if t != chal])
    out = [_c2_swap(m, x) for m, x in zip(ids, sub.smiles)]
    res = sub.assign(smiles=out)
    assert len(res) == len(sub) and list(res.molecule_id) == list(sub.molecule_id)
    for _a, _b in zip(sub.smiles, res.smiles):                      # every row: same members (multiset)
        _la, _lb = _a.split(';'), _b.split(';')
        assert _c2c.Counter(_la) == _c2c.Counter(_lb), (_a[:80], _b[:80])
        if _a != _b:                                                # changed rows: no duplicate, no empty token
            assert len(set(_lb)) == len(_lb) and all(_lb), _b[:80]
    audit['changed'] = int(sum(a != b for a, b in zip(sub.smiles, res.smiles)))
    assert audit['changed'] == len(picks), (audit['changed'], len(picks))
    audit.update(written=len(picks), fallback_unchanged=reason is not None, reason=reason, seconds=round(_c2t.time() - t0, 1))
    _c2j.dump(audit, open(_c2o.path.join(work, f'c2{C2_ARM}_real_audit.json'), 'w'), indent=1, default=str)
    if not rerun:
        res.to_csv(_c2o.path.join(work, 'c2_real_dryrun.csv'), index=False)
        print(f'[c2{C2_ARM}] commit dry run ok (submission.csv unchanged): would fire {len(picks)} | reason {reason} | '
              f'{_c2j.dumps({k: audit[k] for k in audit if k != "fired"}, default=str)}', flush=True)
        return audit
    if not picks:                                                  # nothing fired: the parent's file stays byte-identical
        print(f'[c2{C2_ARM}] NO CHANGE (list kept): {reason}', flush=True)
        return audit
    sub.to_csv(_c2o.path.join(work, 'submission_pre_c2probe.csv'), index=False)
    tmp = sub_path + '.c2_tmp'
    res.to_csv(tmp, index=False)
    assert _c2pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(res)
    _c2o.replace(tmp, sub_path)
    if reason is not None:
        print(f'[c2{C2_ARM}] NO CHANGE (list kept): {reason}', flush=True)
    print(f'[c2{C2_ARM}] swap written: fires {len(picks)} | {_c2j.dumps({k: audit[k] for k in audit if k != "fired"}, default=str)}', flush=True)
    for e in audit.get('fired', []):
        print('[c2%s]' % C2_ARM, _c2j.dumps(e, default=str), flush=True)
    return audit"""

    repl_run = """def _c2_run(work='/kaggle/working', g=None):
    import sys as _c2_sys
    from pathlib import Path as _c2_Path
    if '/kaggle/working' not in _c2_sys.path:
        _c2_sys.path.insert(0, '/kaggle/working')
    import private_safe_v3 as _psv3
    g = globals() if g is None else g
    rerun = bool(g.get('IS_RERUN'))
    t0 = _c2t.time()
    el = (t0 - float(g['NB_T0'])) / 3600
    sub_path = _c2o.path.join(work, 'submission.csv')
    sub = _c2pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles'], list(sub.columns)
    ids = [str(m) for m in sub.molecule_id]
    arms = tuple(g.get('C2_ARMS', C2_ARMS))
    cap = g.get('C2_CAP', C2_CAP)
    en_arm_b = bool(g.get('ENABLE_CONFIRMATORY_ARM_B', False))
    cap_b = g.get('C2_CAP_B', 10)
    lib_guard_b = g.get('C2_LIB_GUARD_B', 0.80)
    audit = dict(
        arms=list(arms), enable_arm_b=en_arm_b, rerun=rerun, session_h=round(el, 3),
        cap=cap, cap_b=cap_b, lib_guard=C2_LIB_GUARD, lib_guard_b=lib_guard_b, molecules=len(ids),
    )
    updated_lists, reason = None, None
    try:
        assert arms and all(a in ('a', 'b') for a in arms), arms
        if rerun and el > C2_START_MAX_H:
            raise _C2Abort(f'session {el:.2f} h > {C2_START_MAX_H} h')
        S = g.get('_C2_E160_STATE')
        if not isinstance(S, dict):
            raise RuntimeError('e160 state not exported (_C2_E160_STATE missing)')
        ea = S.get('_audit') or {}
        audit['e160'] = {k: ea.get(k) for k in ('status', 'w_spec_fc', 'n_v10_scored', 'n_v9_scored', 'n_cp_scored', 'n_v11_scored', 'n_ice_scored',
                                                'n_gl_scored', 'n_pos_fused', 'n_neg_fused', 'n_5p_reranked')}
        if ea.get('status') != 'applied' or not all(isinstance(S.get(n), dict) for n in _C2_NEURAL):
            raise RuntimeError(f"e160 member scores unusable (status {ea.get('status')!r})")
        final = {m: [t for t in x.split(';') if t] for m, x in zip(ids, sub.smiles)}
        formula, key = _c2_chem()
        lib = _c2_libmax(work, g)
        guard = C2_LIB_GUARD if rerun else None
        guard_b = lib_guard_b if rerun else None

        v80_by_mid, fp5_by_mid, s2fp_nb_by_mid, s2s_tta_by_mid = {}, {}, {}, {}
        if en_arm_b:
            w_p = _c2_Path(work)
            for _nf_name in ('neural_candidate_features.parquet', 'outsider_neural_features.parquet'):
                _nf_p = w_p / _nf_name
                if _nf_p.is_file():
                    _nf = _c2pd.read_parquet(_nf_p)
                    _vcol = 'v80_score' if 'v80_score' in _nf.columns else ('neural_score' if 'neural_score' in _nf.columns else None)
                    _has_fp5 = 'fpnet5_score' in _nf.columns
                    for _r in _nf.itertuples(index=False):
                        _m = str(_r.molecule_id)
                        _sm = str(_r.smiles)
                        if _vcol is not None:
                            _vv = _psv3._safe_float(getattr(_r, _vcol, float('nan')))
                            if _vv == _vv:
                                v80_by_mid.setdefault(_m, {})[_sm] = _vv
                        if _has_fp5:
                            _fv = _psv3._safe_float(getattr(_r, 'fpnet5_score', float('nan')))
                            if _fv == _fv:
                                fp5_by_mid.setdefault(_m, {})[_sm] = _fv
            _q_p = w_p / 'effective_query_spectra.parquet'
            _inp_r = g.get('INPUT', '/kaggle/input')
            if _q_p.is_file():
                _out_p = w_p / 'outsider_neural_features.parquet'
                _out_df = _c2pd.read_parquet(_out_p) if _out_p.is_file() else None
                _enr = _psv3.collect_v3_enrichments(
                    w_p, _inp_r, final, _out_df, _q_p, lib_max_by_mid=lib,
                    enable_spec2smiles=bool(g.get('ENABLE_OPT_SPEC2SMILES', True)),
                    enable_spec2fp=bool(g.get('ENABLE_OPT_SPEC2FP', True)),
                    enable_dreams=bool(g.get('ENABLE_OPT_DREAMS', True)),
                    beam_size=int(g.get('SPEC2SMILES_BEAM_SIZE', 12)),
                    device='cuda',
                )
                s2fp_nb_by_mid = _enr.get('s2fp_nb_by_mid') or {}
                s2s_tta_by_mid = _enr.get('s2s_tta_by_mid') or {}

        updated_lists, swap_audit = _psv3.calibrated_rank1_swap(
            final, S, lib_max_by_mid=lib, arms=arms, cap=cap, lib_guard=guard,
            min_agreed_a=float(g.get('C2_MIN_AGREED_A', 0.0)),
            min_fused_b=float(g.get('C2_MIN_FUSED_B', 0.40)),
            min_v80fp_margin_a=float(g.get('C2_MIN_V80FP_MARGIN_A', -0.05)),
            min_v80fp_margin_b=float(g.get('C2_MIN_V80FP_MARGIN_B', 0.15)),
            enable_arm_b=en_arm_b, cap_b=cap_b, lib_guard_b=guard_b,
            v80_by_mid=v80_by_mid, fp5_by_mid=fp5_by_mid,
            s2fp_nb_by_mid=s2fp_nb_by_mid, s2s_tta_by_mid=s2s_tta_by_mid,
            formula_fn=formula, key_fn=key,
        )
        audit['swap'] = {k: v for k, v in swap_audit.items() if k != 'events'}
        audit['fired'] = swap_audit.get('events', [])
        if not audit['fired']:
            raise _C2Abort(f'arms {swap_audit.get("arms", arms)}: no molecule fired')
    except _C2Abort as ex:
        reason = str(ex)
    except Exception:
        if not rerun:
            raise
        reason = 'error: ' + _c2tb.format_exc()[-1500:]
    if reason is not None or updated_lists is None:
        out = list(sub.smiles)
        n_changed = 0
    else:
        out = [';'.join(updated_lists[m]) for m in ids]
        n_changed = int(sum(a != b for a, b in zip(sub.smiles, out)))
    res = sub.assign(smiles=out)
    assert len(res) == len(sub) and list(res.molecule_id) == list(sub.molecule_id)
    for _a, _b in zip(sub.smiles, res.smiles):
        _la, _lb = _a.split(';'), _b.split(';')
        assert _c2c.Counter(_la) == _c2c.Counter(_lb), (_a[:80], _b[:80])
        if _a != _b:
            assert len(set(_lb)) == len(_lb) and all(_lb), _b[:80]
    audit.update(changed=n_changed, fallback_unchanged=reason is not None, reason=reason, seconds=round(_c2t.time() - t0, 1))
    _c2j.dump(audit, open(_c2o.path.join(work, 'c2_private_safe_audit.json'), 'w'), indent=1, default=str)
    if not rerun:
        res.to_csv(_c2o.path.join(work, 'c2_real_dryrun.csv'), index=False)
        print(f'[c2-psv3] commit dry run ok (submission.csv unchanged): would fire {n_changed} | reason {reason}', flush=True)
        return audit
    if n_changed == 0:
        print(f'[c2-psv3] NO CHANGE (list kept): {reason}', flush=True)
        return audit
    sub.to_csv(_c2o.path.join(work, 'submission_pre_c2probe.csv'), index=False)
    tmp = sub_path + '.c2_tmp'
    res.to_csv(tmp, index=False)
    assert _c2pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(res)
    _c2o.replace(tmp, sub_path)
    print(f'[c2-psv3] swap written: fires {n_changed} | {audit.get("swap")}', flush=True)
    return audit"""

    body = patch_unique(body, anchor_run, repl_run, "Cell41 _c2_run")
    nb.cells[idx]["source"] = encode_cell_source(kind, body, meta)

    post_c2_src = """# ── Post-C2 Strictly KEEP1 5-Fold LightGBM Meta-Reranker + v3 Late-Stage Awareness (Ranks 2-25 Only) ──
import json as _v3_json, os as _v3_os, shutil as _v3_shutil, sys as _v3_sys, time as _v3_time, traceback as _v3_tb
from pathlib import Path as _v3_Path
import pandas as _v3_pd

def _load_v3_lib_max(w, g):
    lm = {}
    fce_p = w / 'frozen_candidate_evidence.parquet'
    if fce_p.is_file():
        ev = _v3_pd.read_parquet(fce_p, columns=['molecule_id', 'library_max'])
        lm = {str(k): float(v) for k, v in ev.groupby('molecule_id')['library_max'].max().items()}
    lg = g.get('LIB_MAX')
    if isinstance(lg, dict):
        for k, v in lg.items():
            lm[str(k)] = max(lm.get(str(k), 0.0), float(v))
    return lm

def _run_v3_post_c2_meta(work='/kaggle/working'):
    if '/kaggle/working' not in _v3_sys.path:
        _v3_sys.path.insert(0, '/kaggle/working')
    import private_safe_v3 as _psv3
    g = globals()
    t0 = _v3_time.time()
    w = _v3_Path(work)
    sub_p = w / 'submission.csv'
    if not bool(g.get('ENABLE_META_RANK2_25', True)) or not bool(g.get('PIPELINE_DONE', False)):
        print('[v3-meta] skipped (disabled or commit dry-run)', flush=True)
        return {'status': 'skipped'}
    if (_v3_time.time() - float(g.get('NB_T0', t0))) / 3600.0 > 8.85:
        print('[v3-meta] skipped: session time guard', flush=True)
        return {'status': 'time_guard'}

    _v3_shutil.copyfile(sub_p, w / 'submission_pre_v3_meta.csv')
    sub = _v3_pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    lists_by_mid = {str(m): [s.strip() for s in str(x).split(';') if s.strip()] for m, x in zip(sub['molecule_id'], sub['smiles'])}

    base_p = w / 'neural_candidate_features.parquet'
    out_p = w / 'outsider_neural_features.parquet'
    q_p = w / 'effective_query_spectra.parquet'
    base_df = _v3_pd.read_parquet(base_p) if base_p.is_file() else None
    out_df = _v3_pd.read_parquet(out_p) if out_p.is_file() else None
    q_df = _v3_pd.read_parquet(q_p) if q_p.is_file() else None

    priors = _psv3.load_enriched_priors(INPUT)
    units_idx = _psv3.preindex_pool_units(INPUT, alias_map=priors.get('alias')) if bool(g.get('ENABLE_POOL_UNITS', True)) else None
    iso_map = _psv3.load_formula_isomers_map(INPUT)
    lib_max_by_mid = _load_v3_lib_max(w, g)

    # Optional Stage 07 Spec2Smiles (+ KV beam on lib < 0.70), Stage 05b Spec2FP, and multi-replicate DreaMS
    enr = {}
    if q_p.is_file() and (
        bool(g.get('ENABLE_OPT_SPEC2SMILES', True))
        or bool(g.get('ENABLE_OPT_SPEC2FP', True))
        or bool(g.get('ENABLE_OPT_DREAMS', True))
    ):
        enr = _psv3.collect_v3_enrichments(
            w, INPUT, lists_by_mid, out_df, q_p,
            lib_max_by_mid=lib_max_by_mid,
            enable_spec2smiles=bool(g.get('ENABLE_OPT_SPEC2SMILES', True)),
            enable_spec2fp=bool(g.get('ENABLE_OPT_SPEC2FP', True)),
            enable_dreams=bool(g.get('ENABLE_OPT_DREAMS', True)),
            beam_size=int(g.get('SPEC2SMILES_BEAM_SIZE', 12)),
            device='cuda',
        )
        print('[v3-meta] enrichments:', enr.get('reports'), 'cached=', enr.get('cached'), flush=True)

    # Score newly injected Spec2Smiles de novo candidates through OURS_BUNDLE (v80) + 5-fold FPNet5
    dn_df = enr.get('denovo_df')
    if dn_df is not None and len(dn_df) and q_p.is_file():
        _dn_ev = dn_df[['molecule_id', 'smiles', 'ik14']].drop_duplicates(['molecule_id', 'smiles']).copy()
        _dn_ev['baseline_rank'] = 999
        _dn_ev['source'] = 's2s_denovo'
        _dn_ev['cand_source'] = 's2s_denovo'
        _dn_ev_p = w / '_v3_denovo_evidence.parquet'
        _dn_nf_p = w / '_v3_denovo_neural_features.parquet'
        _dn_ev.to_parquet(_dn_ev_p, index=False)
        _dn_scored = None
        try:
            if 'CODE' in g and 'OURS_BUNDLE' in g and callable(g.get('run_stage')):
                g['run_stage'](
                    [_v3_sys.executable, g['CODE'] / 'neural_scores.py', g['OURS_BUNDLE'], 'final_model.pt',
                     _dn_ev_p, q_p, _dn_nf_p, 'cuda'],
                    w / 'v3_denovo_v80.log', 'Neural scorer · Spec2Smiles de novo (ours)', quiet=True,
                )
                if _dn_nf_p.is_file():
                    _dn_scored = _v3_pd.read_parquet(_dn_nf_p)
                    _dn_scored['v80_score'] = _dn_scored['neural_score'].astype(float)
                    _dn_scored['source'] = 's2s_denovo'
        except Exception as _dn_v80_exc:
            print('[v3-meta] de novo v80 scoring note:', repr(_dn_v80_exc)[:200], flush=True)
        if _dn_scored is None:
            _dn_scored = _dn_ev[['molecule_id', 'smiles', 'source']].copy()
        else:
            try:
                _fp5_info = _psv3.discover_fpnet_5fold(INPUT)
                if bool(g.get('ENABLE_FPNET5', True)) and _fp5_info.get('fold_paths') and _fp5_info.get('fp_bits_path') and _fp5_info.get('casmi_code_dir'):
                    _dn_scored.to_parquet(_dn_nf_p, index=False)
                    _psv3.run_fpnet5_subprocess(
                        w, INPUT, _dn_nf_p, q_p, _dn_nf_p,
                        weight_v80=float(g.get('W_V80', 0.35)),
                        weight_fpnet5=float(g.get('W_FPNET5', 0.65)),
                        device='cuda', timeout_s=300.0, overwrite_neural_score=False,
                    )
                    _dn_scored = _v3_pd.read_parquet(_dn_nf_p)
            except Exception as _dn_fp5_exc:
                print('[v3-meta] de novo fpnet5 scoring note:', repr(_dn_fp5_exc)[:200], flush=True)
        out_df = _v3_pd.concat([out_df, _dn_scored], ignore_index=True) if (out_df is not None and len(out_df)) else _dn_scored

    updated, stats = _psv3.rerank_post_c2_keep1(
        lists_by_mid,
        base_features_df=base_df,
        outsider_features_df=out_df,
        queries_df=q_df,
        priors=priors,
        units_index=units_idx,
        formula_isomers=iso_map,
        spec2fp_scores=enr.get('s2fp_map') or {},
        dreams_cos_map=enr.get('drm_map') or {},
        e160_state=g.get('_C2_E160_STATE'),
        s2fp_features=enr.get('s2fp_features') or {},
        s2s_features=enr.get('s2s_features') or {},
        pos_alpha=float(g.get('META_POS_ALPHA', 0.55)),
        gbdt_w=float(g.get('META_GBDT_W', 0.85)),
        spec2fp_w=float(g.get('META_SPEC2FP_W', 0.25)),
        s2fp_nb_w=float(g.get('META_S2FP_NB_W', 0.25)),
        s2s_w=float(g.get('META_S2S_W', 0.25)),
        dreams_w=float(g.get('META_DREAMS_W', 0.20)),
        isomer_pen_w=float(g.get('META_ISOMER_PEN_W', 0.05)),
        tail_rescue_slots=int(g.get('META_TAIL_RESCUE_SLOTS', 2)),
        tail_min_z_gbdt=float(g.get('META_TAIL_MIN_Z_GBDT', 0.75)),
        guard_ranks_2_4=bool(g.get('GUARD_RANKS_2_4', True)),
        e160_strong_z=float(g.get('E160_STRONG_Z', 0.50)),
        upper_rescue_cap=int(g.get('UPPER_RESCUE_CAP', 3)),
        max_outsider_ppm=float(g.get('MAX_OUTSIDER_PPM', 8.0)),
        max_elem_scaled_loss=float(g.get('OUTSIDER_MAX_ELEM_SCALED_LOSS', 0.35)),
    )

    new_smiles = [';'.join(updated[str(m)][:25]) for m in sub['molecule_id']]
    res = sub.assign(smiles=new_smiles)
    assert len(res) == len(sub) and res['molecule_id'].tolist() == sub['molecule_id'].tolist()
    for orig_s, new_s in zip(sub['smiles'], res['smiles']):
        oa = orig_s.split(';')
        na = new_s.split(';')
        assert 1 <= len(na) <= 25 and len(set(na)) == len(na) and all(na)
        if oa[0] not in _psv3._C2_BAD_SMILES:
            assert na[0] == oa[0], f'KEEP1 violated: {oa[0]} -> {na[0]}'

    tmp_p = w / 'submission.v3meta.tmp.csv'
    res.to_csv(tmp_p, index=False)
    assert _v3_pd.read_csv(tmp_p, dtype=str, keep_default_na=False).equals(res)
    _v3_os.replace(tmp_p, sub_p)
    stats['seconds'] = round(_v3_time.time() - t0, 1)
    (w / 'v3_meta_rerank_audit.json').write_text(_v3_json.dumps(stats, indent=2))
    print('[v3-meta] applied:', _v3_json.dumps(stats), flush=True)
    return stats

try:
    V3_META_AUDIT = _run_v3_post_c2_meta(str(ROOT) if 'ROOT' in globals() else '/kaggle/working')
except Exception as _v3m_exc:
    _v3_tb.print_exc()
    _bak_p = _v3_Path(str(ROOT) if 'ROOT' in globals() else '/kaggle/working') / 'submission_pre_v3_meta.csv'
    _sub_p = _v3_Path(str(ROOT) if 'ROOT' in globals() else '/kaggle/working') / 'submission.csv'
    if _bak_p.is_file():
        _v3_shutil.copyfile(_bak_p, _sub_p)
    if not globals().get('IS_RERUN', False):
        raise
    print('[v3-meta] failed closed in scoring rerun; kept pre-meta submission.csv:', repr(_v3m_exc)[:300], flush=True)
"""
    ast.parse(post_c2_src)
    nb.cells.insert(idx + 1, nbformat.v4.new_code_cell(post_c2_src))


def validate_all_cells(nb: nbformat.NotebookNode) -> Tuple[int, int]:
    """Validate nbformat schema, parse every code cell, and enforce < 1 MB Kaggle limit."""
    nbformat.validate(nb)
    checked = 0
    total_src_bytes = 0
    for idx, cell in enumerate(nb.cells):
        src = cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])
        total_src_bytes += len(src.encode("utf-8"))
        if cell["cell_type"] != "code":
            continue
        if src.startswith("%%writefile "):
            body = src.split("\n", 1)[1] if "\n" in src else ""
            ast.parse(body, filename=f"cell_{idx}_writefile")
        else:
            ast.parse(src, filename=f"cell_{idx}")
        kind, decoded, _ = decode_cell_source(src)
        if kind != "plain":
            ast.parse(decoded, filename=f"cell_{idx}_{kind}_decoded")
        checked += 1
    assert total_src_bytes < KAGGLE_MAX_SRC_BYTES, (
        f"Notebook source {total_src_bytes} bytes exceeds Kaggle 1MB limit ({KAGGLE_MAX_SRC_BYTES})"
    )
    return checked, total_src_bytes


def build_notebook(
    donor_path: Path = DONOR_NB,
    psv3_path: Path = PSV3_SRC_PATH,
    out_path: Path = OUT_NB,
) -> Path:
    """Build parallel/casmi26_private_safe_v3.ipynb deterministically and validate all cells."""
    psv3_src = psv3_path.read_text(encoding="utf-8")
    ast.parse(psv3_src)

    donor_bytes_before = donor_path.read_bytes()
    nb = nbformat.read(str(donor_path), as_version=4)

    _patch_banner(nb)
    _patch_config_and_stage_module(nb)
    _patch_cell10_neural_and_superpool(nb)
    _patch_cell14_starved_fill_and_keying(nb)
    _patch_cell18_extlib(nb)
    _patch_cell22_uniq_and_keyers(nb)
    _patch_cell37_e160(nb)
    _patch_cell39_strat(nb)
    _patch_cell41_c2_and_append_v3_rerank(nb)

    n_code, total_bytes = validate_all_cells(nb)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, str(out_path))
    assert donor_path.read_bytes() == donor_bytes_before, "Donor notebook modified!"
    print(
        f"Built and validated {out_path} ({len(nb.cells)} cells, {n_code} code cells AST-verified, "
        f"{total_bytes} source bytes)"
    )
    return out_path


if __name__ == "__main__":
    build_notebook()
