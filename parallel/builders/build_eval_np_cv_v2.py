"""
Builder script to generate and statically validate parallel/eval_np_cv_v2.ipynb.
Enforces:
- nbformat.validate schema compliance
- ast.parse Python validity on every code cell
- Strict line count limit (<60 lines per code cell)
"""
import ast
import textwrap
from pathlib import Path
import nbformat as nbf

PARALLEL_DIR = Path(__file__).resolve().parents[1]


def build_notebook():
    nb = nbf.v4.new_notebook()
    cells = []

    def md(s: str):
        cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(s).strip()))

    def code(s: str, check_ast: bool = True, check_len: bool = True):
        s = textwrap.dedent(s).strip()
        if check_ast:
            code_lines = [
                line for line in s.splitlines()
                if not line.strip().startswith("!") and not line.strip().startswith("%")
            ]
            if code_lines:
                ast.parse("\n".join(code_lines))
        if check_len:
            n_lines = len(s.splitlines())
            assert n_lines < 60, f"Cell has {n_lines} lines (must be < 60):\n{s[:150]}"
        cells.append(nbf.v4.new_code_cell(s))

    # Cell 0: Title Markdown
    md("""
    # Leak-Free Natural-Product Cross-Validation & OOF Feature Pipeline (v2)

    Dedicated to natural-product CV (`fold0_np_all`, `fold0_np_verified`, and `np_panel_250`), fixing all 6 Kaggle diagnostic bugs:
    1. **Real NP Scope**: Skips the 36,583 synthetic `enveda-180` queries; builds `fold0_np_all`, `fold0_np_verified` (`natural_products` + `coconut_index`), and `np_panel_250`, with top-level `MAX_QUERIES = None` (`2000` for a ~3-min speed check).
    2. **v80 Discovery & SHA-256 Guard**: Excludes `"kit_staged"`, loads `casmi_spectrum_model_ours_v80/final_model.pt`, and asserts `SHA-256(v1_model) != SHA-256(v80_model)`.
    3. **SuperPool & 3-Tier Recall**: Supports `smiles_coconut`, `inchikey14`/`ik14`/`scorer_key`, `mono_mass`, and `pc_mass.npy` + `pc_ik14.npy` (`dtype=|S14`) matching both canonical & raw `inchikey14`.
    4. **FPNet Fold-0**: Loads architecture from `eval_ckpt.py` inside `casmi26-fold-safe-fpnet` safely via `ModelBank`/`ast`/`importlib` and scores top-`FPNET_SHORTLIST_K` (160) union shortlist (top-128 v80 + top-64 v1) on GPU.
    5. **DreaMS kNN**: Embeds non-`enveda-180` queries on GPU via `dreams_minimal_model.py` (`load_model` + `preprocess_batch` + `embed_preprocessed`) + `embedding_model_state_dict.pt`, joins `Enveda180_DreaMS_index.parquet` excluding `fold0_train_idxs` and `q_train_idx`.
    6. **pool_units & Top-64 OOF Export**: Excludes `"source_row"` and `"valid_structure"` from `unit_cols` and streams top-64 union OOF candidates/query every 2,000 queries to `/kaggle/working/cv_oof_features_np_fold0.parquet`.

    **Environment**: Kaggle GPU (T4 x2 / P100), Internet OFF. Expected runtime: ~1.5-2h full run (`MAX_QUERIES=None`), or ~3 min (`MAX_QUERIES=2000`).
    """)

    # Cell 1: Top-Level Config
    code("""
    # Cell 1: Top-Level Configuration
    MAX_QUERIES = None          # Full 18,523-query run; set 2000 for a ~3-min speed check
    FPNET_SHORTLIST_K = 160     # Union shortlist: top-128 by v80 ∪ top-64 by v1 capped at 160
    SMOKE_TEST = False          # Set True for CPU-only synthetic verification without attached assets

    CFG = {
        "SEED": 42,
        "MAX_QUERIES": MAX_QUERIES,
        "FPNET_SHORTLIST_K": FPNET_SHORTLIST_K,
        "SMOKE_TEST": SMOKE_TEST,
        "N_BOOTSTRAP": 1000,
        "PPM_TOLERANCE": 10.0,
        "OOF_TOP_K": 64,
        "OUTPUT_DIR": "/kaggle/working",
        "CACHE_DIR": "/kaggle/working/np_cv_v2_cache",
    }
    import os, random, numpy as np, torch
    random.seed(CFG["SEED"])
    np.random.seed(CFG["SEED"])
    torch.manual_seed(CFG["SEED"])
    os.makedirs(CFG["OUTPUT_DIR"], exist_ok=True)
    os.makedirs(CFG["CACHE_DIR"], exist_ok=True)
    print("Config initialized:", CFG)
    """)

    # Cell 2: Offline RDKit Setup & Environment Report
    code("""
    # Cell 2: Offline RDKit Setup & Environment Report
    import sys, glob, subprocess
    from pathlib import Path

    def _ensure_rdkit():
        try:
            import rdkit
            return rdkit.__version__, "preinstalled"
        except ImportError:
            pass
        py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
        whls = sorted(
            glob.glob("/kaggle/input/**/rdkit*.whl", recursive=True),
            key=lambda p: (py_tag not in p, "2026.3.3" not in p, len(p)),
        )
        if whls:
            res = subprocess.run(
                [sys.executable, "-m", "pip", "install", "--no-index", "--find-links", str(Path(whls[0]).parent), whls[0]],
                capture_output=True, text=True,
            )
            if res.returncode == 0:
                import rdkit
                return rdkit.__version__, f"offline:{Path(whls[0]).name}"
        res_pip = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "rdkit==2026.3.3"],
            capture_output=True, text=True,
        )
        if res_pip.returncode == 0:
            import rdkit
            return rdkit.__version__, "pip:rdkit==2026.3.3"
        raise RuntimeError("RDKit is missing; offline wheel and pip fallback failed.")

    rdkit_ver, rdkit_src = _ensure_rdkit()
    gpu_info = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-only"
    print(f"Python {sys.version.split()[0]} | Torch {torch.__version__} | Device: {gpu_info} | RDKit {rdkit_ver} ({rdkit_src})")
    """)

    # Cell 3+: Embed eval_np_cv_v2.py into /kaggle/working/eval_np_cv_v2.py
    md("""
    ## Embedded `eval_np_cv_v2.py` Module
    Writes the self-contained module to `/kaggle/working/eval_np_cv_v2.py` so Kaggle "Run All" needs no external repo imports.
    """)
    source = (PARALLEL_DIR / "src" / "eval_np_cv_v2.py").read_text(encoding="utf-8")
    ast.parse(source)
    code(
        "import pathlib\n"
        "module_path = pathlib.Path('/kaggle/working/eval_np_cv_v2.py')\n"
        "module_path.write_text('', encoding='utf-8')"
    )
    lines = source.splitlines(keepends=True)
    for i in range(0, len(lines), 45):
        fragment = "\n".join(repr(s) for s in lines[i:i + 45])
        code(
            "fragment = (\n" + fragment + "\n)\n"
            "with module_path.open('a', encoding='utf-8') as stream:\n"
            "    stream.write(fragment)"
        )

    # Cell: Imports, Tautomer Check, Asset Discovery & SHA-256 Guard
    code("""
    # Imports, Tautomer Canonicalizer Check & Asset Discovery
    import sys, json, time, gc
    from pathlib import Path
    import pandas as pd, numpy as np
    sys.path.insert(0, "/kaggle/working")
    import eval_np_cv_v2 as npcv

    k_key = npcv.canon_ik14("CC(=O)CC(=O)C")
    e_key = npcv.canon_ik14("CC(=O)C=C(O)C")
    assert k_key == e_key and len(k_key) == 14, f"Tautomer invariant failed: {k_key} vs {e_key}"
    print(f"Tautomer canonicalizer verified: {k_key}")

    ASSETS = npcv.discover_all_assets()
    for key, path in ASSETS.items():
        if path:
            sz = round(Path(path).stat().st_size / 1e6, 2)
            print(f"  {key:18s} -> [FOUND] {path} ({sz} MB)")
        else:
            print(f"  {key:18s} -> [NOT ATTACHED]")

    if not CFG["SMOKE_TEST"] and ASSETS.get("v1_model") and ASSETS.get("v80_model"):
        v1_sha, v80_sha = npcv.verify_distinct_checkpoints(ASSETS["v1_model"], ASSETS["v80_model"])
    else:
        v1_sha, v80_sha = "smoke_v1", "smoke_v80"
    """)

    # Cell: Load NP Slices (fold0_np_all, fold0_np_verified, np_panel_250)
    code("""
    # Load Leak-Free NP Evaluation Slices (Skipping Synthetic enveda-180)
    np_verified_keys, np_aux_flags = npcv.load_np_verified_keys(
        nat_prod_path=ASSETS.get("nat_prod"), coconut_path=ASSETS.get("coconut")
    )
    print(f"Verified NP reference keys loaded: {len(np_verified_keys):,}")

    if not CFG["SMOKE_TEST"] and ASSETS["train"] and (ASSETS["folds"] or ASSETS["splits"]):
        fold_p = ASSETS["folds"] or ASSETS["splits"]
        folds_df = pd.read_parquet(fold_p) if fold_p.endswith(".parquet") else pd.read_csv(fold_p)
        panel_df = pd.read_parquet(ASSETS["panel"]) if ASSETS.get("panel") else None
        p_keys = set(panel_df["molecule"].dropna().astype(str).str[:14]) if (panel_df is not None and "molecule" in panel_df.columns) else None
        f0_raw, panel_spec_raw = npcv.load_fold0_np_train_streamed(ASSETS["train"], folds_df, panel_keys=p_keys)
        fold0_train_idxs = npcv.extract_fold0_train_idxs(folds_df, f0_raw)
        e180_only_keys = npcv.extract_e180_only_keys(ASSETS["train"])
        slices = npcv.load_np_evaluation_slices(
            f0_raw, folds_df, panel_df=panel_df, panel_spectra_df=panel_spec_raw,
            np_verified_keys=np_verified_keys, max_queries=CFG["MAX_QUERIES"],
        )
        del f0_raw, panel_spec_raw; gc.collect()
    else:
        print("[Notice] Using synthetic CPU fixture (SMOKE_TEST=True).")
        syn_df = pd.DataFrame({
            "molecule_id": [f"m_{i:03d}" for i in range(12)],
            "smiles": ["CCO", "CC(=O)O", "CCN", "c1ccccc1O", "CC(=O)C", "c1ccncc1"] * 2,
            "precursor_mz": [47.049, 61.028, 46.065, 95.049, 59.049, 80.049] * 2,
            "adduct": ["[M+H]+"] * 12, "polarity": ["positive"] * 12,
            "ingest_lib": ["gnps", "enveda-180", "massbank", "pluskal_ms2", "riken", "enveda-np-examples"] * 2,
            "fold_identity": [0] * 12,
            "ms2_mzs": [[25.0, 35.0, 42.0]] * 12,
            "ms2_normalized_intensities": [[0.4, 0.8, 1.0]] * 12,
        })
        np_verified_keys.update(npcv.canon_ik14(s) for s in ["CCO", "CCN", "c1ccccc1O"])
        e180_only_keys = {npcv.canon_ik14("CC(=O)O")}
        fold0_train_idxs = set()
        slices = npcv.load_np_evaluation_slices(
            syn_df, syn_df, panel_df=syn_df[syn_df["ingest_lib"] == "enveda-np-examples"],
            np_verified_keys=np_verified_keys, max_queries=CFG["MAX_QUERIES"],
        )

    f0_np_all = slices["fold0_np_all"]
    f0_np_ver = slices["fold0_np_verified"]
    np_panel = slices["np_panel_250"]
    print(f"  fold0_np_all     : {len(f0_np_all):,} molecules | fold0_train_idxs: {len(fold0_train_idxs):,}")
    print(f"  fold0_np_verified: {len(f0_np_ver):,} molecules | np_panel_250: {len(np_panel):,} molecules | e180_only: {len(e180_only_keys):,}")

    fpnet_train_keys = npcv.load_fpnet_train_keys(ASSETS.get("fpnet_f0"))
    if fpnet_train_keys:
        npcv.assert_fpnet_leak_free(f0_np_all, fpnet_train_keys)
    """)

    # Cell: SuperPool Assembly & 3-Tier Recall Audit
    code("""
    # Assemble SuperPool (Incl. coconut_index smiles_coconut) & 3-Tier Recall Audit
    all_queries_for_mass = pd.concat([f0_np_all, np_panel], ignore_index=True) if len(np_panel) > 0 else f0_np_all
    if not CFG["SMOKE_TEST"] and ASSETS.get("v2_pool"):
        v2_meta = pd.read_parquet(ASSETS["v2_pool"])
        v2_pool = npcv.build_candidate_pool(v2_meta)
        supp_paths = [ASSETS[k] for k in ["nat_prod", "coconut", "ext_mass", "delta_pc", "growth_pc"] if ASSETS.get(k)]
        superpool = npcv.assemble_casmi_superpool(v2_meta, supp_paths, queries_df=all_queries_for_mass)
        del v2_meta
    else:
        mock_p = pd.DataFrame({
            "mono_mass": [46.0418, 60.0211, 45.0578, 94.0418, 58.0418, 79.0418],
            "inchikey14": [npcv.canon_ik14(s) for s in ["CCO", "CC(=O)O", "CCN", "c1ccccc1O", "CC(=O)C", "c1ccncc1"]],
            "smiles_coconut": ["CCO", "CC(=O)O", "CCN", "c1ccccc1O", "CC(=O)C", "c1ccncc1"],
            "src": ["coconut"] * 6,
        })
        v2_pool = npcv.build_candidate_pool(mock_p)
        superpool = v2_pool

    print(f"Candidate Pools Ready | v2_pool: {v2_pool.size:,} | SuperPool: {superpool.size:,}")
    pc_m, pc_k = ASSETS.get("pc_mass"), ASSETS.get("pc_keys")
    pool_recalls = {}
    pool_recalls["fold0_np_all"] = npcv.audit_3tier_pool_recall(
        f0_np_all, v2_pool, superpool, pc_mass_path=pc_m, pc_keys_path=pc_k, ppm=CFG["PPM_TOLERANCE"]
    )
    if len(f0_np_ver) > 0:
        pool_recalls["fold0_np_verified"] = npcv.slice_3tier_recall_audit(pool_recalls["fold0_np_all"], f0_np_ver)
    if len(np_panel) > 0:
        pool_recalls["np_panel_250"] = npcv.audit_3tier_pool_recall(
            np_panel, v2_pool, superpool, pc_mass_path=pc_m, pc_keys_path=pc_k, ppm=CFG["PPM_TOLERANCE"]
        )
    for sname, rec in pool_recalls.items():
        print(f"  [{sname}] N={rec['queries']} | T1(v2)={rec['tier1_v2_recall']}% | T2(SP)={rec['tier2_superpool_recall']}% | T3(PC)={rec['tier3_pubchem_recall']}% | Starved<50={rec['starved_under_50']}")

    del v2_pool, all_queries_for_mass
    gc.collect()
    """)

    # Cell: Load Popularity Table, Shared Eval Context & Score fold0_np_all
    code("""
    # Load Popularity Table, Shared Eval Context & Score fold0_np_all
    pop_table = npcv.load_popularity_prior_table(
        ASSETS.get("popularity"), allowed_keys=superpool.key_set, nat_prod_path=ASSETS.get("nat_prod")
    )
    print(f"Loaded popularity rows: {len(pop_table['raw_to_idx']):,}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    all_dreams_q = pd.concat([f0_np_all, np_panel], ignore_index=True) if len(np_panel) > 0 else f0_np_all
    eval_ctx = npcv.load_eval_context(
        ASSETS, superpool, queries_for_dreams=all_dreams_q, device=device, smoke_test=CFG["SMOKE_TEST"]
    )
    del all_dreams_q

    t0 = time.time()
    oof_path = Path(CFG["OUTPUT_DIR"]) / "cv_oof_features_np_fold0.parquet"
    ch_preds_all, ch_scores_all, oof_res = npcv.run_np_channel_evaluations(
        f0_np_all, superpool, ASSETS, pop_table,
        e180_only_keys=e180_only_keys, np_aux_flags=np_aux_flags,
        device=device, smoke_test=CFG["SMOKE_TEST"],
        oof_top_k=CFG["OOF_TOP_K"], ppm=CFG["PPM_TOLERANCE"], eval_ctx=eval_ctx,
        fpnet_shortlist_k=CFG["FPNET_SHORTLIST_K"], fold0_train_idxs=fold0_train_idxs,
        oof_output_path=oof_path,
    )
    n_oof_rows = oof_res["rows_written"] if isinstance(oof_res, dict) else len(oof_res)
    print(f"fold0_np_all scoring completed in {time.time() - t0:.1f}s | OOF rows: {n_oof_rows:,}")
    """)

    # Cell: Score np_panel_250 (reusing shared eval_ctx)
    code("""
    # Score np_panel_250 Secondary Benchmark (reusing shared eval_ctx)
    if len(np_panel) > 0:
        t0_p = time.time()
        ch_preds_panel, _, _ = npcv.run_np_channel_evaluations(
            np_panel, superpool, ASSETS, pop_table,
            e180_only_keys=e180_only_keys, np_aux_flags=np_aux_flags,
            device=device, smoke_test=CFG["SMOKE_TEST"],
            oof_top_k=CFG["OOF_TOP_K"], ppm=CFG["PPM_TOLERANCE"], eval_ctx=eval_ctx,
            fpnet_shortlist_k=CFG["FPNET_SHORTLIST_K"], fold0_train_idxs=fold0_train_idxs,
        )
        print(f"np_panel_250 scoring completed in {time.time() - t0_p:.1f}s")
    else:
        ch_preds_panel = {}
    """)

    # Cell: Scorecards (fold0_np_all, fold0_np_verified, np_panel_250) + Complementarity/Spearman
    code("""
    # Compile Scorecards on fold0_np_all, fold0_np_verified & np_panel_250
    truths_all = dict(zip(f0_np_all["molecule_id"].astype(str), f0_np_all["true_ik14"].astype(str)))
    truths_ver = dict(zip(f0_np_ver["molecule_id"].astype(str), f0_np_ver["true_ik14"].astype(str)))
    truths_panel = dict(zip(np_panel["molecule_id"].astype(str), np_panel["true_ik14"].astype(str))) if len(np_panel) > 0 else {}

    scorecards = {}
    for label, preds_src, tr_map in [
        ("fold0_np_all", ch_preds_all, truths_all),
        ("fold0_np_verified", ch_preds_all, truths_ver),
        ("np_panel_250", ch_preds_panel, truths_panel),
    ]:
        if tr_map and preds_src:
            sc_df = npcv.compile_scorecard_table(preds_src, tr_map, n_boot=CFG["N_BOOTSTRAP"], seed=CFG["SEED"])
            scorecards[label] = sc_df
            print(f"\\n=== Scorecard: {label} (N={len(tr_map)}) ===")
            print(sc_df.to_string(index=False))

    comp_df = npcv.compute_complementarity_matrix(ch_preds_all, truths_all)
    spearman_df = npcv.compute_spearman_correlation(ch_scores_all)
    print("\\n=== Top-25 Complementarity (fold0_np_all) ===")
    print(comp_df.to_string())
    print("\\n=== Spearman Correlation ===")
    print(spearman_df.to_string())
    """)

    # Cell: Export Top-64 OOF Parquet, JSON Report & Sanity Assertions
    code("""
    # Verify Streamed OOF Parquet & Export JSON Report + Sanity Checks
    if isinstance(oof_res, list):
        oof_df = npcv.export_oof_feature_table(oof_res, oof_path)
        n_oof_rows, oof_cols = len(oof_df), list(oof_df.columns)
    else:
        import pyarrow.parquet as _pq
        _pf = _pq.ParquetFile(oof_path)
        n_oof_rows, oof_cols = _pf.metadata.num_rows, list(_pf.schema_arrow.names)
    missing_cols = [c for c in npcv.OOF_REQUIRED_FEATURE_COLS if c not in oof_cols]
    assert not missing_cols, f"Missing required OOF columns: {missing_cols}"
    print(f"[SAVED] Top-{CFG['OOF_TOP_K']} OOF table -> {oof_path} ({n_oof_rows:,} rows, {len(oof_cols)} cols)")

    rep_path = Path(CFG["OUTPUT_DIR"]) / "cv_np_v2_report.json"
    env_info = {
        "rdkit": npcv.RDKIT_VER, "numpy": np.__version__, "pandas": pd.__version__,
        "torch": torch.__version__, "cuda": torch.cuda.is_available(),
        "v1_sha256": v1_sha, "v80_sha256": v80_sha,
    }
    slice_summaries = {
        "fold0_np_all": len(f0_np_all),
        "fold0_np_verified": len(f0_np_ver),
        "np_panel_250": len(np_panel),
        "ingest_libs": f0_np_all["ingest_lib"].value_counts().to_dict() if len(f0_np_all) > 0 else {},
    }
    npcv.generate_cv_report(env_info, slice_summaries, pool_recalls, scorecards, comp_df, spearman_df, rep_path)
    assert oof_path.is_file() and rep_path.is_file()
    print(f"[SAVED] Benchmark JSON report -> {rep_path}")
    """)

    nb.cells = cells
    return nb


def main():
    nb = build_notebook()
    nbf.validate(nb)
    out_path = PARALLEL_DIR / "eval_np_cv_v2.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Built and validated {out_path} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
