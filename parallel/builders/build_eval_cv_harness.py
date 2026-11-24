"""
Builder script to generate and statically validate notebooks/eval_cv_harness.ipynb.
Enforces:
- nbformat.validate schema compliance
- ast.parse Python validity on every code cell
- Strict line count limit (<60 lines per code cell)
"""
import ast
import json
import textwrap
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def build_notebook():
    nb = nbf.v4.new_notebook()
    cells = []

    def md(s):
        cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(s).strip()))

    def code(s, check_ast=True, check_len=True):
        s = textwrap.dedent(s).strip()
        if check_ast:
            code_lines = [
                line for line in s.splitlines()
                if not line.strip().startswith('!') and not line.strip().startswith('%')
            ]
            if code_lines:
                ast.parse('\n'.join(code_lines))
        if check_len:
            n_lines = len(s.splitlines())
            assert n_lines < 60, f"Cell has {n_lines} lines (must be < 60):\n{s[:150]}"
        cells.append(nbf.v4.new_code_cell(s))

    # Cell 0: Title Markdown
    md('''
    # 🔬 Strategy 2 Cross-Validation & Model Evaluation Harness
    **Comprehensive Benchmarking & Scorecard for Enveda CASMI 2026 (Strategy 2)**

    Evaluates and validates all components from the 0.487 SOTA pipeline and recent audits:
    1. **Leak-Free Splits**: `fold0_timstof` (Primary), `fold0_all` (Domain shift), and `np_panel_250` (Secondary benchmark) with molecule-level grouping.
    2. **Candidate Pool Ceiling**: Exact 3-Tier Recall@inf for `v2_pool`, `CASMI-SuperPool`, and PubChem Tier mmap fallback.
    3. **Real Model Scoring**: Solo `v1`, solo `v80`, `0.5*z(v1) + 0.5*z(v80)` ensemble on inside and outside pool candidates, `fpnet_fold0` (verified 0-leakage), DreaMS kNN, and Spec2Mol.
    4. **Prior & Rule Ablations**: Tautomer-canonical joining fix (+0.012 MRR), MeSH/synonyms (+0.008 MRR), glycosidic/acyl neutral loss rules.
    5. **OOF Feature Table**: Exports real candidate scores to `/kaggle/working/cv_oof_features_fold0.parquet` and structured `/kaggle/working/cv_harness_report.json`.
    ''')

    # Cell 1: Simple PyPI RDKit 2026.3.3 Install
    code('''
    # Cell 1: Simple PyPI RDKit 2026.3.3 Install
    !pip install -q rdkit==2026.3.3
    import rdkit
    print("RDKit:", rdkit.__version__)
    ''')

    # Cell 2: Configuration & Environment
    code('''
    # Cell 2: Harness Configuration
    CFG = {
        "SEED": 42,
        "MAX_QUERIES": None,       # Set to integer (e.g. 500) for fast run; None for full split
        "SMOKE_TEST": False,        # Set True for synthetic CPU smoke run without attached assets
        "N_BOOTSTRAP": 1000,        # Bootstrap resamples for 95% confidence intervals
        "PPM_TOLERANCE": 10.0,      # Monoisotopic mass tolerance
        "OUTPUT_DIR": "/kaggle/working",
        "CACHE_DIR": "/kaggle/working/cv_harness_cache",
    }
    import os, random, time, numpy as np, torch
    random.seed(CFG["SEED"])
    np.random.seed(CFG["SEED"])
    torch.manual_seed(CFG["SEED"])
    os.makedirs(CFG["OUTPUT_DIR"], exist_ok=True)
    os.makedirs(CFG["CACHE_DIR"], exist_ok=True)
    print("Configuration initialized:", CFG)
    ''')

    # Cell 3: Embed eval_cv_harness.py
    md('''
    ## Embedded Evaluation Harness Source
    Embeds `eval_cv_harness.py` directly into the working directory for self-contained execution.
    ''')
    source = (ROOT / 'src' / 'eval_cv_harness.py').read_text(encoding='utf-8')
    ast.parse(source)
    code("import pathlib\nmodule_path = pathlib.Path('/kaggle/working/eval_cv_harness.py')\nmodule_path.write_text('', encoding='utf-8')")
    lines = source.splitlines(keepends=True)
    for i in range(0, len(lines), 45):
        fragment = '\n'.join(repr(s) for s in lines[i:i+45])
        code("fragment = (\n" + fragment + "\n)\nwith module_path.open('a', encoding='utf-8') as stream:\n    stream.write(fragment)")

    # Cell 4: Imports & Tautomer Canonicalization Verification
    code('''
    # Cell 4: Imports & RDKit Canonicalizer Verification
    import sys, json, time, gc, glob
    from pathlib import Path
    import pandas as pd, numpy as np
    sys.path.insert(0, "/kaggle/working")
    import eval_cv_harness as harness

    print(f"Harness loaded | RDKit: {harness.RDKIT_VER} | HAS_RDKIT: {harness.HAS_RDKIT}")
    # Verify tautomer canonicalization on keto-enol pair
    k_key = harness.canon_ik14("CC(=O)CC(=O)C")
    e_key = harness.canon_ik14("CC(=O)C=C(O)C")
    assert k_key == e_key, f"Tautomer invariant failure: {k_key} != {e_key}"
    print(f"Tautomer canonicalization verified: 2,4-pentanedione -> {k_key}")
    ''')

    # Cell 5: Dynamic Asset Discovery
    code('''
    # Cell 5: Dynamic Dataset, Checkpoint & Model Discovery
    print("=== Discovering Attached Assets ===")
    ASSETS = harness.discover_all_assets()
    for key, path in ASSETS.items():
        if path:
            sz = round(Path(path).stat().st_size / 1e6, 2)
            print(f"  {key:15s} -> [FOUND] {path} ({sz} MB)")
        else:
            print(f"  {key:15s} -> [OPTIONAL / NOT ATTACHED]")
    ''')

    # Cell 6: Load Evaluation Slices & Verify Leak-Free
    code('''
    # Cell 6: Load Evaluation Slices & Verify Leak-Free Invariant
    print("=== Constructing Evaluation Slices with Molecule-Level Grouping ===")
    if not CFG["SMOKE_TEST"] and ASSETS["train"] and (ASSETS["folds"] or ASSETS["splits"]):
        fold_p = ASSETS["folds"] or ASSETS["splits"]
        folds_df = pd.read_parquet(fold_p) if fold_p.endswith(".parquet") else pd.read_csv(fold_p)
        train_df = harness.load_fold0_train_streamed(ASSETS["train"], folds_df)
        panel_df = pd.read_parquet(ASSETS["panel"]) if ASSETS["panel"] else None
        slices = harness.load_evaluation_slices(train_df, folds_df, panel_df, max_queries=CFG["MAX_QUERIES"])
        del train_df; gc.collect()
    else:
        print("[Notice] Using synthetic queries for smoke verification.")
        train_df = pd.DataFrame({
            "molecule_id": [f"m_{i:03d}" for i in range(30)],
            "smiles": ["CCO", "CC(=O)O", "CCN", "c1ccccc1O", "CC(=O)C", "c1ccncc1"] * 5,
            "precursor_mz": [47.049, 61.028, 46.065, 95.049, 59.049, 80.049] * 5,
            "adduct": ["[M+H]+"] * 30, "polarity": ["positive"] * 30,
            "instrument_type": ["timsTOF", "timsTOF", "Orbitrap"] * 10,
            "fold_identity": [0, 0, 1] * 10,
        })
        slices = harness.load_evaluation_slices(train_df, train_df, None)
        del train_df; gc.collect()

    f0_timstof = slices["fold0_timstof"]
    f0_all = slices["fold0_all"]
    np_panel = slices["np_panel_250"]
    print(f"  Primary:   fold0_timstof -> {len(f0_timstof)} queries (grouped)")
    print(f"  Secondary: fold0_all     -> {len(f0_all)} queries (grouped)")
    print(f"  Benchmark: np_panel_250  -> {len(np_panel)} queries")

    # Verify FPNet leak-free invariant
    fpnet_train_keys = harness.load_fpnet_train_keys(ASSETS["fpnet_f0"])
    if fpnet_train_keys:
        harness.assert_fpnet_leak_free(f0_timstof, fpnet_train_keys)
    else:
        print("  [Notice] FPNet training keys file not found; skipping leak assert.")
    ''')

    # Cell 7: Mass-bin and Polarity Stratification
    code('''
    # Cell 7: Stratification Breakdowns on fold0_timstof
    print("=== fold0_timstof Stratification Breakdown ===")
    mass_dist = f0_timstof["mass_bin"].value_counts().to_dict()
    pol_dist = f0_timstof["polarity_bin"].value_counts().to_dict()
    strat_summary = {"mass_bins": mass_dist, "polarity": pol_dist}
    print("  Mass Bins: ", json.dumps(mass_dist))
    print("  Polarities:", json.dumps(pol_dist))
    ''')

    # Cell 8: Candidate Pool Recall Ceiling Audit
    code('''
    # Cell 8: Candidate Pool Assembly & 3-Tier Recall Ceiling Audit
    print("=== Candidate Pool Recall Ceiling Audit (+-10 ppm) ===")
    if not CFG["SMOKE_TEST"] and ASSETS["v2_pool"]:
        v2_meta = pd.read_parquet(ASSETS["v2_pool"])
        v2_pool = harness.build_candidate_pool(v2_meta)
        supp_paths = [ASSETS[k] for k in ["nat_prod", "coconut", "ext_mass", "delta_pc", "growth_pc"] if ASSETS.get(k)]
        superpool = harness.assemble_casmi_superpool(v2_meta, supp_paths, queries_df=f0_all)
    else:
        mock_p = pd.DataFrame({
            "mass": [46.0418, 60.0211, 45.0578, 94.0418, 58.0418, 79.0418],
            "key": [harness.canon_ik14(s) for s in ["CCO", "CC(=O)O", "CCN", "c1ccccc1O", "CC(=O)C", "c1ccncc1"]],
            "smiles": ["CCO", "CC(=O)O", "CCN", "c1ccccc1O", "CC(=O)C", "c1ccncc1"],
            "src": ["mock"] * 6,
        })
        v2_pool = harness.build_candidate_pool(mock_p)
        superpool = v2_pool

    pc_m = ASSETS.get("pc_mass")
    pc_k = ASSETS.get("pc_keys")
    rec_3tier_timstof = harness.audit_3tier_pool_recall(f0_timstof, v2_pool, superpool, pc_mass_path=pc_m, pc_keys_path=pc_k, ppm=CFG["PPM_TOLERANCE"])
    rec_3tier_all = harness.audit_3tier_pool_recall(f0_all, v2_pool, superpool, pc_mass_path=pc_m, pc_keys_path=pc_k, ppm=CFG["PPM_TOLERANCE"])
    print(f"fold0_timstof 3-Tier Recall Ceiling (N={len(f0_timstof)}):")
    print(f"  Tier 1 (v2_pool):                  {rec_3tier_timstof['tier1_v2_recall']}% ({rec_3tier_timstof['tier1_hits']}/{rec_3tier_timstof['queries']})")
    print(f"  Tier 2 (SuperPool):                {rec_3tier_timstof['tier2_superpool_recall']}% ({rec_3tier_timstof['tier2_hits']}/{rec_3tier_timstof['queries']})")
    t3_str = f"{rec_3tier_timstof['tier3_pubchem_recall']}% ({rec_3tier_timstof['tier3_hits']}/{rec_3tier_timstof['queries']})" if rec_3tier_timstof['tier3_pubchem_recall'] is not None else f"N/A (keys not attached; mass-covered: {rec_3tier_timstof['tier3_pubchem_mass_covered_queries']}/{rec_3tier_timstof['queries']})"
    print(f"  Tier 3 (SuperPool + PubChem mmap): {t3_str}")
    print(f"  Starved queries (<50 candidates):  {rec_3tier_timstof['starved_under_50']}")

    # Memory cleanup before GPU scoring
    n_f0_all = len(f0_all)
    del v2_pool, f0_all
    if "v2_meta" in locals():
        del v2_meta
    if "supp_paths" in locals():
        del supp_paths
    gc.collect()
    ''')

    # Cell 9: Real Batched GPU Scoring of Models, Ensembles & Prior Ablations
    code('''
    # Cell 9: Real Batched GPU Scoring across All Channels
    print("=== Running Real Batched GPU Scoring across All Channels ===")
    allowed_keys = set(superpool.ik14s)
    pop_maps = harness.load_popularity_prior_maps(ASSETS.get("popularity"), allowed_keys=allowed_keys)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Scoring device: {device} | Queries: {len(f0_timstof)}")

    t0_eval = time.time()
    channel_preds, channel_scores, oof_records = harness.run_real_channel_evaluations(
        f0_timstof, superpool, ASSETS, pop_maps, device=device, smoke_test=CFG["SMOKE_TEST"]
    )
    print(f"Evaluation completed in {time.time() - t0_eval:.1f}s | Channels evaluated: {len(channel_preds)}")
    for ch_name, p in channel_preds.items():
        print(f"  {ch_name:30s} -> {len(p)} predictions")
    ''')

    # Cell 10: Compute Scorecard Table
    code('''
    # Cell 10: Scorecard Compilation (Deltas vs v1 and vs 0.487 Baseline)
    print("=== Model & Prior Scorecard ===")
    truths = dict(zip(f0_timstof["molecule_id"].astype(str), f0_timstof["true_ik14"].astype(str)))
    scorecard_df = harness.compile_scorecard_table(
        channel_preds, truths, n_boot=CFG["N_BOOTSTRAP"], seed=CFG["SEED"]
    )
    print(scorecard_df.to_string(index=False))
    ''')

    # Cell 11: Complementarity & Spearman Matrices
    code('''
    # Cell 11: Complementarity & Spearman Rank Correlation Analysis
    print("=== Channel Complementarity Matrix (Unique Top-25 Hits in Col not in Row) ===")
    comp_df = harness.compute_complementarity_matrix(channel_preds, truths)
    print(comp_df.to_string())
    print()
    print("=== Pairwise Spearman Rank Correlation Matrix ===")
    spearman_df = harness.compute_spearman_correlation(channel_scores)
    print(spearman_df.to_string())
    ''')

    # Cell 12: Export OOF Feature Parquet & JSON Report
    code('''
    # Cell 12: Export Level-2 OOF Candidate Features & Benchmark Report
    print("=== Exporting OOF Features and JSON Report ===")
    oof_path = Path(CFG["OUTPUT_DIR"]) / "cv_oof_features_fold0.parquet"
    harness.export_oof_feature_table(list(f0_timstof["molecule_id"]), oof_records, oof_path)
    print(f"  [SAVED] Level-2 OOF feature table -> {oof_path} ({len(oof_records)} rows)")

    rep_path = Path(CFG["OUTPUT_DIR"]) / "cv_harness_report.json"
    env_info = {
        "rdkit": harness.RDKIT_VER, "numpy": np.__version__, "pandas": pd.__version__,
        "torch": torch.__version__, "cuda_available": torch.cuda.is_available()
    }
    harness.generate_cv_report(
        env_info=env_info,
        slice_summaries={"primary": len(f0_timstof), "all": n_f0_all, "panel": len(np_panel), "stratification": strat_summary},
        pool_recalls={"timstof_3tier": rec_3tier_timstof, "all_3tier": rec_3tier_all},
        scorecard=scorecard_df,
        complementarity_df=comp_df,
        spearman_df=spearman_df,
        output_json_path=rep_path,
    )
    print(f"  [SAVED] Benchmark report -> {rep_path}")
    print("Strategy 2 CV Harness execution complete.")
    ''')

    nb.cells = cells
    return nb


def main():
    nb = build_notebook()
    nbf.validate(nb)
    out_path = ROOT / "notebooks" / "eval_cv_harness.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Built and validated {out_path} ({len(nb.cells)} cells)")

    # Also mirror to root / notebooks if different
    root_nb = ROOT.parent / "notebooks" / "eval_cv_harness.ipynb"
    if root_nb.parent.exists():
        with root_nb.open("w", encoding="utf-8") as f:
            nbf.write(nb, f)
        print(f"Mirrored to {root_nb}")


if __name__ == "__main__":
    main()
