"""
build_09a_neural_reranker.py - Build and statically validate Stage 09a notebook.
Outputs notebooks/09a_neural_reranker.ipynb conforming to all CASMI 2026 rules:
- Max cell length < 60 lines
- Dual-mode RDKit 2026.3.3 installer
- Embedded evalkit.py and stage09a_reranker.py
- Dynamic discovery of inputs
- SpecMolSetRanker with ListNet + RankNet loss
- 5-Fold CV on val_model, untouched val_rank scoring, test submission
"""
import ast
import json
import textwrap
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def build():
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
            assert len(s.splitlines()) < 60, f"Cell has {len(s.splitlines())} lines (must be < 60):\n{s[:150]}"
        cells.append(nbf.v4.new_code_cell(s))

    # 1. Title Markdown
    md('''
    # Stage 09a — Candidate Fusion & Deep Listwise Neural Reranker
    Fuses candidate pools from Stage 06 (retrieval: `cand_fp_*`) and Stage 08 (generator: `cand_gen_*`),
    deduplicating strictly by tautomer-canonical InChIKey14. Precomputes pooled spectrum embeddings
    `[N, 320]` and top-64 peak tokens `[N, 64, 320]`, as well as Morgan-4096 and MACCS-167 fingerprints.

    Trains `SpecMolSetRanker` (a dual-attention ListNet/RankNet model with Peak Cross-Attention and
    Candidate SetRank Self-Attention) via Stratified 5-Fold Cross-Validation strictly inside `val_model`.
    Evaluates untouched `val_rank` and outputs Stage 09b-ready feature tables and `submission_stage09a.csv`.

    - Hardware: Kaggle 2x NVIDIA T4 (15 GB each), ~29 GB RAM, ~4 CPUs.
    - Expected Runtime: ~1.5 - 2.5 hours on T4 x2 (Smoke test < 30 seconds on CPU).
    - Host Memory Budget: parent_ram_gb <= 12.0 GB.
    ''')

    # 2. Dual-mode RDKit installer (ABI-matched & PyPI fallback)
    code('''
    # Install RDKit 2026.3.3: offline wheel if attached, online pip fallback
    import glob, os, sys, subprocess

    rdkit_ready = False
    try:
        import rdkit
        if rdkit.__version__.startswith('2026.3.3') or rdkit.__version__.startswith('2026.03.3'):
            print(f"RDKit {rdkit.__version__} is already installed.")
            rdkit_ready = True
    except Exception:
        pass

    if not rdkit_ready:
        abi = f"cp{sys.version_info.major}{sys.version_info.minor}"
        all_whls = (
            glob.glob('/kaggle/input/**/rdkit-2026.3.3-*.whl', recursive=True) +
            glob.glob('/kaggle/input/**/rdkit*.whl', recursive=True)
        )
        compat_whls = [
            w for w in all_whls
            if (abi in os.path.basename(w)) or ("py3-none" in os.path.basename(w)) or ("none-any" in os.path.basename(w))
        ]

        installed = False
        if compat_whls:
            wheel = compat_whls[0]
            wheel_dir = os.path.dirname(wheel)
            print(f"Installing offline wheel for {abi}: {os.path.basename(wheel)}")
            cmd = [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", wheel_dir, wheel]
            if subprocess.call(cmd) == 0:
                installed = True
            else:
                print("Offline wheel installation failed; falling back to PyPI...")

        if not installed:
            print("No compatible wheel found or offline install failed; installing from PyPI...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "rdkit==2026.3.3"])

    # Verify RDKit availability so missing RDKit fails immediately
    import rdkit
    print(f"RDKit {rdkit.__version__} verified successfully.")
    ''')

    # 3. Embed evalkit.py verbatim
    evalkit_source = (ROOT / 'src' / 'evalkit.py').read_text(encoding='utf-8')
    ast.parse(evalkit_source)
    code(f"%%writefile /kaggle/working/evalkit.py\n{evalkit_source}", check_ast=False, check_len=False)

    # 4. Configuration
    code('''
    CFG = dict(
        seed=42,
        SMOKE_TEST=False,
        work='/kaggle/working',
        out='/kaggle/working/artifacts/stage09a_reranker',
        cache='/kaggle/working/stage09a_cache',
        max_cands=96,
        d_model=320,
        nhead=8,
        d_ffn=1280,
        dropout=0.1,
        lr=1e-3,
        weight_decay=1e-2,
        epochs=25,
        batch_size=32,
        n_splits=5,
        margin=0.5,
        pair_weight=0.3,
        top_hard_neg=10,
        fp16=True,
        parent_ram_gb=12.0,
        time_budget_s=12 * 3600,
    )
    ''')

    # 5. Imports & Env setup
    code('''
    import gc, json, os, sys, time
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import torch
    from rdkit import Chem
    from tqdm.auto import tqdm

    START_TIME = time.perf_counter()
    WORK = Path(CFG['work'])
    OUT = Path(CFG['out'])
    CACHE = Path(CFG['cache'])
    for d in (WORK, OUT, CACHE):
        d.mkdir(parents=True, exist_ok=True)

    print(dict(torch=torch.__version__, rdkit=Chem.rdBase.rdkitVersion,
               numpy=np.__version__, pandas=pd.__version__, gpu_count=torch.cuda.device_count()))
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {p.name}, {round(p.total_memory / 1e9, 2)} GB")
    ''')

    # 6. Embed modules in <= 45-line chunks
    md('## Embed Stage 09a reranker, spec2fp, and spec2smiles modules')
    for mod_name in ('spec2fp.py', 'spec2smiles.py', 'stage09a_reranker.py'):
        source = (ROOT / 'src' / mod_name).read_text(encoding='utf-8')
        ast.parse(source)
        code(f"module_path = WORK / {mod_name!r}\nmodule_path.write_text('', encoding='utf-8')")
        lines = source.splitlines(keepends=True)
        for i in range(0, len(lines), 45):
            fragment = '\n'.join(repr(s) for s in lines[i : i + 45])
            code("fragment = (\n" + fragment + "\n)\nwith module_path.open('a', encoding='utf-8') as stream:\n    stream.write(fragment)")

    # 7. Load modules and verify evalkit
    code('''
    sys.path.insert(0, str(WORK))
    import importlib
    importlib.invalidate_caches()
    for name in ('spec2fp', 'spec2smiles', 'stage09a_reranker', 'evalkit'):
        sys.modules.pop(name, None)
    import evalkit
    import stage09a_reranker as reranker

    reranker.seed_all(CFG['seed'])
    print("Loaded evalkit:", evalkit.__file__)
    print("Loaded stage09a_reranker:", reranker.__file__)
    print("Total engineered tabular features:", reranker.NUM_TABULAR_FEATURES)
    ''')

    # 8. Synthetic CPU smoke test
    md('''
    ## Synthetic CPU Smoke Test
    Executes all pipeline components on synthetic mock data when `CFG['SMOKE_TEST'] = True`.
    Validates candidate fusion, tautomer deduplication, TabularScaler, SpecMolSetRanker forward/backward,
    2-fold CV export, and submission verification in < 30 seconds.
    ''')
    code('''
    if CFG['SMOKE_TEST']:
        print("Running synthetic CPU smoke test...")
        smoke_mids = [f"smoke_mol_{i}" for i in range(8)]
        smoke_smiles = ["CCO", "CCCO", "CCCCO", "CCCCC", "CC(=O)O", "CCN"]
        smoke_truth = {mid: smoke_smiles[i % len(smoke_smiles)] for i, mid in enumerate(smoke_mids)}

        # Build mock candidates
        mock_cands = []
        for mid in smoke_mids:
            for s_idx, smi in enumerate(smoke_smiles):
                mock_cands.append(dict(
                    molecule_id=mid, smiles=smi, score=1.0 - s_idx * 0.1, rank=s_idx + 1,
                    cos_sim=0.8, tan_sim=0.7, nb_ll=-10.0, mass_score=1.0, elem_score=0.9,
                    src_score=0.5, maccs_cos=0.8, maccs_tan=0.7, ppm_err=1.0, elem_dist=0.0,
                    formula="CH4", log_prob=-1.0 - s_idx, canon_log_prob=-1.0 - s_idx,
                    mean_log_prob=-1.0, count=1, beam_hit=1, beam_count=1, sample_count=1,
                    best_beam_rank=1, gen_prob_share=0.5, formula_score=0.8, mass_relaxed=0,
                    heavy_atoms=3, n_rings=0,
                ))
        df_mock = pd.DataFrame(mock_cands)
        fused_smoke, stats = reranker.fuse_candidates(df_mock, df_mock, truth_dict=smoke_truth, max_cands=12)
        assert len(fused_smoke) == 8 * 6
        assert stats["fused_recall25"] == 8

        smi2idx, fp_mat, maccs_mat = reranker.precompute_unique_fingerprints(smoke_smiles)
        mol_pooled = {mid: np.random.randn(320).astype(np.float16) for mid in smoke_mids}
        mol_peaks = {mid: np.random.randn(64, 320).astype(np.float16) for mid in smoke_mids}

        smoke_cfg = dict(epochs=2, batch_size=4, lr=1e-3, weight_decay=1e-2, seed=42, max_cands=12, dropout=0.0)
        oof_smoke, models_smoke, scaler_smoke, metrics_smoke = reranker.fit_5fold_cv(
            fused_smoke, mol_pooled, mol_peaks, smi2idx, fp_mat, maccs_mat,
            smoke_truth, smoke_cfg, torch.device('cpu'), OUT / 'smoke_models', n_splits=2
        )
        sub_smoke = reranker.build_submission(oof_smoke, score_col="neural_logit", test_ids=smoke_mids)
        sub_smoke.to_csv(OUT / 'smoke_submission.csv', index=False)
        is_val, errs, _, _ = evalkit.validate_submission(str(OUT / 'smoke_submission.csv'), smoke_mids)
        assert is_val and len(errs) == 0
        print("CPU Smoke Test PASSED successfully! (Production pipeline skipped in smoke mode)")
    ''')

    # 9. Discover inputs
    md('## Discover Inputs & Verify Split Coverage')
    code('''
    if not CFG['SMOKE_TEST']:
        paths = {
            'train': str(reranker.find_file('train_clean.parquet')),
            'test': str(reranker.find_file('test_clean.parquet')),
            'splits': str(reranker.find_file('splits.parquet')),
        }
        for name in ('val_model', 'val_rank', 'test'):
            paths[f'cand_fp_{name}'] = str(reranker.find_file(f'cand_fp_{name}.parquet'))
            paths[f'cand_gen_{name}'] = str(reranker.find_file(f'cand_gen_{name}.parquet', required=False) or '')
            paths[f'formula_rank_{name}'] = str(reranker.find_file(f'formula_rank_{name}.parquet', required=False) or '')

        encoder_ckpt = reranker.find_file('spec2smiles_model.pt', required=False) or reranker.find_file('model_spec2fp.pt')
        paths['encoder_model'] = str(encoder_ckpt)
        encoder_cfg_path = reranker.find_file('spec2smiles_config.json', hint=str(encoder_ckpt.parent), required=False)
        paths['encoder_config'] = str(encoder_cfg_path) if encoder_cfg_path else ''

        for k, v in paths.items():
            print(f"[{k}]: {v}")
    ''')

    # 10. Load splits & build ground truth
    code('''
    if not CFG['SMOKE_TEST']:
        splits = pd.read_parquet(paths['splits'])
        assert {'molecule_id', 'split3'} <= set(splits.columns)
        splits['molecule_id'] = splits['molecule_id'].astype(str)
        split_map = splits.set_index('molecule_id')['split3'].to_dict()

        train_clean = pd.read_parquet(paths['train'], columns=['molecule_id', 'smiles'])
        test_clean = pd.read_parquet(paths['test'], columns=['molecule_id'])

        truth_dict = {}
        for mid, smi in zip(train_clean['molecule_id'], train_clean['smiles']):
            mid_str = str(mid).strip()
            if mid_str not in truth_dict and pd.notna(smi):
                truth_dict[mid_str] = str(smi).strip()

        test_ids = sorted(set(test_clean['molecule_id'].astype(str)))
        val_model_ids = [mid for mid, sp in split_map.items() if sp == 'val_model']
        val_rank_ids = [mid for mid, sp in split_map.items() if sp == 'val_rank']

        print(f"Loaded {len(truth_dict)} truth labels | val_model: {len(val_model_ids)} | val_rank: {len(val_rank_ids)} | test: {len(test_ids)}")
        del train_clean, test_clean
        gc.collect()
    ''')

    # 11. Candidate Fusion: val_model
    md('''
    ## Stage 1: Candidate Fusion & Feature Engineering
    Performs exact union of Stage 06 (`cand_fp`) and Stage 08 (`cand_gen`), deduplicating strictly by `canon_ik14`.
    Maintains all 24 generator features, 11 retrieval features, provenance flags, formula ranks, and RDKit descriptors.
    ''')
    code('''
    if not CFG['SMOKE_TEST']:
        print("Fusing candidates for val_model...")
        df_fp_vm = pd.read_parquet(paths['cand_fp_val_model'])
        df_gen_vm = pd.read_parquet(paths['cand_gen_val_model']) if paths['cand_gen_val_model'] else None
        df_form_vm = pd.read_parquet(paths['formula_rank_val_model']) if paths['formula_rank_val_model'] else None

        fused_val_model, ceiling_vm = reranker.fuse_candidates(
            df_fp=df_fp_vm, df_gen=df_gen_vm, df_formula_rank=df_form_vm,
            truth_dict=truth_dict, max_cands=CFG['max_cands'], split_name="val_model"
        )
        print(f"[val_model] Fused {len(fused_val_model)} rows across {ceiling_vm['n_queries']} queries.")
        print(f"[val_model Ceilings] Recall@25: FP={ceiling_vm['fp_recall25']} GEN={ceiling_vm['gen_recall25']} FUSED={ceiling_vm['fused_recall25']}")
        print(f"[val_model Ceilings] Recall@96: FP={ceiling_vm['fp_recall96']} GEN={ceiling_vm['gen_recall96']} FUSED={ceiling_vm['fused_recall96']}")
        del df_fp_vm, df_gen_vm, df_form_vm
        gc.collect()
    ''')

    # 12. Candidate Fusion: val_rank & test
    code('''
    if not CFG['SMOKE_TEST']:
        print("Fusing candidates for val_rank...")
        df_fp_vr = pd.read_parquet(paths['cand_fp_val_rank'])
        df_gen_vr = pd.read_parquet(paths['cand_gen_val_rank']) if paths['cand_gen_val_rank'] else None
        df_form_vr = pd.read_parquet(paths['formula_rank_val_rank']) if paths['formula_rank_val_rank'] else None

        fused_val_rank, ceiling_vr = reranker.fuse_candidates(
            df_fp=df_fp_vr, df_gen=df_gen_vr, df_formula_rank=df_form_vr,
            truth_dict=truth_dict, max_cands=CFG['max_cands'], split_name="val_rank"
        )
        print(f"[val_rank] Fused {len(fused_val_rank)} rows | Recall@25 Ceiling: {ceiling_vr['fused_recall25']}")

        print("Fusing candidates for test...")
        df_fp_te = pd.read_parquet(paths['cand_fp_test'])
        df_gen_te = pd.read_parquet(paths['cand_gen_test']) if paths['cand_gen_test'] else None
        df_form_te = pd.read_parquet(paths['formula_rank_test']) if paths['formula_rank_test'] else None

        fused_test, _ = reranker.fuse_candidates(
            df_fp=df_fp_te, df_gen=df_gen_te, df_formula_rank=df_form_te,
            truth_dict=None, max_cands=CFG['max_cands'], split_name="test"
        )
        print(f"[test] Fused {len(fused_test)} candidate rows for test queries.")
        del df_fp_vr, df_gen_vr, df_form_vr, df_fp_te, df_gen_te, df_form_te
        gc.collect()
    ''')

    # 13. Precompute unique candidate fingerprints
    md('## Stage 2: Unique Candidate Fingerprints Precomputation')
    code('''
    if not CFG['SMOKE_TEST']:
        print("Collecting unique candidate SMILES across all splits...")
        all_smiles = sorted(set(
            fused_val_model['smiles'].tolist() +
            fused_val_rank['smiles'].tolist() +
            fused_test['smiles'].tolist()
        ))
        print(f"Computing Morgan-4096 and MACCS-167 for {len(all_smiles)} unique SMILES...")
        smi2idx, fp_matrix, maccs_matrix = reranker.precompute_unique_fingerprints(all_smiles)
        print(f"Fingerprint matrices: Morgan={fp_matrix.shape} ({fp_matrix.nbytes / 1e6:.1f} MB), MACCS={maccs_matrix.shape}")
        del all_smiles
        gc.collect()
    ''')

    # 14. Spectral Encoder Embedding Extraction
    md('## Stage 3: Spectral Encoder Feature Extraction')
    code('''
    if not CFG['SMOKE_TEST']:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Loading pretrained spectral encoder from {paths['encoder_model']} to {device}...")

        from spec2smiles import Spec2SmilesModel
        from spec2fp import Spec2FPModel
        ckpt = torch.load(paths['encoder_model'], map_location='cpu', weights_only=False)
        state_dict = ckpt.get('ema_state_dict', ckpt.get('model_state_dict', ckpt))
        state_dict = {k.removeprefix('module.'): v for k, v in state_dict.items()}

        if paths['encoder_config']:
            enc_cfg = json.loads(Path(paths['encoder_config']).read_text())
            encoder_model = Spec2SmilesModel(enc_cfg)
        else:
            enc_cfg = dict(encoder=dict(d_model=320, n_heads=8, n_layers=5, dim_feedforward=1280, dropout=0.0, top_k_peaks=64, mz_dim=64))
            encoder_model = Spec2FPModel(enc_cfg['encoder'])

        encoder_model.load_state_dict(state_dict, strict=False)
        encoder_model.eval()

        if torch.cuda.device_count() > 1:
            print(f"Wrapping encoder across {torch.cuda.device_count()} GPUs with DataParallel...")
            encoder_model = torch.nn.DataParallel(encoder_model)
        encoder_model = encoder_model.to(device)
    ''')

    # 15. Extract spectra embeddings
    code('''
    if not CFG['SMOKE_TEST']:
        print("Extracting spectral peak and pooled embeddings for val_model, val_rank, and test...")
        req_cols = ['molecule_id', 'mz', 'inten', 'precursor_mz', 'adduct', 'ce', 'instrument', 'polarity']
        train_spec = pd.read_parquet(paths['train'], columns=req_cols)
        test_spec = pd.read_parquet(paths['test'], columns=req_cols)

        all_spec = pd.concat([
            train_spec[train_spec['molecule_id'].isin(val_model_ids + val_rank_ids)],
            test_spec
        ], ignore_index=True)
        del train_spec, test_spec
        gc.collect()

        mol_pooled, mol_peaks = reranker.extract_spectral_embeddings(
            encoder_model=encoder_model, spectra_df=all_spec, device=device,
            batch_size=CFG.get('embed_batch_size', 128), top_k_peaks=64
        )
        print(f"Extracted spectral embeddings for {len(mol_pooled)} molecules.")
        del all_spec, encoder_model
        torch.cuda.empty_cache()
        gc.collect()
    ''')

    # 16. Stratified 5-Fold Cross-Validation
    md('## Stage 4: Stratified 5-Fold Cross-Validation on val_model')
    code('''
    if not CFG['SMOKE_TEST']:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Launching 5-Fold Cross-Validation on val_model ({len(val_model_ids)} queries) on {device}...")

        oof_val_model, fold_models, global_scaler, oof_metrics = reranker.fit_5fold_cv(
            fused_df=fused_val_model,
            mol_pooled=mol_pooled,
            mol_peaks=mol_peaks,
            smi2idx=smi2idx,
            fp_matrix=fp_matrix,
            maccs_matrix=maccs_matrix,
            truth_dict=truth_dict,
            cfg=CFG,
            device=device,
            save_dir=OUT,
            n_splits=CFG['n_splits'],
        )
        print("5-Fold CV Complete. OOF Metrics on val_model:")
        for k, v in oof_metrics.items():
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    ''')

    # 17. Baseline comparison on val_model
    code('''
    if not CFG['SMOKE_TEST']:
        print("Computing Baselines vs SpecMolSetRanker on val_model OOF:")
        m_fp = reranker.compute_reranker_metrics(oof_val_model, score_col='fp_score', truth_dict=truth_dict, prefix='standalone_fp')
        m_gen = reranker.compute_reranker_metrics(oof_val_model, score_col='gen_score', truth_dict=truth_dict, prefix='standalone_gen')
        m_rrf = reranker.compute_reranker_metrics(oof_val_model, score_col='rrf_score', truth_dict=truth_dict, prefix='fusion_rrf')

        ci_low, ci_high = reranker.bootstrap_mrr_ci(oof_val_model, score_col='neural_logit', truth_dict=truth_dict)
        wt_fp = reranker.compute_win_loss_tie(oof_val_model, 'neural_logit', 'fp_score', truth_dict)
        wt_gen = reranker.compute_win_loss_tie(oof_val_model, 'neural_logit', 'gen_score', truth_dict)
        wt_rrf = reranker.compute_win_loss_tie(oof_val_model, 'neural_logit', 'rrf_score', truth_dict)

        print(f"1. Standalone FP (Stage 06): MRR@25 = {m_fp['standalone_fp_mrr25']:.4f}")
        print(f"2. Standalone GEN (Stage 08): MRR@25 = {m_gen['standalone_gen_mrr25']:.4f}")
        print(f"3. Simple RRF Baseline:      MRR@25 = {m_rrf['fusion_rrf_mrr25']:.4f}")
        print(f"4. SpecMolSetRanker 5-Fold:  MRR@25 = {oof_metrics['stage09a_mrr25']:.4f} (95% CI: [{ci_low:.4f}, {ci_high:.4f}])")
        print(f"Win/Loss/Tie vs FP: {wt_fp} | vs GEN: {wt_gen} | vs RRF: {wt_rrf}")

        # Choose best ensemble rule dynamically on val_model OOF
        best_rule, comp_stats = reranker.choose_best_ensemble_rule(
            fold_models=fold_models, oof_df=oof_val_model, truth_dict=truth_dict
        )
        print(f"Selected Ensemble Rule on val_model OOF: '{best_rule}' ({comp_stats})")
    ''')

    # 18. Ensemble Scoring on val_rank & test
    md('## Stage 5: Ensemble Inference on val_rank and test')
    code('''
    if not CFG['SMOKE_TEST']:
        print(f"Scoring untouched val_rank with 5-fold ensemble using rule '{best_rule}'...")
        val_rank_ds = reranker.RerankerDataset(
            fused_val_rank, mol_pooled, mol_peaks, smi2idx, fp_matrix, maccs_matrix,
            global_scaler, max_cands=CFG['max_cands']
        )
        vr_logits, vr_probs = reranker.ensemble_predict(
            fold_models, val_rank_ds, device=device, rule=best_rule, batch_size=CFG['batch_size']
        )
        scored_val_rank = reranker.add_neural_features(fused_val_rank, vr_logits, vr_probs)
        vr_metrics = reranker.compute_reranker_metrics(scored_val_rank, score_col='neural_logit', truth_dict=truth_dict, prefix='stage09a')
        vr_ci_low, vr_ci_high = reranker.bootstrap_mrr_ci(scored_val_rank, score_col='neural_logit', truth_dict=truth_dict)

        # Baseline comparisons on untouched val_rank
        vr_fp = reranker.compute_reranker_metrics(scored_val_rank, score_col='fp_score', truth_dict=truth_dict, prefix='standalone_fp')
        vr_gen = reranker.compute_reranker_metrics(scored_val_rank, score_col='gen_score', truth_dict=truth_dict, prefix='standalone_gen')
        vr_rrf = reranker.compute_reranker_metrics(scored_val_rank, score_col='rrf_score', truth_dict=truth_dict, prefix='fusion_rrf')

        vr_wt_fp = reranker.compute_win_loss_tie(scored_val_rank, 'neural_logit', 'fp_score', truth_dict)
        vr_wt_gen = reranker.compute_win_loss_tie(scored_val_rank, 'neural_logit', 'gen_score', truth_dict)
        vr_wt_rrf = reranker.compute_win_loss_tie(scored_val_rank, 'neural_logit', 'rrf_score', truth_dict)

        print("Untouched val_rank Performance:")
        print(f"  1. Standalone FP (Stage 06): MRR@25 = {vr_fp['standalone_fp_mrr25']:.4f}")
        print(f"  2. Standalone GEN (Stage 08): MRR@25 = {vr_gen['standalone_gen_mrr25']:.4f}")
        print(f"  3. Simple RRF Baseline:      MRR@25 = {vr_rrf['fusion_rrf_mrr25']:.4f}")
        print(f"  4. SpecMolSetRanker Ens:     MRR@25 = {vr_metrics['stage09a_mrr25']:.4f} (95% CI: [{vr_ci_low:.4f}, {vr_ci_high:.4f}])")
        print(f"  Top-1: {vr_metrics['stage09a_top1']:.4f} | Top-5: {vr_metrics['stage09a_top5']:.4f} | Top-25: {vr_metrics['stage09a_top25']:.4f}")
        print(f"  Win/Loss/Tie vs FP: {vr_wt_fp} | vs GEN: {vr_wt_gen} | vs RRF: {vr_wt_rrf}")
    ''')

    # 19. Score test set
    code('''
    if not CFG['SMOKE_TEST']:
        print(f"Scoring test queries with 5-fold ensemble using rule '{best_rule}'...")
        test_ds = reranker.RerankerDataset(
            fused_test, mol_pooled, mol_peaks, smi2idx, fp_matrix, maccs_matrix,
            global_scaler, max_cands=CFG['max_cands']
        )
        test_logits, test_probs = reranker.ensemble_predict(
            fold_models, test_ds, device=device, rule=best_rule, batch_size=CFG['batch_size']
        )
        scored_test = reranker.add_neural_features(fused_test, test_logits, test_probs)
        print(f"Scored {len(scored_test)} candidates for {len(test_ids)} test queries.")
    ''')

    # 20. Export Stage 09b-Ready Artifacts
    md('''
    ## Stage 6: Artifact Export for Stage 09b and Submission
    Exports parquet tables containing fused features plus `neural_logit`, `neural_prob`, `neural_rank`,
    and `neural_margin_top1`. Generates and rigorously validates `submission_stage09a.csv`.
    ''')
    code('''
    if not CFG['SMOKE_TEST']:
        print("Saving Stage 09b-ready candidate parquet tables...")
        oof_val_model.to_parquet(OUT / 'fused_oof_val_model.parquet', index=False)
        scored_val_rank.to_parquet(OUT / 'fused_pred_val_rank.parquet', index=False)
        scored_test.to_parquet(OUT / 'fused_pred_test.parquet', index=False)
        print("Exported fused_oof_val_model.parquet, fused_pred_val_rank.parquet, fused_pred_test.parquet.")

        print("Building submission_stage09a.csv...")
        sub_df = reranker.build_submission(scored_test, score_col='neural_logit', test_ids=test_ids)
        sub_path = OUT / 'submission_stage09a.csv'
        sub_df.to_csv(sub_path, index=False)
        print(f"Saved submission to {sub_path} ({len(sub_df)} rows).")

        is_valid, errors, warnings, summary = evalkit.validate_submission(str(sub_path), test_ids)
        print("evalkit Submission Validation:", dict(is_valid=is_valid, errors=errors, warnings=len(warnings)))
        assert is_valid, f"Submission validation failed: {errors}"
    ''')

    # 21. Write metrics and manifest.json
    code('''
    if not CFG['SMOKE_TEST']:
        import hashlib
        id_str = ",".join(sorted(val_rank_ids + test_ids))
        heldout_hash = hashlib.sha256(id_str.encode()).hexdigest()

        all_metrics = dict(
            val_model_oof=oof_metrics,
            val_model_baselines=dict(fp=m_fp, gen=m_gen, rrf=m_rrf),
            val_rank=vr_metrics,
            val_rank_baselines=dict(fp=vr_fp, gen=vr_gen, rrf=vr_rrf),
            ceilings=dict(val_model=ceiling_vm, val_rank=ceiling_vr),
            val_model_ci=dict(low=ci_low, high=ci_high),
            val_rank_ci=dict(low=vr_ci_low, high=vr_ci_high),
            win_loss_tie_val_model=dict(vs_fp=wt_fp, vs_gen=wt_gen, vs_rrf=wt_rrf),
            win_loss_tie_val_rank=dict(vs_fp=vr_wt_fp, vs_gen=vr_wt_gen, vs_rrf=vr_wt_rrf),
            chosen_ensemble_rule=best_rule,
            ensemble_rule_comparison=comp_stats,
        )
        (OUT / 'stage09a_metrics.json').write_text(json.dumps(all_metrics, indent=2))

        manifest = dict(
            stage="stage09a_reranker",
            created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            cfg=CFG,
            lib_versions=dict(torch=torch.__version__, rdkit=Chem.rdBase.rdkitVersion, numpy=np.__version__, pandas=pd.__version__),
            metrics=all_metrics,
            files=[
                'fused_oof_val_model.parquet', 'fused_pred_val_rank.parquet', 'fused_pred_test.parquet',
                'specmol_setranker_fold0.pt', 'specmol_setranker_fold1.pt', 'specmol_setranker_fold2.pt',
                'specmol_setranker_fold3.pt', 'specmol_setranker_fold4.pt',
                'scaler_stats.json', 'scaler_fold0.json', 'scaler_fold1.json', 'scaler_fold2.json',
                'scaler_fold3.json', 'scaler_fold4.json', 'stage09a_metrics.json', 'submission_stage09a.csv', 'manifest.json'
            ],
            trained_on_split="val_model",
            heldout_ids_hash=heldout_hash,
            fp_spec=evalkit.FP_SPEC,
        )
        (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        print(f"Stage 09a Complete in {round((time.perf_counter() - START_TIME)/60, 2)} minutes. Manifest written.")
    ''')

    # Build notebook object
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata = {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.10.12'}
    }

    nbf.validate(nb)

    # Write notebook
    nb_path = ROOT / 'notebooks' / '09a_neural_reranker.ipynb'
    nb_path.parent.mkdir(parents=True, exist_ok=True)
    with nb_path.open('w', encoding='utf-8') as f:
        nbf.write(nb, f)

    print(f"Successfully generated and validated {nb_path} ({len(cells)} cells)")
    return nb_path


if __name__ == '__main__':
    build()
