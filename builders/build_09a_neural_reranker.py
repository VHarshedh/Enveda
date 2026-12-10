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

    # 2. Dual-mode RDKit installer with ABI filter and robust pip fallback
    code('''
    # Install RDKit 2026.3.3: ABI-compatible offline wheel if attached, online pip fallback
    import glob, os, subprocess, sys
    try:
        import rdkit
        if not (rdkit.__version__.startswith('2026.3.3') or rdkit.__version__.startswith('2026.03.3')):
            raise ImportError
        print(f"RDKit {rdkit.__version__} is already installed.")
    except (ImportError, Exception):
        abi_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
        all_wheels = glob.glob('/kaggle/input/**/rdkit*.whl', recursive=True)
        compat = [w for w in all_wheels if abi_tag in os.path.basename(w) or 'py3-none' in os.path.basename(w)]
        installed = False
        if compat:
            wheel = compat[0]
            print(f"Installing ABI-compatible offline RDKit wheel: {wheel}")
            ret = subprocess.call([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", os.path.dirname(wheel), wheel])
            installed = (ret == 0)
        if not installed:
            print("Installing RDKit 2026.3.3 from PyPI...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "rdkit==2026.3.3"])
        import rdkit
        print(f"Verified RDKit installation: {rdkit.__version__}")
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
        max_cands=128,
        d_model=320,
        nhead=8,
        d_ffn=1280,
        dropout=0.1,
        cand_dropout=0.10,
        lr=1e-3,
        weight_decay=1e-2,
        epochs=30,
        patience=7,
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
    Validates candidate fusion, tautomer deduplication, TabularScaler, 3-family neural training,
    Level-1.5 nested meta-blending, and submission verification in < 45 seconds on CPU.
    ''')
    code('''
    if CFG['SMOKE_TEST']:
        print("Running synthetic CPU smoke test (Part 1: Candidate Fusion & Consensus)...")
        smoke_mids = [f"smoke_mol_{i}" for i in range(8)]
        smoke_smiles = ["CCO", "CCCO", "CCCCO", "CCCCC", "CC(=O)O", "CCN"]
        smoke_truth = {mid: smoke_smiles[i % len(smoke_smiles)] for i, mid in enumerate(smoke_mids)}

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
        smi2idx, fp_mat, maccs_mat = reranker.precompute_unique_fingerprints(smoke_smiles)
        fused_smoke, stats = reranker.fuse_candidates(df_mock, df_mock, truth_dict=smoke_truth, max_cands=12, smi2idx=smi2idx, fp_matrix=fp_mat)
        assert len(fused_smoke) == 8 * 6
        assert stats["fused_recall25"] == 8
        assert "tan_mean_top3_rrf" in fused_smoke.columns
        assert "gap_rrf_score" in fused_smoke.columns
        print("Part 1 Passed: Candidate Fusion & Intra-Query Consensus verified.")
    ''')

    code('''
    if CFG['SMOKE_TEST']:
        print("Running synthetic CPU smoke test (Part 2: 3-Family CV & Nested Blend)...")
        mol_pooled = {mid: np.random.randn(320).astype(np.float16) for mid in smoke_mids}
        mol_peaks = {mid: np.random.randn(64, 320).astype(np.float16) for mid in smoke_mids}
        s_cfg = dict(epochs=1, batch_size=4, lr=1e-3, weight_decay=1e-2, seed=42, max_cands=12, dropout=0.0, patience=2)

        oof_a, _, _, _, _ = reranker.train_model_family_cv(
            "smoke_a", lambda: reranker.SpecMolSetRanker(tab_dim=reranker.NUM_TABULAR_FEATURES, d_model=320, nhead=8),
            lambda: reranker.MRRAlignedLoss(), fused_smoke, mol_pooled, mol_peaks, smi2idx, fp_mat, maccs_mat,
            smoke_truth, s_cfg, torch.device('cpu'), OUT / 'smoke_ckpts', n_splits=2
        )
        oof_b, _, _, _, _ = reranker.train_model_family_cv(
            "smoke_b", lambda: reranker.BilinearDeepSetsRanker(tab_dim=reranker.NUM_TABULAR_FEATURES, d_model=320),
            lambda: reranker.MRRAlignedLoss(), fused_smoke, mol_pooled, mol_peaks, smi2idx, fp_mat, maccs_mat,
            smoke_truth, s_cfg, torch.device('cpu'), OUT / 'smoke_ckpts', n_splits=2
        )
        fused_smoke["nn_a"] = oof_a
        fused_smoke["nn_b"] = oof_b
        fused_smoke = reranker.add_query_zscore(fused_smoke, ["nn_a", "nn_b", "rrf_score"])

        oof_ens, b_stats, avg_w = reranker.optimize_nested_ensemble_weights(fused_smoke, ["z_nn_a", "z_nn_b", "z_rrf_score"], smoke_truth)
        fused_smoke["nn_ens_score"] = oof_ens

        sub_smoke = reranker.build_submission(fused_smoke, score_col="nn_ens_score", test_ids=smoke_mids)
        sub_smoke.to_csv(OUT / 'smoke_submission.csv', index=False)
        is_val, errs, _, _ = evalkit.validate_submission(str(OUT / 'smoke_submission.csv'), smoke_mids)
        assert is_val and len(errs) == 0
        print(f"Part 2 Passed: CPU Smoke Test completed successfully! (Weights: {avg_w.round(3)})")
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
            paths[f'cand_gen_{name}'] = str(reranker.find_file(f'cand_gen_{name}.parquet', required=False, path_contains="spec2smiles_infer") or '')
            paths[f'formula_rank_{name}'] = str(reranker.find_file(f'formula_rank_{name}.parquet', required=False, path_contains="spec2smiles_infer") or '')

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

        test_ids = sorted(set(test_clean['molecule_id'].astype(str)))
        val_model_ids = [mid for mid, sp in split_map.items() if sp == 'val_model']
        val_rank_ids = [mid for mid, sp in split_map.items() if sp == 'val_rank']
        val_targets = set(val_model_ids + val_rank_ids)

        truth_dict = {}
        for mid, smi in zip(train_clean['molecule_id'], train_clean['smiles']):
            mid_str = str(mid).strip()
            if mid_str in val_targets and mid_str not in truth_dict and pd.notna(smi):
                truth_dict[mid_str] = str(smi).strip()

        print(f"Loaded {len(truth_dict)} truth labels | val_model: {len(val_model_ids)} | val_rank: {len(val_rank_ids)} | test: {len(test_ids)}")
        del train_clean, test_clean
        gc.collect()
    ''')

    # 11. Candidate Fusion: val_model
    md('''
    ## Stage 1: Candidate Fusion & Feature Engineering
    Performs exact union of Stage 06 (`cand_fp`) and Stage 08 (`cand_gen`), deduplicating strictly by `canon_ik14`.
    Maintains all generator features, retrieval features, provenance flags, formula ranks, and RDKit descriptors.
    ''')
    code('''
    if not CFG['SMOKE_TEST']:
        print("Fusing candidates for val_model...")
        df_fp_vm = pd.read_parquet(paths['cand_fp_val_model'])
        df_gen_vm = pd.read_parquet(paths['cand_gen_val_model']) if paths['cand_gen_val_model'] else None
        df_form_vm = pd.read_parquet(paths['formula_rank_val_model']) if paths['formula_rank_val_model'] else None

        fused_val_model, ceiling_vm = reranker.fuse_candidates(
            df_fp=df_fp_vm, df_gen=df_gen_vm, df_formula_rank=df_form_vm,
            truth_dict=truth_dict, max_cands=CFG['max_cands'], split_name="val_model",
            compute_descriptors=False
        )
        print(f"[val_model] Fused {len(fused_val_model)} rows across {ceiling_vm['n_queries']} queries.")
        print(f"[val_model Ceilings] Recall@25: FP={ceiling_vm['fp_recall25']} GEN={ceiling_vm['gen_recall25']} FUSED={ceiling_vm['fused_recall25']}")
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
            truth_dict=truth_dict, max_cands=CFG['max_cands'], split_name="val_rank",
            compute_descriptors=False
        )
        print(f"[val_rank] Fused {len(fused_val_rank)} rows | Recall@25 Ceiling: {ceiling_vr['fused_recall25']}")

        print("Fusing candidates for test...")
        df_fp_te = pd.read_parquet(paths['cand_fp_test'])
        df_gen_te = pd.read_parquet(paths['cand_gen_test']) if paths['cand_gen_test'] else None
        df_form_te = pd.read_parquet(paths['formula_rank_test']) if paths['formula_rank_test'] else None

        fused_test, _ = reranker.fuse_candidates(
            df_fp=df_fp_te, df_gen=df_gen_te, df_formula_rank=df_form_te,
            truth_dict=None, max_cands=CFG['max_cands'], split_name="test",
            compute_descriptors=False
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
        print(f"Precomputing Morgan-4096, MACCS-167, and 2D descriptors for {len(all_smiles)} unique SMILES...")
        smi2idx, fp_matrix, maccs_matrix, desc_matrix = reranker.precompute_unique_fingerprints(all_smiles)
        print(f"Fingerprint matrices: Morgan={fp_matrix.shape} ({fp_matrix.nbytes / 1e6:.1f} MB), MACCS={maccs_matrix.shape}, Descriptors={desc_matrix.shape}")
        del all_smiles
        gc.collect()
    ''')

    # 14. Add intra-query consensus features
    code('''
    if not CFG['SMOKE_TEST']:
        print("Computing vectorized intra-query structural consensus features...")
        fused_val_model = reranker.add_intra_query_consensus_features(fused_val_model, smi2idx, fp_matrix, desc_matrix=desc_matrix)
        fused_val_rank = reranker.add_intra_query_consensus_features(fused_val_rank, smi2idx, fp_matrix, desc_matrix=desc_matrix)
        fused_test = reranker.add_intra_query_consensus_features(fused_test, smi2idx, fp_matrix, desc_matrix=desc_matrix)
        del desc_matrix
        gc.collect()

        global_scaler = reranker.TabularScaler()
        global_scaler.fit(fused_val_model)
        (OUT / 'scaler_stats.json').write_text(json.dumps(global_scaler.to_dict(), indent=2))
        print(f"Fitted global scaler on {len(global_scaler.feature_names)} features. Ready for training.")
    ''')

    # 15. Spectral Encoder Embedding Extraction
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

    # 16. Extract spectra embeddings
    code('''
    if not CFG['SMOKE_TEST']:
        print("Extracting spectral peak and pooled embeddings for val_model, val_rank, and test...")
        req_cols = ['molecule_id', 'mz', 'inten', 'precursor_mz', 'adduct', 'ce', 'instrument', 'polarity']
        target_ids = set(val_model_ids + val_rank_ids)
        train_spec = reranker.stream_filtered_parquet(paths['train'], req_cols, target_ids)
        mol_pooled, mol_peaks = reranker.extract_spectral_embeddings(
            encoder_model=encoder_model, spectra_df=train_spec, device=device,
            batch_size=CFG.get('embed_batch_size', 128), top_k_peaks=64
        )
        del train_spec
        gc.collect()

        test_spec = pd.read_parquet(paths['test'], columns=req_cols)
        te_pooled, te_peaks = reranker.extract_spectral_embeddings(
            encoder_model=encoder_model, spectra_df=test_spec, device=device,
            batch_size=CFG.get('embed_batch_size', 128), top_k_peaks=64
        )
        del test_spec, encoder_model
        mol_pooled.update(te_pooled)
        mol_peaks.update(te_peaks)
        del te_pooled, te_peaks
        torch.cuda.empty_cache()
        gc.collect()
        print(f"Extracted spectral embeddings for {len(mol_pooled)} molecules.")
    ''')

    # 17. Model A (Seed 42)
    md('## Stage 4: 3-Family Diverse Neural Reranker Ensemble (5 Folds)')
    code('''
    if not CFG['SMOKE_TEST']:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"=== Training Model A (SpecMolSetRanker, Seed 42) on {device} ===")
        def make_model_a():
            return reranker.SpecMolSetRanker(
                tab_dim=reranker.NUM_TABULAR_FEATURES, d_model=320, nhead=8, d_ffn=1280, dropout=CFG['dropout']
            )
        def make_loss_a():
            return reranker.MRRAlignedLoss(margin=CFG['margin'], pair_weight=CFG['pair_weight'], top_hard_neg=CFG['top_hard_neg'])

        oof_a42, vr_a42, te_a42, models_a42, m_a42 = reranker.train_model_family_cv(
            model_family="nn_setrank_s42", create_model_fn=make_model_a, create_loss_fn=make_loss_a,
            fused_df=fused_val_model, mol_pooled=mol_pooled, mol_peaks=mol_peaks, smi2idx=smi2idx,
            fp_matrix=fp_matrix, maccs_matrix=maccs_matrix, truth_dict=truth_dict, cfg=CFG,
            device=device, save_dir=OUT, cache_dir=CACHE, n_splits=CFG['n_splits'], seed=42,
            cand_dropout=CFG['cand_dropout'], val_rank_df=fused_val_rank, test_df=fused_test, split_seed=42
        )
        print(f"Model A (Seed 42) OOF MRR@25: {m_a42.get('nn_setrank_s42_mrr25', 0.0):.4f}")
        del models_a42
        gc.collect()
    ''')

    # 18. Model A (Seed 1337)
    code('''
    if not CFG['SMOKE_TEST']:
        print(f"=== Training Model A (SpecMolSetRanker, Seed 1337) on {device} ===")
        def make_model_a():
            return reranker.SpecMolSetRanker(
                tab_dim=reranker.NUM_TABULAR_FEATURES, d_model=320, nhead=8, d_ffn=1280, dropout=CFG['dropout']
            )
        def make_loss_a():
            return reranker.MRRAlignedLoss(margin=CFG['margin'], pair_weight=CFG['pair_weight'], top_hard_neg=CFG['top_hard_neg'])

        oof_a1337, vr_a1337, te_a1337, models_a1337, m_a1337 = reranker.train_model_family_cv(
            model_family="nn_setrank_s1337", create_model_fn=make_model_a, create_loss_fn=make_loss_a,
            fused_df=fused_val_model, mol_pooled=mol_pooled, mol_peaks=mol_peaks, smi2idx=smi2idx,
            fp_matrix=fp_matrix, maccs_matrix=maccs_matrix, truth_dict=truth_dict, cfg=CFG,
            device=device, save_dir=OUT, cache_dir=CACHE, n_splits=CFG['n_splits'], seed=1337,
            cand_dropout=CFG['cand_dropout'], val_rank_df=fused_val_rank, test_df=fused_test, split_seed=42
        )
        print(f"Model A (Seed 1337) OOF MRR@25: {m_a1337.get('nn_setrank_s1337_mrr25', 0.0):.4f}")
        del models_a1337
        gc.collect()
    ''')

    # 19. Model B (Seed 42)
    code('''
    if not CFG['SMOKE_TEST']:
        print(f"=== Training Model B (BilinearDeepSetsRanker, Seed 42) on {device} ===")
        def make_model_b():
            return reranker.BilinearDeepSetsRanker(
                tab_dim=reranker.NUM_TABULAR_FEATURES, d_model=320, dropout=CFG['dropout']
            )
        def make_loss_b():
            return reranker.MRRAlignedLoss(margin=CFG['margin'], pair_weight=CFG['pair_weight'], top_hard_neg=CFG['top_hard_neg'])

        oof_b, vr_b, te_b, models_b, m_b = reranker.train_model_family_cv(
            model_family="nn_bilinear", create_model_fn=make_model_b, create_loss_fn=make_loss_b,
            fused_df=fused_val_model, mol_pooled=mol_pooled, mol_peaks=mol_peaks, smi2idx=smi2idx,
            fp_matrix=fp_matrix, maccs_matrix=maccs_matrix, truth_dict=truth_dict, cfg=CFG,
            device=device, save_dir=OUT, cache_dir=CACHE, n_splits=CFG['n_splits'], seed=42,
            cand_dropout=CFG['cand_dropout'], val_rank_df=fused_val_rank, test_df=fused_test, split_seed=42
        )
        print(f"Model B (BilinearDeepSets) OOF MRR@25: {m_b.get('nn_bilinear_mrr25', 0.0):.4f}")
        del models_b
        gc.collect()
    ''')

    # 20. Model C (Seed 2026)
    code('''
    if not CFG['SMOKE_TEST']:
        print(f"=== Training Model C (ListMLEPeakSetRanker, Seed 2026) on {device} ===")
        def make_model_c():
            return reranker.ListMLEPeakSetRanker(
                tab_dim=reranker.NUM_TABULAR_FEATURES, d_model=320, nhead=8, d_ffn=1280, dropout=CFG['dropout']
            )
        def make_loss_c():
            return reranker.ListMLEAndSmoothMRRLoss(tau=0.5, smooth_weight=1.0)

        oof_c, vr_c, te_c, models_c, m_c = reranker.train_model_family_cv(
            model_family="nn_listmle", create_model_fn=make_model_c, create_loss_fn=make_loss_c,
            fused_df=fused_val_model, mol_pooled=mol_pooled, mol_peaks=mol_peaks, smi2idx=smi2idx,
            fp_matrix=fp_matrix, maccs_matrix=maccs_matrix, truth_dict=truth_dict, cfg=CFG,
            device=device, save_dir=OUT, cache_dir=CACHE, n_splits=CFG['n_splits'], seed=2026,
            cand_dropout=CFG['cand_dropout'], val_rank_df=fused_val_rank, test_df=fused_test, split_seed=42
        )
        print(f"Model C (ListMLE + SmoothMRR) OOF MRR@25: {m_c.get('nn_listmle_mrr25', 0.0):.4f}")
        del models_c
        gc.collect()
    ''')

    # 21. Attach predictions and compute query Z-scores
    code('''
    if not CFG['SMOKE_TEST']:
        del mol_pooled, mol_peaks, fp_matrix, maccs_matrix, smi2idx
        gc.collect()
        print("Attaching model predictions across splits...")
        for name, arr in (('nn_setrank_s42', oof_a42), ('nn_setrank_s1337', oof_a1337), ('nn_bilinear', oof_b), ('nn_listmle', oof_c)):
            fused_val_model[name] = arr
        for name, arr in (('nn_setrank_s42', vr_a42), ('nn_setrank_s1337', vr_a1337), ('nn_bilinear', vr_b), ('nn_listmle', vr_c)):
            fused_val_rank[name] = arr
        for name, arr in (('nn_setrank_s42', te_a42), ('nn_setrank_s1337', te_a1337), ('nn_bilinear', te_b), ('nn_listmle', te_c)):
            fused_test[name] = arr

        model_cols = ['nn_setrank_s42', 'nn_setrank_s1337', 'nn_bilinear', 'nn_listmle', 'rrf_score']
        fused_val_model = reranker.add_query_zscore(fused_val_model, model_cols)
        fused_val_rank = reranker.add_query_zscore(fused_val_rank, model_cols)
        fused_test = reranker.add_query_zscore(fused_test, model_cols)
        print("Computed query-level Z-scores for all 4 neural models and RRF baseline.")
    ''')

    # 22. Level-1.5 Nested Meta-Blend
    md('## Stage 5: Level-1.5 Nested Meta-Blend & Evaluation')
    code('''
    if not CFG['SMOKE_TEST']:
        print("Running Level-1.5 Nested Meta-Blending strictly on val_model OOF...")
        z_model_cols = [f"z_{c}" for c in model_cols]
        oof_ens_scores, blend_stats, avg_weights = reranker.optimize_nested_ensemble_weights(
            fused_df=fused_val_model, model_score_cols=z_model_cols, truth_dict=truth_dict, fold_col="fold"
        )
        fused_val_model["nn_ens_score"] = oof_ens_scores
        fused_val_rank["nn_ens_score"] = reranker.apply_ensemble_weights(fused_val_rank, z_model_cols, avg_weights)
        fused_test["nn_ens_score"] = reranker.apply_ensemble_weights(fused_test, z_model_cols, avg_weights)

        # Generate neural probability and rank columns from ensemble score using real per-query softmax
        prob_vm = reranker.compute_query_softmax(fused_val_model, "nn_ens_score")
        prob_vr = reranker.compute_query_softmax(fused_val_rank, "nn_ens_score")
        prob_te = reranker.compute_query_softmax(fused_test, "nn_ens_score")

        fused_val_model = reranker.add_neural_features(fused_val_model, fused_val_model["nn_ens_score"].values, prob_vm)
        fused_val_rank = reranker.add_neural_features(fused_val_rank, fused_val_rank["nn_ens_score"].values, prob_vr)
        fused_test = reranker.add_neural_features(fused_test, fused_test["nn_ens_score"].values, prob_te)

        for col, target in (('neural_logit', 'nn_ens_score'), ('neural_prob', 'nn_ens_prob'), ('neural_rank', 'nn_ens_rank')):
            fused_val_model[target] = fused_val_model[col]
            fused_val_rank[target] = fused_val_rank[col]
            fused_test[target] = fused_test[col]
        print(f"Optimal Regularized Ensemble Weights: {blend_stats['weight_dict']}")
    ''')

    # 23. Evaluation on val_model OOF
    code('''
    if not CFG['SMOKE_TEST']:
        print("=== Comprehensive Evaluation on val_model OOF ===")
        m_ens_vm = reranker.compute_reranker_metrics(fused_val_model, score_col='nn_ens_score', truth_dict=truth_dict, prefix='nn_ensemble')
        ci_low_vm, ci_high_vm = reranker.bootstrap_mrr_ci(fused_val_model, score_col='nn_ens_score', truth_dict=truth_dict)

        m_a42_vm = reranker.compute_reranker_metrics(fused_val_model, score_col='nn_setrank_s42', truth_dict=truth_dict, prefix='setrank_s42')
        m_a1337_vm = reranker.compute_reranker_metrics(fused_val_model, score_col='nn_setrank_s1337', truth_dict=truth_dict, prefix='setrank_s1337')
        m_b_vm = reranker.compute_reranker_metrics(fused_val_model, score_col='nn_bilinear', truth_dict=truth_dict, prefix='bilinear')
        m_c_vm = reranker.compute_reranker_metrics(fused_val_model, score_col='nn_listmle', truth_dict=truth_dict, prefix='listmle')
        m_fp_vm = reranker.compute_reranker_metrics(fused_val_model, score_col='fp_score', truth_dict=truth_dict, prefix='standalone_fp')
        m_gen_vm = reranker.compute_reranker_metrics(fused_val_model, score_col='gen_score', truth_dict=truth_dict, prefix='standalone_gen')
        m_rrf_vm = reranker.compute_reranker_metrics(fused_val_model, score_col='rrf_score', truth_dict=truth_dict, prefix='fusion_rrf')

        wt_fp_vm = reranker.compute_win_loss_tie(fused_val_model, 'nn_ens_score', 'fp_score', truth_dict)
        wt_gen_vm = reranker.compute_win_loss_tie(fused_val_model, 'nn_ens_score', 'gen_score', truth_dict)
        wt_rrf_vm = reranker.compute_win_loss_tie(fused_val_model, 'nn_ens_score', 'rrf_score', truth_dict)

        print(f"1. Standalone FP (Stage 06):    MRR@25 = {m_fp_vm['standalone_fp_mrr25']:.4f}")
        print(f"2. Standalone GEN (Stage 08):   MRR@25 = {m_gen_vm['standalone_gen_mrr25']:.4f}")
        print(f"3. Simple RRF Baseline:         MRR@25 = {m_rrf_vm['fusion_rrf_mrr25']:.4f}")
        print(f"4. SetRank S42 (Model A):       MRR@25 = {m_a42_vm['setrank_s42_mrr25']:.4f}")
        print(f"5. SetRank S1337 (Model A):     MRR@25 = {m_a1337_vm['setrank_s1337_mrr25']:.4f}")
        print(f"6. BilinearDeepSets (Model B):  MRR@25 = {m_b_vm['bilinear_mrr25']:.4f}")
        print(f"7. ListMLE+SmoothMRR (Model C): MRR@25 = {m_c_vm['listmle_mrr25']:.4f}")
        print(f"8. 3-Family Neural Ensemble:    MRR@25 = {m_ens_vm['nn_ensemble_mrr25']:.4f} (95% CI: [{ci_low_vm:.4f}, {ci_high_vm:.4f}])")
        print(f"Win/Loss/Tie vs FP: {wt_fp_vm} | vs GEN: {wt_gen_vm} | vs RRF: {wt_rrf_vm}")
    ''')

    # 24. Evaluation on untouched val_rank
    code('''
    if not CFG['SMOKE_TEST']:
        print("=== Untouched val_rank Performance (Zero Leakage) ===")
        vr_ens = reranker.compute_reranker_metrics(fused_val_rank, score_col='nn_ens_score', truth_dict=truth_dict, prefix='nn_ensemble')
        vr_ci_low, vr_ci_high = reranker.bootstrap_mrr_ci(fused_val_rank, score_col='nn_ens_score', truth_dict=truth_dict)

        vr_a42 = reranker.compute_reranker_metrics(fused_val_rank, score_col='nn_setrank_s42', truth_dict=truth_dict, prefix='setrank_s42')
        vr_a1337 = reranker.compute_reranker_metrics(fused_val_rank, score_col='nn_setrank_s1337', truth_dict=truth_dict, prefix='setrank_s1337')
        vr_b = reranker.compute_reranker_metrics(fused_val_rank, score_col='nn_bilinear', truth_dict=truth_dict, prefix='bilinear')
        vr_c = reranker.compute_reranker_metrics(fused_val_rank, score_col='nn_listmle', truth_dict=truth_dict, prefix='listmle')
        vr_fp = reranker.compute_reranker_metrics(fused_val_rank, score_col='fp_score', truth_dict=truth_dict, prefix='standalone_fp')
        vr_gen = reranker.compute_reranker_metrics(fused_val_rank, score_col='gen_score', truth_dict=truth_dict, prefix='standalone_gen')
        vr_rrf = reranker.compute_reranker_metrics(fused_val_rank, score_col='rrf_score', truth_dict=truth_dict, prefix='fusion_rrf')

        vr_wt_fp = reranker.compute_win_loss_tie(fused_val_rank, 'nn_ens_score', 'fp_score', truth_dict)
        vr_wt_gen = reranker.compute_win_loss_tie(fused_val_rank, 'nn_ens_score', 'gen_score', truth_dict)
        vr_wt_rrf = reranker.compute_win_loss_tie(fused_val_rank, 'nn_ens_score', 'rrf_score', truth_dict)

        print(f"1. Standalone FP (Stage 06):    MRR@25 = {vr_fp['standalone_fp_mrr25']:.4f}")
        print(f"2. Standalone GEN (Stage 08):   MRR@25 = {vr_gen['standalone_gen_mrr25']:.4f}")
        print(f"3. Simple RRF Baseline:         MRR@25 = {vr_rrf['fusion_rrf_mrr25']:.4f}")
        print(f"4. SetRank S42 (Model A):       MRR@25 = {vr_a42['setrank_s42_mrr25']:.4f}")
        print(f"5. SetRank S1337 (Model A):     MRR@25 = {vr_a1337['setrank_s1337_mrr25']:.4f}")
        print(f"6. BilinearDeepSets (Model B):  MRR@25 = {vr_b['bilinear_mrr25']:.4f}")
        print(f"7. ListMLE+SmoothMRR (Model C): MRR@25 = {vr_c['listmle_mrr25']:.4f}")
        print(f"8. 3-Family Neural Ensemble:    MRR@25 = {vr_ens['nn_ensemble_mrr25']:.4f} (95% CI: [{vr_ci_low:.4f}, {vr_ci_high:.4f}])")
        print(f"Top-1: {vr_ens['nn_ensemble_top1']:.4f} | Top-5: {vr_ens['nn_ensemble_top5']:.4f} | Top-25: {vr_ens['nn_ensemble_top25']:.4f}")
        print(f"Win/Loss/Tie vs FP: {vr_wt_fp} | vs GEN: {vr_wt_gen} | vs RRF: {vr_wt_rrf}")
    ''')

    # 25. Export Stage 09b-Ready Artifacts
    md('''
    ## Stage 6: Artifact Export for Stage 09b and Submission
    Exports parquet tables containing fused features plus all individual model predictions
    and `nn_ens_score`, `nn_ens_prob`, and `nn_ens_rank`. Generates and validates `submission_stage09a.csv`.
    ''')
    code('''
    if not CFG['SMOKE_TEST']:
        print("Saving Stage 09b-ready candidate parquet tables...")
        fused_val_model.to_parquet(OUT / 'fused_oof_val_model.parquet', index=False)
        fused_val_rank.to_parquet(OUT / 'fused_pred_val_rank.parquet', index=False)
        fused_test.to_parquet(OUT / 'fused_pred_test.parquet', index=False)
        print("Exported fused_oof_val_model.parquet, fused_pred_val_rank.parquet, fused_pred_test.parquet.")

        print("Building submission_stage09a.csv from nn_ens_score...")
        sub_df = reranker.build_submission(fused_test, score_col='nn_ens_score', test_ids=test_ids)
        sub_path = OUT / 'submission_stage09a.csv'
        sub_df.to_csv(sub_path, index=False)
        print(f"Saved submission to {sub_path} ({len(sub_df)} rows).")

        is_valid, errors, warnings, summary = evalkit.validate_submission(str(sub_path), test_ids)
        print("evalkit Submission Validation:", dict(is_valid=is_valid, errors=errors, warnings=len(warnings)))
        assert is_valid, f"Submission validation failed: {errors}"
    ''')

    # 26. Write metrics and manifest.json
    code('''
    if not CFG['SMOKE_TEST']:
        import hashlib
        id_str = ",".join(sorted(val_rank_ids + test_ids))
        heldout_hash = hashlib.sha256(id_str.encode()).hexdigest()

        all_metrics = dict(
            val_model_oof=dict(
                ensemble=m_ens_vm, setrank_s42=m_a42_vm, setrank_s1337=m_a1337_vm,
                bilinear=m_b_vm, listmle=m_c_vm, baselines=dict(fp=m_fp_vm, gen=m_gen_vm, rrf=m_rrf_vm),
                ci=dict(low=ci_low_vm, high=ci_high_vm), win_loss_tie=dict(vs_fp=wt_fp_vm, vs_gen=wt_gen_vm, vs_rrf=wt_rrf_vm)
            ),
            val_rank=dict(
                ensemble=vr_ens, setrank_s42=vr_a42, setrank_s1337=vr_a1337,
                bilinear=vr_b, listmle=vr_c, baselines=dict(fp=vr_fp, gen=vr_gen, rrf=vr_rrf),
                ci=dict(low=vr_ci_low, high=vr_ci_high), win_loss_tie=dict(vs_fp=vr_wt_fp, vs_gen=vr_wt_gen, vs_rrf=vr_wt_rrf)
            ),
            ceilings=dict(val_model=ceiling_vm, val_rank=ceiling_vr),
            ensemble_weights=blend_stats,
        )
        (OUT / 'stage09a_metrics.json').write_text(json.dumps(all_metrics, indent=2, default=reranker._json_default))

        manifest = dict(
            stage="stage09a_reranker",
            created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            cfg=CFG,
            lib_versions=dict(torch=torch.__version__, rdkit=Chem.rdBase.rdkitVersion, numpy=np.__version__, pandas=pd.__version__),
            metrics=all_metrics,
            files=[
                'fused_oof_val_model.parquet', 'fused_pred_val_rank.parquet', 'fused_pred_test.parquet',
                'scaler_stats.json', 'stage09a_metrics.json', 'submission_stage09a.csv', 'manifest.json'
            ],
            trained_on_split="val_model",
            heldout_ids_hash=heldout_hash,
            fp_spec=evalkit.FP_SPEC,
        )
        (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2, default=reranker._json_default))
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
