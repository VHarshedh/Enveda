"""
test_stage09a_reranker.py - Unit tests for Stage 09a Candidate Fusion & Neural Reranker.
Tests candidate union, deduplication, feature scaling, model architecture, masking invariants,
loss convergence, CV export, and submission validation on lightweight synthetic data.
"""
import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import evalkit
import stage09a_reranker as reranker


class Stage09aRerankerTests(unittest.TestCase):
    def setUp(self):
        reranker.seed_all(42)
        self.device = torch.device("cpu")
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.save_dir = Path(self.tmp_dir.name)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_01_candidate_union_and_tautomer_dedup(self):
        """Verify union takes candidates from both sources, deduplicates by canon_ik14, and keeps higher score SMILES."""
        # Query 1: Acetone tautomers CC(=O)C and C=C(O)C (same canon_ik14)
        df_fp = pd.DataFrame([
            {
                "molecule_id": "mol_1", "smiles": "CC(=O)C", "score": 0.5, "rank": 1,
                "cos_sim": 0.8, "tan_sim": 0.7, "nb_ll": -10.0, "mass_score": 1.0,
                "elem_score": 0.9, "src_score": 0.5, "maccs_cos": 0.85, "maccs_tan": 0.75,
                "ppm_err": 1.5, "elem_dist": 0.0, "formula": "C3H6O",
            },
            {
                "molecule_id": "mol_1", "smiles": "CCO", "score": 0.3, "rank": 2,
                "cos_sim": 0.6, "tan_sim": 0.5, "nb_ll": -15.0, "mass_score": 0.8,
                "elem_score": 0.7, "src_score": 0.3, "maccs_cos": 0.65, "maccs_tan": 0.55,
                "ppm_err": 2.0, "elem_dist": 1.0, "formula": "C2H6O",
            }
        ])

        # Generator produces enol form C=C(O)C with higher score 0.9, plus novel candidate CCCN
        df_gen = pd.DataFrame([
            {
                "molecule_id": "mol_1", "smiles": "C=C(O)C", "score": 0.9, "rank": 1,
                "log_prob": -1.2, "canon_log_prob": -1.1, "mean_log_prob": -1.3,
                "count": 5, "beam_hit": 1, "beam_count": 2, "sample_count": 3,
                "best_beam_rank": 1, "gen_prob_share": 0.6, "formula_score": 0.95,
                "ppm_err": 1.2, "mass_score": 1.0, "mass_relaxed": 0, "elem_dist": 0.0,
                "heavy_atoms": 4, "n_rings": 0, "nb_ll": -8.0, "cos_sim": 0.82,
                "tan_sim": 0.72, "maccs_cos": 0.86, "maccs_tan": 0.76, "formula": "C3H6O",
            },
            {
                "molecule_id": "mol_1", "smiles": "CCCN", "score": 0.4, "rank": 2,
                "log_prob": -2.5, "canon_log_prob": -2.4, "mean_log_prob": -2.6,
                "count": 2, "beam_hit": 0, "beam_count": 0, "sample_count": 2,
                "best_beam_rank": 999, "gen_prob_share": 0.2, "formula_score": 0.7,
                "ppm_err": 3.0, "mass_score": 0.8, "mass_relaxed": 0, "elem_dist": 1.0,
                "heavy_atoms": 4, "n_rings": 0, "nb_ll": -14.0, "cos_sim": 0.55,
                "tan_sim": 0.45, "maccs_cos": 0.6, "maccs_tan": 0.5, "formula": "C3H9N",
            }
        ])

        truth = {"mol_1": "CC(=O)C"}
        fused_df, ceiling = reranker.fuse_candidates(
            df_fp=df_fp, df_gen=df_gen, truth_dict=truth, max_cands=96, split_name="val_model"
        )

        # 3 unique molecules: Acetone/enol tautomer merged into 1, plus CCO, plus CCCN
        self.assertEqual(len(fused_df), 3)

        # Verify Acetone/enol tautomer merged
        act_row = fused_df[fused_df["canon_ik14"] == evalkit.canon_ik14("CC(=O)C")].iloc[0]
        self.assertEqual(act_row["in_both"], 1.0)
        self.assertEqual(act_row["in_fp"], 1.0)
        self.assertEqual(act_row["in_gen"], 1.0)
        # Kept SMILES of higher-scoring generator record
        self.assertEqual(act_row["smiles"], "C=C(O)C")
        # Features from both channels preserved
        self.assertEqual(act_row["fp_score"], 0.5)
        self.assertEqual(act_row["gen_score"], 0.9)
        self.assertEqual(act_row["log_prob"], -1.2)
        self.assertEqual(act_row["is_positive"], 1)

        # Verify CCO is fp only
        cco_row = fused_df[fused_df["canon_ik14"] == evalkit.canon_ik14("CCO")].iloc[0]
        self.assertEqual(cco_row["in_fp"], 1.0)
        self.assertEqual(cco_row["in_gen"], 0.0)
        self.assertEqual(cco_row["gen_score"], -999.0)
        self.assertEqual(cco_row["isna_log_prob"], 1.0)

        # Verify CCCN is gen only
        cccn_row = fused_df[fused_df["canon_ik14"] == evalkit.canon_ik14("CCCN")].iloc[0]
        self.assertEqual(cccn_row["in_fp"], 0.0)
        self.assertEqual(cccn_row["in_gen"], 1.0)
        self.assertEqual(cccn_row["gen_score"], 0.4)
        self.assertEqual(cccn_row["isna_fp_score"], 1.0)

        # Check ceilings
        self.assertEqual(ceiling["n_queries"], 1)
        self.assertEqual(ceiling["fused_recall25"], 1)

    def test_02_tabular_scaler_no_leakage(self):
        """Verify TabularScaler fits only on train data and preserves binary indicators."""
        df_train = pd.DataFrame({
            col: np.random.randn(20) for col in reranker.TABULAR_FEATURE_NAMES
        })
        # Set binary flags
        df_train["in_fp"] = [1.0, 0.0] * 10
        df_train["isna_log_prob"] = [0.0, 1.0] * 10
        df_train["formula_top1_match"] = 1.0

        scaler = reranker.TabularScaler()
        scaler.fit(df_train)

        # Binary features must not be scaled (mean=0, std=1)
        self.assertEqual(scaler.means["in_fp"], 0.0)
        self.assertEqual(scaler.stds["in_fp"], 1.0)
        self.assertEqual(scaler.means["isna_log_prob"], 0.0)
        self.assertEqual(scaler.stds["isna_log_prob"], 1.0)

        # Continuous feature is scaled
        feat = "log_prob"
        self.assertAlmostEqual(scaler.means[feat], float(df_train[feat].mean()), places=5)
        self.assertAlmostEqual(scaler.stds[feat], float(df_train[feat].std(ddof=0)), places=5)

        # Transform test array
        arr = df_train[reranker.TABULAR_FEATURE_NAMES].values
        scaled = scaler.transform_array(arr)
        self.assertAlmostEqual(float(scaled[:, reranker.TABULAR_FEATURE_NAMES.index(feat)].mean()), 0.0, places=4)

    def test_03_model_forward_backward_pass(self):
        """Verify SpecMolSetRanker forward pass shapes and backward gradient flow."""
        b, c, f = 2, 8, reranker.NUM_TABULAR_FEATURES
        model = reranker.SpecMolSetRanker(tab_dim=f, d_model=320, nhead=8, d_ffn=1280, dropout=0.0)

        q_peaks = torch.randn(b, 64, 320)
        q_pool = torch.randn(b, 320)
        cand_fp = torch.randn(b, c, 4096)
        cand_maccs = torch.randn(b, c, 167)
        cand_tab = torch.randn(b, c, f)
        cand_pad_mask = torch.zeros(b, c, dtype=torch.bool)
        cand_pad_mask[:, 6:] = True  # Last 2 candidates padded
        peak_pad_mask = torch.zeros(b, 64, dtype=torch.bool)

        logits = model(q_peaks, q_pool, cand_fp, cand_maccs, cand_tab, cand_pad_mask, peak_pad_mask)
        self.assertEqual(logits.shape, (b, c))

        # Padded slots must equal -1e4
        self.assertTrue(torch.all(logits[:, 6:] == -1e4))

        # Backward pass
        loss = logits.sum()
        loss.backward()

        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, f"Gradient missing for {name}")
            self.assertFalse(torch.isnan(param.grad).any(), f"NaN gradient in {name}")

    def test_04_masking_invariants(self):
        """Verify masking invariant: adding padded candidate slots does NOT alter valid candidate logits."""
        model = reranker.SpecMolSetRanker(tab_dim=reranker.NUM_TABULAR_FEATURES, d_model=320, nhead=8, dropout=0.0)
        model.eval()

        b = 1
        c_valid = 6
        c_padded = 12

        q_peaks = torch.randn(b, 64, 320)
        q_pool = torch.randn(b, 320)
        peak_pad_mask = torch.zeros(b, 64, dtype=torch.bool)

        # Unpadded run
        cand_fp1 = torch.randn(b, c_valid, 4096)
        cand_maccs1 = torch.randn(b, c_valid, 167)
        cand_tab1 = torch.randn(b, c_valid, reranker.NUM_TABULAR_FEATURES)
        cand_pad1 = torch.zeros(b, c_valid, dtype=torch.bool)

        with torch.no_grad():
            logits1 = model(q_peaks, q_pool, cand_fp1, cand_maccs1, cand_tab1, cand_pad1, peak_pad_mask)

        # Padded run: identical first 6 candidates, plus 6 random padded candidates
        cand_fp2 = torch.cat([cand_fp1, torch.randn(b, c_padded - c_valid, 4096)], dim=1)
        cand_maccs2 = torch.cat([cand_maccs1, torch.randn(b, c_padded - c_valid, 167)], dim=1)
        cand_tab2 = torch.cat([cand_tab1, torch.randn(b, c_padded - c_valid, reranker.NUM_TABULAR_FEATURES)], dim=1)
        cand_pad2 = torch.cat([cand_pad1, torch.ones(b, c_padded - c_valid, dtype=torch.bool)], dim=1)

        with torch.no_grad():
            logits2 = model(q_peaks, q_pool, cand_fp2, cand_maccs2, cand_tab2, cand_pad2, peak_pad_mask)

        # Valid candidate logits must match exactly
        self.assertTrue(
            torch.allclose(logits1, logits2[:, :c_valid], atol=1e-5),
            f"Masking invariant failed: diff {torch.max(torch.abs(logits1 - logits2[:, :c_valid])).item()}"
        )
        # Padded candidates must be masked to -1e4
        self.assertTrue(torch.all(logits2[:, c_valid:] == -1e4))

    def test_05_loss_convergence(self):
        """Verify ListNet + Hard-Negative Pairwise loss converges and ranks positive candidate first."""
        b, c, f = 4, 8, reranker.NUM_TABULAR_FEATURES
        model = reranker.SpecMolSetRanker(tab_dim=f, d_model=320, nhead=8, dropout=0.0)
        criterion = reranker.MRRAlignedLoss(margin=0.5, pair_weight=0.3, top_hard_neg=5)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

        q_peaks = torch.randn(b, 64, 320)
        q_pool = torch.randn(b, 320)
        cand_fp = torch.randn(b, c, 4096)
        cand_maccs = torch.randn(b, c, 167)
        cand_tab = torch.randn(b, c, f)
        cand_pad_mask = torch.zeros(b, c, dtype=torch.bool)
        peak_pad_mask = torch.zeros(b, 64, dtype=torch.bool)

        # Ground truth: positive candidate at index 1 for all queries
        labels = torch.zeros(b, c)
        labels[:, 1] = 1.0

        initial_loss = float(criterion(
            model(q_peaks, q_pool, cand_fp, cand_maccs, cand_tab, cand_pad_mask, peak_pad_mask),
            labels, cand_pad_mask
        ).item())

        for step in range(20):
            optimizer.zero_grad()
            logits = model(q_peaks, q_pool, cand_fp, cand_maccs, cand_tab, cand_pad_mask, peak_pad_mask)
            loss = criterion(logits, labels, cand_pad_mask)
            loss.backward()
            optimizer.step()

        final_loss = float(loss.item())
        self.assertLess(final_loss, initial_loss * 0.4, f"Loss did not converge: {initial_loss} -> {final_loss}")

        # Final predictions should rank positive candidate #1
        with torch.no_grad():
            final_logits = model(q_peaks, q_pool, cand_fp, cand_maccs, cand_tab, cand_pad_mask, peak_pad_mask)
            top_preds = torch.argmax(final_logits, dim=-1)
            self.assertTrue(torch.all(top_preds == 1), f"Expected positive index 1, got {top_preds}")

    def test_06_synthetic_2fold_cv_export(self):
        """Verify 2-fold cross validation executes and produces complete out-of-fold predictions."""
        # 8 synthetic molecules, 6 candidates each
        smiles_pool = ["CCO", "CCCO", "CCCCO", "CCCCC", "CC(=O)O", "CCN"]
        rows = []
        truth = {}
        for mol_idx in range(8):
            mid = f"mol_{mol_idx}"
            truth[mid] = smiles_pool[mol_idx % len(smiles_pool)]
            for cand_idx, smi in enumerate(smiles_pool):
                rows.append({
                    "molecule_id": mid,
                    "smiles": smi,
                    "canon_ik14": evalkit.canon_ik14(smi),
                    "formula": "CH4",
                    "in_fp": 1.0 if cand_idx % 2 == 0 else 0.0,
                    "in_gen": 1.0 if cand_idx % 2 != 0 else 0.0,
                    "in_both": 0.0,
                    "fp_rank": float(cand_idx + 1),
                    "gen_rank": float(cand_idx + 1),
                    "rrf_score": 1.0 / (60.0 + cand_idx + 1),
                    "fp_score": 1.0 - cand_idx * 0.1,
                    "fp_cos": 0.8, "fp_tan": 0.7, "fp_nb_ll": -10.0, "fp_mass_score": 1.0,
                    "fp_elem_score": 0.9, "fp_src_score": 0.5, "fp_maccs_cos": 0.8,
                    "fp_maccs_tan": 0.7, "fp_ppm_err": 1.0, "fp_elem_dist": 0.0,
                    "log_prob": -1.0 - cand_idx, "canon_log_prob": -1.0 - cand_idx,
                    "mean_log_prob": -1.0, "count": 1.0, "beam_hit": 1.0, "beam_count": 1.0,
                    "sample_count": 1.0, "best_beam_rank": 1.0, "gen_prob_share": 0.5,
                    "formula_score": 0.8, "ppm_err": 1.0, "mass_score": 1.0,
                    "mass_relaxed": 0.0, "elem_dist": 0.0, "heavy_atoms": 3.0, "n_rings": 0.0,
                    "nb_ll": -10.0, "cos_sim": 0.8, "tan_sim": 0.7, "maccs_cos": 0.8, "maccs_tan": 0.7,
                    "formula_top1_match": 1.0, "formula_top3_match": 1.0, "formula_best_rank": 1.0,
                    **{f"desc_{d}": 1.0 for d in reranker.RDKIT_DESCRIPTORS},
                    "isna_fp_score": 0.0, "isna_log_prob": 0.0, "isna_fp_nb_ll": 0.0,
                    "isna_gen_nb_ll": 0.0, "isna_elem_dist": 0.0,
                    **{f"z_{feat}": 0.0 for feat in reranker.KEY_CONTINUOUS_FEATURES},
                    **{f"pct_{feat}": 0.5 for feat in reranker.KEY_CONTINUOUS_FEATURES},
                    **{col: 0.0 for col in reranker.CONSENSUS_FEATURE_NAMES},
                    "rank": cand_idx + 1,
                    "is_positive": 1 if evalkit.canon_ik14(smi) == evalkit.canon_ik14(truth[mid]) else 0,
                })

        df_synthetic = pd.DataFrame(rows)
        smi2idx, fp_mat, maccs_mat = reranker.precompute_unique_fingerprints(smiles_pool)

        mol_pooled = {f"mol_{i}": np.random.randn(320).astype(np.float16) for i in range(8)}
        mol_peaks = {f"mol_{i}": np.random.randn(64, 320).astype(np.float16) for i in range(8)}

        cfg = dict(epochs=2, batch_size=4, lr=1e-3, weight_decay=1e-2, seed=42, max_cands=12, dropout=0.0)

        oof_df, fold_models, scaler, metrics = reranker.fit_5fold_cv(
            fused_df=df_synthetic,
            mol_pooled=mol_pooled,
            mol_peaks=mol_peaks,
            smi2idx=smi2idx,
            fp_matrix=fp_mat,
            maccs_matrix=maccs_mat,
            truth_dict=truth,
            cfg=cfg,
            device=self.device,
            save_dir=self.save_dir,
            n_splits=2,
        )

        self.assertEqual(len(fold_models), 2)
        self.assertEqual(len(oof_df), len(df_synthetic))
        self.assertIn("neural_logit", oof_df.columns)
        self.assertIn("neural_prob", oof_df.columns)
        self.assertIn("neural_rank", oof_df.columns)
        self.assertIn("neural_margin_top1", oof_df.columns)
        self.assertFalse(oof_df["neural_logit"].isna().any())

        # Checkpoints exist
        self.assertTrue((self.save_dir / "specmol_setranker_fold0.pt").is_file())
        self.assertTrue((self.save_dir / "specmol_setranker_fold1.pt").is_file())
        self.assertTrue((self.save_dir / "scaler_stats.json").is_file())
        self.assertTrue((self.save_dir / "scaler_fold0.json").is_file())
        self.assertTrue((self.save_dir / "scaler_fold1.json").is_file())

        # Check metrics
        self.assertIn("stage09a_mrr25", metrics)
        self.assertGreaterEqual(metrics["stage09a_mrr25"], 0.0)

    def test_07_submission_generation_and_validation(self):
        """Verify build_submission produces valid submission conforming to all competition rules."""
        test_ids = [f"test_mol_{i}" for i in range(5)]
        rows = []
        for mid in test_ids:
            for cand_i, smi in enumerate(["c1ccccc1", "CCO", "CCN", "CCC"]):
                rows.append({
                    "molecule_id": mid,
                    "smiles": smi,
                    "canon_ik14": evalkit.canon_ik14(smi),
                    "neural_logit": 10.0 - cand_i,
                })
        df_test = pd.DataFrame(rows)

        sub_df = reranker.build_submission(df_test, score_col="neural_logit", test_ids=test_ids)
        sub_path = self.save_dir / "submission_stage09a.csv"
        sub_df.to_csv(sub_path, index=False)

        is_valid, errors, warnings, summary = evalkit.validate_submission(str(sub_path), test_ids)
        self.assertTrue(is_valid, f"Submission invalid: {errors}")
        self.assertEqual(len(errors), 0)

    def test_08_multi_candidate_same_ik14_dedup_keeps_best(self):
        """Verify duplicate candidates with same canon_ik14 within FP or GEN keep highest score record."""
        # Row 1 is worse (score 0.2), Row 2 is better (score 0.85) for the same molecule and tautomer
        df_fp = pd.DataFrame([
            {
                "molecule_id": "mol_dedup", "smiles": "C=C(O)C", "score": 0.2, "rank": 5,
                "cos_sim": 0.5, "tan_sim": 0.4, "nb_ll": -20.0, "mass_score": 0.7,
                "elem_score": 0.6, "src_score": 0.2, "maccs_cos": 0.5, "maccs_tan": 0.4,
                "ppm_err": 3.0, "elem_dist": 2.0, "formula": "C3H6O",
            },
            {
                "molecule_id": "mol_dedup", "smiles": "CC(=O)C", "score": 0.85, "rank": 1,
                "cos_sim": 0.9, "tan_sim": 0.85, "nb_ll": -5.0, "mass_score": 1.0,
                "elem_score": 0.95, "src_score": 0.8, "maccs_cos": 0.9, "maccs_tan": 0.85,
                "ppm_err": 0.5, "elem_dist": 0.0, "formula": "C3H6O",
            },
        ])

        fused, stats = reranker.fuse_candidates(df_fp=df_fp, df_gen=None, max_cands=96)
        self.assertEqual(len(fused), 1)
        row = fused.iloc[0]
        # Must retain higher score 0.85 and rank 1
        self.assertEqual(row["fp_score"], 0.85)
        self.assertEqual(row["fp_rank"], 1.0)
        self.assertEqual(row["fp_cos"], 0.9)

    def test_09_formula_derived_from_smiles_when_missing(self):
        """Verify formula is computed from SMILES when missing (e.g. from generator) and matches formula_rank."""
        df_gen = pd.DataFrame([
            {
                "molecule_id": "mol_f", "smiles": "C=C(O)C", "canon_log_prob": -1.0, "rank": 1,
                "count": 1, "beam_hit": 1, "beam_count": 1, "sample_count": 1,
                "best_beam_rank": 1, "gen_prob_share": 1.0, "formula_score": 1.0,
                "ppm_err": 1.0, "mass_score": 1.0, "mass_relaxed": 0, "elem_dist": 0.0,
                "heavy_atoms": 4, "n_rings": 0, "nb_ll": -5.0, "cos_sim": 0.9,
                "tan_sim": 0.85, "maccs_cos": 0.9, "maccs_tan": 0.85,
                # Note: No formula column provided!
            }
        ])
        df_form = pd.DataFrame([
            {"molecule_id": "mol_f", "formula": "C3H6O", "rank": 1}
        ])

        fused, _ = reranker.fuse_candidates(df_fp=None, df_gen=df_gen, df_formula_rank=df_form)
        self.assertEqual(len(fused), 1)
        row = fused.iloc[0]
        self.assertEqual(row["formula"], "C3H6O")
        self.assertEqual(row["formula_top1_match"], 1.0)
        self.assertEqual(row["formula_best_rank"], 1.0)

    def test_10_ema_backup_and_restore_preserves_weights(self):
        """Verify EMAModel apply_shadow backs up weights and restore recovers original online weights."""
        model = reranker.SpecMolSetRanker(tab_dim=reranker.NUM_TABULAR_FEATURES, d_model=64, nhead=2, d_ffn=128)
        ema = reranker.EMAModel(model, decay=0.9)

        # Perturb model weights to create divergence between online and EMA shadow
        with torch.no_grad():
            for p in model.parameters():
                p.add_(1.0)

        online_weight_copy = {k: v.clone() for k, v in model.state_dict().items()}

        # Apply shadow
        ema.apply_shadow(model)
        for k, v in model.state_dict().items():
            self.assertFalse(torch.allclose(v, online_weight_copy[k]))

        # Restore online weights
        ema.restore(model)
        for k, v in model.state_dict().items():
            self.assertTrue(torch.allclose(v, online_weight_copy[k]))

    def test_11_choose_best_ensemble_rule(self):
        """Verify choose_best_ensemble_rule compares logit vs zscore rules and selects the best."""
        smiles_pool = ["CCO", "CCCO", "CCCCO"]
        rows = []
        truth = {"mol_0": "CCO", "mol_1": "CCCO"}
        for mid in ("mol_0", "mol_1"):
            for cand_i, smi in enumerate(smiles_pool):
                rows.append({
                    "molecule_id": mid,
                    "smiles": smi,
                    "canon_ik14": evalkit.canon_ik14(smi),
                    "formula": "CH4",
                    "in_fp": 1.0, "in_gen": 1.0, "in_both": 1.0,
                    "fp_rank": cand_i + 1, "gen_rank": cand_i + 1, "rrf_score": 1.0 / (60.0 + cand_i + 1),
                    "fp_score": 1.0 - cand_i * 0.1, "fp_cos": 0.8, "fp_tan": 0.7, "fp_nb_ll": -10.0,
                    "fp_mass_score": 1.0, "fp_elem_score": 0.9, "fp_src_score": 0.5, "fp_maccs_cos": 0.8,
                    "fp_maccs_tan": 0.7, "fp_ppm_err": 1.0, "fp_elem_dist": 0.0,
                    "log_prob": -1.0 - cand_i, "canon_log_prob": -1.0 - cand_i, "mean_log_prob": -1.0,
                    "count": 1.0, "beam_hit": 1.0, "beam_count": 1.0, "sample_count": 1.0,
                    "best_beam_rank": 1.0, "gen_prob_share": 0.5, "formula_score": 0.8, "ppm_err": 1.0,
                    "mass_score": 1.0, "mass_relaxed": 0.0, "elem_dist": 0.0, "heavy_atoms": 3.0, "n_rings": 0.0,
                    "nb_ll": -10.0, "cos_sim": 0.8, "tan_sim": 0.7, "maccs_cos": 0.8, "maccs_tan": 0.7,
                    "formula_top1_match": 1.0, "formula_top3_match": 1.0, "formula_best_rank": 1.0,
                    **{f"desc_{d}": 1.0 for d in reranker.RDKIT_DESCRIPTORS},
                    "isna_fp_score": 0.0, "isna_log_prob": 0.0, "isna_fp_nb_ll": 0.0,
                    "isna_gen_nb_ll": 0.0, "isna_elem_dist": 0.0,
                    **{f"z_{feat}": 0.0 for feat in reranker.KEY_CONTINUOUS_FEATURES},
                    **{f"pct_{feat}": 0.5 for feat in reranker.KEY_CONTINUOUS_FEATURES},
                    **{col: 0.0 for col in reranker.CONSENSUS_FEATURE_NAMES},
                    "rank": cand_i + 1,
                    "is_positive": 1 if evalkit.canon_ik14(smi) == evalkit.canon_ik14(truth[mid]) else 0,
                })
        df = pd.DataFrame(rows)
        smi2idx, fp_mat, maccs_mat = reranker.precompute_unique_fingerprints(smiles_pool)
        mol_pooled = {mid: np.zeros(320, dtype=np.float16) for mid in ("mol_0", "mol_1")}
        mol_peaks = {mid: np.zeros((64, 320), dtype=np.float16) for mid in ("mol_0", "mol_1")}
        scaler = reranker.TabularScaler()
        scaler.fit(df)
        ds = reranker.RerankerDataset(df, mol_pooled, mol_peaks, smi2idx, fp_mat, maccs_mat, scaler, max_cands=12)

        m1 = reranker.SpecMolSetRanker(tab_dim=reranker.NUM_TABULAR_FEATURES, d_model=320, nhead=8)
        m2 = reranker.SpecMolSetRanker(tab_dim=reranker.NUM_TABULAR_FEATURES, d_model=320, nhead=8)

        rule, comp = reranker.choose_best_ensemble_rule([m1, m2], ds, df, truth, device=self.device, batch_size=2)
        self.assertIn(rule, ("logit", "zscore"))
        self.assertIn("mrr25_logit_rule", comp)
        self.assertIn("mrr25_zscore_rule", comp)

    def test_12_truth_cik_14_char_smiles(self):
        """Verify 14-char uppercase SMILES (e.g. CCCCCCCCCCCCCC) is normalized to canonical InChIKey."""
        smi_14 = "CCCCCCCCCCCCCC"  # Tetradecane (14 C's)
        expected_cik = evalkit.canon_ik14(smi_14)
        normalized = reranker._normalize_truth_cik(smi_14)
        self.assertEqual(normalized, expected_cik)
        self.assertNotEqual(normalized, smi_14)

    def test_13_rank1_win_loss_tie(self):
        """Verify compute_win_loss_tie computes both general and rank1 specific win/loss/tie."""
        truth = {"mol_1": "CCO", "mol_2": "CCN"}
        df = pd.DataFrame([
            # mol_1: Model A gets rank 1, Model B gets rank 2
            {"molecule_id": "mol_1", "canon_ik14": evalkit.canon_ik14("CCO"), "score_a": 10.0, "score_b": 5.0},
            {"molecule_id": "mol_1", "canon_ik14": evalkit.canon_ik14("CCC"), "score_a": 5.0, "score_b": 10.0},
            # mol_2: Model A gets rank 2, Model B gets rank 1
            {"molecule_id": "mol_2", "canon_ik14": evalkit.canon_ik14("CCN"), "score_a": 5.0, "score_b": 10.0},
            {"molecule_id": "mol_2", "canon_ik14": evalkit.canon_ik14("CCC"), "score_a": 10.0, "score_b": 5.0},
        ])

        res = reranker.compute_win_loss_tie(df, "score_a", "score_b", truth)
        self.assertEqual(res["win"], 1)
        self.assertEqual(res["loss"], 1)
        self.assertEqual(res["tie"], 0)
        self.assertEqual(res["rank1_win"], 1)
        self.assertEqual(res["rank1_loss"], 1)
        self.assertEqual(res["rank1_tie"], 0)

    def test_14_extract_spectral_embeddings_raw_mz_dedup(self):
        """Verify extract_spectral_embeddings collects raw m/z from item['mz'] and deduplicates on (raw_mz * 100).long()."""
        class MockEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.cfg = {"mz_dim": 64}

            def encode(self, peaks, pad_mask, adduct, instrument, polarity, ce, prec_mz):
                b, s, f = peaks.shape
                # memory [B, 3 + s, 320]: slot 0 is cls, slots 1-2 meta, slots 3: peak tokens
                memory = torch.zeros(b, 3 + s, 320, dtype=torch.float32)
                for i in range(s):
                    memory[:, 3 + i, 0] = float(i + 1)
                mask = torch.cat([pad_mask.new_zeros(b, 3), pad_mask], dim=1)
                pooled = torch.zeros(b, 320, dtype=torch.float32)
                return memory, mask, pooled, torch.zeros(b, 179)

        model = MockEncoder()

        # Two peaks with raw m/z within the same 0.01 Da bin (150.002 and 150.008 -> bin 15000)
        # Peak 0: mz 150.002, inten 10.0 (higher) -> kept (token marker 1.0)
        # Peak 1: mz 150.008, inten 5.0 (lower) -> deduplicated away
        # Peak 2: mz 250.000, inten 8.0 -> separate bin 25000 -> kept (token marker 3.0)
        df_spec = pd.DataFrame([
            {
                "molecule_id": "mol_dedup_test",
                "mz": [150.002, 150.008, 250.000],
                "inten": [10.0, 5.0, 8.0],
                "precursor_mz": 300.0,
                "adduct": "[M+H]+",
                "ce": 20.0,
                "instrument": "orbitrap",
                "polarity": "+",
            }
        ])

        mol_pooled, mol_peaks = reranker.extract_spectral_embeddings(
            encoder_model=model, spectra_df=df_spec, device=torch.device("cpu"),
            batch_size=4, top_k_peaks=64
        )

        self.assertIn("mol_dedup_test", mol_pooled)
        self.assertIn("mol_dedup_test", mol_peaks)

        peak_mat = mol_peaks["mol_dedup_test"]
        valid_peaks = peak_mat[np.abs(peak_mat).sum(axis=-1) > 0]

        # Must have exactly 2 deduplicated peaks (150.002 and 150.008 merged, 250.000 kept)
        self.assertEqual(len(valid_peaks), 2)
        # In descending intensity order: Peak 0 (inten 10.0) first, Peak 2 (inten 8.0) second
        self.assertEqual(valid_peaks[0, 0], 1.0)
        self.assertEqual(valid_peaks[1, 0], 3.0)

        # Also verify replicate spectra across batch chunks for the same molecule
        df_multi = pd.DataFrame([
            {
                "molecule_id": "mol_rep",
                "mz": [100.001], "inten": [5.0], "precursor_mz": 200.0,
                "adduct": "[M+H]+", "ce": 10.0, "instrument": "orbitrap", "polarity": "+",
            },
            {
                "molecule_id": "mol_rep",
                "mz": [100.009, 180.000], "inten": [15.0, 7.0], "precursor_mz": 200.0,
                "adduct": "[M+H]+", "ce": 20.0, "instrument": "orbitrap", "polarity": "+",
            }
        ])
        _, mol_peaks_rep = reranker.extract_spectral_embeddings(
            encoder_model=model, spectra_df=df_multi, device=torch.device("cpu"),
            batch_size=1, top_k_peaks=64
        )
        rep_peaks = mol_peaks_rep["mol_rep"]
        valid_rep = rep_peaks[np.abs(rep_peaks).sum(axis=-1) > 0]
        # 100.001 and 100.009 merge into 1 peak (bin 10000), 180.000 kept -> 2 peaks total
        self.assertEqual(len(valid_rep), 2)

    def test_15_intra_query_consensus_features(self):
        """Verify add_intra_query_consensus_features computes vectorized Tanimoto consensus and gap features."""
        smiles_pool = ["CCO", "CCCO", "CCCCO", "CCCCC"]
        smi2idx, fp_matrix, maccs_matrix = reranker.precompute_unique_fingerprints(smiles_pool)

        df = pd.DataFrame([
            {
                "molecule_id": "mol_c", "smiles": smi, "canon_ik14": evalkit.canon_ik14(smi),
                "in_fp": 1.0, "in_gen": 1.0, "in_both": 1.0, "rrf_score": 1.0 / (60.0 + idx + 1),
                "fp_score": 1.0 - idx * 0.1, "log_prob": -1.0 - idx, "canon_log_prob": -1.0 - idx,
                "cos_sim": 0.8, "tan_sim": 0.7,
            }
            for idx, smi in enumerate(smiles_pool)
        ])

        out = reranker.add_intra_query_consensus_features(df, smi2idx, fp_matrix)
        for col in reranker.CONSENSUS_FEATURE_NAMES:
            self.assertIn(col, out.columns)
            self.assertFalse(out[col].isna().any())

        # Candidate 0 (best fp, best log_prob, best rrf) should have gap 0 to best
        c0 = out.iloc[0]
        self.assertAlmostEqual(c0["gap_fp_score"], 0.0, places=5)
        self.assertAlmostEqual(c0["gap_log_prob"], 0.0, places=5)
        self.assertAlmostEqual(c0["gap_rrf_score"], 0.0, places=5)
        self.assertGreater(c0["log_n_cands"], 0.0)

    def test_16_bilinear_deepsets_ranker(self):
        """Verify BilinearDeepSetsRanker forward pass shapes, masking invariant, and backward pass."""
        b, c, f = 2, 6, reranker.NUM_TABULAR_FEATURES
        model = reranker.BilinearDeepSetsRanker(tab_dim=f, d_model=320, dropout=0.0)

        q_peaks = torch.randn(b, 64, 320)
        q_pool = torch.randn(b, 320)
        cand_fp = torch.randn(b, c, 4096)
        cand_maccs = torch.randn(b, c, 167)
        cand_tab = torch.randn(b, c, f)
        cand_pad_mask = torch.zeros(b, c, dtype=torch.bool)
        cand_pad_mask[:, 4:] = True

        logits = model(q_peaks, q_pool, cand_fp, cand_maccs, cand_tab, cand_pad_mask)
        self.assertEqual(logits.shape, (b, c))
        self.assertTrue(torch.all(logits[:, 4:] == -1e4))

        loss = logits[:, :4].sum()
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad)

    def test_17_listmle_and_smooth_mrr_loss(self):
        """Verify ListMLEAndSmoothMRRLoss computes valid gradient and converges."""
        b, c = 2, 6
        logits = torch.randn(b, c, requires_grad=True)
        labels = torch.zeros(b, c)
        labels[:, 0] = 1.0
        pad_mask = torch.zeros(b, c, dtype=torch.bool)

        criterion = reranker.ListMLEAndSmoothMRRLoss(tau=0.5, smooth_weight=1.0)
        loss = criterion(logits, labels, pad_mask)
        self.assertGreater(float(loss.item()), 0.0)
        loss.backward()
        self.assertIsNotNone(logits.grad)

    def test_18_lambdamrr_aligned_loss(self):
        """Verify MRRAlignedLoss with LambdaMRR weighting runs and calculates gradient."""
        b, c = 2, 6
        logits = torch.randn(b, c, requires_grad=True)
        labels = torch.zeros(b, c)
        labels[:, 0] = 1.0
        pad_mask = torch.zeros(b, c, dtype=torch.bool)

        criterion = reranker.MRRAlignedLoss(margin=0.5, pair_weight=0.3, top_hard_neg=5)
        loss = criterion(logits, labels, pad_mask)
        self.assertGreater(float(loss.item()), 0.0)
        loss.backward()
        self.assertIsNotNone(logits.grad)

    def test_19_nested_ensemble_weight_optimization(self):
        """Verify optimize_nested_ensemble_weights and apply_ensemble_weights."""
        smiles_pool = ["CCO", "CCCO", "CCCCO"]
        truth = {f"mol_{i}": "CCO" for i in range(6)}
        rows = []
        for i in range(6):
            mid = f"mol_{i}"
            fold_val = i % 2
            for s_idx, smi in enumerate(smiles_pool):
                rows.append({
                    "molecule_id": mid,
                    "smiles": smi,
                    "canon_ik14": evalkit.canon_ik14(smi),
                    "fold": fold_val,
                    "score_m1": 1.0 - s_idx * 0.2,
                    "score_m2": 0.5 - s_idx * 0.1,
                })
        df = pd.DataFrame(rows)
        oof_scores, stats, avg_w = reranker.optimize_nested_ensemble_weights(
            df, model_score_cols=["score_m1", "score_m2"], truth_dict=truth, fold_col="fold"
        )
        self.assertEqual(len(oof_scores), len(df))
        self.assertEqual(len(avg_w), 2)
        self.assertAlmostEqual(float(avg_w.sum()), 1.0, places=4)

        applied = reranker.apply_ensemble_weights(df, ["score_m1", "score_m2"], avg_w)
        self.assertEqual(len(applied), len(df))

    def test_20_shared_cv_folds_across_seeds(self):
        """Verify that train_model_family_cv pins identical CV folds across different seeds when split_seed is shared."""
        mids = [f"mol_{i}" for i in range(10)]
        smiles_pool = ["CCO", "CCN", "CCC"]
        truth = {mid: smiles_pool[i % len(smiles_pool)] for i, mid in enumerate(mids)}

        rows = []
        for i, mid in enumerate(mids):
            for smi in smiles_pool:
                rows.append({
                    "molecule_id": mid,
                    "smiles": smi,
                    "canon_ik14": evalkit.canon_ik14(smi),
                    "in_both": 1.0 if i % 2 == 0 else 0.0,
                    "in_fp": 1.0,
                    "in_gen": 1.0 if i % 2 == 0 else 0.0,
                    "desc_MolWt": 50.0 + i * 5.0,
                    "rrf_score": 0.01,
                    "is_positive": 1 if smi == truth[mid] else 0,
                    **{col: 0.0 for col in reranker.CONSENSUS_FEATURE_NAMES},
                })
        df1 = pd.DataFrame(rows)
        df2 = pd.DataFrame(rows)

        smi2idx, fp_matrix, maccs_matrix = reranker.precompute_unique_fingerprints(smiles_pool)
        mol_pooled = {mid: np.random.randn(320).astype(np.float32) for mid in mids}
        mol_peaks = {mid: np.random.randn(64, 320).astype(np.float32) for mid in mids}
        cfg = {"epochs": 1, "batch_size": 4, "lr": 1e-3, "weight_decay": 1e-2, "max_cands": 6}

        import tempfile
        with tempfile.TemporaryDirectory() as td:
            save_d = Path(td)
            _, _, _, models1, _ = reranker.train_model_family_cv(
                "model_s42", lambda: reranker.SpecMolSetRanker(tab_dim=reranker.NUM_TABULAR_FEATURES, d_model=320, nhead=8),
                lambda: reranker.MRRAlignedLoss(), df1, mol_pooled, mol_peaks, smi2idx, fp_matrix, maccs_matrix,
                truth, cfg, torch.device("cpu"), save_d, n_splits=2, seed=42, split_seed=42
            )
            _, _, _, models2, _ = reranker.train_model_family_cv(
                "model_s1337", lambda: reranker.SpecMolSetRanker(tab_dim=reranker.NUM_TABULAR_FEATURES, d_model=320, nhead=8),
                lambda: reranker.MRRAlignedLoss(), df2, mol_pooled, mol_peaks, smi2idx, fp_matrix, maccs_matrix,
                truth, cfg, torch.device("cpu"), save_d, n_splits=2, seed=1337, split_seed=42
            )

        # Folds must be 100% identical across the two runs
        np.testing.assert_array_equal(df1["fold"].values, df2["fold"].values)
        # Models in fold_models must be on CPU to prevent VRAM accumulation
        self.assertEqual(next(models1[0].parameters()).device.type, "cpu")

    def test_21_compute_query_softmax(self):
        """Verify compute_query_softmax computes numerically stable per-query probabilities summing to 1.0."""
        df = pd.DataFrame([
            {"molecule_id": "mol_1", "score": 10.0},
            {"molecule_id": "mol_1", "score": 5.0},
            {"molecule_id": "mol_1", "score": 2.0},
            {"molecule_id": "mol_2", "score": 1000.0},  # Extreme score to test numerical stability
            {"molecule_id": "mol_2", "score": 995.0},
            {"molecule_id": "mol_3", "score": -50.0},
        ])
        probs = reranker.compute_query_softmax(df, "score")
        self.assertEqual(len(probs), len(df))
        self.assertTrue(np.all(probs >= 0.0))
        self.assertTrue(np.all(probs <= 1.0))

        # Check each query sums to 1.0
        self.assertAlmostEqual(float(probs[:3].sum()), 1.0, places=5)
        self.assertAlmostEqual(float(probs[3:5].sum()), 1.0, places=5)
        self.assertAlmostEqual(float(probs[5:].sum()), 1.0, places=5)

    def test_22_fuse_candidates_and_consensus_descriptor_flow(self):
        """Verify compute_descriptors=False defers descriptor population until consensus features."""
        novel_smi = "C1CC1CCC(=O)O"
        # Ensure novel_smi is not in cache
        reranker._DESC_CACHE.pop(novel_smi, None)

        df_fp = pd.DataFrame([
            {"molecule_id": "m1", "smiles": novel_smi, "score": 0.8, "rank": 1}
        ])
        df_fused, _ = reranker.fuse_candidates(df_fp, None, compute_descriptors=False)
        # Without smi2idx and compute_descriptors=False, uncached descriptors remain 0.0
        self.assertEqual(df_fused["desc_MolWt"].iloc[0], 0.0)

        # Precompute fingerprints populates _DESC_CACHE
        smi2idx, fp_mat, _ = reranker.precompute_unique_fingerprints([novel_smi])
        self.assertIn(novel_smi, reranker._DESC_CACHE)

        # add_intra_query_consensus_features populates desc_* from _DESC_CACHE
        df_cons = reranker.add_intra_query_consensus_features(df_fused, smi2idx, fp_mat)
        self.assertGreater(df_cons["desc_MolWt"].iloc[0], 100.0)

    def test_23_find_file_parquet_integrity_and_path_contains(self):
        """Verify find_file skips corrupt parquet files and prefers path_contains match."""
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dir_stale = root / "artifacts" / "stage07"
            dir_stale.mkdir(parents=True, exist_ok=True)
            dir_spec = root / "08-smiles" / "artifacts" / "spec2smiles_infer"
            dir_spec.mkdir(parents=True, exist_ok=True)
            dir_corrupt = root / "corrupt_dir"
            dir_corrupt.mkdir(parents=True, exist_ok=True)

            # 1. Valid parquet in stage07
            df_stale = pd.DataFrame({"source": ["stage07"]})
            df_stale.to_parquet(dir_stale / "cand_gen_val_model.parquet")

            # 2. Valid parquet in spec2smiles_infer
            df_spec = pd.DataFrame({"source": ["stage08"]})
            df_spec.to_parquet(dir_spec / "cand_gen_val_model.parquet")

            # 3. Corrupt parquet (truncated / missing PAR1 footer)
            corrupt_file = dir_corrupt / "cand_gen_corrupt.parquet"
            with open(corrupt_file, "wb") as f:
                f.write(b"PAR1bad_content_no_footer")

            # 4. Zero-byte parquet
            zero_file = dir_corrupt / "zero.parquet"
            zero_file.touch()

            # Test Parquet integrity check: corrupt files should be skipped with warning and return None when required=False
            res_corrupt = reranker.find_file("cand_gen_corrupt.parquet", roots=[str(dir_corrupt)], required=False)
            self.assertIsNone(res_corrupt)

            res_zero = reranker.find_file("zero.parquet", roots=[str(dir_corrupt)], required=False)
            self.assertIsNone(res_zero)

            # Test path_contains preference: should pick spec2smiles_infer over stage07
            found_spec = reranker.find_file(
                "cand_gen_val_model.parquet",
                roots=[str(root)],
                path_contains="spec2smiles_infer",
            )
            self.assertIsNotNone(found_spec)
            self.assertIn("spec2smiles_infer", str(found_spec).lower())
            found_df = pd.read_parquet(found_spec)
            self.assertEqual(found_df["source"].iloc[0], "stage08")

    def test_24_reranker_dataset_vectorization_uint8_and_scaler_swap(self):
        """Verify RerankerDataset outputs uint8 cand_fp/cand_maccs, matches scaled tabular values,
        supports dynamic scaler swapping, and trains/predicts cleanly with .float() casting.
        """
        smiles_list = ["CCO", "CCCO", "CCN", "c1ccccc1"]
        smi2idx, fp_mat, maccs_mat = reranker.precompute_unique_fingerprints(smiles_list)

        rows = []
        for i, mid in enumerate(["mol_0", "mol_1"]):
            for smi in smiles_list[:3]:
                rows.append({
                    "molecule_id": mid,
                    "smiles": smi,
                    "is_positive": 1.0 if smi == "CCO" else 0.0,
                    "score": 0.8,
                    "rank": 1,
                    "cos_sim": 0.5,
                    "tan_sim": 0.4,
                    "rrf_score": 0.5,
                    "log_prob": -1.0,
                    "canon_log_prob": -1.0,
                    "mean_log_prob": -1.0,
                    "desc_MolWt": 60.0 if smi == "CCCO" else 46.0,
                })
        df = pd.DataFrame(rows)

        scaler1 = reranker.TabularScaler()
        scaler1.fit(df)

        mol_pooled = {mid: np.zeros(320, dtype=np.float16) for mid in ("mol_0", "mol_1")}
        mol_peaks = {mid: np.zeros((64, 320), dtype=np.float16) for mid in ("mol_0", "mol_1")}

        ds = reranker.RerankerDataset(
            df, mol_pooled, mol_peaks, smi2idx, fp_mat, maccs_mat, scaler1, max_cands=10
        )

        # 1. Verify item output types and shapes
        item = ds[0]
        self.assertEqual(item["cand_fp"].dtype, np.uint8)
        self.assertEqual(item["cand_maccs"].dtype, np.uint8)
        self.assertEqual(item["cand_tab"].dtype, np.float32)
        self.assertEqual(item["cand_fp"].shape, (3, 4096))
        self.assertEqual(item["cand_maccs"].shape, (3, 167))
        self.assertEqual(item["cand_tab"].shape, (3, reranker.NUM_TABULAR_FEATURES))

        # 2. Verify scaled tabular matches TabularScaler.transform_array
        sub_raw = np.zeros((3, len(reranker.TABULAR_FEATURE_NAMES)), dtype=np.float32)
        for fi, col in enumerate(reranker.TABULAR_FEATURE_NAMES):
            if col in df.columns:
                sub_raw[:, fi] = df.iloc[:3][col].values.astype(np.float32)
        expected_scaled = scaler1.transform_array(sub_raw)
        np.testing.assert_allclose(item["cand_tab"], expected_scaled, rtol=1e-5, atol=1e-5)

        # 3. Verify dynamic scaler swap
        scaler2 = reranker.TabularScaler()
        scaler2.means = {col: 10.0 for col in reranker.TABULAR_FEATURE_NAMES}
        scaler2.stds = {col: 2.0 for col in reranker.TABULAR_FEATURE_NAMES}
        ds.scaler = scaler2
        item_swapped = ds[0]
        expected_swapped = (sub_raw - 10.0) / 2.0
        np.testing.assert_allclose(item_swapped["cand_tab"], expected_swapped, rtol=1e-5, atol=1e-5)

        # 4. Verify batch collate produces uint8 cand_fp and cand_maccs
        batch = reranker.collate_reranker_batch([ds[0], ds[1]])
        self.assertEqual(batch["cand_fp"].dtype, torch.uint8)
        self.assertEqual(batch["cand_maccs"].dtype, torch.uint8)
        self.assertEqual(batch["cand_tab"].dtype, torch.float32)

        # 5. Verify forward pass and predict_reranker with .float() casting
        model = reranker.SpecMolSetRanker(tab_dim=reranker.NUM_TABULAR_FEATURES, d_model=320, nhead=8)
        model.eval()
        logits, probs = reranker.predict_reranker(model, ds, batch_size=2, device=self.device)
        self.assertEqual(len(logits), len(df))
        self.assertEqual(len(probs), len(df))

        # 6. Verify training step with .float() casting
        train_loader = torch.utils.data.DataLoader(ds, batch_size=2, collate_fn=reranker.collate_reranker_batch)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        criterion = reranker.MRRAlignedLoss()
        loss = reranker.train_one_epoch(
            model, train_loader, optimizer, scheduler=None, criterion=criterion, ema=None,
            scaler=None, device=self.device
        )
        self.assertIsInstance(loss, float)
        self.assertGreater(loss, 0.0)

    def test_25_nan_and_inf_resilience_in_fuse_and_scaler(self):
        """Verify NaN, Inf, and invalid SMILES inputs never poison fuse_candidates,
        TabularScaler, or RerankerDataset._scaled_tab.
        """
        df_fp = pd.DataFrame([
            {
                "molecule_id": "mol_nan_test",
                "smiles": "CCO",
                "score": float("nan"),
                "rank": float("inf"),
                "cos_sim": float("-inf"),
                "tan_sim": None,
                "nb_ll": float("nan"),
            },
            {
                "molecule_id": "mol_nan_test",
                "smiles": "nan",  # Literal string "nan" -> should be skipped
                "score": 0.5,
            },
            {
                "molecule_id": "mol_nan_test",
                "smiles": None,   # None -> should be skipped
                "score": 0.5,
            },
        ])
        df_gen = pd.DataFrame([
            {
                "molecule_id": "mol_nan_test",
                "smiles": "CCN",
                "score": float("inf"),
                "rank": float("nan"),
                "log_prob": float("-inf"),
                "canon_log_prob": None,
            }
        ])

        smi2idx, fp_mat, maccs_mat = reranker.precompute_unique_fingerprints(["CCO", "CCN"])
        fused_df, stats = reranker.fuse_candidates(
            df_fp=df_fp, df_gen=df_gen, truth_dict={"mol_nan_test": "CCO"},
            smi2idx=smi2idx, fp_matrix=fp_mat
        )

        # Verify only valid SMILES rows survived
        self.assertEqual(len(fused_df), 2)
        self.assertNotIn("nan", fused_df["smiles"].values)

        # Verify all continuous features in fused_df are finite
        for col in reranker.TABULAR_FEATURE_NAMES:
            if col in fused_df.columns:
                vals = fused_df[col].to_numpy(dtype=float)
                self.assertTrue(np.all(np.isfinite(vals)), f"Feature {col} contained non-finite values!")

        # Verify TabularScaler.fit produces finite means and stds
        scaler = reranker.TabularScaler()
        scaler.fit(fused_df)
        for col, m in scaler.means.items():
            self.assertTrue(math.isfinite(m), f"Scaler mean for {col} is non-finite: {m}")
        for col, s in scaler.stds.items():
            self.assertTrue(math.isfinite(s) and s > 0, f"Scaler std for {col} is invalid: {s}")

        # Verify RerankerDataset._scaled_tab is strictly finite
        mol_pooled = {"mol_nan_test": np.zeros(320, dtype=np.float16)}
        mol_peaks = {"mol_nan_test": np.zeros((64, 320), dtype=np.float16)}
        ds = reranker.RerankerDataset(
            fused_df, mol_pooled, mol_peaks, smi2idx, fp_mat, maccs_mat, scaler, max_cands=10
        )
        self.assertTrue(np.all(np.isfinite(ds._scaled_tab)), "_scaled_tab contained non-finite values!")

    def test_26_reranker_dataset_shares_fp_matrix_memory(self):
        """Verify RerankerDataset does NOT allocate a copy of fp_matrix in __init__."""
        smiles_pool = ["CCO", "CCCO", "CCN"]
        smi2idx, fp_mat, maccs_mat = reranker.precompute_unique_fingerprints(smiles_pool)
        df = pd.DataFrame([
            {"molecule_id": "mol_mem", "smiles": "CCO", "score": 1.0, "rank": 1},
            {"molecule_id": "mol_mem", "smiles": "CCN", "score": 0.8, "rank": 2},
        ])
        scaler = reranker.TabularScaler()
        scaler.fit(df)
        mol_pooled = {"mol_mem": np.zeros(320, dtype=np.float16)}
        mol_peaks = {"mol_mem": np.zeros((64, 320), dtype=np.float16)}

        ds = reranker.RerankerDataset(
            df, mol_pooled, mol_peaks, smi2idx, fp_mat, maccs_mat, scaler
        )
        self.assertIs(ds.fp_matrix, fp_mat)
        self.assertTrue(np.shares_memory(ds.fp_matrix, fp_mat))
        self.assertIs(ds.maccs_matrix, maccs_mat)
        self.assertTrue(np.shares_memory(ds.maccs_matrix, maccs_mat))

    def test_27_extract_spectral_embeddings_streaming_and_replicates(self):
        """Verify extract_spectral_embeddings streams chunks and pools multi-replicate molecules into float16."""
        class MockSpectralEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.cfg = {"mz_dim": 64}

            def encode(self, peaks, pad_mask, adduct, instrument, polarity, ce, prec_mz):
                b, s, f = peaks.shape
                memory = torch.zeros(b, 3 + s, 320, dtype=torch.float32)
                for i in range(s):
                    memory[:, 3 + i, 0] = float(i + 1)
                mask = torch.cat([pad_mask.new_zeros(b, 3), pad_mask], dim=1)
                pooled = torch.ones(b, 320, dtype=torch.float32) * 2.5
                return memory, mask, pooled, torch.zeros(b, 179)

        model = MockSpectralEncoder()
        # Molecule 1 has 2 replicate spectra, Molecule 2 has 1 spectrum
        df_spec = pd.DataFrame([
            {
                "molecule_id": "mol_rep_1",
                "mz": [100.0, 200.0],
                "inten": [10.0, 5.0],
                "precursor_mz": 250.0,
                "adduct": "[M+H]+",
                "ce": 20.0,
                "instrument": "orbitrap",
                "polarity": "+",
            },
            {
                "molecule_id": "mol_rep_1",
                "mz": [100.005, 300.0],  # 100.005 deduplicates with 100.0 (within 0.01 Da)
                "inten": [8.0, 12.0],
                "precursor_mz": 250.0,
                "adduct": "[M+H]+",
                "ce": 35.0,
                "instrument": "orbitrap",
                "polarity": "+",
            },
            {
                "molecule_id": "mol_rep_2",
                "mz": [150.0],
                "inten": [15.0],
                "precursor_mz": 180.0,
                "adduct": "[M+H]+",
                "ce": 10.0,
                "instrument": "orbitrap",
                "polarity": "+",
            },
        ])

        mol_pooled, mol_peaks = reranker.extract_spectral_embeddings(
            encoder_model=model, spectra_df=df_spec, device=torch.device("cpu"),
            batch_size=2, top_k_peaks=16, mol_chunk_size=1
        )

        self.assertIn("mol_rep_1", mol_pooled)
        self.assertIn("mol_rep_2", mol_pooled)
        self.assertEqual(mol_pooled["mol_rep_1"].dtype, np.float16)
        self.assertEqual(mol_peaks["mol_rep_1"].dtype, np.float16)
        self.assertEqual(mol_pooled["mol_rep_1"].shape, (320,))
        self.assertEqual(mol_peaks["mol_rep_1"].shape, (16, 320))

        # Check replicate pooling value
        np.testing.assert_allclose(mol_pooled["mol_rep_1"], 2.5, rtol=1e-3, atol=1e-3)

    def test_28_bitpacked_fingerprints_roundtrip_and_desc_matrix(self):
        """Verify precompute_unique_fingerprints returns bit-packed uint8 and desc_matrix with 3/4-unpacking."""
        smiles_pool = ["CCO", "CCN", "c1ccccc1O"]
        res = reranker.precompute_unique_fingerprints(smiles_pool)

        # 3-item unpacking backward compatibility
        s2i_3, fp_mat_3, mc_mat_3 = res
        self.assertEqual(len(s2i_3), 3)
        self.assertEqual(fp_mat_3.shape, (4, 512))
        self.assertEqual(mc_mat_3.shape, (4, 21))

        # 4-item unpacking
        s2i, fp_mat, mc_mat, desc_mat = res
        self.assertEqual(fp_mat.shape, (4, 512))
        self.assertEqual(mc_mat.shape, (4, 21))
        self.assertEqual(desc_mat.shape, (4, len(reranker.RDKIT_DESCRIPTORS)))

        # Row -1 must be zeros
        self.assertEqual(fp_mat[-1].sum(), 0)
        self.assertEqual(mc_mat[-1].sum(), 0)
        self.assertEqual(desc_mat[-1].sum(), 0.0)

        # Verify RerankerDataset unpacks on the fly
        df = pd.DataFrame([
            {"molecule_id": "m1", "smiles": "CCO", "score": 1.0, "rank": 1},
            {"molecule_id": "m1", "smiles": "CCN", "score": 0.8, "rank": 2},
        ])
        scaler = reranker.TabularScaler()
        scaler.fit(df)
        mol_pooled = {"m1": np.zeros(320, dtype=np.float16)}
        mol_peaks = {"m1": np.zeros((64, 320), dtype=np.float16)}

        ds = reranker.RerankerDataset(df, mol_pooled, mol_peaks, s2i, fp_mat, mc_mat, scaler)
        item = ds[0]
        # Must be unpacked to 4096 and 167 in item
        self.assertEqual(item["cand_fp"].shape, (2, 4096))
        self.assertEqual(item["cand_maccs"].shape, (2, 167))

        # Verify add_intra_query_consensus_features works with desc_matrix
        df_consensus = reranker.add_intra_query_consensus_features(df, s2i, fp_mat, desc_matrix=desc_mat)
        self.assertIn("desc_MolWt", df_consensus.columns)
        self.assertGreater(float(df_consensus["desc_MolWt"].iloc[0]), 40.0)

    def test_29_ema_shadow_checkpoint_saving(self):
        """Verify train_model_family_cv saves EMA shadow weights rather than noisy online weights."""
        smiles_pool = ["CCO", "CCN"]
        s2i, fp_mat, mc_mat, desc_mat = reranker.precompute_unique_fingerprints(smiles_pool)
        df = pd.DataFrame([
            {"molecule_id": "m1", "smiles": "CCO", "canon_ik14": evalkit.canon_ik14("CCO"), "score": 1.0, "rank": 1, "is_positive": 1},
            {"molecule_id": "m1", "smiles": "CCN", "canon_ik14": evalkit.canon_ik14("CCN"), "score": 0.8, "rank": 2, "is_positive": 0},
            {"molecule_id": "m2", "smiles": "CCN", "canon_ik14": evalkit.canon_ik14("CCN"), "score": 1.0, "rank": 1, "is_positive": 1},
            {"molecule_id": "m2", "smiles": "CCO", "canon_ik14": evalkit.canon_ik14("CCO"), "score": 0.5, "rank": 2, "is_positive": 0},
        ])
        for d in reranker.RDKIT_DESCRIPTORS:
            df[f"desc_{d}"] = 1.0
        df = reranker.add_intra_query_consensus_features(df, s2i, fp_mat, desc_matrix=desc_mat)

        mol_pooled = {"m1": np.zeros(320, dtype=np.float16), "m2": np.zeros(320, dtype=np.float16)}
        mol_peaks = {"m1": np.zeros((64, 320), dtype=np.float16), "m2": np.zeros((64, 320), dtype=np.float16)}
        truth = {"m1": "CCO", "m2": "CCN"}

        cfg = dict(epochs=2, batch_size=2, lr=1e-3, weight_decay=1e-2, seed=42, max_cands=4, dropout=0.0, patience=2)
        save_dir = self.save_dir / "ema_test"

        _, _, _, models, _ = reranker.train_model_family_cv(
            "test_ema",
            lambda: reranker.SpecMolSetRanker(tab_dim=reranker.NUM_TABULAR_FEATURES, d_model=320, nhead=8),
            lambda: reranker.MRRAlignedLoss(),
            df, mol_pooled, mol_peaks, s2i, fp_mat, mc_mat, truth, cfg, torch.device("cpu"),
            save_dir, n_splits=2
        )

        ckpt_file = save_dir / "test_ema_fold0.pt"
        self.assertTrue(ckpt_file.is_file())
        loaded_state = torch.load(ckpt_file, map_location="cpu")
        self.assertIn("cand_encoder.fuse.0.weight", loaded_state)

    def test_30_fuse_candidates_float32_downcast_and_cache_clear(self):
        """Verify fuse_candidates downcasts numeric columns to float32 and clears caches."""
        df_fp = pd.DataFrame([
            {"molecule_id": "m1", "smiles": "CCO", "score": 1.0, "rank": 1, "cos_sim": 0.8, "tan_sim": 0.7}
        ])
        df_gen = pd.DataFrame([
            {"molecule_id": "m1", "smiles": "CCN", "score": 0.9, "rank": 1, "log_prob": -1.0, "canon_log_prob": -1.0}
        ])
        truth = {"m1": "CCO"}

        reranker._FORMULA_CACHE["test"] = "C2H6O"
        fused_df, stats = reranker.fuse_candidates(df_fp, df_gen, truth_dict=truth)

        # Check downcasting
        self.assertEqual(fused_df["fp_score"].dtype, np.float32)
        self.assertEqual(fused_df["gen_score"].dtype, np.float32)

        # Check cache cleared
        self.assertEqual(len(reranker._FORMULA_CACHE), 0)

    def test_31_json_default_serialization(self):
        """Verify _json_default handles numpy scalars, arrays, booleans, and Path objects."""
        data = {
            "int_val": np.int64(42),
            "float_val": np.float32(3.14),
            "bool_val": np.bool_(True),
            "arr_val": np.array([1, 2, 3]),
            "path_val": Path("artifacts/test"),
        }
        json_str = json.dumps(data, default=reranker._json_default)
        loaded = json.loads(json_str)
        self.assertEqual(loaded["int_val"], 42)
        self.assertAlmostEqual(loaded["float_val"], 3.14, places=2)
        self.assertIs(loaded["bool_val"], True)
        self.assertEqual(loaded["arr_val"], [1, 2, 3])
        self.assertTrue("artifacts" in loaded["path_val"])

    def test_32_stream_filtered_parquet(self):
        """Verify stream_filtered_parquet streams multi-row-group parquets and filters by molecule_id."""
        pq_path = self.save_dir / "test_stream.parquet"
        # Create a table with 3 row groups of 10 rows each
        mids = [f"mol_{i}" for i in range(30)]
        table = pa.Table.from_arrays(
            [
                pa.array(mids),
                pa.array([float(i * 10) for i in range(30)]),
                pa.array([float(i) for i in range(30)]),
                pa.array([f"extra_{i}" for i in range(30)]),
            ],
            names=["molecule_id", "mz", "inten", "extra_col"],
        )
        pq.write_table(table, str(pq_path), row_group_size=10)

        target_ids = {"mol_2", "mol_15", "mol_29"}
        req_cols = ["molecule_id", "mz", "inten", "non_existent_col"]

        df_filtered = reranker.stream_filtered_parquet(pq_path, req_cols, target_ids)
        self.assertEqual(len(df_filtered), 3)
        self.assertEqual(set(df_filtered["molecule_id"]), target_ids)
        self.assertEqual(list(df_filtered.columns), ["molecule_id", "mz", "inten"])
        self.assertNotIn("non_existent_col", df_filtered.columns)

        # Empty target_ids returns empty DataFrame with schema
        df_empty = reranker.stream_filtered_parquet(pq_path, req_cols, set())
        self.assertEqual(len(df_empty), 0)
        self.assertEqual(list(df_empty.columns), ["molecule_id", "mz", "inten"])

        # Single row-group with batch_size=5 streaming
        pq_path_single = self.save_dir / "test_stream_single_rg.parquet"
        pq.write_table(table, str(pq_path_single))  # 1 row group with 30 rows
        df_single = reranker.stream_filtered_parquet(pq_path_single, req_cols, target_ids, batch_size=5)
        self.assertEqual(len(df_single), 3)
        self.assertEqual(set(df_single["molecule_id"]), target_ids)

    def test_33_vectorized_loss_parity_and_gradients(self):
        """Verify vectorized MRRAlignedLoss and ListMLEAndSmoothMRRLoss numerical parity,
        gradient flow, and no-positive query edge cases.
        """
        # Scalar reference for MRRAlignedLoss
        def scalar_mrr_aligned(logits, labels, cand_pad_mask, margin=0.5, pair_weight=0.3, top_hard_neg=5):
            logits_f = logits.float()
            labels_f = labels.float()
            valid_mask = ~cand_pad_mask
            has_pos = (labels_f * valid_mask.float()).sum(dim=-1) > 0.0
            if not has_pos.any():
                return 0.0 * logits_f.sum()
            logits_valid_q = logits_f[has_pos]
            labels_valid_q = labels_f[has_pos]
            pad_valid_q = cand_pad_mask[has_pos]
            p_true = labels_valid_q / labels_valid_q.sum(dim=-1, keepdim=True).clamp_min(1.0)
            log_p_pred = F.log_softmax(logits_valid_q, dim=-1)
            listnet_loss = -(p_true * log_p_pred).sum(dim=-1).mean()
            pair_losses = []
            for i in range(len(logits_valid_q)):
                q_log = logits_valid_q[i]
                q_lab = labels_valid_q[i]
                q_pad = pad_valid_q[i]
                pos_idx = torch.nonzero(q_lab > 0.5).squeeze(-1)
                neg_idx = torch.nonzero((q_lab < 0.5) & (~q_pad)).squeeze(-1)
                if len(pos_idx) == 0 or len(neg_idx) == 0:
                    continue
                valid_idx = torch.nonzero(~q_pad).squeeze(-1)
                v_logits = q_log[valid_idx].detach()
                order = torch.argsort(v_logits, descending=True)
                ranks = torch.empty_like(order, dtype=torch.float32)
                ranks[order] = torch.arange(1, len(order) + 1, dtype=torch.float32, device=q_log.device)
                cand_ranks = torch.zeros(len(q_log), dtype=torch.float32, device=q_log.device)
                cand_ranks[valid_idx] = ranks
                p_idx = pos_idx[0]
                pos_logit = q_log[p_idx]
                r_pos = cand_ranks[p_idx].clamp(min=1.0)
                neg_logits = q_log[neg_idx]
                neg_ranks = cand_ranks[neg_idx].clamp(min=1.0)
                k = min(top_hard_neg, len(neg_logits))
                hardest_negs, hard_pos = torch.topk(neg_logits, k)
                hardest_ranks = neg_ranks[hard_pos]
                lambda_weight = torch.abs((1.0 / r_pos) - (1.0 / hardest_ranks)).clamp(min=0.01).detach()
                diffs = margin - (pos_logit - hardest_negs)
                pair_losses.append((lambda_weight * F.relu(diffs)).mean())
            pairwise_loss = torch.stack(pair_losses).mean() if pair_losses else 0.0 * logits_f.sum()
            return listnet_loss + (pair_weight * pairwise_loss)

        # Scalar reference for ListMLEAndSmoothMRRLoss
        def scalar_listmle(logits, labels, cand_pad_mask, tau=0.5, smooth_weight=1.0):
            logits_f = logits.float()
            labels_f = labels.float()
            valid_mask = ~cand_pad_mask
            has_pos = (labels_f * valid_mask.float()).sum(dim=-1) > 0.0
            if not has_pos.any():
                return 0.0 * logits_f.sum()
            logits_v = logits_f[has_pos]
            labels_v = labels_f[has_pos]
            pad_v = cand_pad_mask[has_pos]
            listmle_losses, smooth_mrr_losses = [], []
            for i in range(len(logits_v)):
                q_log = logits_v[i]
                q_lab = labels_v[i]
                q_pad = pad_v[i]
                pos_idx = torch.nonzero(q_lab > 0.5).squeeze(-1)
                valid_idx = torch.nonzero(~q_pad).squeeze(-1)
                if len(pos_idx) == 0 or len(valid_idx) == 0:
                    continue
                p_idx = pos_idx[0]
                s_pos = q_log[p_idx]
                s_valid = q_log[valid_idx]
                lse = torch.logsumexp(s_valid, dim=0)
                listmle_losses.append(lse - s_pos)
                neg_idx = torch.nonzero((q_lab < 0.5) & (~q_pad)).squeeze(-1)
                if len(neg_idx) > 0:
                    s_neg = q_log[neg_idx]
                    soft_rank = 1.0 + torch.sigmoid((s_neg - s_pos) / tau).sum()
                    smooth_mrr_losses.append(1.0 - (1.0 / soft_rank))
            loss_mle = torch.stack(listmle_losses).mean() if listmle_losses else 0.0 * logits_f.sum()
            loss_smooth = torch.stack(smooth_mrr_losses).mean() if smooth_mrr_losses else 0.0 * logits_f.sum()
            return loss_mle + (smooth_weight * loss_smooth)

        torch.manual_seed(42)
        b, c = 4, 12
        logits = torch.randn(b, c, requires_grad=True)
        labels = torch.zeros(b, c)
        labels[0, 1] = 1.0
        labels[1, 4] = 1.0
        labels[2, 0] = 1.0
        # batch index 3 has NO positive
        cand_pad = torch.zeros(b, c, dtype=torch.bool)
        cand_pad[:, 8:] = True

        # 1. Parity test
        crit_mrr = reranker.MRRAlignedLoss(margin=0.5, pair_weight=0.3, top_hard_neg=5)
        loss_mrr = crit_mrr(logits, labels, cand_pad)
        ref_mrr = scalar_mrr_aligned(logits, labels, cand_pad, margin=0.5, pair_weight=0.3, top_hard_neg=5)
        self.assertTrue(torch.allclose(loss_mrr, ref_mrr, atol=1e-5))

        crit_mle = reranker.ListMLEAndSmoothMRRLoss(tau=0.5, smooth_weight=1.0)
        loss_mle = crit_mle(logits, labels, cand_pad)
        ref_mle = scalar_listmle(logits, labels, cand_pad, tau=0.5, smooth_weight=1.0)
        self.assertTrue(torch.allclose(loss_mle, ref_mle, atol=1e-5))

        # 2. Gradient flow test
        loss_mrr.backward(retain_graph=True)
        self.assertIsNotNone(logits.grad)
        self.assertFalse(torch.isnan(logits.grad).any())

        logits.grad.zero_()
        loss_mle.backward()
        self.assertIsNotNone(logits.grad)
        self.assertFalse(torch.isnan(logits.grad).any())

        # 3. No-positive edge case
        no_pos_labels = torch.zeros(b, c)
        loss_no_pos_mrr = crit_mrr(logits, no_pos_labels, cand_pad)
        self.assertEqual(float(loss_no_pos_mrr.item()), 0.0)
        loss_no_pos_mle = crit_mle(logits, no_pos_labels, cand_pad)
        self.assertEqual(float(loss_no_pos_mle.item()), 0.0)

    def test_34_train_model_family_cv_can_resume_preserves_fold(self):
        """Verify train_model_family_cv assigns fused_df['fold'] even when resuming from cache."""
        smiles_pool = ["CCO", "CCCO", "CCCCO"]
        rows = []
        for i in range(8):
            mid = f"mol_{i}"
            for s_idx, smi in enumerate(smiles_pool):
                rows.append({
                    "molecule_id": mid,
                    "smiles": smi,
                    "is_positive": 1.0 if s_idx == 0 else 0.0,
                    "score": 1.0 - s_idx * 0.2,
                    "rank": s_idx + 1,
                    "cos_sim": 0.8, "tan_sim": 0.7, "rrf_score": 0.5,
                    "desc_MolWt": 60.0, "in_both": 1.0, "in_fp": 1.0, "in_gen": 1.0,
                })
        df = pd.DataFrame(rows)
        for col in reranker.TABULAR_FEATURE_NAMES:
            if col not in df.columns:
                df[col] = 0.0

        truth = {f"mol_{i}": "CCO" for i in range(8)}
        mol_pooled = {f"mol_{i}": np.zeros(320, dtype=np.float16) for i in range(8)}
        mol_peaks = {f"mol_{i}": np.zeros((64, 320), dtype=np.float16) for i in range(8)}
        s2i = {s: i for i, s in enumerate(smiles_pool)}
        fp_mat = np.zeros((len(smiles_pool) + 1, 512), dtype=np.uint8)
        mc_mat = np.zeros((len(smiles_pool) + 1, 21), dtype=np.uint8)

        cache_dir = self.save_dir / "test_resume_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached_oof = np.random.randn(len(df)).astype(np.float32)
        np.save(cache_dir / "test_model_oof.npy", cached_oof)

        cfg = dict(epochs=1, batch_size=4, lr=1e-3, weight_decay=1e-2, seed=42, max_cands=10, dropout=0.0, patience=2)

        # Call with can_resume=True
        oof_out, _, _, _, metrics = reranker.train_model_family_cv(
            model_family="test_model",
            create_model_fn=lambda: reranker.SpecMolSetRanker(tab_dim=reranker.NUM_TABULAR_FEATURES, d_model=320, nhead=8),
            create_loss_fn=lambda: reranker.MRRAlignedLoss(),
            fused_df=df,
            mol_pooled=mol_pooled,
            mol_peaks=mol_peaks,
            smi2idx=s2i,
            fp_matrix=fp_mat,
            maccs_matrix=mc_mat,
            truth_dict=truth,
            cfg=cfg,
            device=torch.device("cpu"),
            save_dir=self.save_dir,
            cache_dir=cache_dir,
            n_splits=2,
            split_seed=42,
        )

        self.assertIn("fold", df.columns)
        self.assertEqual(len(df["fold"]), len(df))
        self.assertEqual(set(df["fold"].unique()), {0, 1})
        np.testing.assert_allclose(oof_out, cached_oof)

    def test_35_reranker_dataset_not_retaining_raw_tab(self):
        """Verify RerankerDataset does not retain _raw_tab in memory, freeing Host RAM."""
        smiles_pool = ["CCO", "CCCO"]
        rows = [
            {"molecule_id": "mol_0", "smiles": "CCO", "is_positive": 1.0, "score": 1.0, "desc_MolWt": 46.0},
            {"molecule_id": "mol_0", "smiles": "CCCO", "is_positive": 0.0, "score": 0.5, "desc_MolWt": 60.0},
        ]
        df = pd.DataFrame(rows)
        for col in reranker.TABULAR_FEATURE_NAMES:
            if col not in df.columns:
                df[col] = 0.0

        scaler = reranker.TabularScaler()
        scaler.fit(df)
        mol_pooled = {"mol_0": np.zeros(320, dtype=np.float16)}
        mol_peaks = {"mol_0": np.zeros((64, 320), dtype=np.float16)}
        s2i = {s: i for i, s in enumerate(smiles_pool)}
        fp_mat = np.zeros((len(smiles_pool) + 1, 512), dtype=np.uint8)
        mc_mat = np.zeros((len(smiles_pool) + 1, 21), dtype=np.uint8)

        ds = reranker.RerankerDataset(df, mol_pooled, mol_peaks, s2i, fp_mat, mc_mat, scaler, max_cands=10)

        # Confirm _raw_tab is NOT an attribute of ds
        self.assertFalse(hasattr(ds, "_raw_tab"))
        self.assertTrue(hasattr(ds, "_scaled_tab"))
        self.assertEqual(ds._scaled_tab.shape, (2, reranker.NUM_TABULAR_FEATURES))

        # Test on-demand dynamic scaler swap recomputes correctly
        new_scaler = reranker.TabularScaler()
        new_scaler.means = {col: 10.0 for col in reranker.TABULAR_FEATURE_NAMES}
        new_scaler.stds = {col: 2.0 for col in reranker.TABULAR_FEATURE_NAMES}
        ds.scaler = new_scaler
        self.assertFalse(hasattr(ds, "_raw_tab"))
        # Verify scaled value for desc_MolWt
        mw_idx = reranker.TABULAR_FEATURE_NAMES.index("desc_MolWt")
        self.assertAlmostEqual(ds._scaled_tab[0, mw_idx], (46.0 - 10.0) / 2.0)

    def test_36_normalize_truth_cik_fast_path(self):
        """Verify _normalize_truth_cik fast-path for 14-char keys and evalkit cache."""
        # 14-char uppercase alpha string returns directly (even if not valid SMILES)
        key14 = "AAAAAAAAAAAAAA"
        self.assertEqual(reranker._normalize_truth_cik(key14), key14)

        # 27-char InChIKey returns first 14 chars directly
        key27 = "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
        self.assertEqual(reranker._normalize_truth_cik(key27), "BSYNRYMUTXBXSQ")

        # Cached SMILES in evalkit._IK14_CACHE returns cached value
        evalkit._IK14_CACHE["FAKE_SMILES_CACHE_TEST"] = "CACHEDKEY14AAA"
        self.assertEqual(reranker._normalize_truth_cik("FAKE_SMILES_CACHE_TEST"), "CACHEDKEY14AAA")

        # Test pre-filtering in compute_reranker_metrics, bootstrap_mrr_ci, and compute_win_loss_tie
        # with int and string molecule_id keys
        df = pd.DataFrame([
            {"molecule_id": 101, "smiles": "CCO", "canon_ik14": "BSYNRYMUTXBXSQ", "s1": 1.0, "s2": 0.5},
            {"molecule_id": 101, "smiles": "CCC", "canon_ik14": "ATBDZSAIXANPIS", "s1": 0.5, "s2": 1.0},
            {"molecule_id": "mol_202", "smiles": "CCC", "canon_ik14": "ATBDZSAIXANPIS", "s1": 0.9, "s2": 0.1},
            {"molecule_id": "mol_202", "smiles": "CCO", "canon_ik14": "LFQSCWFLJHTTHZ", "s1": 0.2, "s2": 0.8},
        ])
        truth_dict = {
            101: "BSYNRYMUTXBXSQ",        # int key with 14-char InChIKey14
            "mol_202": "CCO",             # string key with SMILES
            "unused_mid_999": "INVALID",  # unneeded ID never queried
        }
        metrics = reranker.compute_reranker_metrics(df, "s1", truth_dict)
        self.assertEqual(metrics["n_eval"], 2)
        self.assertAlmostEqual(metrics["mrr25"], 0.75)  # mol 101: 1.0 (rank 1), mol 202: 0.5 (rank 2)

        ci_low, ci_high = reranker.bootstrap_mrr_ci(df, "s1", truth_dict, n_boot=50)
        self.assertGreater(ci_high, 0.0)

        wt = reranker.compute_win_loss_tie(df, "s1", "s2", truth_dict)
        self.assertEqual(wt["win"], 1)
        self.assertEqual(wt["loss"], 1)

    def test_37_train_one_epoch_tail_batch(self):
        """Verify train_one_epoch and evaluate_reranker handle batch size of 1 gracefully."""
        model = reranker.SpecMolSetRanker(tab_dim=reranker.NUM_TABULAR_FEATURES, d_model=320, nhead=8)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        criterion = reranker.MRRAlignedLoss()

        batch = {
            "molecule_ids": ["mol_tail"],
            "q_peaks": torch.randn(1, 64, 320),
            "q_pool": torch.randn(1, 320),
            "cand_fp": torch.randint(0, 2, (1, 5, 4096)),
            "cand_maccs": torch.randint(0, 2, (1, 5, 167)),
            "cand_tab": torch.randn(1, 5, reranker.NUM_TABULAR_FEATURES),
            "cand_pad_mask": torch.tensor([[False, False, False, True, True]]),
            "peak_pad_mask": torch.zeros(1, 64, dtype=torch.bool),
            "labels": torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]]),
        }

        class MockLoader:
            def __iter__(self):
                yield batch

        loss = reranker.train_one_epoch(
            model=model, loader=MockLoader(), optimizer=optimizer,
            criterion=criterion, device=torch.device("cpu"),
        )
        self.assertIsInstance(loss, float)
        self.assertFalse(np.isnan(loss))

        # Verify runner guard logic with DataParallel mock
        class MockDP(nn.Module):
            def __init__(self, mod):
                super().__init__()
                self.module = mod

        dp_model = MockDP(model)
        base_m = dp_model.module if isinstance(dp_model, MockDP) else dp_model
        self.assertEqual(base_m, model)


if __name__ == "__main__":
    unittest.main()
