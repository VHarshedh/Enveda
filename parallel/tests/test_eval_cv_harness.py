"""
Unit tests for the Evaluation and Cross-Validation Harness (eval_cv_harness.py).
Uses lightweight synthetic tensors and mock data only (safe for local laptop execution,
no full Kaggle datasets or long training loops).
"""
import ast
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import eval_cv_harness as harness


class TestEvalCVHarness(unittest.TestCase):
    def setUp(self):
        # 6 mock molecules with replicate spectra
        records = []
        base_smiles = ["CCO", "CC(=O)O", "CCN", "c1ccccc1O", "CC(=O)C", "c1ccncc1"]
        base_pmzs = [47.049, 61.028, 46.065, 95.049, 59.049, 80.049]
        for i in range(12):
            idx = i % 6
            mid = f"mol_{idx:02d}"
            records.append({
                "molecule_id": mid,
                "smiles": base_smiles[idx],
                "precursor_mz": base_pmzs[idx],
                "adduct": "[M+H]+",
                "polarity": "positive",
                "instrument_type": "timsTOF" if idx % 2 == 0 else "Orbitrap",
                "fold_identity": 0 if idx < 4 else 1,
                "ms2_mzs": [base_pmzs[idx] - 18.0, base_pmzs[idx] - 2.0],
                "ms2_normalized_intensities": [0.6, 1.0],
                "collision_energy_ev": 20.0 + (i // 6) * 10.0,
            })
        self.mock_train_df = pd.DataFrame(records)
        self.mock_folds_df = pd.DataFrame({
            "molecule_id": [f"mol_{i:02d}" for i in range(6)],
            "fold_identity": [0, 0, 0, 0, 1, 1],
        })

    def test_tautomer_canonicalization(self):
        """Test tautomer canonicalization invariant on keto-enol pair."""
        keto = "CC(=O)CC(=O)C"
        enol = "CC(=O)C=C(O)C"
        k_key = harness.canon_ik14(keto)
        e_key = harness.canon_ik14(enol)
        if harness.HAS_RDKIT:
            self.assertEqual(k_key, e_key, "Keto-enol tautomers must map to identical InChIKey14")
            self.assertEqual(len(k_key), 14)
        else:
            self.assertTrue(len(k_key) > 0)

    def test_adduct_calculations_and_charges(self):
        """Test exact adduct math with z=1 and z=2 and polarity fallbacks without smiles."""
        pmz = 300.0
        m_pos = harness.calc_neutral_mass(pmz, "[M+H]+", "positive")
        self.assertAlmostEqual(m_pos, pmz - 1.007276, places=5)

        m_neg = harness.calc_neutral_mass(pmz, "[M-H]-", "negative")
        self.assertAlmostEqual(m_neg, pmz - (-1.007276), places=5)

        m_2h_pos = harness.calc_neutral_mass(pmz, "[M+2H]2+", "positive")
        self.assertAlmostEqual(m_2h_pos, 2 * pmz - 2.014552, places=4)

        m_2h_neg = harness.calc_neutral_mass(pmz, "[M-2H]2-", "negative")
        self.assertAlmostEqual(m_2h_neg, 2 * pmz + 2.014552, places=4)

        m_unk_pos = harness.calc_neutral_mass(pmz, None, "positive")
        self.assertAlmostEqual(m_unk_pos, pmz - 1.007276, places=5)

        m_unk_neg = harness.calc_neutral_mass(pmz, "UNKNOWN_ADDUCT", "negative")
        self.assertAlmostEqual(m_unk_neg, pmz + 1.007276, places=5)

    def test_adduct_water_loss_charge(self):
        """Specifically assert calc_neutral_mass(283.0, '[M+H-H2O]+') == 300.00274 (not z=2)."""
        nm = harness.calc_neutral_mass(283.0, "[M+H-H2O]+", "positive")
        self.assertAlmostEqual(nm, 300.00274, places=4)
        # Verify it did not falsely assign z=2 (which would yield ~600.0)
        self.assertLess(nm, 400.0)

        # Also verify [M-H-H2O]- does not falsely get z=2
        nm_neg = harness.calc_neutral_mass(283.0, "[M-H-H2O]-", "negative")
        self.assertAlmostEqual(nm_neg, 283.0 - (-19.018317), places=4)
        self.assertLess(nm_neg, 400.0)

    def test_molecule_level_grouping_and_replicates(self):
        """Test grouping replicate spectra by molecule_id before scoring."""
        slices = harness.load_evaluation_slices(self.mock_train_df, self.mock_folds_df, None)
        f0_all = slices["fold0_all"]
        self.assertEqual(len(f0_all), 4)
        self.assertEqual(f0_all["molecule_id"].nunique(), len(f0_all))
        first_row = f0_all.iloc[0]
        self.assertEqual(first_row["n_replicates"], 2)
        self.assertEqual(len(first_row["spectra"]), 2)
        self.assertIn("neutral_mass", f0_all.columns)
        self.assertIn("true_ik14", f0_all.columns)

    def test_parse_polarity_and_collision_energy(self):
        """Test robust polarity and collision energy parsing across formats and datatypes."""
        self.assertEqual(harness.parse_polarity("positive"), "positive")
        self.assertEqual(harness.parse_polarity("pos"), "positive")
        self.assertEqual(harness.parse_polarity("+1"), "positive")
        self.assertEqual(harness.parse_polarity(1), "positive")
        self.assertEqual(harness.parse_polarity("+"), "positive")
        self.assertEqual(harness.parse_polarity("negative"), "negative")
        self.assertEqual(harness.parse_polarity("neg"), "negative")
        self.assertEqual(harness.parse_polarity("-1"), "negative")
        self.assertEqual(harness.parse_polarity(-1), "negative")
        self.assertEqual(harness.parse_polarity("-"), "negative")
        self.assertEqual(harness.parse_polarity(None), "positive")
        self.assertEqual(harness.parse_polarity(np.nan), "positive")

        self.assertAlmostEqual(harness.parse_collision_energy(35.0), 35.0)
        self.assertAlmostEqual(harness.parse_collision_energy("25.5"), 25.5)
        self.assertAlmostEqual(harness.parse_collision_energy([10.0, 20.0, 30.0]), 20.0)
        self.assertAlmostEqual(harness.parse_collision_energy(np.array([15.0, 45.0])), 30.0)
        self.assertAlmostEqual(harness.parse_collision_energy(None, default=20.0), 20.0)
        self.assertAlmostEqual(harness.parse_collision_energy(np.nan, default=20.0), 20.0)
        self.assertAlmostEqual(harness.parse_collision_energy([], default=20.0), 20.0)

    def test_raw_competition_schema_join_and_negative_mode(self):
        """
        Test raw competition train.parquet schema without molecule_id column:
        (spectrum_id, inchikey14, smiles, ionization_mode, list-valued collision_energy_ev)
        joined with spectra_folds-style DataFrame (spectrum_id, fold), asserting both
        fold0_timstof and fold0_all group cleanly with negative-mode polarity preserved.
        """
        raw_train_df = pd.DataFrame([
            {
                "spectrum_id": "s_neg_1a",
                "inchikey14": "IK14_MOL_NEG1",
                "smiles": "CC(=O)[O-]",
                "ionization_mode": "negative",
                "collision_energy_ev": [15.0, 30.0],
                "instrument_type": "timsTOF",
                "precursor_mz": 89.024,
                "adduct": "[M-H]-",
                "ms2_mzs": np.array([45.0, 60.0, 89.0]),
                "ms2_normalized_intensities": np.array([0.3, 0.7, 1.0]),
            },
            {
                "spectrum_id": "s_neg_1b",
                "inchikey14": "IK14_MOL_NEG1",
                "smiles": "CC(=O)[O-]",
                "ionization_mode": "neg",
                "collision_energy_ev": [20.0, 40.0],
                "instrument_type": "timsTOF",
                "precursor_mz": 89.024,
                "adduct": "[M-H]-",
                "ms2_mzs": np.array([45.0, 70.0]),
                "ms2_normalized_intensities": np.array([0.5, 1.0]),
            },
            {
                "spectrum_id": "s_neg_2",
                "inchikey14": "IK14_MOL_NEG2",
                "smiles": "[O-]c1ccccc1",
                "ionization_mode": "-1",
                "collision_energy_ev": np.array([20.0, 40.0]),
                "instrument_type": "timsTOF",
                "precursor_mz": 93.034,
                "adduct": "[M-H]-",
                "ms2_mzs": np.array([65.0, 93.0]),
                "ms2_normalized_intensities": np.array([0.8, 1.0]),
            },
            {
                "spectrum_id": "s_neg_3",
                "inchikey14": "IK14_MOL_NEG3",
                "smiles": "CC(=O)CC(=O)[O-]",
                "ionization_mode": -1,
                "collision_energy_ev": 25.0,
                "instrument_type": "Orbitrap",
                "precursor_mz": 101.024,
                "adduct": "[M-H]-",
                "ms2_mzs": np.array([43.0, 58.0, 101.0]),
                "ms2_normalized_intensities": np.array([0.4, 0.9, 1.0]),
            },
            {
                "spectrum_id": "s_pos_4",
                "inchikey14": "IK14_MOL_POS4",
                "smiles": "CCO",
                "ionization_mode": "positive",
                "collision_energy_ev": [20.0],
                "instrument_type": "timsTOF",
                "precursor_mz": 47.049,
                "adduct": "[M+H]+",
                "ms2_mzs": np.array([31.0, 45.0]),
                "ms2_normalized_intensities": np.array([0.6, 1.0]),
            },
        ])

        spectra_folds_df = pd.DataFrame({
            "spectrum_id": ["s_neg_1a", "s_neg_1b", "s_neg_2", "s_neg_3", "s_pos_4"],
            "fold": [0, 0, 0, 0, 1],
        })

        slices = harness.load_evaluation_slices(raw_train_df, spectra_folds_df, None)
        f0_timstof = slices["fold0_timstof"]
        f0_all = slices["fold0_all"]

        # fold0_all includes 3 molecules (s_pos_4 is fold 1)
        self.assertEqual(len(f0_all), 3)
        self.assertEqual(f0_all["molecule_id"].nunique(), 3)

        # fold0_timstof excludes Orbitrap (s_neg_3), leaving 2 molecules
        self.assertEqual(len(f0_timstof), 2)
        self.assertEqual(f0_timstof["molecule_id"].nunique(), 2)

        # molecule_id cleanly derived from inchikey14
        mids = set(f0_timstof["molecule_id"])
        self.assertEqual(mids, {"IK14_MOL_NEG1", "IK14_MOL_NEG2"})

        # Replicates grouped under IK14_MOL_NEG1
        row_1 = f0_timstof[f0_timstof["molecule_id"] == "IK14_MOL_NEG1"].iloc[0]
        self.assertEqual(row_1["n_replicates"], 2)
        self.assertEqual(len(row_1["spectra"]), 2)

        # Negative-mode polarity preserved in both fold0_timstof and fold0_all
        for row in f0_timstof.itertuples():
            self.assertEqual(row.polarity_bin, "negative")
            for spec in row.spectra:
                self.assertEqual(spec["polarity"], "negative")

        # Collision energy correctly parsed from list/ndarray mean
        ce_1a = row_1["spectra"][0]["collision_energy"]
        ce_1b = row_1["spectra"][1]["collision_energy"]
        self.assertAlmostEqual(ce_1a, 22.5, places=4)
        self.assertAlmostEqual(ce_1b, 30.0, places=4)

        # Ensure passing np.ndarray ms2_mzs/intensities into run_real_channel_evaluations completes without ValueError
        pool_df = pd.DataFrame({
            "mono_mass": [90.031, 94.041],
            "scorer_key": ["IK14_MOL_NEG1", "IK14_MOL_NEG2"],
            "normalized_smiles": ["CC(=O)O", "Oc1ccccc1"],
            "src": ["test", "test"],
        })
        pool = harness.build_candidate_pool(pool_df)
        assets = {
            "v1_model": None, "v80_model": None, "fpnet_f0": None,
            "dreams_idx": None, "dreams_emb": None, "spec2mol": None,
            "popularity": None, "units": None,
        }
        pop_maps = {"raw_pop": {}, "canon_pop": {}, "mesh": {}, "synonyms": {}}
        ch_preds, ch_scores, oof_records = harness.run_real_channel_evaluations(
            f0_timstof, pool, assets, pop_maps, device="cpu", smoke_test=True
        )
        self.assertGreater(len(ch_preds), 0)
        self.assertGreater(len(oof_records), 0)

    def test_build_candidate_pool_alias_fallback(self):
        """Test build_candidate_pool auto-resolves mono_mass/scorer_key/normalized_smiles aliases."""
        alias_df = pd.DataFrame({
            "mono_mass": [100.05, 200.10],
            "scorer_key": ["KEY_1", "KEY_2"],
            "normalized_smiles": ["CCO", "CCN"],
            "src": ["alias_db", "alias_db"],
        })
        pool = harness.build_candidate_pool(alias_df)
        self.assertEqual(pool.size, 2)
        np.testing.assert_allclose(pool.masses, np.array([100.05, 200.10]))
        self.assertEqual(pool.ik14s, ["KEY_1", "KEY_2"])
        self.assertEqual(pool.smiles, ["CCO", "CCN"])

    def test_mrr25_and_metrics(self):
        """Test MRR@25 ranking metric calculations."""
        truths = {"m1": "KEY_A", "m2": "KEY_B", "m3": "KEY_C"}
        preds = {
            "m1": ["KEY_A", "KEY_X", "KEY_Y"],
            "m2": ["KEY_X", "KEY_B", "KEY_Y"],
            "m3": ["KEY_X"] * 30,
        }
        res = harness.evaluate_predictions(preds, truths)
        expected_mrr = (1.0 + 0.5 + 0.0) / 3.0
        self.assertAlmostEqual(res["mrr25"], expected_mrr, places=4)
        self.assertAlmostEqual(res["top1"], 1.0 / 3.0, places=4)
        self.assertAlmostEqual(res["top5"], 2.0 / 3.0, places=4)
        self.assertAlmostEqual(res["top25"], 2.0 / 3.0, places=4)

    def test_dedup_in_mrr25(self):
        """Test candidate deduplication preserves highest rank."""
        ranked = ["KEY_X", "KEY_X", "KEY_A", "KEY_A"]
        rr = harness.calc_mrr25(ranked, "KEY_A")
        self.assertAlmostEqual(rr, 0.5, places=4)

    def test_aligned_bootstrap_and_win_loss(self):
        """Test bootstrap CI and win/loss/tie aligned on query keys."""
        rr_a = {"m1": 1.0, "m2": 0.5, "m3": 0.0}
        rr_b = {"m1": 0.5, "m2": 0.5, "m3": 0.0}
        wlt = harness.compute_win_loss_tie(rr_a, rr_b, query_order=["m1", "m2", "m3"])
        self.assertEqual(wlt["win"], 1)
        self.assertEqual(wlt["loss"], 0)
        self.assertEqual(wlt["tie"], 2)

        ci_res = harness.paired_bootstrap_ci(rr_a, rr_b, n_boot=200, seed=42)
        self.assertIn("ci_a", ci_res)
        self.assertIn("ci_delta", ci_res)
        self.assertTrue(ci_res["ci_delta"][0] <= ci_res["ci_delta"][1])

    def test_candidate_pool_and_3tier_recall(self):
        """Test candidate pool building, 3-tier recall ceiling and PubChem mmap fallback."""
        pool_df = pd.DataFrame({
            "mass": [46.0418, 60.0211, 45.0578, 94.0418],
            "key": [harness.canon_ik14(s) for s in ["CCO", "CC(=O)O", "CCN", "c1ccccc1O"]],
            "smiles": ["CCO", "CC(=O)O", "CCN", "c1ccccc1O"],
            "src": ["pool"] * 4,
        })
        v2_pool = harness.build_candidate_pool(pool_df)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            mass_path = tmp / "pc_mass.npy"
            np.save(mass_path, np.array([46.0418, 50.0, 94.0418], dtype=np.float64))

            slices = harness.load_evaluation_slices(self.mock_train_df, self.mock_folds_df)
            f0_all = slices["fold0_all"]

            audit_res = harness.audit_3tier_pool_recall(
                f0_all, v2_pool, v2_pool, pc_mass_path=mass_path, ppm=10.0
            )
            self.assertIn("tier1_v2_recall", audit_res)
            self.assertIn("tier2_superpool_recall", audit_res)
            self.assertIn("tier3_pubchem_recall", audit_res)
            self.assertGreater(audit_res["tier1_hits"], 0)

    def test_superpool_assembly_scorer_key_and_mass_filtering(self):
        """Test SuperPool assembly skips serial canon_ik14 when scorer_key is present."""
        v2_df = pd.DataFrame({
            "mass": [100.0],
            "scorer_key": ["PRECOMP_KEY_V2"],
            "smiles": ["CCO"],
            "src": ["v2"],
        })
        supp_df = pd.DataFrame({
            "exact_mass": [100.0, 500.0],
            "scorer_key": ["PRECOMP_KEY_SUPP1", "PRECOMP_KEY_SUPP2"],
            "smiles": ["CC(=O)C", "C1CCCCC1"],
            "src": ["supp", "supp"],
        })
        queries_df = pd.DataFrame({"neutral_mass": [100.0]})

        # Filter by queries_df mass +-20 ppm should drop the 500.0 Da molecule
        superpool = harness.assemble_casmi_superpool(v2_df, [supp_df], queries_df=queries_df)
        self.assertEqual(superpool.size, 2)
        self.assertIn("PRECOMP_KEY_V2", superpool.ik14s)
        self.assertIn("PRECOMP_KEY_SUPP1", superpool.ik14s)
        self.assertNotIn("PRECOMP_KEY_SUPP2", superpool.ik14s)

    def test_assert_fpnet_leak_free(self):
        """Test leak-free verification on disjoint vs leaking keys."""
        queries = pd.DataFrame({"true_ik14": ["KEY_A", "KEY_B"]})
        disjoint_keys = {"KEY_X", "KEY_Y", "KEY_Z"}
        harness.assert_fpnet_leak_free(queries, disjoint_keys)

        leaking_keys = {"KEY_A", "KEY_OTHER"}
        with self.assertRaises(AssertionError):
            harness.assert_fpnet_leak_free(queries, leaking_keys)

    def test_spectrum_candidate_model_batched_scoring(self):
        """Test SpectrumCandidateModel forward pass and batched scoring on synthetic tensors."""
        cfg = {"width": 64, "heads": 4, "layers": 2, "fp_bits": 128, "temperature": 0.1, "fp_score_weight": 1.0}
        model = harness.SpectrumCandidateModel(cfg)
        feat_handler = harness.FeatureHandler(fp_bits=128)

        query_spectra = [
            {"mzs": [50.0, 100.0], "intensities": [0.5, 1.0], "precursor_mz": 120.0, "adduct": "[M+H]+", "polarity": "positive", "collision_energy": 20.0},
        ]
        candidate_smiles = ["CCO", "CC(=O)O", "CCN"]

        scores = harness.batch_score_spectrum_model(
            model, feat_handler, cfg, query_spectra, candidate_smiles, device="cpu"
        )
        self.assertEqual(len(scores), len(candidate_smiles))
        self.assertTrue(np.all(np.isfinite(scores)))

    def test_load_spectrum_model_code_bundle_and_mismatched_state_dict(self):
        """Test load_spectrum_model uses code_bundle_path and rejects mismatched state dicts."""
        if not harness.HAS_TORCH:
            return
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            code_dir = tmp / "code_bundle"
            code_dir.mkdir()
            (code_dir / "model.py").write_text(
                "import torch\nimport torch.nn as nn\n"
                "class SpectrumCandidateModel(nn.Module):\n"
                "    def __init__(self, cfg=None):\n"
                "        super().__init__()\n"
                "        self.fc = nn.Linear(10, 10)\n",
                encoding="utf-8"
            )
            (code_dir / "features.py").write_text(
                "class DummyFeatures:\n    pass\n",
                encoding="utf-8"
            )

            # 1. Valid checkpoint in a checkpoint-only directory
            ckpt_only_dir = tmp / "ckpt_only"
            ckpt_only_dir.mkdir()
            torch.save({"state_dict": {"fc.weight": torch.eye(10), "fc.bias": torch.zeros(10)}}, ckpt_only_dir / "final_model.pt")

            model, feat, cfg = harness.load_spectrum_model(
                ckpt_only_dir,
                checkpoint_name="final_model.pt",
                device="cpu",
                code_bundle_path=code_dir,
            )
            self.assertIsNotNone(model)
            self.assertTrue(hasattr(model, "fc"))

            # 2. Mismatched checkpoint (bogus keys)
            mismatch_dir = tmp / "mismatch"
            mismatch_dir.mkdir()
            torch.save({"state_dict": {"bogus_key": torch.zeros(5)}}, mismatch_dir / "final_model.pt")

            with self.assertRaises(RuntimeError):
                harness.load_spectrum_model(
                    mismatch_dir,
                    checkpoint_name="final_model.pt",
                    device="cpu",
                    code_bundle_path=code_dir,
                )

    def test_batch_score_spectrum_model_resilience_and_fp_cache(self):
        """Test batch_score_spectrum_model survives ValueError/TypeError, returns zeros when empty, and reuses fp_cache."""
        if not harness.HAS_TORCH:
            return
        cfg = {"width": 64, "heads": 4, "layers": 2, "fp_bits": 128, "temperature": 0.1, "fp_score_weight": 1.0, "min_peaks": 3}
        model = harness.SpectrumCandidateModel(cfg)
        model.eval()

        class ErrorFeatHandler:
            def __init__(self):
                self.structure_calls = 0
            def structure(self, smi, fp_bits=128):
                self.structure_calls += 1
                return None, np.ones((fp_bits,), dtype=np.float32)
            def peaks(self, mzs, ints, pmz, max_pk):
                raise ValueError("Malformed peak data")
            def metadata(self, pmz, adduct, pol, ce):
                return np.zeros((4,), dtype=np.float32), 1

        fh = ErrorFeatHandler()
        cands = ["CCO", "CCN"]
        specs = [{"mzs": [50.0], "intensities": [1.0]}]

        # 1. Survives ValueError from feat_handler.peaks and returns zeros when no usable spectra remain
        scores = harness.batch_score_spectrum_model(model, fh, cfg, specs, cands, device="cpu")
        self.assertEqual(len(scores), 2)
        np.testing.assert_array_equal(scores, np.zeros(2, dtype=float))

        # 2. Returns zeros immediately when query_spectra has no valid peaks (empty records)
        empty_specs = []
        scores_empty = harness.batch_score_spectrum_model(model, fh, cfg, empty_specs, cands, device="cpu")
        np.testing.assert_array_equal(scores_empty, np.zeros(2, dtype=float))

        # 3. Reuses fp_cache without recomputing feat_handler.structure()
        class NormalFeatHandler(harness.FeatureHandler):
            def __init__(self):
                super().__init__(fp_bits=128)
                self.structure_calls = 0
            def structure(self, smi, fp_bits=None):
                self.structure_calls += 1
                return super().structure(smi, fp_bits)

        normal_fh = NormalFeatHandler()
        fp_cache = {}
        valid_specs = [{
            "mzs": [50.0, 70.0, 90.0],
            "intensities": [0.5, 0.8, 1.0],
            "precursor_mz": 100.0,
            "adduct": "[M+H]+",
            "polarity": "positive",
            "collision_energy": 20.0
        }]

        # First call: populates fp_cache
        res1 = harness.batch_score_spectrum_model(model, normal_fh, cfg, valid_specs, cands, device="cpu", fp_cache=fp_cache)
        self.assertEqual(normal_fh.structure_calls, 2)
        self.assertEqual(len(fp_cache), 2)

        # Second call: reuses fp_cache so structure_calls does NOT increase
        res2 = harness.batch_score_spectrum_model(model, normal_fh, cfg, valid_specs, cands, device="cpu", fp_cache=fp_cache)
        self.assertEqual(normal_fh.structure_calls, 2)
        np.testing.assert_allclose(res1, res2)

    def test_batch_score_spectrum_model_invalid_structure_fallback(self):
        """
        Verify that batch_score_spectrum_model survives ValueError('Invalid structure')
        from feat_handler.structure(), substitutes a zero fingerprint vector cached in fp_cache,
        and still scores the remaining valid candidates normally.
        """
        if not harness.HAS_TORCH:
            return
        cfg = {"width": 64, "heads": 4, "layers": 2, "fp_bits": 128, "temperature": 0.1, "fp_score_weight": 1.0, "min_peaks": 3}
        model = harness.SpectrumCandidateModel(cfg)
        model.eval()

        class FaultyStructureFeatHandler:
            def __init__(self):
                self.calls = []

            def structure(self, smi, fp_bits=128):
                self.calls.append(smi)
                if smi in ["nan", "INVALID_STRUCTURE", "None"]:
                    raise ValueError("Invalid structure")
                arr = np.zeros((fp_bits,), dtype=np.float32)
                arr[0] = 1.0
                return None, arr

            def peaks(self, mzs, ints, pmz, max_pk):
                arr = np.zeros((max_pk, 2), dtype=np.float32)
                arr[:len(mzs), 0] = mzs
                arr[:len(ints), 1] = ints
                return arr, len(mzs)

            def metadata(self, pmz, adduct, pol, ce):
                return np.zeros((4,), dtype=np.float32), 1

        fh = FaultyStructureFeatHandler()
        fp_cache = {}
        cands = ["CCO", "INVALID_STRUCTURE", "CCN"]
        valid_specs = [{
            "mzs": [50.0, 70.0, 90.0],
            "intensities": [0.5, 0.8, 1.0],
            "precursor_mz": 100.0,
            "adduct": "[M+H]+",
            "polarity": "positive",
            "collision_energy": 20.0
        }]

        # 1. Survives ValueError('Invalid structure') and scores all candidates
        scores = harness.batch_score_spectrum_model(
            model, fh, cfg, valid_specs, cands, device="cpu", fp_cache=fp_cache
        )
        self.assertEqual(len(scores), 3)
        self.assertTrue(np.all(np.isfinite(scores)))

        # 2. Substitutes a zero fingerprint vector cached in fp_cache for the invalid SMILES
        self.assertIn((cfg["fp_bits"], "INVALID_STRUCTURE"), fp_cache)
        packed_inv = fp_cache[(cfg["fp_bits"], "INVALID_STRUCTURE")]
        self.assertEqual(packed_inv.dtype, np.uint8)
        unpacked_inv = np.unpackbits(packed_inv, count=cfg["fp_bits"]).astype(np.float32)
        np.testing.assert_array_equal(
            unpacked_inv,
            np.zeros((cfg["fp_bits"],), dtype=np.float32)
        )
        self.assertIn((cfg["fp_bits"], "CCO"), fp_cache)
        unpacked_cco = np.unpackbits(fp_cache[(cfg["fp_bits"], "CCO")], count=cfg["fp_bits"]).astype(np.float32)
        self.assertAlmostEqual(float(unpacked_cco[0]), 1.0)

        # 3. Subsequent call reuses fp_cache and does NOT re-invoke feat_handler for invalid SMILES
        initial_call_count = len(fh.calls)
        scores_cached = harness.batch_score_spectrum_model(
            model, fh, cfg, valid_specs, cands, device="cpu", fp_cache=fp_cache
        )
        self.assertEqual(len(fh.calls), initial_call_count)
        np.testing.assert_allclose(scores, scores_cached)

    def test_build_candidate_pool_drops_invalid_smiles(self):
        """Verify build_candidate_pool drops rows where smiles is NaN, empty, 'nan', or 'None' (case-insensitive)."""
        df = pd.DataFrame({
            "mass": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0],
            "key": [f"KEY_{i}" for i in range(9)],
            "smiles": [
                "CCO",
                np.nan,
                None,
                "",
                "   ",
                "nan",
                "NaN",
                "None",
                "none",
            ],
            "src": ["pool"] * 9,
        })
        pool = harness.build_candidate_pool(df)
        self.assertEqual(pool.size, 1)
        self.assertEqual(pool.smiles, ["CCO"])
        self.assertEqual(pool.ik14s, ["KEY_0"])
        self.assertAlmostEqual(pool.masses[0], 100.0)

    def test_batch_score_spectrum_model_none_and_nan_pmz_and_ce(self):
        """
        Verify that batch_score_spectrum_model survives None, np.nan, and np.float32('nan') values
        for precursor_mz and collision_energy without raising TypeError or ValueError.
        """
        if not harness.HAS_TORCH:
            return
        cfg = {"width": 64, "heads": 4, "layers": 2, "fp_bits": 128, "temperature": 0.1, "fp_score_weight": 1.0, "min_peaks": 3}
        model = harness.SpectrumCandidateModel(cfg)
        model.eval()

        fh = harness.FeatureHandler(fp_bits=128)
        cands = ["CCO", "CCN"]

        # 1. precursor_mz=None and collision_energy=None
        specs_none = [{
            "mzs": [50.0, 70.0, 90.0],
            "intensities": [0.5, 0.8, 1.0],
            "precursor_mz": None,
            "collision_energy": None,
            "adduct": None,
            "polarity": None,
        }]
        scores_none = harness.batch_score_spectrum_model(model, fh, cfg, specs_none, cands, device="cpu")
        self.assertEqual(len(scores_none), 2)
        self.assertTrue(np.all(np.isfinite(scores_none)))
        self.assertFalse(np.all(scores_none == 0.0))

        # 2. precursor_mz=np.nan and collision_energy=np.nan
        specs_nan = [{
            "mzs": [50.0, 70.0, 90.0],
            "intensities": [0.5, 0.8, 1.0],
            "precursor_mz": np.nan,
            "collision_energy": np.nan,
        }]
        scores_nan = harness.batch_score_spectrum_model(model, fh, cfg, specs_nan, cands, device="cpu")
        self.assertEqual(len(scores_nan), 2)
        self.assertTrue(np.all(np.isfinite(scores_nan)))

        # 3. precursor_mz=np.float32('nan') and collision_energy=np.float32('nan')
        specs_f32_nan = [{
            "mzs": [50.0, 70.0, 90.0],
            "intensities": [0.5, 0.8, 1.0],
            "precursor_mz": np.float32("nan"),
            "collision_energy": np.float32("nan"),
        }]
        scores_f32_nan = harness.batch_score_spectrum_model(model, fh, cfg, specs_f32_nan, cands, device="cpu")
        self.assertEqual(len(scores_f32_nan), 2)
        self.assertTrue(np.all(np.isfinite(scores_f32_nan)))
        self.assertFalse(np.all(scores_f32_nan == 0.0))

    def test_object_dtype_none_precursor_mz(self):
        """
        Verify that load_evaluation_slices and run_real_channel_evaluations
        safely handle object-dtype None for precursor_mz without raising TypeError.
        """
        train_df = pd.DataFrame({
            "molecule_id": ["m1", "m1", "m2"],
            "smiles": ["CCO", "CCO", "CCN"],
            "precursor_mz": [None, 47.049, None],
            "adduct": ["[M+H]+", "[M+H]+", "[M+H]+"],
            "polarity": ["positive", "positive", "positive"],
            "instrument_type": ["timsTOF", "timsTOF", "timsTOF"],
            "ms2_mzs": [[30.0, 40.0, 47.0]] * 3,
            "ms2_normalized_intensities": [[0.5, 0.8, 1.0]] * 3,
            "collision_energy_ev": [20.0, 25.0, 20.0],
            "fold_identity": [0, 0, 0],
        })
        folds_df = pd.DataFrame({"molecule_id": ["m1", "m2"], "fold_identity": [0, 0]})

        # Test load_evaluation_slices with object-dtype None
        slices = harness.load_evaluation_slices(train_df, folds_df, None)
        f0_timstof = slices["fold0_timstof"]
        self.assertEqual(len(f0_timstof), 2)
        self.assertGreater(f0_timstof.iloc[0]["neutral_mass"], 0.0)

        for spec in f0_timstof.iloc[0]["spectra"]:
            self.assertTrue(isinstance(spec["precursor_mz"], float))
            self.assertFalse(np.isnan(spec["precursor_mz"]))

        # Test run_real_channel_evaluations with object-dtype None precursor_mz
        pool = harness.build_candidate_pool(pd.DataFrame({
            "mass": [46.0418, 45.0578],
            "key": ["KEY1", "KEY2"],
            "smiles": ["CCO", "CCN"],
            "src": ["test", "test"],
        }))
        assets = {
            "v1_model": None, "v80_model": None, "fpnet_f0": None,
            "dreams_idx": None, "dreams_emb": None, "spec2mol": None,
            "units": None,
        }
        pop_maps = {"raw_pop": {}, "canon_pop": {}, "mesh": {}, "synonyms": {}}
        preds, scores, oof = harness.run_real_channel_evaluations(
            f0_timstof, pool, assets, pop_maps, device="cpu", smoke_test=True
        )
        self.assertGreater(len(preds), 0)

    def test_assemble_casmi_superpool_normalized_smiles_and_missing_mass(self):
        """
        Verify assemble_casmi_superpool maps normalized_smiles -> smiles so rows are not dropped,
        and skips supplementary tables missing mass columns with a warning.
        """
        v2_meta = pd.DataFrame({
            "mass": [100.0, 200.0],
            "key": ["V2_KEY1", "V2_KEY2"],
            "smiles": ["CCO", "CCN"],
        })

        supp_good = pd.DataFrame({
            "mono_mass": [150.0],
            "scorer_key": ["SUPP_KEY1"],
            "normalized_smiles": ["CCCO"],
        })

        supp_bad_no_mass = pd.DataFrame({
            "scorer_key": ["BAD_KEY"],
            "smiles": ["CCCC"],
        })

        superpool = harness.assemble_casmi_superpool(
            v2_meta, [supp_good, supp_bad_no_mass], queries_df=None
        )

        self.assertEqual(superpool.size, 3)
        self.assertIn("CCCO", superpool.smiles)
        self.assertIn("SUPP_KEY1", superpool.ik14s)
        self.assertIn("CCO", superpool.smiles)

    def test_bit_packed_fp_cache_equivalence(self):
        """
        Verify that fp_cache entries are stored as bit-packed uint8 arrays
        and unpacked equivalents match full float32 fingerprints.
        """
        if not harness.HAS_TORCH:
            return
        cfg = {"width": 64, "heads": 4, "layers": 2, "fp_bits": 128, "temperature": 0.1, "fp_score_weight": 1.0, "min_peaks": 3}
        model = harness.SpectrumCandidateModel(cfg)
        model.eval()

        fh = harness.FeatureHandler(fp_bits=128)
        fp_cache = {}
        cands = ["CCO", "c1ccccc1"]
        specs = [{
            "mzs": [50.0, 70.0, 90.0],
            "intensities": [0.5, 0.8, 1.0],
            "precursor_mz": 100.0,
            "adduct": "[M+H]+",
            "polarity": "positive",
            "collision_energy": 20.0
        }]

        scores1 = harness.batch_score_spectrum_model(model, fh, cfg, specs, cands, device="cpu", fp_cache=fp_cache)

        # 1. Stored entries must be uint8 with packed size (fp_bits // 8 bytes)
        for s in cands:
            self.assertIn((cfg["fp_bits"], s), fp_cache)
            packed = fp_cache[(cfg["fp_bits"], s)]
            self.assertEqual(packed.dtype, np.uint8)
            self.assertEqual(len(packed), cfg["fp_bits"] // 8)

            # 2. Unpacked bits match original FeatureHandler structure
            unpacked = np.unpackbits(packed, count=cfg["fp_bits"]).astype(np.float32)
            _, raw_fp = fh.structure(s, fp_bits=cfg["fp_bits"])
            np.testing.assert_array_equal(unpacked, raw_fp)

        # 3. Subsequent score call with cached packed bits yields identical scores
        scores2 = harness.batch_score_spectrum_model(model, fh, cfg, specs, cands, device="cpu", fp_cache=fp_cache)
        np.testing.assert_allclose(scores1, scores2)

    def test_generate_cv_report_numpy_types_and_nan(self):
        """
        Verify that generate_cv_report serializes np.int64 in strat_summary and
        complementarity_df.to_dict(orient='split'), handles np.floating, np.bool_,
        np.ndarray, Path, and converts NaN/Inf to None without raising TypeError.
        """
        s_series = pd.Series(["50-100", "100-200", "100-200"]).value_counts()
        strat_summary = {
            "mass_bins": s_series.to_dict(),  # Contains np.int64 values
            "polarity": {"positive": np.int64(2), "negative": np.int64(1)},
        }
        comp_df = pd.DataFrame(
            data=[[np.int64(0), np.int64(5)], [np.int64(2), np.int64(0)]],
            index=["v1", "v80"],
            columns=["v1", "v80"],
        )
        scorecard_df = pd.DataFrame({
            "channel": ["v1", "v80"],
            "mrr25": [np.float64(0.42), np.float64(np.nan)],
            "ci_lower": [0.40, np.float64(np.nan)],
            "is_best": [np.bool_(True), np.bool_(False)],
        })
        spearman_df = pd.DataFrame(
            data=[[1.0, np.float64(np.nan)], [np.float64(np.nan), 1.0]],
            index=["v1", "v80"],
            columns=["v1", "v80"],
        )
        env_info = {
            "rdkit": "2026.03.6",
            "numpy": np.__version__,
            "torch": "2.14.1",
            "device_count": np.int32(1),
            "output_dir": Path("/kaggle/working"),
        }
        pool_recalls = {
            "tier1_hits": np.int64(150),
            "tier1_recall": np.float64(75.5),
            "tier3_recall": np.float64(np.nan),
            "array_data": np.array([1, 2, 3]),
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            json_path = Path(tmp_dir) / "cv_harness_report.json"
            report = harness.generate_cv_report(
                env_info=env_info,
                slice_summaries={"stratification": strat_summary},
                pool_recalls=pool_recalls,
                scorecard=scorecard_df,
                complementarity_df=comp_df,
                spearman_df=spearman_df,
                output_json_path=json_path,
            )

            self.assertTrue(json_path.exists())
            raw_text = json_path.read_text(encoding="utf-8")
            # Verify no un-serializable NaN remains in standard JSON
            self.assertNotIn(": NaN", raw_text)
            self.assertIn("null", raw_text)

            # Must load cleanly with standard json.loads
            loaded = json.loads(raw_text)
            self.assertEqual(loaded["evaluation_slices"]["stratification"]["mass_bins"]["100-200"], 2)
            self.assertEqual(loaded["evaluation_slices"]["stratification"]["polarity"]["positive"], 2)
            self.assertEqual(loaded["top25_complementarity_matrix"]["data"][0][1], 5)
            self.assertIsNone(loaded["scorecard"][1]["mrr25"])
            self.assertIsNone(loaded["candidate_pool_recall_ceilings"]["tier3_recall"])
            self.assertEqual(loaded["candidate_pool_recall_ceilings"]["array_data"], [1, 2, 3])

    def test_z_score_ensemble(self):
        """Test z-score scaling and ensemble blending."""
        s1 = np.array([1.0, 2.0, 3.0, 4.0])
        s2 = np.array([10.0, 20.0, 30.0, 40.0])
        ens = harness.blend_z_scores(s1, s2, weight_a=0.5)
        self.assertEqual(len(ens), 4)
        self.assertAlmostEqual(float(np.mean(ens)), 0.0, places=5)
        self.assertTrue(ens[0] < ens[1] < ens[2] < ens[3])

    def test_popularity_and_mesh_priors(self):
        """Test loading popularity prior maps and prior feature extraction."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("inchikey14,pop,log1p_mesh,log1p_synonyms,scorer_key\n")
            f.write("RAW_KEY_1,10.0,1.5,2.0,CANON_KEY_1\n")
            f.flush()
            csv_path = f.name

        maps = harness.load_popularity_prior_maps(csv_path)
        self.assertIn("RAW_KEY_1", maps["raw_pop"])
        self.assertIn("CANON_KEY_1", maps["canon_pop"])
        self.assertAlmostEqual(maps["canon_pop"]["CANON_KEY_1"], 10.0)
        self.assertAlmostEqual(maps["mesh"]["CANON_KEY_1"], 1.5)
        self.assertAlmostEqual(maps["synonyms"]["CANON_KEY_1"], 2.0)

    def test_sugar_and_acyl_loss_rules_and_preindex(self):
        """Test neutral loss detection (precursor_mz - fragment_mz) and pre-indexed dict lookup."""
        # Query with precursor 300.0 and hexose loss (162.0528) -> peak at 137.9472
        peaks = [(137.9472, 1.0), (100.0, 0.5)]
        losses = harness.detect_neutral_losses(peaks, 300.0, ppm_tol=20.0)
        self.assertIn("hexose", losses)

        pool_units_df = pd.DataFrame({
            "key": ["CAND_HEX", "CAND_PLAIN"],
            "hexose": [True, False],
            "malonyl": [False, False],
        })
        indexed_map = harness.preindex_pool_units(pool_units_df)
        self.assertEqual(indexed_map["CAND_HEX"], {"hexose"})
        self.assertNotIn("CAND_PLAIN", indexed_map)

        scores = harness.score_sugar_and_acyl_units(peaks, 300.0, ["CAND_HEX", "CAND_PLAIN"], indexed_map)
        self.assertGreater(scores["CAND_HEX"], 0.0)
        self.assertEqual(scores["CAND_PLAIN"], 0.0)

    def test_feature_handler_smiles_caching(self):
        """Test that FeatureHandler.structure uses LRU caching for SMILES fingerprints."""
        fh = harness.FeatureHandler(fp_bits=2048)
        info_before = harness._calc_cached_structure_fp.cache_info()
        _, fp1 = fh.structure("CC(=O)O")
        _, fp2 = fh.structure("CC(=O)O")
        info_after = harness._calc_cached_structure_fp.cache_info()
        self.assertGreater(info_after.hits, info_before.hits)
        np.testing.assert_array_equal(fp1, fp2)

    def test_production_error_on_missing_models(self):
        """Test that smoke_test=False raises RuntimeError when models are missing."""
        slices = harness.load_evaluation_slices(self.mock_train_df, self.mock_folds_df)
        f0_timstof = slices["fold0_timstof"]
        pool_df = pd.DataFrame({
            "mass": [46.0418],
            "key": ["KEY_MOCK"],
            "smiles": ["CCO"],
            "src": ["test"],
        })
        pool = harness.build_candidate_pool(pool_df)
        assets = {"v1_model": None, "v80_model": None}
        pop_maps = {"raw_pop": {}, "canon_pop": {}, "mesh": {}, "synonyms": {}}

        with self.assertRaises(RuntimeError):
            harness.run_real_channel_evaluations(
                f0_timstof, pool, assets, pop_maps, device="cpu", smoke_test=False
            )

    def test_skipped_channels_and_nan_oof(self):
        """Test that unattached channels are omitted from channel_preds/scores and set to NaN in OOF."""
        slices = harness.load_evaluation_slices(self.mock_train_df, self.mock_folds_df)
        f0_timstof = slices["fold0_timstof"]
        pool_df = pd.DataFrame({
            "mass": [46.0418, 60.0211, 45.0578, 94.0418, 58.0418, 79.0418],
            "key": [harness.canon_ik14(s) for s in ["CCO", "CC(=O)O", "CCN", "c1ccccc1O", "CC(=O)C", "c1ccncc1"]],
            "smiles": ["CCO", "CC(=O)O", "CCN", "c1ccccc1O", "CC(=O)C", "c1ccncc1"],
            "src": ["test_pool"] * 6,
        })
        pool = harness.build_candidate_pool(pool_df)
        assets = {
            "v1_model": None, "v80_model": None, "fpnet_f0": None,
            "dreams_idx": None, "dreams_emb": None, "spec2mol": None,
            "popularity": None, "units": None
        }
        pop_maps = {
            "raw_pop": {}, "canon_pop": {},
            "mesh": {"KEY_TEST": 1.0}, "synonyms": {"KEY_TEST": 2.0}
        }

        ch_preds, ch_scores, oof_records = harness.run_real_channel_evaluations(
            f0_timstof, pool, assets, pop_maps, device="cpu", smoke_test=True
        )

        # fpnet, dreams, spec2mol must NOT be in channel_preds or channel_scores
        self.assertNotIn("casmi26-fold-safe-fpnet", ch_preds)
        self.assertNotIn("dreams_knn", ch_preds)
        self.assertNotIn("spec2mol", ch_preds)
        self.assertNotIn("casmi26-fold-safe-fpnet", ch_scores)
        self.assertNotIn("dreams_knn", ch_scores)
        self.assertNotIn("spec2mol", ch_scores)

        # OOF records must contain np.nan for skipped channels
        self.assertGreater(len(oof_records), 0)
        rec = oof_records[0]
        self.assertTrue(np.isnan(rec["fpnet_score"]))
        self.assertTrue(np.isnan(rec["dreams_score"]))
        self.assertTrue(np.isnan(rec["spec2mol_score"]))

    def test_audit_3tier_pool_recall_no_fake_mass_hits(self):
        """Specifically assert audit_3tier_pool_recall does not count mass-only matches as true ik14 hits."""
        query_df = pd.DataFrame([{
            "molecule_id": "q1",
            "neutral_mass": 300.0,
            "true_ik14": "TRUE_KEY_12345",
        }])
        empty_pool = harness.build_candidate_pool(pd.DataFrame(columns=["mass", "key", "smiles", "src"]))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            mass_path = tmp / "pc_mass.npy"
            np.save(mass_path, np.array([300.0], dtype=np.float64))

            # Case A: No key array attached -> tier3_pubchem_recall is None, mass covered is 1
            res_no_keys = harness.audit_3tier_pool_recall(
                query_df, empty_pool, empty_pool, pc_mass_path=mass_path
            )
            self.assertIsNone(res_no_keys["tier3_pubchem_recall"], "Recall must be None when key lookup is unavailable")
            self.assertIsNone(res_no_keys["tier3_hits"])
            self.assertEqual(res_no_keys["tier3_pubchem_mass_covered_queries"], 1)
            self.assertEqual(res_no_keys["tier2_hits"], 0)
            self.assertEqual(res_no_keys["tier1_hits"], 0)

            # Case B: Key array attached with different key -> tier3_pubchem_recall is 0.0
            keys_path = tmp / "pc_keys.npy"
            np.save(keys_path, np.array(["DIFF_KEY_67890"], dtype="<U14"))
            res_diff = harness.audit_3tier_pool_recall(
                query_df, empty_pool, empty_pool, pc_mass_path=mass_path, pc_keys_path=keys_path
            )
            self.assertEqual(res_diff["tier3_pubchem_recall"], 0.0)
            self.assertEqual(res_diff["tier3_hits"], 0)
            self.assertEqual(res_diff["tier3_pubchem_mass_covered_queries"], 1)

            # Case C: Key array attached with matching key -> tier3_pubchem_recall is 100.0
            np.save(keys_path, np.array(["TRUE_KEY_12345"], dtype="<U14"))
            res_match = harness.audit_3tier_pool_recall(
                query_df, empty_pool, empty_pool, pc_mass_path=mass_path, pc_keys_path=keys_path
            )
            self.assertEqual(res_match["tier3_pubchem_recall"], 100.0)
            self.assertEqual(res_match["tier3_hits"], 1)

    def test_dreams_knn_real_cosine_sim_and_leak_mask(self):
        """Test DreaMS kNN computes real cosine similarity and masks query_ik14."""
        idx_df = pd.DataFrame({
            "molecule_id": ["q1", "ref1", "ref2"],
            "inchikey14": ["QUERY_KEY", "CAND_KEY_A", "CAND_KEY_B"],
        })
        embs = np.array([
            [1.0, 0.0],
            [0.6, 0.8],
            [0.0, 1.0],
        ], dtype=np.float32)

        # CAND_KEY_A has cosine sim 0.6 with q1; QUERY_KEY is query_ik14 and must be masked to 0.0
        scores = harness.score_dreams_knn(
            idx_df, embs, {}, ["CAND_KEY_A", "CAND_KEY_B", "QUERY_KEY"],
            query_ik14="QUERY_KEY", query_id="q1"
        )
        self.assertAlmostEqual(scores["CAND_KEY_A"], 0.6, places=4)
        self.assertAlmostEqual(scores["CAND_KEY_B"], 0.0, places=4)
        self.assertEqual(scores["QUERY_KEY"], 0.0)

    def test_discover_all_assets_hints(self):
        """Test discover_all_assets finds train.parquet without 'clean' and supports *fold*.csv."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            train_file = tmp / "train.parquet"
            train_file.write_text("dummy")
            fold_file = tmp / "my_fold_identities.csv"
            fold_file.write_text("dummy")

            assets = harness.discover_all_assets(roots=[str(tmp)])
            self.assertIsNotNone(assets["train"])
            self.assertTrue(assets["train"].endswith("train.parquet"))
            self.assertIsNotNone(assets["folds"])
            self.assertTrue(assets["folds"].endswith(".csv"))

    def test_load_fpnet_model_skips_cli_and_catches_system_exit(self):
        """Test load_fpnet_model ignores CLI scripts and catches SystemExit without crashing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ckpt_path = tmp / "fpnet_fold0.pt"
            torch.save({"state_dict": {}}, str(ckpt_path))

            # CLI script with parse_args() at top level
            cli_script = tmp / "arg_script.py"
            cli_script.write_text(
                "import argparse\nparser = argparse.ArgumentParser()\nparser.parse_args()\n",
                encoding="utf-8"
            )

            # CLI script with eval_ prefix
            eval_script = tmp / "eval_infer.py"
            eval_script.write_text("import sys\nsys.exit(2)\n", encoding="utf-8")

            # Script with train_ prefix
            train_script = tmp / "train_net.py"
            train_script.write_text("raise SystemExit('train fail')\n", encoding="utf-8")

            # Must return None without raising SystemExit
            try:
                res = harness.load_fpnet_model(ckpt_path, device="cpu")
                self.assertIsNone(res)
            except SystemExit:
                self.fail("load_fpnet_model raised SystemExit when encountering CLI script")

    def test_load_evaluation_slices_normalized_smiles_alias(self):
        """Test load_evaluation_slices maps normalized_smiles -> smiles and populates true_ik14."""
        train_df = pd.DataFrame([
            {
                "spectrum_id": "s1",
                "normalized_smiles": "CC(=O)CC(=O)C",
                "precursor_mz": 101.06,
                "adduct": "[M+H]+",
                "polarity": "positive",
                "instrument_type": "timsTOF",
                "fold": 0,
            },
            {
                "spectrum_id": "s2",
                "normalized_smiles": "CC(=O)C=C(O)C",
                "precursor_mz": 101.06,
                "adduct": "[M+H]+",
                "polarity": "positive",
                "instrument_type": "timsTOF",
                "fold": 0,
            },
        ])
        folds_df = pd.DataFrame({
            "spectrum_id": ["s1", "s2"],
            "fold": [0, 0],
        })
        slices = harness.load_evaluation_slices(train_df, folds_df, None)
        f0_timstof = slices["fold0_timstof"]
        self.assertGreater(len(f0_timstof), 0)

        # Confirm smiles is populated from normalized_smiles and true_ik14 is computed via canon_ik14
        for row in f0_timstof.itertuples():
            self.assertTrue(len(row.smiles) > 0)
            self.assertEqual(len(row.true_ik14), 14)

        keto_key = harness.canon_ik14("CC(=O)CC(=O)C")
        self.assertEqual(f0_timstof.iloc[0]["true_ik14"], keto_key)

    def test_load_fold0_train_streamed_multi_row_group(self):
        """Test load_fold0_train_streamed filters multi-row-group parquet and projects required columns."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            train_path = tmp / "train.parquet"

            rg1 = {
                "spectrum_id": ["s1", "s2"],
                "molecule_id": ["m1", "m2"],
                "smiles": ["CCO", "CCN"],
                "precursor_mz": [47.05, 46.07],
                "adduct": ["[M+H]+", "[M+H]+"],
                "polarity": ["positive", "positive"],
                "instrument_type": ["timsTOF", "timsTOF"],
                "ms2_mzs": [[30.0, 45.0], [25.0, 40.0]],
                "ms2_normalized_intensities": [[0.5, 1.0], [0.8, 1.0]],
                "collision_energy_ev": [20.0, 25.0],
                "unused_large_text": ["LARGE_TEXT_1", "LARGE_TEXT_2"],
            }
            rg2 = {
                "spectrum_id": ["s3", "s4"],
                "molecule_id": ["m1", "m3"],
                "smiles": ["CCO", "c1ccccc1O"],
                "precursor_mz": [47.05, 95.05],
                "adduct": ["[M+H]+", "[M+H]+"],
                "polarity": ["positive", "positive"],
                "instrument_type": ["timsTOF", "Orbitrap"],
                "ms2_mzs": [[31.0, 47.0], [65.0, 95.0]],
                "ms2_normalized_intensities": [[0.6, 1.0], [0.4, 1.0]],
                "collision_energy_ev": [30.0, 35.0],
                "unused_large_text": ["LARGE_TEXT_3", "LARGE_TEXT_4"],
            }
            rg3 = {
                "spectrum_id": ["s5"],
                "molecule_id": ["m4"],
                "smiles": ["c1ccncc1"],
                "precursor_mz": [80.05],
                "adduct": ["[M+H]+"],
                "polarity": ["positive"],
                "instrument_type": ["timsTOF"],
                "ms2_mzs": [[50.0, 80.0]],
                "ms2_normalized_intensities": [[0.7, 1.0]],
                "collision_energy_ev": [20.0],
                "unused_large_text": ["LARGE_TEXT_5"],
            }

            schema = pa.schema([
                ("spectrum_id", pa.string()),
                ("molecule_id", pa.string()),
                ("smiles", pa.string()),
                ("precursor_mz", pa.float64()),
                ("adduct", pa.string()),
                ("polarity", pa.string()),
                ("instrument_type", pa.string()),
                ("ms2_mzs", pa.list_(pa.float64())),
                ("ms2_normalized_intensities", pa.list_(pa.float64())),
                ("collision_energy_ev", pa.float64()),
                ("unused_large_text", pa.string()),
            ])

            with pq.ParquetWriter(str(train_path), schema=schema) as writer:
                writer.write_table(pa.Table.from_pydict(rg1, schema=schema))
                writer.write_table(pa.Table.from_pydict(rg2, schema=schema))
                writer.write_table(pa.Table.from_pydict(rg3, schema=schema))

            folds_df = pd.DataFrame({
                "molecule_id": ["m1", "m2", "m3", "m4"],
                "fold_identity": [0, 1, 1, 0],
            })

            train_f0 = harness.load_fold0_train_streamed(train_path, folds_df)

            self.assertEqual(len(train_f0), 3)
            self.assertEqual(set(train_f0["spectrum_id"]), {"s1", "s3", "s5"})
            self.assertEqual(set(train_f0["molecule_id"]), {"m1", "m4"})
            self.assertNotIn("unused_large_text", train_f0.columns)
            self.assertIn("spectrum_id", train_f0.columns)
            self.assertIn("precursor_mz", train_f0.columns)

    def test_assemble_casmi_superpool_streaming_from_file_paths(self):
        """Test assemble_casmi_superpool streaming from file paths and projection."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            v2_path = tmp / "v2_pool.parquet"
            supp1_path = tmp / "supp1.parquet"
            supp2_path = tmp / "supp2.parquet"

            pd.DataFrame({
                "mass": [100.0],
                "scorer_key": ["KEY_V2"],
                "smiles": ["CCO"],
                "src": ["v2"],
            }).to_parquet(v2_path, index=False)

            pd.DataFrame({
                "mono_mass": [150.0],
                "key": ["KEY_SUPP1"],
                "smiles": ["CCN"],
                "src": ["supp1"],
                "unused_heavy_blob": ["X" * 1000],
            }).to_parquet(supp1_path, index=False)

            pd.DataFrame({
                "exact_mass": [200.0, 900.0],
                "scorer_key": ["KEY_SUPP2", "KEY_OUT_OF_MASS"],
                "smiles": ["CCCO", "C" * 50],
                "src": ["supp2", "supp2"],
            }).to_parquet(supp2_path, index=False)

            queries_df = pd.DataFrame({"neutral_mass": [100.0, 150.0, 200.0]})

            superpool = harness.assemble_casmi_superpool(
                v2_path, [supp1_path, supp2_path], queries_df=queries_df
            )

            self.assertIsInstance(superpool, harness.CandidatePool)
            self.assertEqual(superpool.size, 3)
            self.assertIn("KEY_V2", superpool.ik14s)
            self.assertIn("KEY_SUPP1", superpool.ik14s)
            self.assertIn("KEY_SUPP2", superpool.ik14s)
            self.assertNotIn("KEY_OUT_OF_MASS", superpool.ik14s)

    def test_load_popularity_prior_maps_allowed_keys_chunked(self):
        """Test load_popularity_prior_maps with allowed_keys chunked filtering."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("inchikey14,pop,log1p_mesh,log1p_synonyms,scorer_key\n")
            for i in range(50):
                f.write(f"RAW_{i:02d},{i * 2.0},{i * 0.1},{i * 0.2},CANON_{i:02d}\n")
            f.flush()
            csv_path = f.name

        allowed = {"CANON_05", "CANON_15", "RAW_25"}
        maps = harness.load_popularity_prior_maps(csv_path, allowed_keys=allowed)

        self.assertIn("CANON_05", maps["canon_pop"])
        self.assertIn("CANON_15", maps["canon_pop"])
        self.assertIn("RAW_25", maps["raw_pop"])
        self.assertNotIn("CANON_01", maps["canon_pop"])
        self.assertNotIn("RAW_01", maps["raw_pop"])
        self.assertEqual(len(maps["canon_pop"]), 3)
        self.assertAlmostEqual(maps["canon_pop"]["CANON_05"], 10.0)

    def test_batch_score_spectrum_model_chunked_numerical_parity(self):
        """Test numerical parity between cand_chunk_size=16 and unchunked scoring."""
        if not harness.HAS_TORCH:
            return

        cfg = {
            "width": 64,
            "heads": 4,
            "layers": 2,
            "fp_bits": 128,
            "temperature": 0.1,
            "fp_score_weight": 1.0,
            "min_peaks": 2,
            "max_peaks": 30,
        }
        model = harness.SpectrumCandidateModel(cfg)
        model.eval()
        feat_handler = harness.FeatureHandler(fp_bits=128)

        query_spectra = [
            {
                "mzs": [50.0, 70.0, 90.0, 110.0],
                "intensities": [0.4, 0.7, 0.9, 1.0],
                "precursor_mz": 120.0,
                "adduct": "[M+H]+",
                "polarity": "positive",
                "collision_energy": 20.0,
            },
            {
                "mzs": [50.0, 80.0, 110.0],
                "intensities": [0.3, 0.8, 1.0],
                "precursor_mz": 120.0,
                "adduct": "[M+H]+",
                "polarity": "positive",
                "collision_energy": 30.0,
            },
        ]

        base_smiles = [
            "CCO", "CCN", "c1ccccc1O", "CC(=O)O", "CC(=O)C", "c1ccncc1",
            "CCCC", "CCCCO", "c1ccc(O)cc1", "CC(C)O", "CCC(=O)O", "CCOC"
        ]
        candidate_smiles = base_smiles * 4

        fp_cache_chunked: dict = {}
        scores_chunked = harness.batch_score_spectrum_model(
            model,
            feat_handler,
            cfg,
            query_spectra,
            candidate_smiles,
            device="cpu",
            cand_chunk_size=16,
            fp_cache=fp_cache_chunked,
        )

        fp_cache_unchunked: dict = {}
        scores_unchunked = harness.batch_score_spectrum_model(
            model,
            feat_handler,
            cfg,
            query_spectra,
            candidate_smiles,
            device="cpu",
            cand_chunk_size=1024,
            fp_cache=fp_cache_unchunked,
        )

        self.assertEqual(len(scores_chunked), len(candidate_smiles))
        self.assertEqual(len(scores_unchunked), len(candidate_smiles))
        np.testing.assert_allclose(scores_chunked, scores_unchunked, rtol=1e-5, atol=1e-5)

    def test_assemble_casmi_superpool_v2_mono_mass(self):
        """Verify assemble_casmi_superpool normalizes mono_mass in v2_base without producing NaN/zero masses."""
        v2_df = pd.DataFrame({
            "mono_mass": [180.0634, 150.0528, 120.0423],
            "key": ["KEY_A", "KEY_B", "KEY_C"],
            "smiles": ["C(C1C(C(C(C(O1)O)O)O)O)O", "C1=CC=C(C=C1)O", "CCO"],
            "src": ["v2", "v2", "v2"],
        })
        supp_df = pd.DataFrame({
            "mass": [200.0813],
            "key": ["KEY_D"],
            "smiles": ["CCCC"],
            "src": ["supp"],
        })
        pool = harness.assemble_casmi_superpool(v2_df, [supp_df])
        self.assertEqual(len(pool.masses), 4)
        self.assertTrue(np.all(pool.masses > 0.0), f"Masses contained zero/NaN: {pool.masses}")
        # CandidatePool sorts masses in ascending order
        self.assertAlmostEqual(float(pool.masses[0]), 120.0423, places=4)
        self.assertTrue(any(abs(m - 180.0634) < 1e-4 for m in pool.masses))

    def test_load_evaluation_slices_join_key_dtype_mismatch(self):
        """Verify load_evaluation_slices handles dtype mismatch (int64 vs str/object) without ValueError."""
        folds_df = pd.DataFrame({
            "spectrum_id": [101, 102, 103],
            "fold_identity": [0, 0, 1],
        })
        train_df = pd.DataFrame({
            "spectrum_id": ["101", "102", "103"],
            "molecule_id": ["m1", "m2", "m3"],
            "smiles": ["CCO", "CCN", "c1ccccc1"],
            "precursor_mz": [47.049, 46.065, 79.053],
            "adduct": ["[M+H]+", "[M+H]+", "[M+H]+"],
            "polarity": ["positive", "positive", "positive"],
            "instrument_type": ["timsTOF", "timsTOF", "timsTOF"],
        })
        slices = harness.load_evaluation_slices(train_df, folds_df, None)
        self.assertIn("fold0_all", slices)
        self.assertEqual(len(slices["fold0_all"]), 2)

    def test_load_fold0_train_streamed_iter_batches(self):
        """Verify load_fold0_train_streamed correctly streams batches and filters to fold-0 rows."""
        import tempfile
        import pyarrow.parquet as pq
        import pyarrow as pa

        with tempfile.TemporaryDirectory() as tmpdir:
            train_pq = Path(tmpdir) / "train.parquet"
            data = pd.DataFrame({
                "spectrum_id": [f"spec_{i}" for i in range(100)],
                "molecule_id": [f"mol_{i % 20}" for i in range(100)],
                "smiles": ["CCO" if i % 2 == 0 else "CCN" for i in range(100)],
                "precursor_mz": [100.0 + i for i in range(100)],
                "adduct": ["[M+H]+"] * 100,
                "polarity": ["positive"] * 100,
                "instrument_type": ["timsTOF"] * 100,
                "collision_energy": [20.0] * 100,
            })
            tbl = pa.Table.from_pandas(data)
            pq.write_table(tbl, train_pq, row_group_size=20)

            folds_df = pd.DataFrame({
                "spectrum_id": [f"spec_{i}" for i in range(100)],
                "fold_identity": [0 if i < 35 else 1 for i in range(100)],
            })

            res_df = harness.load_fold0_train_streamed(train_pq, folds_df)
            self.assertEqual(len(res_df), 35)
            self.assertTrue(all(int(s.split("_")[1]) < 35 for s in res_df["spectrum_id"]))

    def test_load_popularity_prior_maps_retains_raw_tautomer_keys_when_no_scorer_key(self):
        """Verify compact popularity CSV without scorer_key retains all raw tautomer keys even with allowed_keys."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            pop_csv = Path(tmpdir) / "pop_small.csv"
            df = pd.DataFrame({
                "inchikey14": ["TAUTO_KEY_RAW1", "TAUTO_KEY_RAW2", "CANON_KEY_1"],
                "pop": [12.5, 4.2, 88.0],
                "log1p_mesh": [1.0, 0.5, 2.0],
            })
            df.to_csv(pop_csv, index=False)

            allowed_keys = {"CANON_KEY_1"}
            pop_maps = harness.load_popularity_prior_maps(pop_csv, allowed_keys=allowed_keys)

            self.assertIn("TAUTO_KEY_RAW1", pop_maps["raw_pop"])
            self.assertIn("TAUTO_KEY_RAW2", pop_maps["raw_pop"])
            self.assertIn("CANON_KEY_1", pop_maps["raw_pop"])
            self.assertEqual(pop_maps["raw_pop"]["TAUTO_KEY_RAW1"], 12.5)

    def test_notebook_structure_and_cells(self):
        """Validate generated notebook schema and strict <60 line limit per code cell."""
        import nbformat
        nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "eval_cv_harness.ipynb"
        self.assertTrue(nb_path.is_file(), f"Notebook missing: {nb_path}")
        nb = nbformat.read(nb_path, as_version=4)
        nbformat.validate(nb)
        self.assertGreater(len(nb.cells), 10)
        for i, cell in enumerate(nb.cells):
            if cell.cell_type == "code":
                lines = cell.source.splitlines()
                self.assertLess(len(lines), 60, f"Cell {i} has {len(lines)} lines >= 60")
                code_to_parse = "\n".join(l for l in lines if not l.strip().startswith(("!", "%")))
                if code_to_parse:
                    ast.parse(code_to_parse)


if __name__ == "__main__":
    unittest.main()
