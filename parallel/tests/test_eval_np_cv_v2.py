"""
Lightweight synthetic CPU unit tests for parallel/eval_np_cv_v2.ipynb and
parallel/src/eval_np_cv_v2.py.

Verifies all 6 bug fixes:
  1. fold0_np_all (skipping enveda-180), fold0_np_verified, np_panel_250, MAX_QUERIES
  2. kit_staged exclusion & SHA-256(v1_model) != SHA-256(v80_model) guard
  3. smiles_coconut / inchikey14 / ik14 / scorer_key / mono_mass SuperPool loading
     and pc_ik14.npy (dtype=|S14) canonical + raw matching in 3-tier recall
  4. fpnet_fold0.pt loading from eval_ckpt.py via ast/importlib without running __main__
  5. DreaMS minimal model + Enveda180_DreaMS_index join on inchikey14 & train_idx
     with strict self-exclusion
  6. pool_units exclusion of source_row & valid_structure + top-64 OOF export schema
"""
import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path

import nbformat as nbf
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "parallel" / "src"))
import eval_np_cv_v2 as npcv


class TestEvalNPCVv2(unittest.TestCase):
    def test_notebook_valid_and_has_max_queries(self):
        nb_path = ROOT / "parallel" / "eval_np_cv_v2.ipynb"
        self.assertTrue(nb_path.is_file(), f"Missing notebook: {nb_path}")
        nb = nbf.read(nb_path, as_version=4)
        nbf.validate(nb)
        all_code = "\n".join(
            "".join(c["source"]) for c in nb.cells if c["cell_type"] == "code"
        )
        self.assertIn("MAX_QUERIES = None", all_code)
        self.assertIn("FPNET_SHORTLIST_K = 160", all_code)
        self.assertIn("rdkit==2026.3.3", all_code)
        for c in nb.cells:
            if c["cell_type"] == "code":
                src = "".join(c["source"])
                py_lines = [l for l in src.splitlines() if not l.strip().startswith(("!", "%"))]
                if py_lines:
                    ast.parse("\n".join(py_lines))

    def test_sha256_guard_and_kit_staged_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            v1_dir = tdir / "casmi-spectrum-model-v1" / "casmi_spectrum_model_v1"
            kit_dir = tdir / "casmi26-scorer-train-v80" / "kit_staged"
            v80_dir = tdir / "casmi26-scorer-train-v80" / "casmi_spectrum_model_ours_v80"
            for d in (v1_dir, kit_dir, v80_dir):
                d.mkdir(parents=True)

            (v1_dir / "final_model.pt").write_bytes(b"v1-weights-payload")
            (kit_dir / "final_model.pt").write_bytes(b"v1-weights-payload")
            (v80_dir / "final_model.pt").write_bytes(b"v80-weights-payload-different")

            found_v80 = npcv.discover_v80_checkpoint(roots=[str(tdir)])
            found_v1 = npcv.discover_v1_checkpoint(roots=[str(tdir)])
            self.assertIsNotNone(found_v80)
            self.assertIsNotNone(found_v1)
            self.assertNotIn("kit_staged", str(found_v80))
            self.assertIn("casmi_spectrum_model_ours_v80", str(found_v80))

            h1, h80 = npcv.verify_distinct_checkpoints(found_v1, found_v80)
            self.assertNotEqual(h1, h80)

            # Identical SHA-256 must fail assertion
            dup_v80 = tdir / "dup_v80.pt"
            dup_v80.write_bytes(b"v1-weights-payload")
            with self.assertRaises(AssertionError):
                npcv.verify_distinct_checkpoints(found_v1, dup_v80)

            # kit_staged path must fail assertion
            with self.assertRaises(AssertionError):
                npcv.verify_distinct_checkpoints(found_v1, kit_dir / "final_model.pt")

    def test_smiles_coconut_superpool_loading(self):
        v2_df = pd.DataFrame({
            "mass": [100.05],
            "key": ["V2KEYAAAAAAAAA"],
            "smiles": ["CCO"],
            "src": [1],
        })
        coconut_df = pd.DataFrame({
            "mono_mass": [200.10, 300.15],
            "inchikey14": ["COCOKEYAAAAAAA", "COCOKEYBBBBBBB"],
            "smiles_coconut": ["CCN", "c1ccccc1O"],
        })
        with tempfile.TemporaryDirectory() as tmp:
            cc_path = Path(tmp) / "coconut_index.parquet"
            coconut_df.to_parquet(cc_path, index=False)
            pool = npcv.assemble_casmi_superpool(v2_df, [cc_path])

        self.assertEqual(pool.size, 3)
        self.assertIn("CCN", pool.smiles)
        self.assertIn("c1ccccc1O", pool.smiles)
        self.assertIn("COCOKEYAAAAAAA", pool.ik14s)
        self.assertIn("V2KEYAAAAAAAAA", pool.v2_key_set)
        self.assertNotIn("COCOKEYAAAAAAA", pool.v2_key_set)

    def test_pc_ik14_bytes_matching_canonical_and_raw(self):
        keto = "CC(=O)CC(=O)C"
        enol = "CC(=O)C=C(O)C"
        canon_k = npcv.canon_ik14(keto)
        raw_k = npcv.fast_ik14(enol)

        v2_pool = npcv.build_candidate_pool(pd.DataFrame({
            "mass": [46.0418],
            "key": ["OTHERKEYAAAAAA"],
            "smiles": ["CCO"],
        }))
        queries_df = pd.DataFrame([
            {"molecule_id": "q_canon", "neutral_mass": 100.0524, "true_ik14": canon_k, "raw_ik14": "RAWK1AAAAAAAAA"},
            {"molecule_id": "q_raw", "neutral_mass": 200.1000, "true_ik14": "CANON2AAAAAAAA", "raw_ik14": raw_k},
            {"molecule_id": "q_miss", "neutral_mass": 300.1500, "true_ik14": "MISSING1AAAAAA", "raw_ik14": "MISSING2AAAAAA"},
        ])

        with tempfile.TemporaryDirectory() as tmp:
            p_mass = Path(tmp) / "pc_mass.npy"
            p_ik14 = Path(tmp) / "pc_ik14.npy"
            np.save(p_mass, np.array([100.0524, 200.1000, 300.1500], dtype=np.float64))
            np.save(
                p_ik14,
                np.array([canon_k.encode("ascii"), raw_k.encode("ascii"), b"NOPEKEYAAAAAAA"], dtype="|S14"),
            )
            res = npcv.audit_3tier_pool_recall(
                queries_df, v2_pool, v2_pool, pc_mass_path=p_mass, pc_keys_path=p_ik14, ppm=10.0
            )
        self.assertEqual(res["tier3_hits"], 2)
        self.assertAlmostEqual(res["tier3_pubchem_recall"], round(2 / 3 * 100.0, 2))

    def test_fold0_np_all_and_verified_slicing(self):
        train_df = pd.DataFrame({
            "molecule_id": ["m_np1", "m_np1", "m_synth", "m_gnps", "m_panel"],
            "inchikey14": ["NP1KEYAAAAAAAA", "NP1KEYAAAAAAAA", "SYNTHKEYAAAAAA", "GNPSKEYAAAAAAA", "PANELKEYAAAAAA"],
            "smiles": ["CCO", "CCO", "CCC", "CCN", "c1ccccc1O"],
            "ingest_lib": ["pluskal_ms2", "pluskal_ms2", "enveda-180", "gnps", "enveda-np-examples"],
            "precursor_mz": [47.049, 47.049, 45.069, 46.065, 95.049],
            "adduct": ["[M+H]+"] * 5,
            "polarity": ["positive"] * 5,
            "fold_identity": [0, 0, 0, 0, 0],
            "ms2_mzs": [[25.0, 35.0, 42.0]] * 5,
            "ms2_normalized_intensities": [[0.4, 0.8, 1.0]] * 5,
        })
        verified_keys = {"NP1KEYAAAAAAAA", "PANELKEYAAAAAA"}
        slices = npcv.load_np_evaluation_slices(
            train_df,
            folds_df=None,
            panel_df=train_df[train_df["ingest_lib"] == "enveda-np-examples"],
            np_verified_keys=verified_keys,
            max_queries=10,
        )
        f0_all = slices["fold0_np_all"]
        f0_ver = slices["fold0_np_verified"]
        np_panel = slices["np_panel_250"]

        self.assertNotIn("enveda-180", set(f0_all["ingest_lib"]))
        self.assertEqual(len(f0_all), 3)
        self.assertEqual(len(f0_ver), 2)
        self.assertEqual(set(f0_ver["molecule_id"]), {"m_np1", "m_panel"})
        self.assertEqual(len(np_panel), 1)
        self.assertEqual(np_panel.iloc[0]["molecule_id"], "m_panel")

        # Verify MAX_QUERIES cap
        slices_capped = npcv.load_np_evaluation_slices(
            train_df, folds_df=None, panel_df=None, np_verified_keys=verified_keys, max_queries=2
        )
        self.assertEqual(len(slices_capped["fold0_np_all"]), 2)

    def test_pool_units_excludes_source_row_and_valid_structure(self):
        units_df = pd.DataFrame({
            "source_row": [10, 20],
            "key": ["KEY_A", "KEY_B"],
            "hexose": [1, 0],
            "galloyl": [0, 1],
            "valid_structure": [1, 1],
        })
        umap = npcv.preindex_pool_units(units_df)
        self.assertEqual(umap["KEY_A"], {"hexose"})
        self.assertEqual(umap["KEY_B"], {"galloyl"})
        self.assertNotIn("source_row", umap["KEY_A"])
        self.assertNotIn("valid_structure", umap["KEY_A"])

    def test_fpnet_eval_ckpt_loading_and_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            eval_py = tdir / "eval_ckpt.py"
            eval_py.write_text(
                "import torch\n"
                "import torch.nn as nn\n"
                "class FPNet(nn.Module):\n"
                "    def __init__(self, nbits=64, d=16, layers=1, heads=2):\n"
                "        super().__init__()\n"
                "        self.net = nn.Sequential(nn.Linear(2, d), nn.ReLU(), nn.Linear(d, nbits))\n"
                "    def forward(self, x):\n"
                "        return self.net(x.mean(dim=1))\n"
                "if __name__ == '__main__':\n"
                "    raise SystemExit(99)\n",
                encoding="utf-8",
            )
            import torch.nn as nn

            class _TmpFPNet(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.net = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 64))

            tmp_m = _TmpFPNet()
            ckpt_p = tdir / "fpnet_fold0.pt"
            torch.save({"model": tmp_m.state_dict(), "nbits": 64, "d": 16, "layers": 1, "heads": 2}, ckpt_p)

            bundle = npcv.load_fpnet_model(ckpt_p, eval_ckpt_path=eval_py, device="cpu")
            self.assertIsNotNone(bundle)
            self.assertEqual(bundle.nbits, 64)
            scores = npcv.batch_score_fpnet(
                bundle,
                [{"mzs": [50.0, 80.0], "intensities": [0.5, 1.0], "precursor_mz": 100.0}],
                ["CCO", "CCN", "c1ccccc1O"],
                device="cpu",
            )
            self.assertEqual(len(scores), 3)
            self.assertTrue(np.all(np.isfinite(scores)))

            # Missing/mismatched checkpoint must fail loudly
            bad_p = tdir / "bad_fpnet.pt"
            torch.save({"model": {"wrong_key": torch.zeros(3)}, "nbits": 64}, bad_p)
            with self.assertRaises(RuntimeError):
                npcv.load_fpnet_model(bad_p, eval_ckpt_path=eval_py, device="cpu")

    def test_dreams_minimal_model_and_knn_self_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            d_py = tdir / "dreams_minimal_model.py"
            d_py.write_text(
                "import torch\n"
                "import torch.nn as nn\n"
                "class DreaMSModel(nn.Module):\n"
                "    def __init__(self):\n"
                "        super().__init__()\n"
                "        self.proj = nn.Linear(2, 8)\n"
                "    def forward(self, x, prec=None):\n"
                "        return self.proj(x.mean(dim=1))\n"
                "if __name__ == '__main__':\n"
                "    raise RuntimeError('should not execute __main__')\n",
                encoding="utf-8",
            )
            import torch.nn as nn

            class _TmpD(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.proj = nn.Linear(2, 8)

            sd_p = tdir / "embedding_model_state_dict.pt"
            torch.save(_TmpD().state_dict(), sd_p)

            d_model, d_mod = npcv.load_dreams_model(d_py, sd_p, device="cpu")
            q_df = pd.DataFrame([{
                "molecule_id": "q1",
                "neutral_mass": 100.0,
                "spectra": [{"mzs": [40.0, 60.0], "intensities": [0.5, 1.0], "precursor_mz": 101.0}],
            }])
            q_embs = npcv.embed_dreams_queries(q_df, d_model, d_mod, device="cpu")
            self.assertIn("q1", q_embs)
            self.assertEqual(q_embs["q1"].shape, (8,))
            self.assertAlmostEqual(float(np.linalg.norm(q_embs["q1"])), 1.0, places=5)

            # kNN leakage guard: excludes ONLY fold0_train_idxs and q_train_idx (NOT blanket k14)
            idx_df = pd.DataFrame({
                "inchikey14": ["SELF_IK14_AAAA", "SELF_IK14_AAAA", "CAND_IK14_BBBB", "CAND_IK14_CCCC"],
                "train_idx": [101, 999, 102, 103],
            })
            embs = np.stack([
                q_embs["q1"],              # row 0: train_idx=101 (in fold0_train_idxs -> excluded!)
                q_embs["q1"] * 0.95,       # row 1: train_idx=999 (other fold -> KEPT, non-zero truth!)
                q_embs["q1"] * 0.9,        # row 2: train_idx=102 (matches q_train_idx=102 -> excluded!)
                -q_embs["q1"],             # row 3: train_idx=103 (negative match)
            ]).astype(np.float32)
            ik_idx = npcv.build_dreams_ik_index(idx_df)
            knn_scores = npcv.score_dreams_knn(
                idx_df, embs, {"train_idx": 102},
                ["SELF_IK14_AAAA", "CAND_IK14_BBBB", "CAND_IK14_CCCC"],
                query_ik14="SELF_IK14_AAAA",
                query_embedding=q_embs["q1"],
                ik_to_rows=ik_idx,
                fold0_train_idxs={101},
            )
            self.assertAlmostEqual(knn_scores["SELF_IK14_AAAA"], 1.0, places=4)
            self.assertEqual(knn_scores["CAND_IK14_BBBB"], 0.0)  # excluded by train_idx == 102!
            self.assertAlmostEqual(knn_scores["CAND_IK14_CCCC"], -1.0, places=4)

    def test_top64_oof_export_and_schema(self):
        # Create 70 candidates within +-10 ppm of mass 200.0 to test top-64 cutoff
        smis = ["CCO", "CCN", "CC(=O)O", "c1ccccc1O", "CC(=O)C", "c1ccncc1", "CCCO"] * 10
        keys = [f"KEY{i:03d}AAAAAAAA" for i in range(70)]
        pool = npcv.CandidatePool(
            masses=np.full(70, 200.0, dtype=np.float64),
            ik14s=keys,
            smiles=smis,
            sources=["coconut"] * 70,
            v2_keys=set(keys[:30]),
        )
        queries_df = pd.DataFrame([{
            "molecule_id": "mol_test",
            "smiles": "CCO",
            "true_ik14": keys[0],
            "raw_ik14": keys[0],
            "ingest_lib": "gnps",
            "is_np_verified": True,
            "neutral_mass": 200.0,
            "spectra": [{"mzs": [50.0, 100.0, 150.0], "intensities": [0.3, 0.7, 1.0], "precursor_mz": 201.007, "adduct": "[M+H]+", "polarity": "positive", "collision_energy": 20.0}],
        }])

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            pop_csv = tdir / "pool_popularity.csv"
            pd.DataFrame({
                "inchikey14": [keys[0]],
                "scorer_key": [keys[0]],
                "pop": [12.5],
                "log1p_substances": [2.1],
                "log1p_pubmed": [1.4],
                "log1p_patents": [0.7],
                "log1p_mesh": [0.9],
                "np_coconut": [1],
                "np_lotus": [1],
                "np_npatlas": [0],
                "src_natural_product": [1],
                "src_metabolite_pathway": [1],
                "src_chemical_vendor": [0],
            }).to_csv(pop_csv, index=False)

            pop_tbl = npcv.load_popularity_prior_table(pop_csv, allowed_keys=pool.key_set)
            preds, scores, oof_records = npcv.run_np_channel_evaluations(
                queries_df, pool,
                assets={"v1_model": None, "v80_model": None, "fpnet_f0": None, "dreams_idx": None, "dreams_emb": None, "units": None},
                pop_table=pop_tbl,
                e180_only_keys={keys[1]},
                device="cpu",
                smoke_test=True,
                oof_top_k=64,
            )
            self.assertEqual(len(oof_records), 64)
            oof_path = tdir / "cv_oof_features_np_fold0.parquet"
            oof_df = npcv.export_oof_feature_table(oof_records, oof_path)
            self.assertTrue(oof_path.is_file())
            self.assertEqual(len(oof_df), 64)
            for col in npcv.OOF_REQUIRED_FEATURE_COLS:
                self.assertIn(col, oof_df.columns, f"Missing required OOF column: {col}")
            self.assertEqual(set(oof_df["ingest_lib"]), {"gnps"})
            self.assertEqual(set(oof_df["is_np_verified"]), {1})

    def test_fpnet_modelbank_and_crash_proof_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # 1. casmi.fpnet.ModelBank loading path
            casmi_dir = tdir / "code" / "casmi"
            casmi_dir.mkdir(parents=True)
            (casmi_dir / "__init__.py").write_text("", encoding="utf-8")
            (casmi_dir / "chem.py").write_text(
                "def adduct_index(a): return 1\n"
                "def raw_fingerprint(s): return [1]*64\n",
                encoding="utf-8",
            )
            (casmi_dir / "fpnet.py").write_text(
                "import numpy as np\n"
                "def prep_peaks(mzs, ints, pmz): return np.zeros((4,)), np.ones((4,))\n"
                "class ModelBank:\n"
                "    def __init__(self, paths, device='cpu'):\n"
                "        self.nbits = 32\n"
                "    def logits_el(self, items):\n"
                "        return np.ones((len(items), 32), dtype=np.float32), None\n",
                encoding="utf-8",
            )
            ckpt_p = tdir / "fpnet_fold0.pt"
            ckpt_p.write_bytes(b"stub")
            bits_p = tdir / "fp_bits.npy"
            np.save(bits_p, np.arange(32, dtype=np.int32))

            bundle = npcv.load_fpnet_model(
                ckpt_p, fp_bits_path=bits_p, casmi_code_dir=tdir / "code", device="cpu"
            )
            self.assertTrue(hasattr(bundle.model, "logits_el"))
            sc = npcv.batch_score_fpnet(
                bundle,
                [{"mzs": [50.0], "intensities": [1.0], "precursor_mz": 100.0}],
                ["CCO", "CCN"],
                device="cpu",
            )
            self.assertEqual(len(sc), 2)
            self.assertTrue(np.allclose(sc, 32.0))

            # Clean sys.modules casmi entries after test
            for m_k in [k for k in list(sys.modules) if k == "casmi" or k.startswith("casmi.")]:
                sys.modules.pop(m_k, None)

        # 2. Crash-proof fallback when eval_ckpt / dreams_minimal_model fail inside load_eval_context
        with tempfile.TemporaryDirectory() as tmp2:
            t2 = Path(tmp2)
            bad_fp = t2 / "fpnet_fold0.pt"
            bad_fp.write_bytes(b"not-a-valid-pt")
            bad_eval = t2 / "eval_ckpt.py"
            bad_eval.write_text("class BrokenFPNet:\n    def __init__(self, x): pass\n", encoding="utf-8")

            bad_d_py = t2 / "dreams_minimal_model.py"
            bad_d_py.write_text("class BrokenDreams:\n    def forward(self, x): pass\n", encoding="utf-8")
            bad_d_sd = t2 / "embedding_model_state_dict.pt"
            bad_d_sd.write_bytes(b"bad-sd")
            d_idx = t2 / "Enveda180_DreaMS_index.parquet"
            pd.DataFrame({"inchikey14": ["KEY000AAAAAAAA"], "train_idx": [0]}).to_parquet(d_idx, index=False)
            d_emb = t2 / "Enveda180_DreaMS_embeddings.npy"
            np.save(d_emb, np.ones((1, 8), dtype=np.float32))

            pool = npcv.CandidatePool(np.array([100.0]), ["KEY000AAAAAAAA"], ["CCO"], ["v2"])
            q_df = pd.DataFrame([{
                "molecule_id": "m1", "smiles": "CCO", "true_ik14": "KEY000AAAAAAAA",
                "raw_ik14": "KEY000AAAAAAAA", "ingest_lib": "gnps", "is_np_verified": True,
                "neutral_mass": 100.0,
                "spectra": [{"mzs": [40.0, 60.0, 80.0], "intensities": [0.5, 0.8, 1.0], "precursor_mz": 101.0}],
            }])
            ctx = npcv.load_eval_context(
                {
                    "v1_model": None, "v80_model": None,
                    "fpnet_f0": str(bad_fp), "fpnet_eval_ckpt": str(bad_eval),
                    "dreams_idx": str(d_idx), "dreams_emb": str(d_emb),
                    "dreams_model_py": str(bad_d_py), "dreams_state_dict": str(bad_d_sd),
                    "units": None,
                },
                pool, queries_for_dreams=q_df, device="cpu", smoke_test=True,
            )
            self.assertFalse(ctx["fpnet_active"])
            self.assertTrue(ctx["v1_active"])
            self.assertTrue(ctx["dreams_active"])  # index fallback survived broken model!

            # Reusing ctx across two calls populates shared fp_cache without reloading
            pop_tbl = npcv.load_popularity_prior_table(None)
            preds1, _, _ = npcv.run_np_channel_evaluations(q_df, pool, {}, pop_tbl, smoke_test=True, eval_ctx=ctx)
            cache_sz_1 = len(ctx["fp_cache"])
            self.assertGreater(cache_sz_1, 0)
            preds2, _, _ = npcv.run_np_channel_evaluations(q_df, pool, {}, pop_tbl, smoke_test=True, eval_ctx=ctx)
            self.assertEqual(len(ctx["fp_cache"]), cache_sz_1)
            self.assertEqual(preds1["casmi_spectrum_model_v1"], preds2["casmi_spectrum_model_v1"])
            import gc
            ctx.clear()
            del ctx
            gc.collect()

    def test_stratified_max_queries_preserves_examples(self):
        rows = []
        for i in range(10):
            rows.append({
                "molecule_id": f"ex_{i}", "smiles": "CCO", "ingest_lib": "enveda-np-examples",
                "precursor_mz": 47.049, "adduct": "[M+H]+", "polarity": "positive", "fold_identity": 0,
                "ms2_mzs": [25.0, 35.0, 42.0], "ms2_normalized_intensities": [0.4, 0.8, 1.0],
            })
        for lib, cnt in [("gnps", 60), ("massbank", 30), ("pluskal_ms2", 10)]:
            for i in range(cnt):
                rows.append({
                    "molecule_id": f"{lib}_{i}", "smiles": "CCN", "ingest_lib": lib,
                    "precursor_mz": 46.065, "adduct": "[M+H]+", "polarity": "positive", "fold_identity": 0,
                    "ms2_mzs": [25.0, 35.0, 42.0], "ms2_normalized_intensities": [0.4, 0.8, 1.0],
                })
        df = pd.DataFrame(rows)
        slices = npcv.load_np_evaluation_slices(df, folds_df=None, max_queries=30, random_state=42)
        f0 = slices["fold0_np_all"]
        self.assertEqual(len(f0), 30)
        vc = f0["ingest_lib"].value_counts().to_dict()
        # All 10 enveda-np-examples preserved; remaining 20 split 12/6/2 across 60/30/10
        self.assertEqual(vc["enveda-np-examples"], 10)
        self.assertEqual(vc["gnps"], 12)
        self.assertEqual(vc["massbank"], 6)
        self.assertEqual(vc["pluskal_ms2"], 2)

    def test_canon_ik14_skipped_on_non_top100_window_candidates(self):
        # 150 distinct SMILES in window -> canon_ik14 should NOT be called on all 150 during scoring
        smis = [f"C{'C' * (i % 12)}O" + ("N" * (i // 12)) for i in range(150)]
        keys = [f"WINKEY{i:04d}AAAA" for i in range(150)]
        pool = npcv.CandidatePool(
            masses=np.full(150, 200.0, dtype=np.float64),
            ik14s=keys,
            smiles=smis,
            sources=["v2"] * 150,
        )
        q_df = pd.DataFrame([{
            "molecule_id": "q_big", "smiles": "CCO", "true_ik14": keys[0], "raw_ik14": keys[0],
            "ingest_lib": "gnps", "is_np_verified": False, "neutral_mass": 200.0,
            "spectra": [{"mzs": [40.0, 60.0, 80.0], "intensities": [0.4, 0.8, 1.0], "precursor_mz": 201.0}],
        }])
        pop_tbl = npcv.load_popularity_prior_table(None)
        called_smis = set()
        orig_canon = npcv.canon_ik14

        def _counting_canon(s):
            called_smis.add(s)
            return orig_canon(s)

        npcv.canon_ik14 = _counting_canon
        try:
            _, _, oof = npcv.run_np_channel_evaluations(
                q_df, pool, {}, pop_tbl, device="cpu", smoke_test=True, oof_top_k=64
            )
        finally:
            npcv.canon_ik14 = orig_canon

        self.assertEqual(len(oof), 64)
        self.assertLessEqual(len(called_smis), 100)

    def test_nan_mzs_and_fpnet_failure_on_query2_cleanup(self):
        # 1. Scalar np.nan mzs / intensities must not raise TypeError in DreaMS formatter or run loop
        arr, precs = npcv._format_dreams_spectrum_batch([
            {"mzs": np.nan, "intensities": np.nan, "precursor_mz": 150.0},
            {"mzs": [50.0, 80.0], "intensities": np.nan, "precursor_mz": 150.0},
        ])
        self.assertEqual(arr.shape, (2, 100, 2))
        self.assertEqual(precs.tolist(), [150.0, 150.0])

        pool = npcv.CandidatePool(np.array([150.0]), ["KEY000AAAAAAAA"], ["CCO"], ["v2"])
        q_df = pd.DataFrame([
            {
                "molecule_id": "q1", "smiles": "CCO", "true_ik14": "KEY000AAAAAAAA",
                "raw_ik14": "KEY000AAAAAAAA", "ingest_lib": "gnps", "is_np_verified": True,
                "neutral_mass": 150.0,
                "spectra": [{"mzs": np.nan, "intensities": np.nan, "precursor_mz": 151.0}],
            },
            {
                "molecule_id": "q2", "smiles": "CCO", "true_ik14": "KEY000AAAAAAAA",
                "raw_ik14": "KEY000AAAAAAAA", "ingest_lib": "gnps", "is_np_verified": True,
                "neutral_mass": 150.0,
                "spectra": [{"mzs": [40.0, 60.0, 80.0], "intensities": np.nan, "precursor_mz": 151.0}],
            },
        ])

        pop_tbl = npcv.load_popularity_prior_table(None)
        ctx = npcv.load_eval_context({}, pool, device="cpu", smoke_test=True)
        # 2. Simulate FPNet working on query 1 and crashing on query 2
        ctx["fpnet_active"] = True
        ctx["fpnet_bundle"] = npcv.FPNetBundle(model=object(), nbits=32)
        calls = {"n": 0}
        orig_fp_scorer = npcv.batch_score_fpnet

        def _flaky_fpnet(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] >= 2:
                raise RuntimeError("boom on query 2")
            return np.array([1.0], dtype=float)

        npcv.batch_score_fpnet = _flaky_fpnet
        try:
            preds, sc_dict, oof = npcv.run_np_channel_evaluations(
                q_df, pool, {}, pop_tbl, smoke_test=True, eval_ctx=ctx
            )
        finally:
            npcv.batch_score_fpnet = orig_fp_scorer

        self.assertFalse(ctx["fpnet_active"])
        self.assertNotIn("casmi26-fold-safe-fpnet", preds)
        self.assertNotIn("casmi26-fold-safe-fpnet", sc_dict)
        self.assertEqual(len(oof), 2)

    def test_dreams_native_load_model_and_preprocess_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            py_p = tdir / "dreams_minimal_model.py"
            sd_p = tdir / "embedding_model_state_dict.pt"
            sd_p.write_bytes(b"not-raw-torch-zip-handled-by-native-load_model")
            py_p.write_text(
                "\n".join([
                    "import numpy as np",
                    "import torch",
                    "import torch.nn as nn",
                    "class _DummyDreaMS(nn.Module):",
                    "    def __init__(self):",
                    "        super().__init__()",
                    "        self.lin = nn.Linear(4, 4)",
                    "    def forward(self, x):",
                    "        return x",
                    "def load_model(state_dict_path, device='cpu'):",
                    "    m = _DummyDreaMS()",
                    "    m.loaded_from = str(state_dict_path)",
                    "    m.loaded_dev = str(device)",
                    "    return m",
                    "def preprocess_batch(items):",
                    "    return np.stack([np.array([float(len(mzs)), float(pmz), 1.0, 2.0], dtype=np.float32) for mzs, ints, pmz in items])",
                    "def embed_preprocessed(model, spec_arr):",
                    "    return torch.tensor(spec_arr, dtype=torch.float32)",
                ]),
                encoding="utf-8",
            )
            model, mod = npcv.load_dreams_model(py_p, sd_p, device="cpu")
            self.assertEqual(getattr(model, "loaded_from", None), str(sd_p))
            q_df = pd.DataFrame([
                {"molecule_id": "q1", "neutral_mass": 200.0, "spectra": [{"mzs": [50.0, 100.0], "intensities": [0.5, 1.0], "precursor_mz": 201.0}]},
                {"molecule_id": "q2", "neutral_mass": 250.0, "spectra": [{"mzs": np.nan, "intensities": np.nan, "precursor_mz": 251.0}]},
            ])
            embs = npcv.embed_dreams_queries(q_df, model, mod, device="cpu", batch_size=2)
            self.assertEqual(set(embs.keys()), {"q1", "q2"})
            self.assertEqual(embs["q1"].shape, (4,))
            self.assertAlmostEqual(float(np.linalg.norm(embs["q1"])), 1.0, places=5)
            self.assertAlmostEqual(float(np.linalg.norm(embs["q2"])), 1.0, places=5)

    def test_fpnet_shortlist_128_bounded_lru_and_no_fast_ik14(self):
        lru = npcv.BoundedLRUCache(max_size=3)
        for i in range(5):
            lru[f"k{i}"] = np.array([i], dtype=np.uint8)
        self.assertEqual(len(lru), 3)
        self.assertNotIn("k0", lru)
        self.assertIn("k4", lru)

        n_c = 150
        masses = np.full(n_c, 200.0, dtype=np.float64)
        keys = [f"KEY{i:011d}" for i in range(n_c)]
        smiles = [f"INVALID_SMI_{i}" for i in range(n_c)]
        srcs = ["coconut" if i % 2 == 0 else "v2" for i in range(n_c)]
        pool = npcv.CandidatePool(masses, keys, smiles, srcs)

        q_df = pd.DataFrame([{
            "molecule_id": "q_short", "smiles": "CCO", "true_ik14": keys[0],
            "raw_ik14": keys[0], "ingest_lib": "gnps", "is_np_verified": True,
            "neutral_mass": 200.0,
            "spectra": [{"mzs": [50.0, 100.0], "intensities": [0.5, 1.0], "precursor_mz": 201.0}],
        }])
        pop_tbl = npcv.load_popularity_prior_table(None)
        ctx = npcv.load_eval_context({}, pool, device="cpu", smoke_test=True)
        self.assertIsInstance(ctx["fp_cache"], npcv.BoundedLRUCache)
        ctx["fpnet_active"] = True
        ctx["fpnet_bundle"] = npcv.FPNetBundle(model=object(), nbits=32)

        observed_len = {}
        orig_fp_scorer = npcv.batch_score_fpnet
        orig_fast_ik14 = npcv.fast_ik14

        def _check_shortlist(bundle, specs, c_smi, device=None, fp_cache=None, **kwargs):
            observed_len["n"] = len(c_smi)
            return np.linspace(1.0, 0.1, len(c_smi), dtype=float)

        def _forbid_fast_ik14(smi):
            raise AssertionError("fast_ik14 must not be called in full-window popularity loop")

        npcv.batch_score_fpnet = _check_shortlist
        npcv.fast_ik14 = _forbid_fast_ik14
        try:
            preds, sc_dict, oof = npcv.run_np_channel_evaluations(
                q_df, pool, {}, pop_tbl, smoke_test=True, eval_ctx=ctx,
                oof_top_k=150, fpnet_shortlist_k=128,
            )
        finally:
            npcv.batch_score_fpnet = orig_fp_scorer
            npcv.fast_ik14 = orig_fast_ik14

        self.assertEqual(observed_len["n"], 128)
        self.assertEqual(len(oof), 150)
        nan_count = sum(1 for r in oof if np.isnan(r["fpnet_f0_score"]))
        self.assertEqual(nan_count, 22)
        self.assertLessEqual(len(preds["casmi26-fold-safe-fpnet"]["q_short"]), 25)
        self.assertTrue(all(k in set(keys) for k in preds["casmi26-fold-safe-fpnet"]["q_short"]))

    def test_split_fp_caches_and_mass_sorted_queries(self):
        pool = npcv.CandidatePool(
            np.array([150.0, 220.0, 300.0]),
            ["KEY150AAAAAAAA", "KEY220AAAAAAAA", "KEY300AAAAAAAA"],
            ["CCO", "CCN", "CCCO"],
            ["v2", "v2", "v2"],
        )
        seen_masses = []
        orig_query = pool.query

        def _spy_query(tm, ppm=10.0):
            seen_masses.append(float(tm))
            return orig_query(tm, ppm=ppm)

        pool.query = _spy_query
        q_df = pd.DataFrame([
            {"molecule_id": "q_300", "smiles": "CCCO", "true_ik14": "KEY300AAAAAAAA", "raw_ik14": "KEY300AAAAAAAA", "ingest_lib": "gnps", "neutral_mass": 300.0, "spectra": [{"mzs": [50.0, 100.0, 150.0], "intensities": [0.4, 0.8, 1.0], "precursor_mz": 301.0}]},
            {"molecule_id": "q_150", "smiles": "CCO", "true_ik14": "KEY150AAAAAAAA", "raw_ik14": "KEY150AAAAAAAA", "ingest_lib": "gnps", "neutral_mass": 150.0, "spectra": [{"mzs": [50.0, 100.0, 150.0], "intensities": [0.4, 0.8, 1.0], "precursor_mz": 151.0}]},
            {"molecule_id": "q_220", "smiles": "CCN", "true_ik14": "KEY220AAAAAAAA", "raw_ik14": "KEY220AAAAAAAA", "ingest_lib": "gnps", "neutral_mass": 220.0, "spectra": [{"mzs": [50.0, 100.0, 150.0], "intensities": [0.4, 0.8, 1.0], "precursor_mz": 221.0}]},
        ])
        ctx = npcv.load_eval_context({}, pool, device="cpu", smoke_test=True)
        self.assertIsInstance(ctx["v_fp_cache"], npcv.BoundedLRUCache)
        self.assertIsInstance(ctx["fpnet_fp_cache"], npcv.BoundedLRUCache)
        self.assertIsNot(ctx["v_fp_cache"], ctx["fpnet_fp_cache"])
        self.assertEqual(ctx["v_fp_cache"].max_size, 200_000)
        self.assertEqual(ctx["fpnet_fp_cache"].max_size, 200_000)

        pop_tbl = npcv.load_popularity_prior_table(None)
        npcv.run_np_channel_evaluations(q_df, pool, {}, pop_tbl, smoke_test=True, eval_ctx=ctx)
        self.assertEqual(seen_masses, [150.0, 220.0, 300.0])
        self.assertGreater(len(ctx["v_fp_cache"]), 0)
        self.assertEqual(len(ctx["fpnet_fp_cache"]), 0)

    def test_union_shortlist_160_and_union_oof_top64_retains_fpnet_hits(self):
        n_c = 200
        masses = np.full(n_c, 200.0, dtype=np.float64)
        keys = [f"UNI{i:011d}" for i in range(n_c)]
        smiles = [f"INVALID_UNI_{i}" for i in range(n_c)]
        pool = npcv.CandidatePool(masses, keys, smiles, ["v2"] * n_c)

        q_df = pd.DataFrame([{
            "molecule_id": "q_uni", "smiles": "CCO", "true_ik14": keys[180],
            "raw_ik14": keys[180], "ingest_lib": "gnps", "is_np_verified": True,
            "neutral_mass": 200.0,
            "spectra": [{"mzs": [50.0, 100.0, 150.0], "intensities": [0.4, 0.8, 1.0], "precursor_mz": 201.0}],
        }])
        pop_tbl = npcv.load_popularity_prior_table(None)
        ctx = npcv.load_eval_context({}, pool, device="cpu", smoke_test=True)
        ctx["fpnet_active"] = True
        ctx["fpnet_bundle"] = npcv.FPNetBundle(model=object(), nbits=32)

        orig_spec_scorer = npcv.batch_score_spectrum_model
        orig_fp_scorer = npcv.batch_score_fpnet
        call_info = {"spec_n": 0, "short_len": 0}

        def _mock_spec(model, feat, cfg, specs, c_smi, **kwargs):
            call_info["spec_n"] += 1
            if model is ctx["v1_model"]:
                # Reverse order for v1 so top-64 of v1 (indices 136..199) are disjoint from top-128 of v80 (0..127)
                sc = np.linspace(0.0, 100.0, len(c_smi), dtype=float)
                # Boost index 180 strongly so it enters top-160 union despite lower v80 score
                sc[180] = 999.0
                return sc
            return np.linspace(100.0, 0.0, len(c_smi), dtype=float)

        def _mock_fpnet(bundle, specs, c_smi, **kwargs):
            call_info["short_len"] = len(c_smi)
            out = np.linspace(-1.0, -50.0, len(c_smi), dtype=float)
            # Candidate 180 is included inside c_smi -> give it highest FPNet score
            if "INVALID_UNI_180" in c_smi:
                out[c_smi.index("INVALID_UNI_180")] = 15.0
            return out

        npcv.batch_score_spectrum_model = _mock_spec
        npcv.batch_score_fpnet = _mock_fpnet
        try:
            preds, _, oof = npcv.run_np_channel_evaluations(
                q_df, pool, {}, pop_tbl, smoke_test=True, eval_ctx=ctx,
                oof_top_k=64, fpnet_shortlist_k=160,
            )
        finally:
            npcv.batch_score_spectrum_model = orig_spec_scorer
            npcv.batch_score_fpnet = orig_fp_scorer

        self.assertIn("ensemble_0.2v1+0.8v80", preds)
        self.assertEqual(call_info["short_len"], 160)
        self.assertEqual(len(oof), 64)
        oof_by_ik = {r["ik14"]: r for r in oof}
        # FPNet winner keys[180] must be retained in union OOF top-64 with finite fpnet_f0_score!
        self.assertIn(keys[180], oof_by_ik)
        self.assertAlmostEqual(oof_by_ik[keys[180]]["fpnet_f0_score"], 15.0, places=4)
        self.assertEqual(oof_by_ik[keys[180]]["is_true"], 1)

    def test_streamed_chunked_oof_parquet_export_and_mass_sorted_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            pool = npcv.CandidatePool(
                np.array([100.0, 100.0, 200.0, 200.0, 300.0, 300.0, 400.0, 400.0, 500.0, 500.0]),
                [f"STR{i:011d}" for i in range(10)],
                [f"INVALID_STR_{i}" for i in range(10)],
                ["coconut"] * 10,
                v2_keys={f"STR{i:011d}" for i in range(5)},
            )
            q_df = pd.DataFrame([
                {
                    "molecule_id": f"qs_{idx_m}", "smiles": "CCO", "true_ik14": f"STR{2 * idx_m:011d}",
                    "raw_ik14": f"STR{2 * idx_m:011d}", "ingest_lib": "gnps", "is_np_verified": (idx_m % 2 == 0),
                    "neutral_mass": float(m),
                    "spectra": [{"mzs": [50.0, 100.0, 150.0], "intensities": [0.4, 0.8, 1.0], "precursor_mz": float(m) + 1.0}],
                }
                for m, idx_m in [(500.0, 4), (100.0, 0), (300.0, 2), (400.0, 3), (200.0, 1)]
            ])
            pop_tbl = npcv.load_popularity_prior_table(None)
            ctx = npcv.load_eval_context({}, pool, device="cpu", smoke_test=True)
            oof_p = tdir / "streamed_oof.parquet"
            preds, _, oof_res = npcv.run_np_channel_evaluations(
                q_df, pool, {}, pop_tbl, smoke_test=True, eval_ctx=ctx,
                oof_top_k=2, oof_output_path=oof_p, oof_flush_queries=2,
            )
            self.assertIsInstance(oof_res, dict)
            self.assertEqual(oof_res["rows_written"], 10)
            self.assertTrue(oof_p.is_file())
            df_read = pd.read_parquet(oof_p)
            self.assertEqual(len(df_read), 10)
            for col in npcv.OOF_REQUIRED_FEATURE_COLS:
                self.assertIn(col, df_read.columns)

            # Fast non-redundant 3-tier recall audit + slice
            audit_all = npcv.audit_3tier_pool_recall(q_df, None, pool)
            ver_sub = q_df[q_df["is_np_verified"]].copy()
            audit_ver = npcv.slice_3tier_recall_audit(audit_all, ver_sub)
            self.assertEqual(audit_all["queries"], 5)
            self.assertEqual(audit_ver["queries"], 3)
            self.assertEqual(audit_ver["tier2_hits"], 3)

    def test_score_dreams_knn_safe_int_handles_nan_and_strings(self):
        embs = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.9, 0.1, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
        ], dtype=np.float32)
        idx_df = pd.DataFrame({
            "inchikey14": ["KAAAAAAAAAAAAA", "KAAAAAAAAAAAAA", "KBBBBBBBBBBBBB"],
            "train_idx": [np.nan, "42", "not_an_int"],
        })
        q_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        q_spec = {"train_idx": "42.0"}
        sc = npcv.score_dreams_knn(
            idx_df, embs, q_spec, ["KAAAAAAAAAAAAA", "KBBBBBBBBBBBBB"],
            query_embedding=q_emb, fold0_train_idxs={10, 42},
        )
        # Row 0 (NaN train_idx) is not crashed & scores ~1.0; row 1 ("42") excluded cleanly; row 2 ("not_an_int") valid
        self.assertGreater(sc["KAAAAAAAAAAAAA"], 0.99)
        self.assertGreater(sc["KBBBBBBBBBBBBB"], 0.65)
        self.assertIsNone(npcv._safe_int(float("nan")))
        self.assertIsNone(npcv._safe_int("bad_int"))
        self.assertEqual(npcv._safe_int("42.0"), 42)
        self.assertEqual(npcv._safe_int(" 99 "), 99)

    def test_zero_nan_fpnet_on_rule_promoted_oof_rows_and_dreams_skip(self):
        n_c = 250
        masses = np.full(n_c, 250.0, dtype=np.float64)
        keys = [f"RLP{i:011d}" for i in range(n_c)]
        # Use INVALID smiles except check canon_ik14 isn't called on all-zero dreams_sc
        smiles = [f"INVALID_RLP_{i}" for i in range(n_c)]
        pool = npcv.CandidatePool(masses, keys, smiles, ["v2"] * n_c)

        q_df = pd.DataFrame([{
            "molecule_id": "q_rule", "smiles": "CCO", "true_ik14": keys[245],
            "raw_ik14": keys[245], "ingest_lib": "gnps", "is_np_verified": True,
            "neutral_mass": 250.0,
            "spectra": [{"mzs": [88.0, 140.0], "intensities": [1.0, 0.5], "precursor_mz": 251.007276}],
        }])
        # Candidate 245 gets huge canonical popularity (log1p_mesh) so rules_final_score ranks it #1
        pop_tbl = {
            "features": np.array([[20.0, 0.0, 0.0, 0.0, 500.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            "canon_to_idx": {keys[245]: 0},
            "raw_to_idx": {keys[245]: 0},
            "synonyms": {keys[245]: 1.0},
        }
        ctx = npcv.load_eval_context({}, pool, device="cpu", smoke_test=True)
        ctx["fpnet_active"] = True
        ctx["fpnet_bundle"] = npcv.FPNetBundle(model=object(), nbits=32)

        orig_spec = npcv.batch_score_spectrum_model
        orig_fp = npcv.batch_score_fpnet
        orig_canon = npcv.canon_ik14
        canon_called_keys = []

        def _track_canon(s):
            canon_called_keys.append(s)
            return orig_canon(s)

        def _mock_spec(model, feat, cfg, specs, c_smi, **kwargs):
            # Descending 100..0 so candidates 200..249 are well outside top-128 v80 & top-64 v1
            return np.linspace(100.0, 0.0, len(c_smi), dtype=float)

        def _mock_fpnet(bundle, specs, c_smi, **kwargs):
            return np.linspace(10.0, 1.0, len(c_smi), dtype=float)

        npcv.batch_score_spectrum_model = _mock_spec
        npcv.batch_score_fpnet = _mock_fpnet
        npcv.canon_ik14 = _track_canon
        try:
            # Make dreams active with all non-positive scores to test fast-path skip too
            ctx["dreams_active"] = True
            ctx["dreams_emb"] = np.array([[-1.0, 0.0]], dtype=np.float32)
            ctx["dreams_idx_df"] = pd.DataFrame({"inchikey14": [keys[0]], "train_idx": [999]})
            ctx["ik_to_dreams_rows"] = {keys[0]: np.array([0], dtype=np.int64)}
            ctx["query_dreams_embs"] = {"q_rule": np.array([1.0, 0.0], dtype=np.float32)}
            preds, _, oof = npcv.run_np_channel_evaluations(
                q_df, pool, {}, pop_tbl, smoke_test=True, eval_ctx=ctx,
                oof_top_k=64, fpnet_shortlist_k=80,
            )
        finally:
            npcv.batch_score_spectrum_model = orig_spec
            npcv.batch_score_fpnet = orig_fp
            npcv.canon_ik14 = orig_canon

        self.assertEqual(len(oof), 64)
        fp_vals = np.array([r["fpnet_f0_score"] for r in oof], dtype=float)
        self.assertTrue(np.all(np.isfinite(fp_vals)), "All 64 OOF rows must have finite fpnet_f0_score")
        oof_by_ik = {r["ik14"]: r for r in oof}
        self.assertIn(keys[245], oof_by_ik)
        self.assertEqual(preds["dreams_knn"]["q_rule"], keys[:25])

    def test_oof_writer_crash_safe_close_on_exception(self):
        with tempfile.TemporaryDirectory() as tmp:
            oof_p = Path(tmp) / "partial_oof.parquet"
            pool = npcv.CandidatePool(
                np.array([100.0, 200.0]), ["CLS00000000001", "CLS00000000002"],
                ["INVALID_C1", "INVALID_C2"], ["v2", "v2"],
            )
            q_df = pd.DataFrame([
                {
                    "molecule_id": "qm1", "smiles": "CCO", "true_ik14": "CLS00000000001",
                    "raw_ik14": "CLS00000000001", "ingest_lib": "gnps", "is_np_verified": True,
                    "neutral_mass": 100.0, "spectra": [],
                },
                {
                    "molecule_id": "qm2", "smiles": "CCN", "true_ik14": "CLS00000000002",
                    "raw_ik14": "CLS00000000002", "ingest_lib": "gnps", "is_np_verified": False,
                    "neutral_mass": 200.0, "spectra": [],
                },
            ])
            pop_tbl = npcv.load_popularity_prior_table(None)
            ctx = npcv.load_eval_context({}, pool, device="cpu", smoke_test=True)
            orig_spec = npcv.batch_score_spectrum_model

            def _boom_on_second(*args, **kwargs):
                if getattr(_boom_on_second, "n", 0) >= 2:
                    raise RuntimeError("simulated mid-run crash")
                _boom_on_second.n = getattr(_boom_on_second, "n", 0) + 1
                return np.array([1.0], dtype=float)

            npcv.batch_score_spectrum_model = _boom_on_second
            try:
                with self.assertRaises(RuntimeError):
                    npcv.run_np_channel_evaluations(
                        q_df, pool, {}, pop_tbl, smoke_test=True, eval_ctx=ctx,
                        oof_top_k=1, oof_output_path=oof_p, oof_flush_queries=100,
                    )
            finally:
                npcv.batch_score_spectrum_model = orig_spec

            self.assertTrue(oof_p.is_file())
            df_partial = pd.read_parquet(oof_p)
            self.assertEqual(len(df_partial), 1)
            self.assertEqual(df_partial.iloc[0]["molecule_id"], "qm1")

    def test_fpnet_fp_cache_packbits_little_and_bit_exact(self):
        import torch
        import torch.nn as nn

        nbits = 10226
        rng = np.random.default_rng(7)
        vecs_by_smi = {
            f"CAND_{i}": (rng.random(nbits) > 0.85).astype(np.float32)
            for i in range(4)
        }
        z_logits = rng.normal(size=(nbits,)).astype(np.float32)

        class _ConstBank(nn.Module):
            def __init__(self):
                super().__init__()
                self.nbits = nbits

            def logits_el(self, items):
                return torch.tensor(np.tile(z_logits[None, :], (len(items), 1)), dtype=torch.float32), None

        class _FakeEvalMod:
            @staticmethod
            def prep_peaks(mz, it, prec):
                return np.zeros((10, 1), dtype=np.float32), np.ones((10,), dtype=np.float32)

        class _FakeChem:
            @staticmethod
            def adduct_index(a):
                return 0

            @staticmethod
            def raw_fingerprint(s):
                return vecs_by_smi[s]

        bundle = npcv.FPNetBundle(
            model=_ConstBank(),
            eval_mod=_FakeEvalMod(),
            casmi_chem=_FakeChem(),
            fp_bits=np.arange(nbits, dtype=np.int64),
            nbits=nbits,
        )
        cache = npcv.BoundedLRUCache(max_size=100)
        cache[("fpnet", nbits, "CAND_3")] = vecs_by_smi["CAND_3"]  # legacy float32 compatibility

        specs = [{"mzs": [100.0], "intensities": [1.0], "precursor_mz": 200.0, "adduct": "[M+H]+", "polarity": "positive"}]
        smis = ["CAND_0", "CAND_1", "CAND_2", "CAND_3"]
        sc1 = npcv.batch_score_fpnet(bundle, specs, smis, device="cpu", fp_cache=cache)
        sc2 = npcv.batch_score_fpnet(bundle, specs, smis, device="cpu", fp_cache=cache)

        expected = np.array([float(vecs_by_smi[s] @ z_logits) for s in smis], dtype=float)
        self.assertIsNotNone(sc1)
        np.testing.assert_allclose(sc1, expected, rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(sc2, expected, rtol=1e-5, atol=1e-4)

        packed0 = cache.get(("fpnet", nbits, "CAND_0"))
        self.assertIsInstance(packed0, np.ndarray)
        self.assertEqual(packed0.dtype, np.uint8)
        self.assertEqual(packed0.nbytes, (nbits + 7) // 8)

    def test_prior_tautomer_canon_ik14_alias_map(self):
        k_enol = "KEY_ENOL_00001"
        k_keto = "KEY_KETO_00001"
        k_decoy = "KEY_DECOY_0002"

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            pop_p = tdir / "pool_popularity.csv"
            np_p = tdir / "natural_products.parquet"

            # pool_popularity.csv has ONLY inchikey14 (no scorer_key), storing k_keto -> pop 18.0
            pd.DataFrame([
                {"inchikey14": k_keto, "pop": 18.0, "log1p_mesh": 4.0},
                {"inchikey14": k_decoy, "pop": 2.0, "log1p_mesh": 0.0},
            ]).to_csv(pop_p, index=False)

            # natural_products aliases ik14=k_keto <-> scorer_key=k_enol
            pd.DataFrame([
                {"ik14": k_keto, "scorer_key": k_enol},
            ]).to_parquet(np_p, index=False)

            pool = npcv.CandidatePool(
                np.array([200.0, 200.001], dtype=np.float64),
                [k_decoy, k_enol],
                ["INVALID_DECOY", "INVALID_ENOL"],
                ["v2", "v2"],
            )
            pop_tbl = npcv.load_popularity_prior_table(pop_p, allowed_keys=pool.key_set, nat_prod_path=np_p)
            self.assertEqual(pop_tbl["alias_map"].get(k_enol), k_keto)

            q_df = pd.DataFrame([{
                "molecule_id": "qm_taut", "smiles": "CCO",
                "true_ik14": k_enol, "raw_ik14": k_enol,
                "ingest_lib": "gnps", "is_np_verified": True, "neutral_mass": 200.0, "spectra": [],
            }])
            ctx = npcv.load_eval_context({}, pool, device="cpu", smoke_test=True)
            orig_spec = npcv.batch_score_spectrum_model
            npcv.batch_score_spectrum_model = lambda *a, **kw: np.array([0.0, 0.0], dtype=float)
            try:
                preds, _, _ = npcv.run_np_channel_evaluations(q_df, pool, {}, pop_tbl, smoke_test=True, eval_ctx=ctx, oof_top_k=2)
            finally:
                npcv.batch_score_spectrum_model = orig_spec

            # Raw fails to resolve k_enol so decoy (pop=2.0) wins; canon resolves via alias (pop=18.0)!
            self.assertEqual(preds["prior_raw_inchikey14"]["qm_taut"][0], k_decoy)
            self.assertEqual(preds["prior_tautomer_canon_ik14"]["qm_taut"][0], k_enol)
            self.assertNotEqual(
                preds["prior_raw_inchikey14"]["qm_taut"],
                preds["prior_tautomer_canon_ik14"]["qm_taut"],
            )

    def test_detect_neutral_losses_multisp_tol_da_and_intensity_filter(self):
        # Spec 0: 8 mDa malonyl loss at 35% intensity + hexose at 40%
        # Spec 1: 0.1% noise peak at exact hexose loss (must be ignored!) + NaN peak spec skipped
        # Spec 2: hexose at 25% -> total hexose hits = 2 (>= 2 glycoside threshold)
        specs = [
            {"precursor_mz": 300.0, "mzs": [300.0 - 86.0004 + 0.008, 300.0 - 162.0528, 250.0], "intensities": [35.0, 40.0, 100.0]},
            {"precursor_mz": 300.0, "mzs": [300.0 - 162.0528, 250.0], "intensities": [0.1, 100.0]},
            {"precursor_mz": 300.0, "mzs": float("nan"), "intensities": float("nan")},
            {"precursor_mz": 300.0, "mzs": [300.0 - 162.0528, 240.0], "intensities": [25.0, 100.0]},
        ]
        losses = npcv.detect_neutral_losses(specs)
        self.assertEqual(losses.get("malonyl"), 1)
        self.assertEqual(losses.get("hexose"), 2)

        # Verify intensity noise peak alone (< 2%) yields empty dict
        noise_only = [{"precursor_mz": 300.0, "mzs": [300.0 - 162.0528, 250.0], "intensities": [0.1, 100.0]}]
        self.assertEqual(npcv.detect_neutral_losses(noise_only), {})

        # Verify glycoside penalty on >= 2 hexose losses for candidate without glycoside units
        units_map = {"KEY_MAL_HEX": {"malonyl", "hexose"}, "KEY_NONE": set()}
        sc = npcv.score_sugar_and_acyl_units(specs, candidate_keys=["KEY_MAL_HEX", "KEY_NONE"], pool_units=units_map)
        self.assertAlmostEqual(sc["KEY_MAL_HEX"], 0.30, places=6)
        self.assertAlmostEqual(sc["KEY_NONE"], -0.04, places=6)

    def test_load_dreams_model_allows_fourier_frequencies_buffer(self):
        import torch
        import torch.nn as nn

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            py_p = tdir / "dreams_minimal_model.py"
            sd_p = tdir / "embedding_model_state_dict.pt"
            py_p.write_text(
                "import torch\n"
                "import torch.nn as nn\n"
                "class MiniDreams(nn.Module):\n"
                "    def __init__(self):\n"
                "        super().__init__()\n"
                "        self.proj = nn.Linear(2, 4)\n"
                "    def forward(self, x):\n"
                "        return self.proj(x.mean(dim=1))\n",
                encoding="utf-8",
            )
            tmp_m = nn.Linear(2, 4)
            sd = {
                "proj.weight": tmp_m.weight.detach().clone(),
                "proj.bias": tmp_m.bias.detach().clone(),
                "backbone.fourier_enc.Fourier frequencies": torch.zeros(4),
            }
            torch.save(sd, sd_p)
            m, _ = npcv.load_dreams_model(py_p, sd_p, device="cpu")
            self.assertIsNotNone(m)

            # Still reject real weight mismatch
            bad_sd = dict(sd)
            bad_sd["extra_layer.weight"] = torch.zeros(4, 4)
            bad_p = tdir / "bad_sd.pt"
            torch.save(bad_sd, bad_p)
            with self.assertRaises(RuntimeError):
                npcv.load_dreams_model(py_p, bad_p, device="cpu")


if __name__ == "__main__":
    unittest.main()
