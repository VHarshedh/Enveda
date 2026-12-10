"""CPU unit & notebook-contract tests for parallel/src/private_safe_v1.py and casmi26_private_safe_v1.ipynb."""
from __future__ import annotations

import ast
import json
import sys
from collections import Counter
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
BUILDER_DIR = Path(__file__).resolve().parents[1] / "builders"
ROOT_DIR = Path(__file__).resolve().parents[2]

for _p in (str(SRC_DIR), str(BUILDER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import private_safe_v1 as psv1  # noqa: E402
from build_private_safe_v1 import DONOR_NB, GUARDED_NB, OUT_NB, decode_cell_source  # noqa: E402


def _make_chem_smile(idx: int) -> str:
    """Return distinct valid organic SMILES with unique formulas/connectivities."""
    chains = [
        "CCO", "CCCO", "CCCCO", "CC(=O)O", "CC(=O)N", "c1ccccc1", "c1ccncc1",
        "c1ccc(O)cc1", "c1ccc(N)cc1", "CC(C)O", "CCN(C)C", "c1cnc2ccccc2c1",
        "CC1=CC(=O)CC(=O)C1", "O=C(O)c1ccccc1", "COc1ccccc1", "Fc1ccccc1",
        "Clc1ccccc1", "CC(C)(C)O", "c1ccc2[nH]ccc2c1", "O=Cc1ccccc1",
        "CS(=O)(=O)C", "OP(=O)(O)O", "CC(N)C(=O)O", "c1ccoc1", "c1ccsc1",
        "CC(=O)Oc1ccccc1", "NC(=O)c1ccccc1", "COc1ccc(O)cc1", "c1ccc(CO)cc1",
        "O=C1CCCCC1",
    ]
    if idx < len(chains):
        return chains[idx]
    return f"C{'C' * (idx - len(chains) + 6)}O"


def test_canon_k14_and_enriched_priors(tmp_path: Path) -> None:
    """Tautomer pairs map identically even when pool_popularity indexes only one tautomer."""
    smi_enol = "Oc1ccccn1"      # 2-hydroxypyridine
    smi_keto = "O=c1cccc[nH]1"  # 2-pyridone
    k_enol = psv1.canon_k14(smi_enol)
    k_keto = psv1.canon_k14(smi_keto)
    assert k_enol is not None and k_enol == k_keto

    r_keto = psv1.raw_k14(smi_keto)
    r_enol = psv1.raw_k14(smi_enol)
    assert r_keto is not None and r_enol is not None

    inp = tmp_path / "input"
    inp.mkdir()
    pd.DataFrame([
        {
            "inchikey14": r_keto,
            "pop": 8.0,
            "src_spectral_library": 1.0,
            "np_coconut": 1,
            "np_lotus": 1,
            "np_npatlas": 0,
            "log1p_mesh": 4.0,
            "log1p_pubmed": 3.0,
            "src_natural_product": 1,
            "src_metabolite_pathway": 1,
            "src_chemical_vendor": 0,
        },
        {
            "inchikey14": "OTHERKEYAAAAAA",
            "pop": 1.0,
            "src_spectral_library": 0.0,
            "np_coconut": 0,
            "np_lotus": 0,
            "np_npatlas": 0,
            "log1p_mesh": 0.0,
            "log1p_pubmed": 0.0,
            "src_natural_product": 0,
            "src_metabolite_pathway": 0,
            "src_chemical_vendor": 1,
        },
    ]).to_csv(inp / "pool_popularity.csv", index=False)

    # Alias raw tautomer r_keto <-> canonical tautomer k_enol via natural_products.parquet
    pd.DataFrame([
        {"ik14": r_keto, "scorer_key": k_enol, "smiles": smi_enol, "mono_mass": 95.037114},
    ]).to_parquet(inp / "natural_products.parquet", index=False)
    pd.DataFrame([{"inchikey14": "LOTUSONLYAAAAA"}]).to_parquet(inp / "candidates_lotus.parquet", index=False)

    priors = psv1.load_enriched_priors(inp)
    assert priors["np"].get("LOTUSONLYAAAAA") == 1
    sc_enol = psv1.score_enriched_prior(priors, smi_enol, lib_hit=True, pop_w=0.10, spec_w=0.05, np_w=0.02, mesh_w=0.10, pathway_w=0.08)
    sc_keto = psv1.score_enriched_prior(priors, smi_keto, lib_hit=True, pop_w=0.10, spec_w=0.05, np_w=0.02, mesh_w=0.10, pathway_w=0.08)
    expected = 0.10 * (8.0 / 20.0) + 0.05 * 1.0 + 0.02 * 1.0 + 0.10 * (4.0 / 5.0) + 0.08 * 1.0
    assert abs(sc_enol - expected) < 1e-9
    assert abs(sc_keto - expected) < 1e-9


def test_pool_units_exclusion_and_sugar_loss(tmp_path: Path) -> None:
    """pool_units excludes source_row/valid_structure & scores sugar neutral losses safely."""
    inp = tmp_path / "sugar_and_acyl_units"
    inp.mkdir()
    smi_gly = "OC[C@H]1O[C@@H](Oc2ccccc2)[C@H](O)[C@@H](O)[C@@H]1O"
    smi_non = "c1ccccc1O"
    k_gly = psv1.canon_k14(smi_gly)
    k_non = psv1.canon_k14(smi_non)
    assert k_gly and k_non and k_gly != k_non

    pd.DataFrame([
        {"source_row": 1, "valid_structure": 1, "key": k_gly, "hexose": 1, "uronic_acid": 0, "galloyl": 1},
        {"source_row": 2, "valid_structure": 1, "key": k_non, "hexose": 0, "uronic_acid": 0, "galloyl": 0},
    ]).to_parquet(inp / "pool_units.parquet", index=False)

    units_idx = psv1.preindex_pool_units(tmp_path)
    assert units_idx is not None
    assert "source_row" not in units_idx["unit_cols"]
    assert "valid_structure" not in units_idx["unit_cols"]
    assert set(units_idx["unit_cols"]) == {"hexose", "uronic_acid", "galloyl"}

    # Include 2 valid glycoside-loss spectra + 1 float NaN peak row (must not crash!)
    spec_rows = [
        {"precursor_mz": 300.0, "ms2_mzs": [137.9472, 200.0], "ms2_normalized_intensities": [0.8, 0.2]},
        {"precursor_mz": 300.0, "ms2_mzs": [137.9460, 147.9890], "ms2_normalized_intensities": [1.0, 0.5]},
        {"precursor_mz": 300.0, "ms2_mzs": float("nan"), "ms2_normalized_intensities": float("nan")},
    ]
    nl_counts, n_valid = psv1.detect_neutral_losses(spec_rows)
    assert n_valid == 2
    assert nl_counts["hexose"] == 2
    assert nl_counts["galloyl"] == 1

    sc_gly = psv1.score_pool_units(units_idx, nl_counts, smi_gly, match_w=0.06, sugar_miss_pen=0.02, max_bonus=0.10)
    sc_non = psv1.score_pool_units(units_idx, nl_counts, smi_non, match_w=0.06, sugar_miss_pen=0.02, max_bonus=0.10)
    # 2 matching units * 0.06 = 0.12, capped at max_bonus=0.10
    assert abs(sc_gly - 0.10) < 1e-9
    assert abs(sc_non - (-0.02)) < 1e-9  # >= 2 hexose losses -> mild non-glycoside penalty


def test_pool_units_default_weights_and_cap(tmp_path: Path) -> None:
    """score_pool_units & score_enriched_prior enforce updated default weights and max_bonus=0.10 cap."""
    inp = tmp_path / "sugar_and_acyl_units"
    inp.mkdir()
    smi_multi = "OC[C@H]1O[C@@H](Oc2ccccc2)[C@H](O)[C@@H](O)[C@@H]1O"
    k_multi = psv1.canon_k14(smi_multi)
    assert k_multi
    pd.DataFrame([
        {"source_row": 1, "valid_structure": 1, "key": k_multi, "hexose": 1, "uronic_acid": 1, "galloyl": 1},
    ]).to_parquet(inp / "pool_units.parquet", index=False)
    units_idx = psv1.preindex_pool_units(tmp_path)
    losses = {"hexose": 1, "uronic_acid": 1, "galloyl": 1}  # 3 * 0.06 = 0.18 -> capped to 0.10
    sc = psv1.score_pool_units(units_idx, losses, smi_multi)
    assert abs(sc - 0.10) < 1e-9

    priors = {"pop": {k_multi: 20.0}, "spec": {k_multi: 1.0}, "np": {k_multi: 1}, "mesh": {k_multi: 5.0}, "pathway": {k_multi: 1.0}, "alias": {}}
    sp = psv1.score_enriched_prior(priors, smi_multi, lib_hit=True)
    # 0.08 + 0.08 + 0.08 + 0.05 + 0.04 = 0.33
    assert abs(sp - 0.33) < 1e-9


def test_superpool_outsider_dedup_thin_vs_prerank_and_cap(tmp_path: Path) -> None:
    """SuperPool expands full window on thin (<30) queries and v80-preranks non-thin queries to prerank_k before FPNet5."""
    inp = tmp_path / "assets"
    inp.mkdir()

    # Build coconut_index + natural_products around mass 200.0
    m_target = 200.0
    base_smi = "Oc1ccccn1"       # tautomer enol in baseline -> canon_k14(base_smi)
    dup_taut_smi = "O=c1cccc[nH]1"  # same canon_k14 as base_smi, must be deduped!

    coco_rows = [{"inchikey14": psv1.raw_k14(dup_taut_smi), "smiles_coconut": dup_taut_smi, "mono_mass": m_target}]
    novel_smis = []
    for i in range(10):
        s = _make_chem_smile(i)
        novel_smis.append(s)
        coco_rows.append({"inchikey14": psv1.canon_k14(s), "smiles_coconut": s, "mono_mass": m_target + 0.0001 * i})
    pd.DataFrame(coco_rows).to_parquet(inp / "coconut_index.parquet", index=False)

    extra_s = _make_chem_smile(12)
    pd.DataFrame([{"ik14": psv1.canon_k14(extra_s), "scorer_key": psv1.canon_k14(extra_s), "smiles": extra_s, "mono_mass": m_target}]).to_parquet(
        inp / "natural_products.parquet", index=False
    )

    # dreams_np numpy arrays
    ds_smi = _make_chem_smile(13)
    np.save(inp / "dreams_np_mass.npy", np.array([m_target], dtype=np.float64))
    np.save(inp / "dreams_np_smiles.npy", np.array([ds_smi], dtype=object))

    ev_df = pd.DataFrame([
        {"molecule_id": "m_thin", "smiles": base_smi, "metric_key": psv1.canon_k14(base_smi), "baseline_rank": 1, "processed": True},
        {"molecule_id": "m_rich", "smiles": base_smi, "metric_key": psv1.canon_k14(base_smi), "baseline_rank": 1, "processed": True},
    ])
    q_df = pd.DataFrame([
        {"molecule_id": "m_thin", "nm": m_target, "precursor_mz": m_target + 1.007276, "adduct": "[M+H]+", "ionization_mode": "positive"},
        {"molecule_id": "m_rich", "nm": m_target, "precursor_mz": m_target + 1.007276, "adduct": "[M+H]+", "ionization_mode": "positive"},
    ])

    v80_calls, fp5_inputs = [], {}

    def _mock_v80(mid: str, smis: list[str]) -> np.ndarray:
        v80_calls.append((mid, len(smis)))
        return np.array([10.0 if s == novel_smis[-1] else float(len(smis) - i) * 0.1 for i, s in enumerate(smis)], dtype=np.float64)

    def _mock_fp5(mid: str, smis: list[str]) -> np.ndarray:
        fp5_inputs[mid] = list(smis)
        return np.array([float(len(smis) - i) for i in range(len(smis))], dtype=np.float64)

    out_df, diag = psv1.collect_superpool_outsiders(
        ev_df, q_df, inp,
        scorer_v80_fn=_mock_v80,
        scorer_fpnet5_fn=_mock_fp5,
        topk=3,
        prerank_k=4,
        thin_pool_threshold=30,
        v2_pool_counts={"m_thin": 5, "m_rich": 120},
    )
    assert diag["thin_full_molecules"] == 1
    assert diag["v80_preranked_molecules"] == 1
    # Full novel count = 12 (10 coconut + 1 np + 1 dreams); dup tautomer was filtered out!
    assert dup_taut_smi not in set(out_df["smiles"])
    assert len(fp5_inputs["m_thin"]) == 12  # thin bypasses prerank_k=4 cap
    assert len(fp5_inputs["m_rich"]) == 4   # rich molecule pre-ranked to top-4 before 10k-bit FPNet5
    assert novel_smis[-1] in fp5_inputs["m_rich"]  # v80 winner made top-4 shortlist
    assert (out_df.groupby("molecule_id").size() <= 3).all()
    assert list(out_df.columns) == ["molecule_id", "smiles", "metric_key", "source", "source_rank", "baseline_rank", "processed"]


def test_fpnet5_subprocess_isolation_and_scoring(tmp_path: Path) -> None:
    """run_fpnet5_subprocess executes isolated with sys.path=/kaggle/working semantics and blends 0.35*v80 + 0.65*fpnet5."""
    assert "sys.path.insert(0, '/kaggle/working')" in psv1.FPNET5_SUBPROCESS_SCRIPT or "'/kaggle/working'" in psv1.FPNET5_SUBPROCESS_SCRIPT

    work = tmp_path / "work"
    work.mkdir()
    # Write private_safe_v1 into work_dir so subprocess imports it via work_dir on sys.path
    (work / "private_safe_v1.py").write_text((SRC_DIR / "private_safe_v1.py").read_text(encoding="utf-8"), encoding="utf-8")

    # Build fake casmi package + 5-fold checkpoints + kit_staged decoy
    inp = tmp_path / "kaggle_input"
    fp_dir = inp / "casmi26-fold-safe-fpnet"
    kit_decoy = inp / "kit_staged" / "casmi26-fold-safe-fpnet"
    pool_dir = inp / "casmi26-v2-pool"
    code_dir = inp / "casmi26-v3-models" / "code"
    for d in (fp_dir, kit_decoy, pool_dir, code_dir / "casmi"):
        d.mkdir(parents=True)
    for k in range(5):
        (fp_dir / f"fpnet_fold{k}.pt").write_bytes(b"pt")
    (kit_decoy / "fpnet_fold0.pt").write_bytes(b"decoy")
    np.save(pool_dir / "fp_bits.npy", np.array([0, 1, 2, 3], dtype=np.int32))

    (code_dir / "casmi" / "__init__.py").write_text("", encoding="utf-8")
    (code_dir / "casmi" / "chem.py").write_text(
        "import numpy as np\n"
        "def adduct_index(a): return 0\n"
        "def raw_fingerprint(s):\n"
        "    if s == 'CCO': return np.array([1, 0, 0, 0], dtype=np.float32)\n"
        "    if s == 'c1ccccc1': return np.array([0, 1, 0, 0], dtype=np.float32)\n"
        "    return np.array([0, 0, 1, 0], dtype=np.float32)\n",
        encoding="utf-8",
    )
    (code_dir / "casmi" / "spectra.py").write_text(
        "def merge_spectra(pairs): return pairs[0]\n",
        encoding="utf-8",
    )
    (code_dir / "casmi" / "fpnet.py").write_text(
        "import numpy as np\n"
        "def prep_peaks(mz, it, prec): return mz, it\n"
        "class ModelBank:\n"
        "    def __init__(self, paths, device='cpu'):\n"
        "        assert len(paths) == 5\n"
        "        assert all('kit_staged' not in p for p in paths)\n"
        "        self.nbits = 4\n"
        "    def logits_el(self, items):\n"
        "        return np.tile(np.array([[10.0, 1.0, 0.0, 0.0]], dtype=np.float32), (len(items), 1)), None\n",
        encoding="utf-8",
    )

    info = psv1.discover_fpnet_5fold(inp)
    assert len(info["fold_paths"]) == 5
    assert all("kit_staged" not in p for p in info["fold_paths"])

    ev_p = work / "ev.parquet"
    q_p = work / "q.parquet"
    out_p = work / "out.parquet"
    pd.DataFrame([
        {"molecule_id": "m1", "smiles": "c1ccccc1", "baseline_rank": 1, "processed": True, "neural_score": 5.0},
        {"molecule_id": "m1", "smiles": "CCO", "baseline_rank": 2, "processed": True, "neural_score": 1.0},
    ]).to_parquet(ev_p, index=False)
    pd.DataFrame([
        {"molecule_id": "m1", "ms2_mzs": [50.0, 100.0], "ms2_normalized_intensities": [1.0, 0.5],
         "precursor_mz": 79.0, "adduct": "[M+H]+", "ionization_mode": "positive", "collision_energy_ev": 20.0},
    ]).to_parquet(q_p, index=False)

    rep = psv1.run_fpnet5_subprocess(work, inp, ev_p, q_p, out_p, weight_v80=0.35, weight_fpnet5=0.65, device="cpu")
    assert rep["status"] == "ok" and rep["n_folds"] == 5 and rep["molecules_scored"] == 1
    res = pd.read_parquet(out_p)
    assert {"v80_score", "fpnet5_score", "v80_fp_blend", "neural_score"}.issubset(res.columns)
    # CCO gets FPNet5=10.0 (+1 z) vs c1ccccc1=1.0 (-1 z); v80 is opposite (+1 vs -1). 0.65 > 0.35 so CCO wins!
    sc_ben = float(res.loc[res["smiles"] == "c1ccccc1", "neural_score"].iloc[0])
    sc_cco = float(res.loc[res["smiles"] == "CCO", "neural_score"].iloc[0])
    assert sc_cco > sc_ben
    assert np.isclose(sc_cco - sc_ben, 2.0 * (0.65 - 0.35), atol=1e-4)


def test_extlib_source_b_adduct_and_mono_mass() -> None:
    """ExtLib Source A resolves mono_mass fallback & Source B preserves non-[M+H]+ MassBank adducts."""
    assert psv1.resolve_mass_column(["inchikey14", "mono_mass", "formula"]) == "mono_mass"
    assert psv1.resolve_mass_column(["exact_mass", "mono_mass"]) == "exact_mass"
    assert psv1.resolve_mass_column(["id"]) is None

    # Non-[M+H]+ adduct with valid precursor_mz
    r_na = psv1.parse_extlib_source_b_row({
        "ion_mode": "positive", "adduct": "[M+Na]+", "exact_mass": 300.1,
        "precursor_mz": 323.0892, "smiles": "CCO", "mzs": [100.0, 150.0, 200.0], "intensities": [1.0, 0.4, 0.2],
    })
    assert r_na is not None
    assert r_na[3] == "[M+Na]+" and abs(r_na[1] - 323.0892) < 1e-6

    # Negative mode [M+CH2O2-H]- missing precursor_mz -> shifts by ADDUCT_DELTA[adduct], NOT -1.007276
    r_fmt = psv1.parse_extlib_source_b_row({
        "ion_mode": "negative", "adduct": "[M+CH2O2-H]-", "mono_mass": 400.0,
        "precursor_mz": np.nan, "smiles": "CCO", "mzs": [100.0, 150.0, 200.0], "intensities": [1.0, 0.4, 0.2],
    })
    assert r_fmt is not None
    assert r_fmt[3] == "[M+CH2O2-H]-" and abs(r_fmt[1] - (400.0 + psv1.ADDUCT_DELTA["[M+CH2O2-H]-"])) < 1e-6


def test_strat_preserve_ranks_2_25() -> None:
    """Split STRAT keeps pre_overlay[0] at Rank 1 while preserving AN2+6P rank 2-25 ordering & tautomer dedup."""
    pre = ["CCO", "CCCO", "CCCCO", "c1ccccc1"]
    cur = ["CCCCO", "c1ccccc1", "Oc1ccccn1", "O=c1cccc[nH]1", "CCO"]
    out = psv1.strat_preserve_ranks_2_25(pre, cur, max_len=25)
    assert out[0] == "CCO"
    # Oc1ccccn1 & O=c1cccc[nH]1 are tautomers -> deduplicated to first appearance in cur!
    assert out == ["CCO", "CCCCO", "c1ccccc1", "Oc1ccccn1", "CCCO"]


def test_calibrated_rank1_swap_arms_and_uncapped() -> None:
    """Uncapped Rank-1 swap promotes >15 unanimous challengers confirming v80+FPNet5 margin across arm a and arm b."""
    lists = {}
    lib_max = {}
    state = {
        "_v10_out": {}, "_v9_out": {}, "_cp_out": {}, "_v11_out": {},
        "_ice_out": {}, "_gl_out": {}, "_v80_fp_out": {},
    }
    # Create 18 arm='a' molecules + 4 arm='b' molecules + 1 lib-guarded molecule + 1 false-positive unconfirmed molecule
    # Pair distinct same-formula tautomer-distinct isomers: O=C(C)C vs CC(=O)C no -> propanal vs acetone vs methyloxirane!
    lead_s, chal_s, third_s = "CC(=O)C", "CCC=O", "CC1CO1"  # all C3H6O, distinct connectivities!
    assert psv1.mol_formula(lead_s) == psv1.mol_formula(chal_s) == psv1.mol_formula(third_s) == "C3H6O"
    assert psv1.canon_k14(lead_s) != psv1.canon_k14(chal_s)

    for i in range(18):
        m = f"a_{i}"
        lists[m] = [lead_s, third_s, chal_s]
        lib_max[m] = 0.50
        for nk in ("_v10_out", "_v9_out", "_cp_out", "_v11_out"):
            state[nk][m] = {lead_s: 0.0, third_s: -1.0, chal_s: 5.0}
        state["_v80_fp_out"][m] = {lead_s: 0.0, third_s: -1.0, chal_s: 4.0}

    for i in range(4):
        m = f"b_{i}"
        lists[m] = [lead_s, third_s, chal_s]
        lib_max[m] = 0.50
        state["_ice_out"][m] = {lead_s: -0.5, third_s: -1.0, chal_s: 3.0}
        state["_gl_out"][m] = {lead_s: -0.5, third_s: -1.0, chal_s: 3.0}
        for nk in ("_v10_out", "_v9_out", "_cp_out", "_v11_out"):
            state[nk][m] = {lead_s: 0.0, third_s: -1.0, chal_s: 4.0}
        state["_v80_fp_out"][m] = {lead_s: 0.0, third_s: -1.0, chal_s: 4.0}

    # Guarded molecule (library_max >= 0.825)
    lists["lib_ok"] = [lead_s, chal_s]
    lib_max["lib_ok"] = 0.91
    for nk in ("_v10_out", "_v9_out", "_cp_out", "_v11_out", "_v80_fp_out"):
        state[nk]["lib_ok"] = {lead_s: 0.0, chal_s: 5.0}

    # Unconfirmed molecule (v80_fp disagrees on challenger)
    lists["unconf"] = [lead_s, chal_s]
    lib_max["unconf"] = 0.40
    for nk in ("_v10_out", "_v9_out", "_cp_out", "_v11_out"):
        state[nk]["unconf"] = {lead_s: 0.0, chal_s: 5.0}
    state["_v80_fp_out"]["unconf"] = {lead_s: 2.0, chal_s: 0.0}

    # Default arm=('a',), uncapped -> ALL 18 arm='a' swap (> cap=15), b untouched!
    out_a, aud_a = psv1.calibrated_rank1_swap(lists, state, lib_max, arms=("a",), cap=None)
    assert aud_a["swapped"] == 18
    for i in range(18):
        assert out_a[f"a_{i}"][:2] == [chal_s, lead_s]
        assert Counter(out_a[f"a_{i}"]) == Counter(lists[f"a_{i}"])
    assert out_a["b_0"] == lists["b_0"]
    assert out_a["lib_ok"] == lists["lib_ok"]
    assert out_a["unconf"] == lists["unconf"]

    # Ablation arms=('a', 'b'), uncapped -> 18 + 4 = 22 swapped!
    out_ab, aud_ab = psv1.calibrated_rank1_swap(lists, state, lib_max, arms=("a", "b"), cap=None)
    assert aud_ab["swapped"] == 22
    for i in range(4):
        assert out_ab[f"b_{i}"][:2] == [chal_s, lead_s]

    # Duplicate challenger SMILES preserves Counter multiset cleanly (single-index removal)
    dup_lists = {"dup_m": [lead_s, chal_s, third_s, chal_s]}
    dup_out, dup_aud = psv1.calibrated_rank1_swap(
        dup_lists,
        {k: {"dup_m": v.get("a_0", {})} for k, v in state.items()},
        {"dup_m": 0.4},
        arms=("a",),
        cap=None,
    )
    assert dup_aud["swapped"] == 1
    assert dup_out["dup_m"][:2] == [chal_s, lead_s]
    assert Counter(dup_out["dup_m"]) == Counter(dup_lists["dup_m"])


def test_build_joint_v80_fp_scores_prevents_inflation_and_handles_partial_nan() -> None:
    """Joint z-scoring keeps lower-raw outsiders below base leaders and handles NaN fpnet5_score safely."""
    base_df = pd.DataFrame([
        {"molecule_id": "m1", "smiles": "BASE_TOP", "v80_score": 10.0, "fpnet5_score": 10.0},
        {"molecule_id": "m1", "smiles": "BASE_MID", "v80_score": 8.0, "fpnet5_score": 8.0},
        {"molecule_id": "m2", "smiles": "B2_HI", "v80_score": 10.0, "fpnet5_score": 10.0},
        {"molecule_id": "m2", "smiles": "B2_LO", "v80_score": 6.0, "fpnet5_score": 2.0},
    ])
    outsider_df = pd.DataFrame([
        {"molecule_id": "m1", "smiles": "OUT_WEAK_HI", "v80_score": 2.0, "fpnet5_score": 2.0},
        {"molecule_id": "m1", "smiles": "OUT_WEAK_LO", "v80_score": 1.0, "fpnet5_score": 1.0},
        {"molecule_id": "m2", "smiles": "OUT_NAN_FP5", "v80_score": 1.0, "fpnet5_score": float("nan")},
    ])
    joint = psv1.build_joint_v80_fp_scores(base_df, outsider_df, weight_v80=0.35, weight_fpnet5=0.65)
    # m1: weak outsiders MUST score strictly below BASE_MID (no independent z-score inflation!)
    assert joint["m1"]["BASE_TOP"] > joint["m1"]["BASE_MID"] > joint["m1"]["OUT_WEAK_HI"] > joint["m1"]["OUT_WEAK_LO"]
    # m2: outsider with NaN fpnet5 falls back to z_v80 alone (~-1.16) instead of getting z_fp5=0.0 above B2_LO!
    assert joint["m2"]["OUT_NAN_FP5"] < joint["m2"]["B2_LO"]


def test_packed_fp_cache_bit_exact_and_nbytes() -> None:
    """Bitpacked fp_cache stores (10226 + 7)//8 uint8 bytes and yields bit-exact dot products."""
    nbits = 10226
    rng = np.random.default_rng(19)
    bits = np.arange(nbits, dtype=np.int64)
    vecs = {f"S_{i}": (rng.random(nbits) > 0.85).astype(np.float32) for i in range(5)}
    z_vec = rng.normal(size=(nbits,)).astype(np.float32)

    cache = psv1.BoundedLRUCache(100)
    psv1._parallel_raw_fps(list(vecs.keys()), cache, lambda s: vecs[s], bits, max_workers=2)
    packed0 = cache.get("S_0")
    assert isinstance(packed0, np.ndarray)
    assert packed0.dtype == np.uint8
    assert packed0.nbytes == (nbits + 7) // 8

    # Also mix in a pre-populated float32 entry to verify backward compatibility
    cache.set("S_RAW", vecs["S_4"])
    pos, F = psv1.unpack_fp_batch(["S_0", "S_1", "S_2", "S_RAW"], cache, nbits)
    assert pos == [0, 1, 2, 3]
    assert F is not None and F.shape == (4, nbits)
    expected = np.array([float(vecs[s] @ z_vec) for s in ["S_0", "S_1", "S_2", "S_4"]], dtype=np.float32)
    np.testing.assert_allclose(F @ z_vec, expected, rtol=1e-5, atol=1e-4)


def test_generated_notebook_valid_contracts_and_immutable_donors() -> None:
    """Built casmi26_private_safe_v1.ipynb validates cleanly, preserves donors, and embeds private_safe_v1 contracts."""
    assert OUT_NB.is_file(), f"Missing built notebook {OUT_NB}"
    nb = nbformat.read(str(OUT_NB), as_version=4)
    nbformat.validate(nb)

    all_decoded = []
    has_writefile = False
    for idx, cell in enumerate(nb.cells):
        if cell["cell_type"] != "code":
            continue
        src = cell["source"]
        if src.startswith("%%writefile "):
            has_writefile = True
            assert "/kaggle/working/private_safe_v1.py" in src.splitlines()[0]
            ast.parse(src.split("\n", 1)[1], filename=f"cell_{idx}_wf")
            all_decoded.append(src)
        else:
            ast.parse(src, filename=f"cell_{idx}")
            kind, decoded, _ = decode_cell_source(src)
            if kind != "plain":
                ast.parse(decoded, filename=f"cell_{idx}_{kind}")
            all_decoded.append(decoded)

    assert has_writefile
    joined = "\n".join(all_decoded)

    # Explicitly assert every compressed cell's SHA-256 digest matches its decompressed payload
    lzma_count = 0
    for idx, cell in enumerate(nb.cells):
        if cell["cell_type"] != "code":
            continue
        src = cell["source"]
        if "_v66ag_body = _v66ag_lz.decompress" in src:
            kind, decoded, _ = decode_cell_source(src)
            assert kind == "lzma_b85"
            lzma_count += 1
            ast.parse(decoded, filename=f"cell_{idx}_sha_verified")
    assert lzma_count >= 10

    # Verify Cell 4 notes lazy RDKit binding and Cell 24 has pool_meta.parquet guard
    assert "binds lazily after bootstrap.py" in joined
    assert "pool_meta.parquet').is_file()" in joined

    # CV-aligned defaults & mandatory revisions
    for token in (
        "V1_WEIGHT = 0.0",
        "W_V80 = 0.35",
        "W_FPNET5 = 0.65",
        "ENABLE_NPF = False",
        "NPF_LAM = 0.0",
        "E160_W_SPEC_FC = 0.35",
        "STRAT_PRESERVE_RANKS_2_25 = True",
        "POP_W, SPEC_W, NP_W = 0.08, 0.08, 0.08",
        "MESH_W = 0.05",
        "PATHWAY_W = 0.04",
        "RULES_W = 0.06",
        "SUGAR_MISS_PEN = 0.02",
        "RULES_MAX_BONUS = 0.10",
        "C2_ARMS = ('a',)",
        "C2_CAP = None",
        "build_joint_v80_fp_scores",
        "run_fpnet5_subprocess",
        "run_superpool_outsiders_subprocess",
        "load_enriched_priors",
        "score_pool_units",
        "resolve_mass_column",
        "parse_extlib_source_b_row",
        "strat_preserve_ranks_2_25",
        "calibrated_rank1_swap",
        "'_v80_fp_out'",
        "sys.path.insert(0, '/kaggle/working')",
    ):
        assert token in joined, f"Missing expected contract token: {token}"

    # Verify donors still exist and parse cleanly
    for donor in (DONOR_NB, GUARDED_NB):
        assert donor.is_file()
        nbformat.validate(nbformat.read(str(donor), as_version=4))


def test_lazy_ensure_rdkit_binds_after_import() -> None:
    """Fix #1: HAS_RDKIT=False at import time still binds RDKit lazily once available."""
    import types

    orig_state = (
        psv1.HAS_RDKIT,
        psv1.Chem,
        psv1.Descriptors,
        psv1.rdMolDescriptors,
        psv1.rdMolStandardize,
        psv1._TAUT_ENUM,
        psv1._RAW_K14_CACHE,
        psv1._CANON_K14_CACHE,
        psv1._FORMULA_CACHE,
    )
    saved_mods = {k: v for k, v in sys.modules.items() if k == "rdkit" or k.startswith("rdkit.")}

    try:
        psv1.HAS_RDKIT = False
        psv1.Chem = None
        psv1.Descriptors = None
        psv1.rdMolDescriptors = None
        psv1.rdMolStandardize = None
        psv1._TAUT_ENUM = None
        psv1._RAW_K14_CACHE = None
        psv1._CANON_K14_CACHE = None
        psv1._FORMULA_CACHE = None

        fake_rdkit = types.ModuleType("rdkit")
        fake_chem = types.ModuleType("rdkit.Chem")
        fake_logger = types.ModuleType("rdkit.RDLogger")
        fake_desc = types.ModuleType("rdkit.Chem.Descriptors")
        fake_rdmd = types.ModuleType("rdkit.Chem.rdMolDescriptors")
        fake_ms = types.ModuleType("rdkit.Chem.MolStandardize")
        fake_rms = types.ModuleType("rdkit.Chem.MolStandardize.rdMolStandardize")

        fake_logger.DisableLog = lambda *_args, **_kwargs: None
        fake_chem.MolFromSmiles = lambda s: object() if s == "MOCK_MOL" else None
        fake_chem.MolToInchiKey = lambda _m: "MOCKINCHIKEY14-UHFFFAOYSA-N"
        fake_chem.RemoveStereochemistry = lambda _m: None
        fake_chem.Descriptors = fake_desc
        fake_chem.rdMolDescriptors = fake_rdmd
        fake_rdmd.CalcMolFormula = lambda _m: "C6H12O6"

        class _FakeTE:
            def SetMaxTautomers(self, _n: int) -> None:
                pass

            def SetMaxTransforms(self, _n: int) -> None:
                pass

            def Canonicalize(self, m: object) -> object:
                return m

        fake_rms.TautomerEnumerator = _FakeTE
        fake_ms.rdMolStandardize = fake_rms
        fake_chem.MolStandardize = fake_ms
        fake_rdkit.Chem = fake_chem
        fake_rdkit.RDLogger = fake_logger

        sys.modules.update({
            "rdkit": fake_rdkit,
            "rdkit.RDLogger": fake_logger,
            "rdkit.Chem": fake_chem,
            "rdkit.Chem.Descriptors": fake_desc,
            "rdkit.Chem.rdMolDescriptors": fake_rdmd,
            "rdkit.Chem.MolStandardize": fake_ms,
            "rdkit.Chem.MolStandardize.rdMolStandardize": fake_rms,
        })

        assert psv1.canon_k14("MOCK_MOL") == "MOCKINCHIKEY14"
        assert psv1.raw_k14("MOCK_MOL") == "MOCKINCHIKEY14"
        assert psv1.mol_formula("MOCK_MOL") == "C6H12O6"
        assert psv1.HAS_RDKIT is True
    finally:
        for k in list(sys.modules.keys()):
            if k == "rdkit" or k.startswith("rdkit."):
                sys.modules.pop(k, None)
        sys.modules.update(saved_mods)
        (
            psv1.HAS_RDKIT,
            psv1.Chem,
            psv1.Descriptors,
            psv1.rdMolDescriptors,
            psv1.rdMolStandardize,
            psv1._TAUT_ENUM,
            psv1._RAW_K14_CACHE,
            psv1._CANON_K14_CACHE,
            psv1._FORMULA_CACHE,
        ) = orig_state


def test_superpool_nan_sentinel_preserves_within_list_z(tmp_path: Path) -> None:
    """Fix #2: np.nan unscored candidates do not distort within_list_z and always sort last."""
    inp = tmp_path / "assets"
    inp.mkdir()
    m_target = 250.0
    s_hi, s_mid, s_lo, s_bad = "CCO", "CCCO", "CCCCO", "c1ccccc1"
    pd.DataFrame([
        {"inchikey14": psv1.canon_k14(s_hi), "smiles_coconut": s_hi, "mono_mass": m_target},
        {"inchikey14": psv1.canon_k14(s_mid), "smiles_coconut": s_mid, "mono_mass": m_target + 0.0001},
        {"inchikey14": psv1.canon_k14(s_lo), "smiles_coconut": s_lo, "mono_mass": m_target + 0.0002},
        {"inchikey14": psv1.canon_k14(s_bad), "smiles_coconut": s_bad, "mono_mass": m_target + 0.0003},
    ]).to_parquet(inp / "coconut_index.parquet", index=False)

    ev_df = pd.DataFrame([
        {"molecule_id": "m_thin", "smiles": "CC(=O)O", "metric_key": psv1.canon_k14("CC(=O)O"), "baseline_rank": 1, "processed": True},
    ])
    q_df = pd.DataFrame([
        {"molecule_id": "m_thin", "nm": m_target, "precursor_mz": m_target + 1.007276, "adduct": "[M+H]+", "ionization_mode": "positive"},
    ])
    score_map = {s_hi: 10.0, s_mid: 5.0, s_lo: 1.0, s_bad: np.nan}

    out_df, _ = psv1.collect_superpool_outsiders(
        ev_df,
        q_df,
        inp,
        scorer_v80_fn=lambda _m, smis: np.array([score_map[s] for s in smis], dtype=np.float64),
        scorer_fpnet5_fn=lambda _m, smis: np.array([score_map[s] for s in smis], dtype=np.float64),
        topk=4,
        thin_pool_threshold=30,
        v2_pool_counts={"m_thin": 2},
    )
    ranked = out_df["smiles"].tolist()
    assert ranked == [s_hi, s_mid, s_lo, s_bad]


def test_preindex_pool_units_handles_string_and_float_metadata_cols(tmp_path: Path) -> None:
    """Fix #3: preindex_pool_units ignores string 'src' and float 'mono_mass' metadata columns cleanly."""
    u_dir = tmp_path / "sugar_and_acyl_units"
    u_dir.mkdir()
    pd.DataFrame([
        {
            "source_row": 0,
            "valid_structure": True,
            "key": "TESTKEY0000001",
            "src": "coconut",
            "mono_mass": 300.123,
            "exact_mass": 300.123,
            "hexose": 1,
            "galloyl": 0,
        },
        {
            "source_row": 1,
            "valid_structure": True,
            "key": "TESTKEY0000002",
            "src": "v2_pool",
            "mono_mass": 250.000,
            "exact_mass": 250.000,
            "hexose": 0,
            "galloyl": 1,
        },
    ]).to_parquet(u_dir / "pool_units.parquet", index=False)

    idx = psv1.preindex_pool_units(tmp_path)
    assert idx is not None
    assert idx["unit_cols"] == ["hexose", "galloyl"]
    assert "TESTKEY0000001" in idx["vectors"]
    assert "TESTKEY0000002" in idx["vectors"]


def test_uniq_fp_paths_falls_back_when_fp_bits_without_pool_meta(tmp_path: Path) -> None:
    """Fix #4: _uniq_fp_paths returns pool_meta.parquet directory even if shorter path holds fp_bits.npy."""
    nb = nbformat.read(str(OUT_NB), as_version=4)
    uniq_src = None
    for cell in nb.cells:
        if cell["cell_type"] != "code":
            continue
        _, dec, _ = decode_cell_source(cell["source"])
        if "def _uniq_fp_paths(" in dec:
            uniq_src = dec
            break
    assert uniq_src is not None

    # Extract _uniq_fp_paths without executing notebook-level side effects
    mod_ast = ast.parse(uniq_src)
    fn_node = next(n for n in mod_ast.body if isinstance(n, ast.FunctionDef) and n.name == "_uniq_fp_paths")
    fn_mod = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(fn_mod)
    ns: dict = {}
    exec(compile(fn_mod, "_uniq_fp_paths_test", "exec"), ns)
    _uniq_fp_paths = ns["_uniq_fp_paths"]

    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))

    # Shorter dir has fp_bits.npy + fpnet_fold0.pt WITHOUT pool_meta.parquet; longer dir has pool_meta.parquet
    fp_only_dir = tmp_path / "a_fp"
    pool_dir = tmp_path / "very_long_v2_pool_directory_name"
    code_dir = tmp_path / "casmi26-v3-models" / "code" / "casmi"
    for d in (fp_only_dir, pool_dir, code_dir):
        d.mkdir(parents=True)
    np.save(fp_only_dir / "fp_bits.npy", np.array([0, 1], dtype=np.int32))
    (fp_only_dir / "fpnet_fold0.pt").write_bytes(b"f0")
    pd.DataFrame([{"key": "K1", "mass": 200.0}]).to_parquet(pool_dir / "pool_meta.parquet", index=False)
    (code_dir / "fpnet.py").write_text("", encoding="utf-8")

    _, _, _, resolved_pool = _uniq_fp_paths(tmp_path)
    assert Path(resolved_pool) == pool_dir
