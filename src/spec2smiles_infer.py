"""Stage 08 inference runtime, embedded verbatim into the generated notebook."""
import contextlib
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import psutil
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

ELEMENTS = ['C', 'H', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I']
EXTRA = ['Na', 'K', 'Si', 'B', 'Se']
PT = Chem.GetPeriodicTable()
MASS = {e: PT.GetMostCommonIsotopeMass(e) for e in ELEMENTS + EXTRA}
NOMINAL = {e: round(MASS[e]) for e in MASS}
ADDUCTS = {'[M+H]+': (1, 1.007276), '[M-H]-': (1, -1.007276),
    '[M+Na]+': (1, 22.989218), '[M+K]+': (1, 38.963158),
    '[M+NH4]+': (1, 18.033823), '[M+Cl]-': (1, 34.969402),
    '[M+2H]2+': (2, 2.014552), '[M-2H]2-': (2, -2.014552),
    '[M+H-H2O]+': (1, -17.003289), '[M-H2O+H]+': (1, -17.003289),
    '[M-H2O-H]-': (1, -19.017841), '[M+FA-H]-': (1, 44.998201),
    '[M+CH2O2-H]-': (1, 44.998201), '[M+HAc-H]-': (1, 59.013851),
    '[M+2Na-H]+': (1, 44.971160), '[M]+': (1, -0.000549)}
RAW_COLS = [
    'molecule_id', 'smiles', 'ik14', 'log_prob', 'canon_log_prob', 'mean_log_prob',
    'count', 'beam_hit', 'beam_count', 'sample_count', 'best_beam_rank',
    'gen_prob_share', 'formula_score', 'ppm_err', 'mass_score', 'mass_relaxed',
    'elem_dist', 'heavy_atoms', 'n_rings',
    'nb_ll', 'cos_sim', 'tan_sim', 'maccs_cos', 'maccs_tan',
]


def find_file(pattern, hint='', required=True, roots=None):
    roots = roots or ['/kaggle/input', '/kaggle/working']
    if pattern == 'evalkit.py':
        path = Path('/kaggle/working/evalkit.py')
        if not path.is_file() and required:
            raise FileNotFoundError(f'Missing {path}; modules are not imported from input datasets')
        return path if path.is_file() else None
    hits = [p for root in roots for p in Path(root).rglob(pattern) if p.is_file()]
    hits.sort(key=lambda p: (bool(hint and hint in str(p)), p.stat().st_mtime,
                             str(p)), reverse=True)
    if not hits and required:
        raise FileNotFoundError(f'Missing {pattern}; searched {roots}')
    return hits[0] if hits else None


def load_evalkit(work):
    path = Path(work) / 'evalkit.py'
    if not path.is_file():
        raise FileNotFoundError(f'Provide the Stage 02 module at {path}')
    spec = importlib.util.spec_from_file_location('evalkit', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules['evalkit'] = module
    spec.loader.exec_module(module)
    assert Path(module.__file__).resolve() == path.resolve()
    return module


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)
    RDLogger.DisableLog('rdApp.*')


def check_ram(limit=10e9):
    used = psutil.Process().memory_info().rss
    if used >= limit:
        raise MemoryError(f'Process RAM {used / 1e9:.2f} GB >= {limit / 1e9} GB')
    return used


class SchemaAdapter:
    aliases = {'molecule_id': ['molecule_id', 'mol_id', 'id'],
        'smiles': ['smiles', 'SMILES', 'canonical_smiles'],
        'mz': ['mz', 'mzs', 'peak_mz'], 'inten': ['inten', 'intensity', 'intensities'],
        'precursor_mz': ['precursor_mz', 'precursor_mass', 'parent_mz'],
        'neutral_mass': ['neutral_mass', 'exact_mass'], 'adduct': ['adduct', 'adduct_type'],
        'ce': ['ce', 'collision_energy'], 'instrument': ['instrument', 'instrument_type'],
        'polarity': ['polarity', 'ion_mode'], 'formula': ['formula', 'molecular_formula']}

    def __init__(self, path, required):
        self.path = str(path)
        names = pq.ParquetFile(path).schema_arrow.names
        self.mapping = {key: next((v for v in opts if v in names), None)
                        for key, opts in self.aliases.items()}
        missing = [key for key in required if self.mapping.get(key) is None]
        if missing:
            raise ValueError(f'{path}: missing {missing}; available {names}')

    def batches(self, keys, batch_size=4096):
        mapping = {self.mapping[k]: k for k in keys if self.mapping.get(k)}
        for batch in pq.ParquetFile(self.path).iter_batches(
                batch_size=batch_size, columns=list(mapping), use_threads=False):
            frame = batch.to_pandas().rename(columns=mapping)
            if 'molecule_id' in frame:
                if frame.molecule_id.isna().any():
                    raise ValueError('Null molecule_id')
                frame['molecule_id'] = frame.molecule_id.astype(str)
            yield frame


def parse_formula(formula):
    parts = re.findall(r'([A-Z][a-z]?)(\d*)', str(formula))
    if ''.join(e + n for e, n in parts) != str(formula):
        return {}
    result = Counter()
    for e, n in parts:
        result[e] += int(n or 1)
    return dict(result)


def formula_text(counts):
    order = ['C', 'H'] + sorted(set(counts) - {'C', 'H'})
    return ''.join(e + (str(counts[e]) if counts[e] != 1 else '')
                   for e in order if counts.get(e, 0))


@lru_cache(maxsize=100000)
def smiles_formula(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ''
    mol = rdMolStandardize.Uncharger().uncharge(rdMolStandardize.FragmentParent(mol))
    return formula_text(parse_formula(rdMolDescriptors.CalcMolFormula(mol)))


def mass_hypotheses(group):
    masses, unknown = [], set()
    for row in group[['precursor_mz', 'adduct', 'polarity']].drop_duplicates().itertuples():
        adduct = str(row.adduct).strip()
        if adduct not in ADDUCTS:
            unknown.add(adduct)
            neg = str(row.polarity).lower() in ('negative', '-', '-1')
            choices = ['[M-H]-', '[M+Cl]-'] if neg else ['[M+H]+', '[M+Na]+', '[M+NH4]+']
        else:
            choices = [adduct]
        for name in choices:
            charge, shift = ADDUCTS[name]
            mass = float(row.precursor_mz) * charge - shift
            if math.isfinite(mass) and mass > 0:
                masses.append((mass, name))
    if not masses:
        raise ValueError('No finite positive precursor-derived neutral mass')
    return [(float(np.median([m for m, a in masses if a == name])), name)
            for name in sorted({a for _, a in masses})], sorted(unknown)


def build_formula_stats(train_adapter, split_map, db_path, cfg):
    prior, seen, counts = Counter(), set(), []
    for frame in train_adapter.batches(['molecule_id', 'smiles']):
        frame = frame.loc[frame.molecule_id.map(split_map).eq('train')]
        for row in frame.drop_duplicates('molecule_id').itertuples():
            if row.molecule_id in seen:
                continue
            seen.add(row.molecule_id)
            f = smiles_formula(str(row.smiles))
            d = parse_formula(f)
            if d and not (set(d) - set(MASS)):
                prior[f] += 1
                counts.append(d)
        check_ram(cfg['parent_ram_gb'] * 1e9)
    if not counts:
        raise ValueError('No train-only formulas usable for chemical bounds')
    allowed = ELEMENTS + [e for e in EXTRA if any(d.get(e, 0) for d in counts)]
    # Condition upper element/C ratios on molecules containing each element so rare
    # elements (<1% frequency, e.g. Br/I/B/Si/Se) are never banned with hi == 0.
    ratios = {}
    for e in allowed:
        if e == 'C':
            ratios[e] = [1.0, 1.0]
        elif e == 'H':
            h_ratios = [d.get('H', 0) / max(d.get('C', 0), 1) for d in counts]
            ratios[e] = np.percentile(h_ratios, [1, 99]).tolist()
        else:
            pos = [d[e] / max(d.get('C', 0), 1) for d in counts if d.get(e, 0) > 0]
            hi = float(np.percentile(pos, 99)) if pos else 0.0
            ratios[e] = [0.0, hi]
    bounds = {e: max(d.get(e, 0) for d in counts) for e in allowed}
    bounds.update(cfg.get('formula_max_counts', {}))
    if db_path:
        adapter = SchemaAdapter(db_path, [])
        key = 'formula' if adapter.mapping['formula'] else 'smiles'
        if not adapter.mapping[key]:
            raise ValueError('DB needs a formula or smiles column')
        for frame in adapter.batches([key]):
            values = frame[key].dropna().astype(str).value_counts()
            for value, freq in values.items():
                f = formula_text(parse_formula(value)) if key == 'formula' else smiles_formula(value)
                if f:
                    prior[f] += int(freq)
            check_ram(cfg['parent_ram_gb'] * 1e9)
    return dict(prior=dict(prior), allowed=allowed, ratios=ratios, bounds=bounds,
                prior_definition='one count per train molecule plus each optional DB row')


def sane_formula(d, stats):
    c = d.get('C', 0)
    if c < 1:
        return False
    h, n = d.get('H', 0), d.get('N', 0)
    hal = sum(d.get(e, 0) for e in ('F', 'Cl', 'Br', 'I', 'Na', 'K'))
    dbe2 = 2 + 2 * (c + d.get('Si', 0)) + n + d.get('P', 0) + d.get('B', 0) - h - hal
    if dbe2 < 0 or dbe2 % 2:
        return False
    nominal = sum(NOMINAL[e] * v for e, v in d.items())
    if nominal % 2 != n % 2:
        return False
    return all(lo - 1e-9 <= d.get(e, 0) / c <= hi + 1e-9
               for e, (lo, hi) in stats['ratios'].items())


def enumerate_formulas(mass, stats, ppm, max_formulas=2000, pred_c=None, max_nodes=30000):
    """Bounded heavy-element search ordered by closeness to pred_c (or descending C) for high-mass recall."""
    tolerance = mass * ppm / 1e6
    bounds, ratios = stats['bounds'], stats['ratios']
    elements = sorted((e for e in stats['allowed'] if e not in ('C', 'H')),
                      key=lambda e: MASS[e], reverse=True)
    max_c = min(bounds['C'], int((mass + tolerance) / 12))
    c_order = (sorted(range(1, max_c + 1), key=lambda c: (abs(c - pred_c), -c))
               if pred_c is not None else range(max_c, 0, -1))
    emitted = 0
    nodes = 0
    for c in c_order:
        d = {'C': c}
        ranges = {e: (max(0, math.ceil(ratios[e][0] * c - 1e-9)),
                      min(bounds[e], math.floor(ratios[e][1] * c + 1e-9)))
                  for e in elements + ['H']}
        if any(lo > hi for lo, hi in ranges.values()):
            continue
        suffix_min, suffix_max = [0.] * (len(elements) + 1), [0.] * (len(elements) + 1)
        suffix_min[-1], suffix_max[-1] = [x * MASS['H'] for x in ranges['H']]
        for i in range(len(elements) - 1, -1, -1):
            e = elements[i]
            suffix_min[i] = suffix_min[i+1] + ranges[e][0] * MASS[e]
            suffix_max[i] = suffix_max[i+1] + ranges[e][1] * MASS[e]

        def walk(i, remaining):
            nonlocal emitted, nodes
            nodes += 1
            if max_nodes and nodes >= max_nodes:
                return
            if max_formulas and emitted >= max_formulas:
                return
            if remaining + tolerance < suffix_min[i] or remaining - tolerance > suffix_max[i]:
                return
            if i == len(elements):
                lo = max(ranges['H'][0], math.ceil((remaining - tolerance) / MASS['H']))
                hi = min(ranges['H'][1], math.floor((remaining + tolerance) / MASS['H']))
                for h in range(lo, hi + 1):
                    d['H'] = h
                    if sane_formula(d, stats):
                        emitted += 1
                        yield formula_text(d)
                        if max_formulas and emitted >= max_formulas:
                            return
                return
            e = elements[i]
            lo = max(ranges[e][0], math.ceil((remaining - tolerance - suffix_max[i+1]) / MASS[e]))
            hi = min(ranges[e][1], math.floor((remaining + tolerance - suffix_min[i+1]) / MASS[e]))
            for value in range(lo, hi + 1):
                d[e] = value
                yield from walk(i+1, remaining - value * MASS[e])
                if (max_formulas and emitted >= max_formulas) or (max_nodes and nodes >= max_nodes):
                    break
            d.pop(e, None)
        yield from walk(0, mass - c * 12)
        if (max_formulas and emitted >= max_formulas) or (max_nodes and nodes >= max_nodes):
            break


def rank_formulas(hypotheses, pred, stats, cfg):
    scores = {}
    order = cfg['elements_order']
    pred = np.clip(np.asarray(pred, dtype=float), 0.0, None)
    cap = cfg.get('max_formulas', 2000)
    max_nodes = cfg.get('max_formula_nodes', 30000)
    pred_c = float(pred[order.index('C')]) if 'C' in order else None
    for mass, adduct in hypotheses:
        for formula in enumerate_formulas(mass, stats, cfg['ppm'], max_formulas=cap, pred_c=pred_c, max_nodes=max_nodes):
            d = parse_formula(formula)
            actual = np.array([d.get(e, 0) for e in order])
            count_loss = np.mean(np.abs(actual - pred) / np.sqrt(pred + 1))
            presence_loss = np.mean(np.abs((actual > 0) - (1 - np.exp(-pred))))
            prior = math.log1p(stats['prior'].get(formula, 0))
            score = -count_loss - cfg['presence_weight'] * presence_loss + cfg['prior_weight'] * prior
            if formula not in scores or score > scores[formula]['score']:
                scores[formula] = dict(formula=formula, score=float(score), mass=mass, adduct=adduct)
    return sorted(scores.values(), key=lambda r: (-r['score'], r['formula']))


def _fallback_canon_ik14(mol):
    try:
        te = rdMolStandardize.TautomerEnumerator()
        te.SetMaxTautomers(50)
        te.SetMaxTransforms(100)
        canon = te.Canonicalize(mol)
        return Chem.MolToInchiKey(canon)[:14]
    except Exception:
        return Chem.MolToInchiKey(mol)[:14]


@lru_cache(maxsize=100000)
def canonical_record(smiles):
    """Canonicalize SMILES using evalkit.canon_ik14 (consistent with Stages 02/06/09/10)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        return None
    if Chem.GetFormalCharge(mol) != 0 or '.' in smiles:
        mol = rdMolStandardize.Uncharger().uncharge(rdMolStandardize.FragmentParent(mol))
        if mol is None or not mol.GetNumAtoms():
            return None
    ek = sys.modules.get('evalkit')
    key = ek.canon_ik14(mol) if (ek is not None and hasattr(ek, 'canon_ik14')) else _fallback_canon_ik14(mol)
    if not key:
        return None
    return (Chem.MolToSmiles(mol, isomericSmiles=False), key,
            float(rdMolDescriptors.CalcExactMolWt(mol)),
            formula_text(parse_formula(rdMolDescriptors.CalcMolFormula(mol))))


def _fp_scores(mol, fp_context):
    ek = sys.modules.get('evalkit')
    if fp_context is None or ek is None or not hasattr(ek, 'compute_morgan_fp'):
        return dict(nb_ll=0.0, cos_sim=0.0, tan_sim=0.0, maccs_cos=0.0, maccs_tan=0.0)
    p_fp, p_mc, fp_logits, fp_log_not_p, p_fp_norm, p_mc_norm, p_fp_sum, p_mc_sum = fp_context
    c_fp = ek.compute_morgan_fp(mol).astype(np.float32)
    c_mc = ek.compute_maccs_fp(mol).astype(np.float32)
    dot_fp, dot_mc = float(c_fp @ p_fp), float(c_mc @ p_mc)
    c_fp_sum, c_mc_sum = float(c_fp.sum()), float(c_mc.sum())
    return dict(
        nb_ll=float((float(c_fp @ fp_logits) + fp_log_not_p) / 4096.0),
        cos_sim=float(dot_fp / max(math.sqrt(c_fp_sum) * p_fp_norm, 1e-8)),
        tan_sim=float(dot_fp / max(c_fp_sum + p_fp_sum - dot_fp, 1e-8)),
        maccs_cos=float(dot_mc / max(math.sqrt(c_mc_sum) * p_mc_norm, 1e-8)),
        maccs_tan=float(dot_mc / max(c_mc_sum + p_mc_sum - dot_mc, 1e-8)),
    )


def _prepare_fp_context(p_fp, p_mc):
    if p_fp is None or p_mc is None:
        return None
    p_fp_clip = np.clip(p_fp, 1e-6, 1.0 - 1e-6)
    fp_logits = np.log(p_fp_clip) - np.log1p(-p_fp_clip)
    fp_log_not_p = float(np.sum(-np.logaddexp(0.0, fp_logits)))
    return (p_fp, p_mc, fp_logits, fp_log_not_p,
            float(np.linalg.norm(p_fp)), float(np.linalg.norm(p_mc)),
            float(p_fp.sum()), float(p_mc.sum()))


def postprocess(mid, paths, hypotheses, ranked, cfg, fp_context=None, elem_pred=None):
    valid, records = 0, []
    formula_scores = {r['formula']: r['score'] for r in ranked}
    default_fscore = min(formula_scores.values(), default=0.) - 1.
    relax_ppm = cfg['relax_ppm']
    order = cfg['elements_order']
    pred_arr = np.clip(np.asarray(elem_pred, dtype=float), 0.0, None) if elem_pred is not None else None
    smi_cache, beam_idx = {}, 0
    for smi, logp, method in paths:
        if method == 'beam':
            beam_idx += 1
        if not smi:
            continue
        if smi not in smi_cache:
            parsed = Chem.MolFromSmiles(smi)
            if parsed is None or not parsed.GetNumAtoms():
                smi_cache[smi] = None
            else:
                mol = parsed
                if Chem.GetFormalCharge(mol) != 0 or '.' in smi:
                    mol = rdMolStandardize.Uncharger().uncharge(rdMolStandardize.FragmentParent(mol))
                if mol is None or not mol.GetNumAtoms():
                    smi_cache[smi] = ('valid_only',)
                else:
                    mass = float(rdMolDescriptors.CalcExactMolWt(mol))
                    ppm = min(abs(mass - m) / m * 1e6 for m, _ in hypotheses)
                    if ppm > relax_ppm:
                        smi_cache[smi] = ('mass_rejected',)
                    else:
                        rec = canonical_record(smi)
                        smi_cache[smi] = (rec, ppm) if rec is not None else ('valid_only',)
        cached = smi_cache[smi]
        if cached is None:
            continue
        valid += 1
        if cached[0] in ('valid_only', 'mass_rejected'):
            continue
        (canonical, key, mass, formula), ppm = cached
        records.append(dict(molecule_id=mid, smiles=canonical, ik14=key, formula=formula,
            log_prob=logp, ppm_err=ppm, method=method,
            beam_rank=beam_idx if method == 'beam' else 999,
            formula_score=formula_scores.get(formula, default_fscore)))
    strict = [r for r in records if r['ppm_err'] <= cfg['ppm']]
    relaxed = not strict
    kept = strict or [r for r in records if r['ppm_err'] <= relax_ppm]
    total_kept = max(len(kept), 1)
    output = []
    for key in sorted({r['ik14'] for r in kept}):
        hits = [r for r in kept if r['ik14'] == key]
        best = max(hits, key=lambda r: r['log_prob']).copy()
        formula = best.pop('formula')
        best.pop('method', None)
        best.pop('beam_rank', None)
        b_hits = [r for r in hits if r['method'] == 'beam']
        s_hits = [r for r in hits if r['method'] != 'beam']
        best_beam_rank = min((r['beam_rank'] for r in b_hits), default=999)
        mass_score = -0.5 * (min(best['ppm_err'], 50.0) / 7.5) ** 2
        if pred_arr is not None:
            f_counts = parse_formula(formula)
            elem_dist = float(np.abs(np.array([f_counts.get(e, 0) for e in order]) - pred_arr).sum())
        else:
            elem_dist = 0.0
        mol = Chem.MolFromSmiles(best['smiles'])
        heavy_atoms = int(mol.GetNumHeavyAtoms()) if mol is not None else 0
        n_rings = int(rdMolDescriptors.CalcNumRings(mol)) if mol is not None else 0
        best.update(
            canon_log_prob=float(best['log_prob']),
            count=len(hits),
            beam_hit=int(bool(b_hits)),
            beam_count=len(b_hits),
            sample_count=len(s_hits),
            best_beam_rank=int(best_beam_rank),
            gen_prob_share=float(len(hits) / total_kept),
            mean_log_prob=float(np.mean([r['log_prob'] for r in hits])),
            mass_score=float(mass_score),
            mass_relaxed=relaxed,
            elem_dist=elem_dist,
            heavy_atoms=heavy_atoms,
            n_rings=n_rings,
        )
        best.update(_fp_scores(mol, fp_context) if mol is not None else
                    dict(nb_ll=0.0, cos_sim=0.0, tan_sim=0.0, maccs_cos=0.0, maccs_tan=0.0))
        output.append(best)
    diag = dict(molecule_id=mid, attempted=len(paths), valid=valid,
        canonicalization_limited=0, strict_mass_hits=len(strict), kept_hits=len(kept),
        unique=len(output), no_strict_survivor=relaxed, no_survivor=not output,
        formula_count=len(ranked), formula_top3=[r['formula'] for r in ranked[:3]])
    return output, diag


def autocast(device):
    return torch.autocast('cuda', dtype=torch.float16) if device.type == 'cuda' else contextlib.nullcontext()


@torch.inference_mode()
def encode_group(model, group, device):
    """Pool replicate spectra matching Stage 07 v2: sqrt(peaks)-weighted meta/cond + 0.01 Da m/z peak dedup."""
    import spec2smiles as s2s
    from spec2fp import collate_spectra
    top_k_peaks = model.cfg['top_k_peaks']
    mz_dim = model.cfg['mz_dim']
    feat_dim = 2 * mz_dim + 1
    meta_mem_sum = pooled_sum = cond_sum = fp_sum = maccs_sum = None
    total_weight = 0.0
    peak_tokens_list, peak_intens_list, peak_mzs_list = [], [], []
    mem_dim = None
    with autocast(device):
        for start in range(0, len(group), 32):
            sub = group.iloc[start:start + 32]
            items = [s2s.spectrum_item(r, model.cfg) for r in sub.itertuples(index=False)]
            batch = collate_spectra(items, top_k_peaks, feat_dim)
            batch_dev = {k: v.to(device) for k, v in batch.items()}
            memory, mask, pooled, cond_vec, _counts, fp_p, maccs_p = model.encode(**batch_dev, return_fp=True)
            mem_dim = memory.shape[-1]
            valid_peaks = ~mask[:, 3:]
            w_spec = valid_peaks.sum(1).float().sqrt().clamp_min(1.0)
            w_col = w_spec[:, None]
            meta_mem = (memory[:, :3].float() * w_spec[:, None, None]).sum(0, keepdim=True)
            meta_mem_sum = meta_mem if meta_mem_sum is None else meta_mem_sum + meta_mem
            pooled_w = (pooled.float() * w_col).sum(0, keepdim=True)
            pooled_sum = pooled_w if pooled_sum is None else pooled_sum + pooled_w
            cond_w = (cond_vec.float() * w_col).sum(0, keepdim=True)
            cond_sum = cond_w if cond_sum is None else cond_sum + cond_w
            fp_w = (fp_p.float() * w_col).sum(0)
            fp_sum = fp_w if fp_sum is None else fp_sum + fp_w
            mc_w = (maccs_p.float() * w_col).sum(0)
            maccs_sum = mc_w if maccs_sum is None else maccs_sum + mc_w
            total_weight += float(w_spec.sum().item())
            for it in items:
                peak_mzs_list.append(torch.from_numpy(it['mz']).float().to(device))
            peak_tokens_list.append(memory[:, 3:][valid_peaks].float())
            peak_intens_list.append(batch_dev['peaks'][..., mz_dim][valid_peaks].float())
    all_peak_toks = torch.cat(peak_tokens_list, dim=0)
    all_peak_ints = torch.cat(peak_intens_list, dim=0)
    all_peak_mzs = torch.cat(peak_mzs_list, dim=0) if peak_mzs_list else torch.zeros(0, device=device)
    mol_peaks = torch.zeros((1, top_k_peaks, mem_dim), dtype=torch.float32, device=device)
    mol_peak_mask = torch.ones((1, top_k_peaks), dtype=torch.bool, device=device)
    if len(all_peak_toks) > 0:
        sorted_idx = torch.argsort(all_peak_ints, descending=True)
        bins = (all_peak_mzs[sorted_idx] * 100).long()
        _, unique_pos = np.unique(bins.cpu().numpy(), return_index=True)
        dedup_idx = sorted_idx[torch.from_numpy(np.sort(unique_pos)).to(device)]
        take = min(top_k_peaks, len(dedup_idx))
        chosen = dedup_idx[:take][torch.argsort(all_peak_mzs[dedup_idx[:take]])]
        mol_peaks[0, :take] = all_peak_toks[chosen]
        mol_peak_mask[0, :take] = False
    hypotheses, _ = mass_hypotheses(group)
    mass = float(group.neutral_mass.median()) if 'neutral_mass' in group else hypotheses[0][0]
    if not math.isfinite(mass) or mass <= 0:
        mass = hypotheses[0][0]
    w_norm = max(total_weight, 1e-6)
    mol_mem = torch.cat([meta_mem_sum / w_norm, mol_peaks], dim=1)
    mol_mask = torch.cat([torch.zeros((1, 3), dtype=torch.bool, device=device), mol_peak_mask], dim=1)
    with autocast(device):
        memory, mask = model.conditioned_memory(
            mol_mem, mol_mask, torch.tensor([mass], device=device),
            pooled_sum / w_norm, cond_sum / w_norm)
    return memory, mask, (fp_sum / w_norm).cpu().numpy(), (maccs_sum / w_norm).cpu().numpy()


def _has_kv_decoder(model):
    if not hasattr(model, 'decoder') or not hasattr(model.decoder, 'layers'):
        return False
    if not hasattr(model, 'token_emb') or not hasattr(model, 'positions') or not hasattr(model, 'output'):
        return False
    layers = getattr(model.decoder, 'layers', None)
    if not layers:
        return False
    for layer in layers:
        if not getattr(layer, 'norm_first', False):
            return False
        sa = getattr(layer, 'self_attn', None)
        if sa is None or not getattr(sa, 'batch_first', False):
            return False
    return True


def _precompute_cross_kv(model, memory, mask=None):
    cross_kv = []
    b, s, d = memory.shape
    mem_attn_mask = None
    if mask is not None and mask.any():
        mem_attn_mask = torch.zeros((b, 1, 1, s), dtype=memory.dtype, device=memory.device)
        mem_attn_mask = mem_attn_mask.masked_fill(mask[:, None, None, :], float('-inf'))
    for layer in model.decoder.layers:
        mha = layer.multihead_attn
        num_heads = mha.num_heads
        head_dim = mha.head_dim
        k_w = mha.in_proj_weight[d:2*d]
        v_w = mha.in_proj_weight[2*d:3*d]
        k_b = mha.in_proj_bias[d:2*d]
        v_b = mha.in_proj_bias[2*d:3*d]
        k = torch.nn.functional.linear(memory, k_w, k_b).view(b, s, num_heads, head_dim).transpose(1, 2)
        v = torch.nn.functional.linear(memory, v_w, v_b).view(b, s, num_heads, head_dim).transpose(1, 2)
        cross_kv.append((k, v, mem_attn_mask))
    return cross_kv


def _kv_step(model, token_t, step, self_kv_cache, cross_kv_cache):
    if token_t.ndim == 1:
        token_t = token_t[:, None]
    b = token_t.shape[0]
    d = model.positions.shape[1]
    x = model.token_emb(token_t) * math.sqrt(d) + model.positions[step:step+1]

    new_self_kv = []
    for l_idx, layer in enumerate(model.decoder.layers):
        h = layer.norm1(x)
        sa = layer.self_attn
        num_heads = sa.num_heads
        head_dim = sa.head_dim

        q_w, k_w, v_w = sa.in_proj_weight.chunk(3)
        q_b, k_b, v_b = sa.in_proj_bias.chunk(3)
        q = torch.nn.functional.linear(h, q_w, q_b).view(b, 1, num_heads, head_dim).transpose(1, 2)
        k = torch.nn.functional.linear(h, k_w, k_b).view(b, 1, num_heads, head_dim).transpose(1, 2)
        v = torch.nn.functional.linear(h, v_w, v_b).view(b, 1, num_heads, head_dim).transpose(1, 2)

        if self_kv_cache is not None and len(self_kv_cache) > l_idx:
            prev_k, prev_v = self_kv_cache[l_idx]
            k = torch.cat([prev_k, k], dim=2)
            v = torch.cat([prev_v, v], dim=2)
        new_self_kv.append((k, v))

        sa_out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        sa_out = sa_out.transpose(1, 2).contiguous().view(b, 1, d)
        x = x + layer.dropout1(sa.out_proj(sa_out))

        h = layer.norm2(x)
        mha = layer.multihead_attn
        cross_k, cross_v, mem_attn_mask = cross_kv_cache[l_idx]
        cq_w = mha.in_proj_weight[:d]
        cq_b = mha.in_proj_bias[:d]
        cq = torch.nn.functional.linear(h, cq_w, cq_b).view(b, 1, mha.num_heads, mha.head_dim).transpose(1, 2)

        ca_out = torch.nn.functional.scaled_dot_product_attention(cq, cross_k, cross_v, attn_mask=mem_attn_mask)
        ca_out = ca_out.transpose(1, 2).contiguous().view(b, 1, d)
        x = x + layer.dropout2(mha.out_proj(ca_out))

        h = layer.norm3(x)
        ff = layer.linear2(layer.dropout(layer.activation(layer.linear1(h))))
        x = x + layer.dropout3(ff)

    if getattr(model.decoder, 'norm', None) is not None:
        x = model.decoder.norm(x)
    logits = model.output(x)
    return logits.squeeze(1), new_self_kv


@torch.inference_mode()
def decode_beam(model, memory, mask, cfg, prefix=None):
    """GPU-resident batched beam search with per-molecule active compaction, exact early stopping, and optional KV-cache."""
    b, length, dim = memory.shape
    k, device = cfg['beam'], memory.device
    num_return = cfg['num_return']
    lp = cfg['length_penalty']
    prefix = prefix or [1]
    plen = len(prefix)
    max_len = cfg['max_length']
    max_out = max_len - plen + 1
    archive_size = max(num_return, k)
    archive_scores = torch.full((b, archive_size), -torch.inf, device=device)
    archive = torch.zeros((b, archive_size, max_out), dtype=torch.long, device=device)
    stop_idx = num_return - 1
    max_norm = max(max_out, 1) ** lp
    active_mols = torch.arange(b, device=device)
    seq = torch.tensor(prefix, dtype=torch.long, device=device)[None, None].expand(b, k, -1).clone()
    scores = torch.full((b, k), -torch.inf, device=device)
    scores[:, 0] = 0.0

    use_kv = cfg.get('use_kv', True) and _has_kv_decoder(model)
    if use_kv:
        cross_kv_base = _precompute_cross_kv(model, memory, mask)
        cross_kv = []
        for ck, cv, cm in cross_kv_base:
            num_heads, head_dim = ck.shape[1], ck.shape[3]
            ck_exp = ck[:, None].expand(-1, k, -1, -1, -1).reshape(b * k, num_heads, length, head_dim)
            cv_exp = cv[:, None].expand(-1, k, -1, -1, -1).reshape(b * k, num_heads, length, head_dim)
            cm_exp = cm[:, None].expand(-1, k, -1, -1, -1).reshape(b * k, 1, 1, length) if cm is not None else None
            cross_kv.append((ck_exp, cv_exp, cm_exp))
        self_kv = None
        for p in range(plen):
            tok = torch.tensor(prefix[p], dtype=torch.long, device=device).expand(b * k)
            with autocast(device):
                logits, self_kv = _kv_step(model, tok, p, self_kv, cross_kv)
        logits = logits.float()

    for step in range(plen, max_len):
        ba = active_mols.numel()
        if ba == 0:
            break
        if not use_kv:
            mem_a = memory[active_mols][:, None].expand(-1, k, -1, -1).reshape(ba * k, length, dim)
            mask_a = mask[active_mols][:, None].expand(-1, k, -1).reshape(ba * k, length)
            with autocast(device):
                logits = model.decode(seq.reshape(ba * k, -1), mem_a, mask_a)[:, -1].float()
        logp = logits.log_softmax(-1).reshape(ba, k, -1)
        logp[:, :, [0, 1, 3]] = -torch.inf
        if step == plen:
            logp[:, :, 2] = -torch.inf
        combined = logp + scores[:, :, None]
        if step > plen:
            out_len = step - plen + 1
            eos_norm = combined[:, :, 2] / (out_len ** lp)
            eos_ids = torch.cat((seq[:, :, plen:], torch.full((ba, k, 1), 2, dtype=torch.long, device=device)), dim=2)
            padded = torch.nn.functional.pad(eos_ids, (0, max_out - out_len))
            cur_scores = archive_scores[active_mols]
            cur_arch = archive[active_mols]
            new_scores, keep = torch.cat((cur_scores, eos_norm), dim=1).topk(archive_size, dim=1)
            new_arch = torch.cat((cur_arch, padded), dim=1).gather(1, keep[:, :, None].expand(-1, -1, max_out))
            archive_scores[active_mols] = new_scores
            archive[active_mols] = new_arch
        combined[:, :, 2] = -torch.inf
        scores, indices = combined.flatten(1).topk(k, dim=1)
        vocab = logp.shape[-1]
        parents, tokens = indices // vocab, indices % vocab
        seq = torch.cat((seq.gather(1, parents[:, :, None].expand(-1, -1, step)), tokens[:, :, None]), dim=2)

        if use_kv:
            new_self_kv = []
            for cached_k, cached_v in self_kv:
                num_heads, head_dim = cached_k.shape[1], cached_k.shape[3]
                ck = cached_k.view(ba, k, num_heads, step, head_dim)
                ck = ck.gather(1, parents[:, :, None, None, None].expand(-1, -1, num_heads, step, head_dim))
                cv = cached_v.view(ba, k, num_heads, step, head_dim)
                cv = cv.gather(1, parents[:, :, None, None, None].expand(-1, -1, num_heads, step, head_dim))
                new_self_kv.append((ck.view(ba * k, num_heads, step, head_dim), cv.view(ba * k, num_heads, step, head_dim)))
            self_kv = new_self_kv

        if step >= plen + 19:
            live_upper = scores.max(1).values / max_norm
            target_thresh = archive_scores[active_mols, stop_idx]
            still_live = ~((target_thresh > -torch.inf) & (live_upper <= target_thresh))
            if not still_live.all():
                active_mols = active_mols[still_live]
                seq = seq[still_live]
                scores = scores[still_live]
                if use_kv:
                    self_kv = [(ck.view(ba, k, num_heads, step, head_dim)[still_live].reshape(-1, num_heads, step, head_dim),
                                cv.view(ba, k, num_heads, step, head_dim)[still_live].reshape(-1, num_heads, step, head_dim))
                               for ck, cv in self_kv]
                    cross_kv = [(ck.view(ba, k, num_heads, length, head_dim)[still_live].reshape(-1, num_heads, length, head_dim),
                                 cv.view(ba, k, num_heads, length, head_dim)[still_live].reshape(-1, num_heads, length, head_dim),
                                 cm.view(ba, k, 1, 1, length)[still_live].reshape(-1, 1, 1, length) if cm is not None else None)
                                for ck, cv, cm in cross_kv]
                ba = active_mols.numel()
                if ba == 0:
                    break

        if use_kv:
            next_tokens = seq[:, :, step].reshape(ba * k)
            with autocast(device):
                logits, self_kv = _kv_step(model, next_tokens, step, self_kv, cross_kv)
            logits = logits.float()

    completed = []
    for paths, vals in zip(archive[:, :num_return].cpu().tolist(), archive_scores[:, :num_return].cpu().tolist()):
        completed.append([(ids[:ids.index(2) + 1], score) for ids, score in zip(paths, vals)
                          if math.isfinite(score) and 2 in ids])
    return completed


@torch.inference_mode()
def decode_sample(model, memory, mask, cfg, prefix=None):
    """Split-temperature nucleus sampling with active-sequence compaction and optional KV-cache."""
    b, length, dim = memory.shape
    n, device = cfg['samples'], memory.device
    schedules = cfg.get('sample_schedules') or [(n, cfg['temperature'], cfg['top_p'])]
    if sum(cnt for cnt, _, _ in schedules) != n:
        raise ValueError(f'sample_schedules counts must sum to samples={n}')
    temp_per_mol = [t for cnt, t, _ in schedules for _ in range(cnt)]
    top_p_per_mol = [p for cnt, _, p in schedules for _ in range(cnt)]
    temp = torch.tensor(temp_per_mol, dtype=torch.float32, device=device).repeat(b)[:, None]
    top_p = torch.tensor(top_p_per_mol, dtype=torch.float32, device=device).repeat(b)[:, None]
    prefix = prefix or [1]
    plen = len(prefix)
    max_len = cfg['max_length']
    total = b * n
    seq = torch.full((total, max_len), 2, dtype=torch.long, device=device)
    seq[:, :plen] = torch.tensor(prefix, dtype=torch.long, device=device)
    scores = torch.zeros(total, device=device)
    lengths = torch.zeros(total, device=device)
    done = torch.zeros(total, dtype=torch.bool, device=device)

    use_kv = cfg.get('use_kv', True) and _has_kv_decoder(model)
    if use_kv:
        cross_kv_base = _precompute_cross_kv(model, memory, mask)
        cross_kv = []
        for ck, cv, cm in cross_kv_base:
            num_heads, head_dim = ck.shape[1], ck.shape[3]
            ck_exp = ck[:, None].expand(-1, n, -1, -1, -1).reshape(total, num_heads, length, head_dim)
            cv_exp = cv[:, None].expand(-1, n, -1, -1, -1).reshape(total, num_heads, length, head_dim)
            cm_exp = cm[:, None].expand(-1, n, -1, -1, -1).reshape(total, 1, 1, length) if cm is not None else None
            cross_kv.append((ck_exp, cv_exp, cm_exp))
        self_kv = None
        for p in range(plen):
            tok = torch.tensor(prefix[p], dtype=torch.long, device=device).expand(total)
            with autocast(device):
                logits, self_kv = _kv_step(model, tok, p, self_kv, cross_kv)
        logits = logits.float()
    else:
        mem = memory[:, None].expand(-1, n, -1, -1).reshape(total, length, dim)
        masks = mask[:, None].expand(-1, n, -1).reshape(total, length)

    for step in range(plen, max_len):
        active = torch.nonzero(~done, as_tuple=False).squeeze(1)
        if active.numel() == 0:
            break
        if use_kv:
            if step == plen:
                cur_logits = logits[active]
            else:
                prev_toks = seq[active, step - 1]
                act_self_kv = [(k[active], v[active]) for k, v in self_kv]
                act_cross_kv = [(k[active], v[active], m[active] if m is not None else None) for k, v, m in cross_kv]
                with autocast(device):
                    cur_logits, updated_self_kv = _kv_step(model, prev_toks, step - 1, act_self_kv, act_cross_kv)
                cur_logits = cur_logits.float()
                new_self_kv = []
                for (k_full, v_full), (k_act, v_act) in zip(self_kv, updated_self_kv):
                    num_heads, head_dim = k_full.shape[1], k_full.shape[3]
                    slot_k = torch.zeros((total, num_heads, 1, head_dim), dtype=k_full.dtype, device=device)
                    slot_v = torch.zeros((total, num_heads, 1, head_dim), dtype=v_full.dtype, device=device)
                    slot_k[active] = k_act[:, :, -1:, :]
                    slot_v[active] = v_act[:, :, -1:, :]
                    k_exp = torch.cat([k_full, slot_k], dim=2)
                    v_exp = torch.cat([v_full, slot_v], dim=2)
                    new_self_kv.append((k_exp, v_exp))
                self_kv = new_self_kv
        else:
            with autocast(device):
                cur_logits = model.decode(seq[active, :step], mem[active], masks[active])[:, -1].float()

        original = cur_logits.log_softmax(-1)
        cur_logits[:, [0, 1, 3]] = -torch.inf
        if step == plen:
            cur_logits[:, 2] = -torch.inf
        values, indices = (cur_logits / temp[active]).sort(descending=True)
        probs = values.softmax(-1)
        values[(probs.cumsum(-1) - probs) >= top_p[active]] = -torch.inf
        chosen = torch.multinomial(values.softmax(-1), 1)
        token = indices.gather(1, chosen).squeeze(1)
        scores[active] += original.gather(1, token[:, None]).squeeze(1)
        lengths[active] += 1.0
        seq[active, step] = token
        done[active] = token.eq(2)

    result = [[] for _ in range(b)]
    for i, (ids, score, size, finished) in enumerate(zip(seq.cpu().tolist(),
            scores.cpu().tolist(), lengths.cpu().tolist(), done.cpu().tolist())):
        output = ids[plen:plen + int(size)] if finished else []
        result[i // n].append((output, score / max(size, 1) ** cfg['length_penalty']))
    return result


@torch.inference_mode()
def score_canonical_smiles(model, tokenizer, memory, mask, chunk_candidates, device, cfg, microbatch=64):
    """Single parallel teacher-forced pass over surviving canonical SMILES to remove traversal noise."""
    jobs = []
    max_len = min(cfg['max_length'], tokenizer.max_length)
    for mol_idx, cand_list in enumerate(chunk_candidates):
        for cand in cand_list:
            try:
                toks = tokenizer.tokens(cand['smiles'])
            except ValueError:
                continue
            if len(toks) + 2 > max_len:
                continue
            ids = [1] + [tokenizer.vocab.get(t, 3) for t in toks] + [2]
            if 3 in ids:
                continue
            jobs.append((mol_idx, cand, ids))
    if not jobs:
        return
    lp = cfg['length_penalty']
    for start in range(0, len(jobs), microbatch):
        sub = jobs[start:start + microbatch]
        max_t = max(len(ids) for _, _, ids in sub)
        tok_tensor = torch.zeros((len(sub), max_t), dtype=torch.long, device=device)
        mol_indices = []
        for row_i, (mol_idx, _, ids) in enumerate(sub):
            tok_tensor[row_i, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            mol_indices.append(mol_idx)
        idx_t = torch.tensor(mol_indices, dtype=torch.long, device=device)
        with autocast(device):
            logits = model.decode(tok_tensor[:, :-1], memory[idx_t], mask[idx_t]).float()
        logp = logits.log_softmax(-1)
        targets = tok_tensor[:, 1:]
        tok_ll = logp.gather(2, targets.unsqueeze(-1)).squeeze(-1)
        valid_mask = targets.ne(0)
        seq_ll = (tok_ll * valid_mask).sum(1)
        seq_len = valid_mask.sum(1).float().clamp_min(1.0)
        norm_ll = (seq_ll / (seq_len ** lp)).cpu().tolist()
        for (_, cand, _), val in zip(sub, norm_ll):
            if math.isfinite(val):
                cand['canon_log_prob'] = float(val)


def prediction_map(paths, name, expected, cfg):
    ids = pd.read_parquet(paths[f'ids_{name}'], columns=['molecule_id']).molecule_id.astype(str)
    values = np.load(paths[f'elem_{name}'], mmap_mode='r')
    if ids.duplicated().any() or values.shape != (len(ids), len(cfg['elements_order'])):
        raise ValueError(f'{name}: element array/ID shape mismatch or duplicated IDs')
    missing = set(expected) - set(ids)
    if missing:
        raise ValueError(f'{name}: {len(missing)} missing element predictions')
    if not np.isfinite(values).all():
        raise ValueError(f'{name}: non-finite predicted element counts')
    neg_count = int((values < 0).sum())
    if neg_count:
        print(f'[{name}] Clipping {neg_count} negative elem_pred entries (min={float(values.min()):.4f}) to 0.0', flush=True)
    wanted = set(expected)
    return {mid: np.clip(np.array(values[i], dtype=np.float32, copy=True), 0.0, None)
            for i, mid in enumerate(ids) if mid in wanted}


def generate_chunk(model, tokenizer, chunk, device, cfg):
    encoded = [encode_group(model, group, device) for _, group in chunk]
    memory = torch.cat([m for m, _, _, _ in encoded])
    mask = torch.cat([m for _, m, _, _ in encoded])
    fp_contexts = [_prepare_fp_context(fp, mc) for _, _, fp, mc in encoded]
    beam = decode_beam(model, memory, mask, cfg)
    sample = decode_sample(model, memory, mask, cfg)
    paths = [[(tokenizer.decode(ids) if ids else '', score, method)
              for method, seqs in [('beam', b), ('sample', s)] for ids, score in seqs]
             for b, s in zip(beam, sample)]
    return paths, fp_contexts, memory, mask


def run_worker(job_path, shard):
    job = json.loads(Path(job_path).read_text())
    cfg, paths = job['cfg'], job['paths']
    seed_all(cfg['seed'] + shard)
    load_evalkit(cfg['work'])
    import spec2smiles as s2s
    device = torch.device('cpu' if cfg['SMOKE_TEST'] else 'cuda:0')
    if device.type == 'cuda':
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(.95, cfg['gpu_memory_gb'] * 1e9 / total))
        torch.cuda.reset_peak_memory_stats()
    model_cfg = json.loads(Path(paths['config']).read_text())
    model = s2s.Spec2SmilesModel(model_cfg)
    checkpoint = torch.load(paths['model'], map_location='cpu', weights_only=False)
    state = checkpoint.get('ema_state_dict', checkpoint.get('model_state_dict', checkpoint))
    model.load_state_dict({k.removeprefix('module.'): v for k, v in state.items()}, strict=True)
    del checkpoint, state
    model.to(device).eval()
    tokenizer = s2s.SmilesTokenizer.load(paths['vocab'])
    if cfg['max_length'] > min(tokenizer.max_length, model.positions.shape[0]):
        raise ValueError('Configured sequence length exceeds trained positional/vocabulary limit')
    if model_cfg.get('formula_prefix', False):
        raise ValueError('This runtime targets Stage 07 v2; formula-prefix checkpoints need their trained adapter')
    print('Conditioning: native predicted elements; formula prefix/no-formula token unsupported', flush=True)

    use_kv = _has_kv_decoder(model)
    if use_kv:
        try:
            with torch.no_grad():
                test_mem = torch.randn(1, 8, model.positions.shape[1], device=device)
                test_mask = torch.zeros(1, 8, dtype=torch.bool, device=device)
                test_toks = torch.tensor([[1, 4, 5, 2]], device=device)
                with autocast(device):
                    out_full = model.decode(test_toks, test_mem, test_mask).float()
                    cross_kv = _precompute_cross_kv(model, test_mem, test_mask)
                    self_kv = None
                    out_steps = []
                    for t in range(test_toks.shape[1]):
                        l_t, self_kv = _kv_step(model, test_toks[:, t], t, self_kv, cross_kv)
                        out_steps.append(l_t.float())
                    out_step = torch.stack(out_steps, dim=1)
                    parity_diff = (out_full - out_step).abs().max().item()
            if parity_diff >= 2e-2:
                print(f'WARNING: KV-cache parity diff={parity_diff:.4f} >= 2e-2; fallback to use_kv=False', flush=True)
                use_kv = False
            else:
                print(f'KV-cache enabled (parity diff={parity_diff:.6f} < 2e-2)', flush=True)
        except Exception as e:
            print(f'WARNING: KV-cache self-test error ({e}); fallback to use_kv=False', flush=True)
            use_kv = False
    cfg['use_kv'] = use_kv

    stats = json.loads(Path(paths['formula_stats']).read_text())
    shard_dir = Path(cfg['cache']) / 'shards'
    shard_dir.mkdir(parents=True, exist_ok=True)
    batch_size = cfg['batch_size']
    # Run test first so test candidates are checkpointed within the first minute.
    for name in ('test', 'val_model', 'val_rank'):
        parts = [Path(p) for p in job['parts'][name][str(shard)]]
        expected = job['ids'][name][shard::2]
        predictions = prediction_map(paths, name, expected, cfg)
        for part in parts:
            seed_all(cfg['seed'] + shard + int(part.stem) * 101 +
                     {'val_model': 0, 'val_rank': 100000, 'test': 200000}[name])
            stem = shard_dir / f'{name}_shard{shard}_{part.stem}'
            complete = stem.with_suffix('.done.json')
            if cfg['resume'] and complete.exists():
                if json.loads(complete.read_text())['run_hash'] == job['run_hash']:
                    continue
            frame = pd.read_parquet(part)
            groups = list(frame.groupby('molecule_id', sort=False))
            rows, diagnostics, formula_rows, index = [], [], [], 0
            part_gpu_s = part_formula_s = part_rdkit_s = 0.0
            started = time.perf_counter()
            while index < len(groups):
                chunk = groups[index:index + batch_size]
                attempt_rng = torch.get_rng_state()
                cuda_rng = torch.cuda.get_rng_state() if device.type == 'cuda' else None
                try:
                    t_g0 = time.perf_counter()
                    generated, fp_contexts, memory, mask = generate_chunk(model, tokenizer, chunk, device, cfg)
                    part_gpu_s += time.perf_counter() - t_g0
                except torch.OutOfMemoryError:
                    if batch_size == 1:
                        raise RuntimeError('OOM at batch=1; beam/sample counts preserved. Use a larger GPU.')
                    batch_size = max(1, batch_size // 2)
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.set_rng_state(attempt_rng)
                    if cuda_rng is not None:
                        torch.cuda.set_rng_state(cuda_rng)
                    print(f'OOM: retry batch={batch_size}, beam={cfg["beam"]}', flush=True)
                    continue
                chunk_candidates = []
                for (mid, group), paths_generated, fp_ctx in zip(chunk, generated, fp_contexts):
                    hypotheses, unknown = mass_hypotheses(group)
                    t_f0 = time.perf_counter()
                    ranked = rank_formulas(hypotheses, predictions[mid], stats, cfg)
                    part_formula_s += time.perf_counter() - t_f0

                    t_r0 = time.perf_counter()
                    candidates, diag = postprocess(mid, paths_generated, hypotheses, ranked, cfg,
                                                   fp_context=fp_ctx, elem_pred=predictions[mid])
                    part_rdkit_s += time.perf_counter() - t_r0

                    diag.update(split=name, unknown_adducts=unknown)
                    chunk_candidates.append(candidates)
                    diagnostics.append(diag)
                    formula_rows.extend(dict(molecule_id=mid, rank=i+1, **r) for i, r in enumerate(ranked[:3]))
                t_g1 = time.perf_counter()
                score_canonical_smiles(model, tokenizer, memory, mask, chunk_candidates, device, cfg)
                part_gpu_s += time.perf_counter() - t_g1
                del memory, mask
                for candidates in chunk_candidates:
                    rows.extend(candidates)
                index += len(chunk)
                check_ram(cfg['worker_ram_gb'] * 1e9)
                print(f'{name} shard={shard} {part.stem}: {index}/{len(groups)}', flush=True)
            pd.DataFrame(rows, columns=RAW_COLS).to_parquet(stem.with_suffix('.parquet'), index=False)
            pd.DataFrame(diagnostics).to_parquet(stem.with_suffix('.diag.parquet'), index=False)
            pd.DataFrame(formula_rows, columns=['molecule_id', 'rank', 'formula', 'score', 'mass', 'adduct']).to_parquet(stem.with_suffix('.formula.parquet'), index=False)
            peak = torch.cuda.max_memory_reserved() / 1e9 if device.type == 'cuda' else 0.
            if peak >= 12:
                raise MemoryError(f'GPU memory budget violated: {peak:.2f} GB')
            total_part_s = time.perf_counter() - started
            complete.write_text(json.dumps(dict(run_hash=job['run_hash'], queries=len(groups),
                seconds=total_part_s, gpu_s=part_gpu_s, formula_s=part_formula_s,
                rdkit_s=part_rdkit_s, peak_gpu_gb=peak, batch_size=batch_size)))
            print(f'{name} shard={shard} {part.stem}: {len(groups)} queries; '
                  f'total_s={total_part_s:.2f} (gpu_s={part_gpu_s:.2f}, formula_s={part_formula_s:.2f}, rdkit_s={part_rdkit_s:.2f}); '
                  f'peak={peak:.2f} GB', flush=True)
            del frame, groups, rows, diagnostics, formula_rows
            gc.collect()


def scored(frame, alpha, formula_weight=0., fp_weight=0., mass_weight=0., elem_weight=0., canon_weight=0.):
    frame = frame.copy()
    fp_term = 0.0
    if fp_weight and {'nb_ll', 'cos_sim', 'tan_sim', 'maccs_cos', 'maccs_tan'} <= set(frame):
        fp_term = (2.0 * frame['nb_ll'] + 1.8 * frame['cos_sim'] + 1.8 * frame['tan_sim']
                   + 0.6 * frame['maccs_cos'] + 0.6 * frame['maccs_tan'])
    mass_term = frame['mass_score'] if (mass_weight and 'mass_score' in frame) else 0.0
    elem_term = frame['elem_dist'] if (elem_weight and 'elem_dist' in frame) else 0.0
    if canon_weight and 'canon_log_prob' in frame:
        base_ll = (1.0 - canon_weight) * frame['log_prob'] + canon_weight * frame['canon_log_prob']
    else:
        base_ll = frame['log_prob']
    frame['score'] = (base_ll + alpha * np.log(frame['count'])
                      + formula_weight * frame.formula_score
                      + fp_weight * fp_term
                      + mass_weight * mass_term
                      - elem_weight * elem_term)
    frame['source'] = 'gen'
    frame = frame.sort_values(['molecule_id', 'score', 'ik14'], ascending=[True, False, True])
    frame['rank'] = frame.groupby('molecule_id', sort=False).cumcount() + 1
    return frame


def tune_weights_val_model(raw_val_model, truth_val_model, cfg):
    """Two-pass coordinate grid search on val_model only (fast, deterministic, zero val_rank leakage)."""
    trials = []
    # Pass 1: coarse grid over (alpha, fp_weight, canon_weight)
    for alpha in cfg['alpha_grid']:
        for fpw in cfg.get('fp_weight_grid', [0.]):
            for cw in cfg.get('canon_weight_grid', [0., 0.5, 1.0]):
                res = ranking_metrics(scored(raw_val_model, alpha, 0.0, fpw, 0.4, 0.04, cw), truth_val_model)
                trials.append(dict(alpha=alpha, formula_weight=0.0, fp_weight=fpw,
                                   mass_weight=0.4, elem_weight=0.04, canon_weight=cw, **res))
    best1 = max(trials, key=lambda r: (r['mrr25'], -r['alpha'], -r['fp_weight'], -r['canon_weight']))
    # Pass 2: refine (formula_weight, mass_weight, elem_weight) around best Pass 1 weights
    for fw in cfg['formula_weight_grid']:
        for mw in cfg.get('mass_weight_grid', [0.0, 0.4, 0.8]):
            for ew in cfg.get('elem_weight_grid', [0.0, 0.04]):
                res = ranking_metrics(
                    scored(raw_val_model, best1['alpha'], fw, best1['fp_weight'], mw, ew, best1['canon_weight']),
                    truth_val_model)
                trials.append(dict(alpha=best1['alpha'], formula_weight=fw, fp_weight=best1['fp_weight'],
                                   mass_weight=mw, elem_weight=ew, canon_weight=best1['canon_weight'], **res))
    tuning = pd.DataFrame(trials).drop_duplicates(
        ['alpha', 'formula_weight', 'fp_weight', 'mass_weight', 'elem_weight', 'canon_weight'])
    tuning = tuning.sort_values(
        ['mrr25', 'alpha', 'fp_weight', 'canon_weight', 'formula_weight', 'mass_weight', 'elem_weight'],
        ascending=[False, True, True, True, True, True, True]).reset_index(drop=True)
    return tuning


def score_quantiles(frame):
    if frame.empty or 'score' not in frame:
        return {}
    qs = np.quantile(frame['score'].to_numpy(dtype=float), [0.1, 0.25, 0.5, 0.75, 0.9])
    return {f'p{int(p*100)}': float(v) for p, v in zip([0.1, 0.25, 0.5, 0.75, 0.9], qs)}


def ranking_metrics(frame, truth):
    ranks = {}
    for mid, group in frame.groupby('molecule_id', sort=False):
        keys = group.ik14.drop_duplicates().head(25).tolist()
        if truth.get(mid) in keys:
            ranks[mid] = keys.index(truth[mid]) + 1
    n = len(truth)
    return dict(queries=n, mrr25=sum(1/r for r in ranks.values()) / max(n, 1),
                **{f'top{k}': sum(r <= k for r in ranks.values()) / max(n, 1) for k in (1, 5, 25)})


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


if __name__ == '__main__':
    run_worker(sys.argv[1], int(sys.argv[2]))