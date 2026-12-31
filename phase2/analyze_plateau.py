#!/usr/bin/env python
"""Decisions fixed in PLATEAU_PROTOCOL.md. Refuses an incomplete batch or a run with other settings. Usage: analyze_plateau.py [outputs_h100]"""
import json, os, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_plateau_manifest as M
CEN, THIRD, MIN_FLAT, ALPHA = 151, np.log(2 / 3), 8, .05
MAIN = {'P1': ('structured-signal', 'structured', 'Making one shape informative shortens the escape, with the sum intact: missing shape signal contributes',
               'More shape signal, at this level, does not explain the slow escape; the missing-signal explanation is withdrawn'),
        'P2': ('structured-nobit', 'structured', 'The easy relation reward delays the escape', 'The relation reward is not what holds the network; more than two thirds of the escape time remains when it is removed'),
        'P3': ('scrambled-low', 'structured', 'Low signal alone does not produce the full delay; combining the shapes by a sum adds to it',
               'The slow escape does not need a sum between the shapes; low signal without it is enough, with the common axis step still present')}
SECOND = {'S1': ('scrambled-high', 'scrambled-low'), 'S2': ('shift-free', 'scrambled-low')}

def first(h, t): return next((e['epoch'] for e in h if e['val_acc'] >= t), CEN)
def flat(h): s = first(h, 60); return sum(18 <= e['val_acc'] <= 23 for e in h if e['epoch'] < s)
def bounds(d, a):                                                                # one-sided 1-a bounds of the mean
    d = np.asarray(d, float); w = stats.t.ppf(1 - a, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); return d.mean() - w, d.mean() + w
def verdict(d, a):
    lo, hi = bounds(d, a); m = np.mean(d)
    return dict(ratio=np.exp(m), bounds=[np.exp(lo), np.exp(hi)], level=1 - a, verdict='supported' if hi < 0 and m < THIRD else 'ruled out' if lo > THIRD else 'unresolved')

def load(out):
    H, miss = {}, []
    for r in M.RUNS:
        d = M.folder(out, *r)
        if not os.path.exists(d + '/result.json') or not os.path.exists(d + '/history.json'): miss.append(d); continue
        s, h = json.load(open(d + '/result.json')), json.load(open(d + '/history.json')); arch, arm, i, lr = r
        want = M.SETTINGS | dict(arch=arch, seed=i, dataset_seed=100 + i, label_mode=M.mode(arm, i), lr=float(lr), n_classes=10); bad = {k: s.get(k) for k, v in want.items() if s.get(k) != v}
        if bad: raise SystemExit(f'{d}: unexpected settings {bad}. No decisions.')
        if [e['epoch'] for e in h] != list(range(1, len(h) + 1)) or not (len(h) == 150 and max(e['val_acc'] for e in h[:-1]) < 99 or len(h) <= 150 and h[-1]['val_acc'] >= 99 and all(e['val_acc'] < 99 for e in h[:-1])):
            raise SystemExit(f'{d}: history is cut short or continues after 99%. No decisions.')
        H[r] = h
    if miss: raise SystemExit(f'Incomplete batch: {len(miss)} of {len(M.RUNS)} runs missing, e.g. {miss[0]}. No decisions.')
    return H

def analyze(H):
    E = lambda arch, arm, t=60, lr=M.LR, reps=M.REPS: np.array([first(H[arch, arm, i, lr], t) for i in reps], float)
    D = lambda x, y, t=60, lr=M.LR, reps=M.REPS, arch='vit': np.log(E(arch, x, t, lr, reps)) - np.log(E(arch, y, t, lr, reps))
    F = {a: [flat(H['vit', a, i, M.LR]) for i in M.REPS] for a in M.ARMS}; plateau = bool(np.median(F['structured']) >= MIN_FLAT); res = dict(structured_has_plateau=plateau)
    for p, (x, y, yes, no) in MAIN.items():
        v = res[p] = verdict(D(x, y), ALPHA / len(MAIN)); v['other_rates'] = {r: np.exp(D(x, y, 60, r, M.RATE_REPS).mean()) for r in M.RATES}; v['other_criteria'] = {t: np.exp(D(x, y, t).mean()) for t in (50, 90)}
        if not plateau: v['verdict'] = 'not tested'; v['say'] = ''; continue
        v['say'] = yes if v['verdict'] == 'supported' else no if v['verdict'] == 'ruled out' else 'The role of this factor is open'
        if v['verdict'] == 'supported':
            v['claimed_at_rates'] = sorted([M.LR] + [r for r, q in v['other_rates'].items() if q < 1], key=float); v['criterion_exceptions'] = [t for t, q in v['other_criteria'].items() if not q < 1]
            c = D(x, y, reps=M.CNN_REPS) - D(x, y, reps=M.CNN_REPS, arch='cnn'); hi = bounds(c, ALPHA)[1]                    # S3
            v['S3_cnn_lead'] = dict(change=np.exp(c.mean()), upper_bound=np.exp(hi), supported=bool(hi < 0), median_epochs={f'{m}/{a}': np.median(E(m, a, reps=M.CNN_REPS)) for m in ('vit', 'cnn') for a in (x, y)})
    V = [res[p]['verdict'] for p in MAIN]
    res['conclusion'] = 'The plateau depends on the particular shape pairs in hash10; no main test is made' if not plateau else 'The cause is unknown: all three explanations are ruled out at the tested size' if set(V) == {'ruled out'} else 'Verdicts are read separately'
    for p, (x, y) in SECOND.items(): res[p] = verdict(D(x, y), ALPHA) | dict(note='secondary, uncorrected', other_criteria={t: np.exp(D(x, y, t).mean()) for t in (50, 90)})
    res['epochs_at_18_to_23'] = F; res['epochs'] = {f'{m}/{a}/{t}': E(m, a, t, reps=R) for m, A, R in (('vit', M.ARMS, M.REPS), ('cnn', M.CORE, M.CNN_REPS)) for a in A for t in (18, 50, 60, 90, 99)}
    return json.loads(json.dumps(res, default=lambda o: o.tolist()))

if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'outputs_h100'; res = analyze(load(out)); os.makedirs(f'{out}/analysis', exist_ok=True)
    json.dump(res, open(f'{out}/analysis/plateau.json', 'w'), indent=1); print(json.dumps({k: v for k, v in res.items() if k not in ('epochs', 'epochs_at_18_to_23')}, indent=1))
