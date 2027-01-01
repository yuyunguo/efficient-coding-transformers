#!/usr/bin/env python
"""Decisions fixed in STIMULUS_PROTOCOL.md. Refuses an incomplete batch or a run with other settings. Usage: analyze_stimulus.py outputs_stimulus"""
import json, os, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_stimulus_manifest as M
RELIABLE, ALPHA = 12, .05
# test: (arm expected to do better, comparison arm, level, harmful change?)
TESTS = {'S1': ('clear', 'initial', ALPHA / 4, False), 'S2': ('bright', 'clear', ALPHA / 4, False), 'S3': ('repaired', 'bright', ALPHA / 4, False), 'S4': ('repaired', 'repaired_conflict', ALPHA / 4, True),
         'S5': ('repaired', 'nobright', ALPHA, False), 'S6': ('clear', 'clear_conflict', ALPHA, True)}

def load(out):
    R, miss = {}, []
    for r in M.RUNS:
        arch, arm, i, lr, ep = r; d = M.folder(out, *r); stop = M.STOP[arm]
        if not all(os.path.exists(f'{d}/{f}.json') for f in ('result', 'history')): miss.append(d); continue
        s, h = (json.load(open(f'{d}/{f}.json')) for f in ('result', 'history')); want = M.SETTINGS | dict(task=f'stim_{arm}', arch=arch, seed=i, dataset_seed=300 + i, lr=float(lr), epochs_budget=ep, stop_at=stop)
        bad = {k: s.get(k) for k, v in want.items() if s.get(k) != v}
        if bad: raise SystemExit(f'{d}: unexpected settings {bad}. No decisions.')
        v = [e['val_acc'] for e in h]
        if [e['epoch'] for e in h] != list(range(1, len(h) + 1)) or len(h) > ep or max(v[:-1], default=0) >= stop or (len(h) < ep and v[-1] < stop): raise SystemExit(f'{d}: history is cut short or continues after success. No decisions.')
        R[r] = dict(val=v, test=s['test_acc'])
    if miss: raise SystemExit(f'Incomplete batch: {len(miss)} of {len(M.RUNS)} runs missing, e.g. {miss[0]}. No decisions.')
    return R

def analyze(R):
    good = lambda arch, arm, reps, lr=M.LR, ep=150: sum(R[arch, arm, i, lr, ep]['val'][-1] >= M.STOP[arm] for i in reps)          # a run stops at its first success
    k = {a: good('vit', a, M.REPS) for a in M.ARMS}; n = len(M.REPS); cnn = {a: good('cnn', a, M.CNN_REPS) for a in M.CNN_ARMS}; unlearned = [a for a, c in cnn.items() if c < 4]; res = dict(successes_of_15=k, reliable=[a for a in M.ARMS if k[a] >= RELIABLE], cnn_successes_of_5=cnn, arms_the_cnn_did_not_learn=unlearned)
    for t, (x, y, lev, harm) in TESTS.items():
        p = float(stats.fisher_exact([[k[x], n - k[x]], [k[y], n - k[y]]], alternative='greater')[1])
        v = ('hurts' if harm else 'helps') if p < lev else ('tolerated' if harm else 'not needed') if k[y] >= RELIABLE else 'open'
        block = [a for a in (x, y) if a in unlearned and k[a] < RELIABLE]; res[t] = dict(better=x, comparison=y, successes=[k[x], k[y]], p=p, level=lev, verdict='not interpreted' if block else v, secondary=t in ('S5', 'S6'))
        if block: res[t]['why'] = f'neither ViT nor the CNN learned {block}'
    V = {t: res[t]['verdict'] for t in TESTS}; rel = res['reliable']; say = res['say'] = []
    if V['S1'] == 'helps':
        if 'clear' in rel: say.append('The ambiguous scenes held ViT back; brightness was not needed; the main claim covers ViT' + {'hurts': '; this points to the conflicting labels', 'tolerated': '; this points to the less dependable cue'}.get(V['S6'], '; labels and cue are not separated'))
        else: say.append('Clear scenes contribute but are not enough by themselves')
    if V['S2'] == 'helps':
        if 'bright' not in rel: say.append('Brightness contributes but is not enough by itself')
        elif 'nobright' in rel: say.append('Clear labels were not enough in the initial layout; brightness or the new layout closed the gap, so the paper does not say that ViT needs brightness')
        else: say.append('Clear labels were not enough; ViT also needed roles marked by brightness')
        if cnn['clear'] >= 4: say.append('Part of the initial gap was a real difference between ViT and the CNN under this training; abstract and main claim say so')
    if V['S3'] == 'helps': say.append('The new layout mattered, which neither of the two intended repairs explains')
    if V['S4'] == 'hurts': say.append('Conflicting labels are harmful even when roles are easy to see')
    if V['S4'] == 'tolerated': say.append('Conflicting labels alone do not explain the failure')
    if V['S1'] == V['S2'] == 'helps': say.append('Both contributed')
    if {V[t] for t in ('S1', 'S2', 'S3', 'S4')} <= {'open', 'not interpreted'}: say.append('The cause stays unknown, and the limitation stays in the paper')
    q = res['clear_450_epochs_successes_of_5'] = good('vit', 'clear', M.LONG_REPS, ep=M.LONG)
    if 'clear' not in rel: say.append('ViT is slow on clear scenes without brightness, not shown to be unable' if q >= 4 else 'ViT did not learn clear scenes without brightness reliably under the training we tried')
    o = res['other_rates_successes_of_3'] = {f'{a}/{r}': good('vit', a, M.RATE_REPS, r) for a in M.RATE_ARMS for r in M.RATES}; res['reliable_only_at_another_rate'] = [c for c, v in o.items() if v == 3 and c.split('/')[0] not in rel]
    first = lambda v, t: next((e + 1 for e, x in enumerate(v) if x >= t), None)
    res['runs'] = {'/'.join(map(str, r)): dict(last_epoch=len(d['val']), best_val=max(d['val']), test=d['test'], epoch_75=first(d['val'], .75 * M.CEIL[r[1]])) for r, d in R.items()}
    return res

if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'outputs_stimulus'; res = analyze(load(out)); os.makedirs(f'{out}/analysis', exist_ok=True)
    json.dump(res, open(f'{out}/analysis/stimulus.json', 'w'), indent=1); print(json.dumps({k: v for k, v in res.items() if k != 'runs'}, indent=1))
