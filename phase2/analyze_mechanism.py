#!/usr/bin/env python
"""Decisions fixed in MECHANISM_PROTOCOL.md, Parts A and B. Refuses an incomplete batch. Usage: analyze_mechanism.py [outputs_mechanism]"""
import json, os, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_mechanism_manifest as M
L15, FAST = np.log(1.5), 12
TESTS = {'M1': (('patch', 'conv'), ('patch', 'attn')), 'M2': (('conv', 'conv'), ('patch', 'conv')), 'S1': (('patch_loud', 'attn'), ('patch', 'attn')), 'S2': (('overlap', 'attn'), ('patch_loud', 'attn')),
         'S3': (('deep', 'attn'), ('patch_loud', 'attn')), 'S4': (('conv', 'attn'), ('conv_nonorm', 'attn'))}
GATE = (('conv', 'attn'), ('patch', 'attn'))
LEVEL = {'M': .05 / 4, 'S': .05 / 8}
OPEN, SLOW = 'The question is called open', 'That change alone hinders learning'
SAY = {'M1': dict(faster='In an otherwise identical network, replacing attention by local convolution shortens learning: part of the gap can come from attention', similar='In this network, attention or convolution makes no large difference to learning time', slower='Attention is not a handicap here; the convolutional models are fast for other reasons'),
       'M2': dict(faster='The tokenizer matters with or without attention', similar='With convolution as the mixer, the tokenizer makes no large difference; its benefit is tied to attention', slower='The conv tokenizer helps attention but hinders the convolution mixer'),
       'S1': dict(faster="A stronger starting signal is enough to shorten learning; the tokenizer's design is not credited for that part", similar='The stronger signal does not explain the effect', slower=SLOW),
       'S2': dict(faster='Overlap helps on its own, beyond signal strength', similar='Overlap alone makes no large difference', slower=SLOW),
       'S3': dict(faster='Depth with nonlinearity helps on its own, beyond signal strength', similar='Depth with nonlinearity alone makes no large difference', slower=SLOW),
       'S4': dict(faster='Normalization adds to the effect', similar='Normalization is not needed for most of the effect', slower=SLOW)}

def verdict(d, a, ref):
    """d: paired log ratios; a: one-sided level of each bound; ref: ep99 of the reference arm."""
    d = np.asarray(d, float); m = d.mean(); h = stats.t.ppf(1 - a, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); lo, hi = m - h, m + h
    v = 'faster' if hi < 0 and m < -L15 else 'slower' if lo > 0 and m > L15 else 'similar' if lo > -L15 and hi < L15 else 'unresolved'
    if v == 'similar' and np.median(ref) < FAST: v = 'too fast to tell'
    return dict(ratio=np.exp(m), bounds=[np.exp(lo), np.exp(hi)], verdict=v)

def load(out):
    R, T, X = M.choose(out); H, miss = {}, []
    for q in M.main_runs(R):
        if os.path.exists(M.folder(out, q) + '/result.json'): H[q[0], q[1], q[3]] = M.history(out, q)
        else: miss.append(M.folder(out, q))
    if miss: raise SystemExit(f'Incomplete batch: {len(miss)} runs missing, e.g. {miss[0]}. No decisions.')
    return H, R, T, X

def analyze(H, R, T, X):
    E = lambda a, t=99, n=15: np.array([M.first(H['A', a, i], t, 151) for i in range(1, n + 1)], float); D = lambda x, y, t=99, n=15: np.log(E(x, t, n) / E(y, t, n)); res = {}
    g = res['gate'] = verdict(D(*GATE), LEVEL['S'], E(GATE[1])); opened = g['verdict'] == 'faster'
    for k, (x, y) in TESTS.items():
        v = res[k] = verdict(D(x, y), LEVEL[k[0]], E(y)); v['ratio_at_50_and_90'] = [np.exp(D(x, y, t).mean()) for t in (50, 90)]; v['chosen_rates'] = [R[x], R[y]]
        v['ratio_at_equal_rates'] = {r: np.exp(np.mean(np.log(T[x][r]) - np.log(T[y][r]))) for r in M.GRID}
        if k[0] == 'S' and not opened: v['verdict'] = 'not tested'; v['say'] = 'No tokenizer effect to take apart in this network'
        else: v['say'] = SAY[k].get(v['verdict'], OPEN)
    ci = lambda d: dict(ratio=np.exp(np.mean(d)), ci95=np.exp(np.mean(d) + np.array([-1, 1]) * stats.t.ppf(.975, len(d) - 1) * np.std(d, ddof=1) / len(d) ** .5))
    res['no_claim'] = {f'reach: local / full attention, {s}': ci(D((s, 'local'), (s, 'attn'), n=10)) for s in ('patch', 'conv')} | {f'fixed weights: convolution / local attention, {s}': ci(D((s, 'conv'), (s, 'local'), n=10)) for s in ('patch', 'conv')} | {
        'interaction: tokenizer effect with convolution / with attention': ci(D(*TESTS['M2']) - D(*GATE)), 'conv without norm / patch': ci(D(('conv_nonorm', 'attn'), ('patch', 'attn'))), 'conv without norm / loud patch': ci(D(('conv_nonorm', 'attn'), ('patch_loud', 'attn')))}
    B = res['B'] = {}
    for b, s in M.RECIPES.items():
        never = s['epochs'] + 1; e = {m: [M.first(H['B', (b, m), i], 99, never) for i in M.BREPS] for m in M.MODELS}
        B[b] = dict(ep99=e, never=never) | {f'{m} before vit': dict(wins=sum(x < y for x, y in zip(e[m], e['vit'])), holds=all(x < y for x, y in zip(e[m], e['vit'])), ratio=np.exp(np.mean(np.log(e[m]) - np.log(e['vit'])))) for m in ('cnn', 'convstem')}
    for m in ('cnn', 'convstem'): x = [b for b in M.RECIPES if not B[b][f'{m} before vit']['holds']]; res[f'B: {m} before vit'] = 'holds in all five recipes' if not x else 'exceptions: ' + ', '.join(x)
    res['rates'] = {'/'.join(n): dict(rate=r, end_of_range=r in X.get(n, ())) for n, r in R.items()}; res['epochs'] = {f'{a[0]}/{a[1]}/{t}': E(a, t, len(M.reps(a))) for a in M.TUNED + M.LOCAL for t in (50, 90, 99)}
    return json.loads(json.dumps(res, default=lambda o: o.tolist()))

if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'outputs_mechanism'; res = analyze(*load(out)); os.makedirs(f'{out}/analysis', exist_ok=True); json.dump(res, open(f'{out}/analysis/mechanism.json', 'w'), indent=1); print(json.dumps({k: v for k, v in res.items() if k != 'epochs'}, indent=1))
