#!/usr/bin/env python
"""F2 at accuracy criteria other than 99% (protocol amendment of 2026-12-30). Sensitivity only: it cannot change the F2 decision, which
analyze_confirm.py makes with its original rule. Reads hash10 and lut10s{i} runs only; never opens held-out results.
Usage: analyze_confirm_f2_sensitivity.py [--out outputs_h100]"""
import argparse, json, os
import numpy as np
import analyze_confirm as A
CRITERIA = (50, 90, 95, 97, 98, 99)


def summarize(out):
    R = {(n, l): A.load(out, n, '', l) for n in ('cnn', 'vit') for l in ('hash10', 'lut10')}
    miss = [f'{n} {l} rep{i}' for (n, l), r in R.items() for i, x in zip(A.REPS, r) if x is None]
    if miss: raise SystemExit(f'Incomplete: {len(miss)} runs missing, e.g. {miss[:3]}. No results are shown.')
    res = {}
    for l in ('hash10', 'lut10'):
        for q in CRITERIA:
            c, v = A.ep(R['cnn', l], q), A.ep(R['vit', l], q); d = c - v
            lo, hi = A.bound(d, 2, 'lower'), A.bound(d, 2, 'upper')
            res[f'{l}_ep{q}'] = dict(A.describe(d), cnn=c.mean(), vit=v.mean(), unsolved=dict(cnn=int((c == A.CENS).sum()), vit=int((v == A.CENS).sum())),
                                     lower=lo, upper=hi, order='CNN first' if hi < 0 else 'ViT first' if lo > 0 else 'unresolved')
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='outputs_h100'); a = ap.parse_args()
    res = summarize(a.out); os.makedirs(f'{a.out}/analysis', exist_ok=True)
    json.dump(res, open(f'{a.out}/analysis/confirmatory_f2_sensitivity.json', 'w'), indent=1, default=float)
    for k, r in res.items(): print(f"{k:12s} CNN {r['cnn']:6.1f}  ViT {r['vit']:6.1f}  diff [{r['lower']:.1f}, {r['upper']:.1f}]  {r['order']}  unsolved {r['unsolved']}")
