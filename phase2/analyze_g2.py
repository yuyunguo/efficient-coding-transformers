#!/usr/bin/env python
"""Decisions fixed in GENERATOR2_PROTOCOL.md (tests T1, T2, T3). Refuses an incomplete batch. Usage: analyze_g2.py [--out outputs_h100]"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_confirm as A
from make_g2_manifest import ARCH, DO0, FIXED, REPS, mode
SPEC, CRIT = dict(ARCH, do0=DO0), (50, 90, 95, 97, 98, 99)
GFLOP = {'vit': 1.4892, 'convstem': 1.685, 'cnn': 0.9846}   # training GFLOPs per image, 3 x forward (matmul, convolution and attention)
IMAGES = 40000


def load(out, task, n, t, lr, arm=''):
    R = []
    for i in REPS:
        d = f'{out}/{task}__{mode(t, i)}__ds{200 + i}/{SPEC[n][1]}_G2_{SPEC[n][2]}{arm}lr{lr}_seed{i}'
        R.append((json.load(open(f'{d}/result.json')), json.load(open(f'{d}/history.json'))) if os.path.exists(f'{d}/result.json') else None)
        if R[-1] is not None: assert len(R[-1][1]) == 150, f'{d}: not 150 epochs'
    return R


def uns(e): return int((e == A.CENS).sum())
def lohi(d, K): return A.bound(d, K, 'lower'), A.bound(d, K, 'upper')


def t1(conv, vit):
    c, v = A.ep(conv, 99), A.ep(vit, 99); d = np.log(c / v); lo, hi = lohi(d, 1); cut = np.log(2 / 3)
    if v.mean() <= 10: r = 'not testable (too easy)'
    elif hi < cut: r = 'replicated' if uns(c) <= uns(v) else 'not claimed (more unsolved conv-stem runs)'
    elif lo > 0: r = 'smaller than claimed; reversed'
    elif lo > cut: r = 'smaller than claimed or absent'
    else: r = 'unresolved'
    return dict(A.describe(d), ratio=np.exp(d.mean()), ratio_lower=np.exp(lo), ratio_upper=np.exp(hi), unsolved=dict(convstem=uns(c), vit=uns(v)), result=r)


def t2(R):
    E = {(n, t, q): A.ep(R[n, t], q) for n in ('cnn', 'vit') for t in ('hash10', 'lut') for q in CRIT}; D = {(t, q): E['cnn', t, q] - E['vit', t, q] for t in ('hash10', 'lut') for q in CRIT}
    s = A.bound(D['hash10', 99], 2, 'upper') < 0 and uns(E['cnn', 'hash10', 99]) <= uns(E['vit', 'hash10', 99])
    a = A.bound(D['lut', 99], 2, 'lower') > 0 and uns(E['vit', 'lut', 99]) <= uns(E['cnn', 'lut', 99])
    early, late = bool(A.bound(D['lut', 90], 2, 'upper') < 0), bool(A.bound(D['lut', 95], 2, 'lower') > 0)
    if not (s and a): r = 'no reversal claimed'
    elif early: r = 'crossover'
    elif late: r = 'reversal'
    else: r = 'reversal at criterion; early order unresolved'
    tab = {f'{t}_ep{q}': dict(A.describe(D[t, q]), cnn=E['cnn', t, q].mean(), vit=E['vit', t, q].mean(), bounds_K2=lohi(D[t, q], 2), unsolved=dict(cnn=uns(E['cnn', t, q]), vit=uns(E['vit', t, q]))) for t, q in D}
    return dict(step1=dict(structured=bool(s), arbitrary=bool(a)), step2=dict(cnn_first_at_90=early, vit_first_at_95=late) if s and a else 'not tested', result=r, criteria=tab)


def dropout(do0, std):
    x, y = A.ep(do0, 99), A.ep(std, 99); hi = A.bound(x - y, 1, 'upper'); n = len(x) - uns(x)
    return dict(A.describe(x - y), upper=hi, solved_without=n, solved_with=len(y) - uns(y), stall_attributed_to_dropout=bool(hi < 0 and n >= 8))


def t3(pair, ref):
    s, h = (np.array([r[0][f'final_{k}']['joint'] for r in pair]) for k in ('seen_test', 'held_pair')); g = s - h; lo, hi = lohi(g, 6)
    dec = {str(t): 'generalizes' if hi < t else 'does not' if lo > t else 'unresolved' for t in (2, 5, 10)}
    rh = float(np.mean([r[0]['final_held_pair']['joint'] for r in ref])); ok = int((s >= 95).sum()) >= 8 and rh >= 95
    return dict(A.describe(g), seen=s.mean(), held=h.mean(), lower=lo, upper=hi, tolerance=dec, seen_ge95=int((s >= 95).sum()), ref_held=rh, result=dec['5'] if ok else 'not testable',
                factors_held={f: float(np.mean([r[0]['final_held_pair'][f] for r in pair])) for f in ('shapeA', 'shapeB', 'relation')})


def main(out):
    cfg = json.load(open(f'{out}/manifests/G2_rates.json')); task, rate = cfg['task'], cfg['rates']; R, miss = {}, []
    def need(key, *a, **k): R[key] = load(out, task, *a, **k); miss.extend(f'{key} rep{i}' for i, r in zip(REPS, R[key]) if r is None)
    for n in ARCH:
        for t in ('hash10', 'lut'):
            need((n, t), n, t, rate[f'{n}/{t}']); need((n, t, 'fixed'), n, t, FIXED)
        for arm in ('pair', 'ref'): need((n, arm), n, 'factored', rate[f'{n}/factored'], arm=arm + '_')
    for t in ('hash10', 'lut'): need(('do0', t), 'do0', t, rate[f'cnn/{t}'])
    if miss: raise SystemExit(f'Incomplete batch: {len(miss)} runs missing, e.g. {miss[:3]}. No decisions.')
    fx = {(n, t): R[n, t, 'fixed'] for n in ARCH for t in ('hash10', 'lut')}
    res = dict(task=task, rates=rate, T1=t1(R['convstem', 'hash10'], R['vit', 'hash10']), T2=t2(R), T2_dropout=dropout(R['do0', 'lut'], R['cnn', 'lut']),
               T3={n: t3(R[n, 'pair'], R[n, 'ref']) for n in ARCH}, fixed_rate=dict(T1=t1(fx['convstem', 'hash10'], fx['vit', 'hash10']), T2=t2(fx)), arms={})
    for n in SPEC:
        for t in ('hash10', 'lut'):
            e = {q: A.ep(R[n, t], q) for q in CRIT}
            res['arms'][f'{n}/{t}'] = dict({f'ep{q}': e[q].tolist() for q in CRIT}, solved=len(e[99]) - uns(e[99]), test_acc=[r[0]['test_acc'] for r in R[n, t]],
                                           pflop_to_99=float(GFLOP['cnn' if n == 'do0' else n] * IMAGES * e[99].mean() / 1e6))
    os.makedirs(f'{out}/analysis', exist_ok=True); json.dump(res, open(f'{out}/analysis/generator2.json', 'w'), indent=1, default=float)
    print('T1', res['T1']['result'], '| T2', res['T2']['result'], '| dropout', res['T2_dropout']['stall_attributed_to_dropout'], '| T3', {n: r['result'] for n, r in res['T3'].items()})
    print('at 3e-4: T1', res['fixed_rate']['T1']['result'], '| T2', res['fixed_rate']['T2']['result'])
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='outputs_h100'); main(ap.parse_args().out)
