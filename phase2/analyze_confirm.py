#!/usr/bin/env python
"""Confirmatory analysis fixed in CONFIRMATORY_PROTOCOL.md. Usage: analyze_confirm.py [--out outputs_h100]
Refuses to run on an incomplete batch unless --partial (which prints no decisions)."""
import sys, os, json, glob, argparse
import numpy as np
from scipy import stats
REPS, CENS, NAN = range(1, 11), 151, float('nan')
ARCH = {'resnet': ('resnet', ''), 'cnn': ('cnn', ''), 'convnext': ('convnext', 'convnext_'), 'convstem': ('vit', 'convstemgn_'),
        'swin': ('swin', 'abspos_'), 'vit': ('vit', '')}


def load(out, name, arm, mode='hash10'):
    """Runs for replicates 1..10. arm: '' or e.g. 'pair_', 'auxpos1.0_'. Exactly one LR per arm is allowed."""
    a, inf = ARCH[name]; R = []
    for i in REPS:
        md = mode if mode != 'lut10' else f'lut10s{i}'
        g = glob.glob(f'{out}/compositional__{md}__ds{100 + i}/{a}_K2_{inf}{arm}lr*_seed{i}/result.json')
        if len(g) > 1: raise SystemExit(f'ambiguous runs: {g}')
        R.append((json.load(open(g[0])), json.load(open(os.path.join(os.path.dirname(g[0]), 'history.json')))) if g else None)
    return R


def ep(R, t): return np.array([NAN if r is None else next((e['epoch'] for e in r[1] if e['val_acc'] >= t), CENS) for r in R], float)


def bound(d, K, side):
    """One-sided 95% Bonferroni-t bound for the mean of paired differences d."""
    n = len(d); return d.mean() + (1 if side == 'upper' else -1) * stats.t.ppf(1 - 0.05 / K, n - 1) * d.std(ddof=1) / np.sqrt(n)


def describe(d):
    b = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1)
    return dict(mean=d.mean(), sd=d.std(ddof=1), boot95=np.percentile(b, [2.5, 97.5]).tolist(),
                p_signed_rank=float(stats.wilcoxon(d).pvalue) if np.any(d) else 1.0, per_replicate=d.tolist())


def main(out, partial=False):
    miss, res = [], {}
    def need(name, arm, mode='hash10'):
        R = load(out, name, arm, mode); miss.extend(f'{name} {mode} {arm or "main"} rep{i}' for i, r in zip(REPS, R) if r is None); return R
    H = {n: need(n, '') for n in ('vit', 'convstem', 'swin', 'cnn')}; L = {n: need(n, '', 'lut10') for n in ('vit', 'cnn')}
    F = {(n, a): need(n, a + '_', 'factored') for n in ARCH for a in ('pair', 'triple', 'ref')}
    X = {(n, a): need(n, a + '1.0_') for n in ('vit', 'swin', 'cnn') for a in ('auxshape', 'auxpos')}
    print(f'missing runs: {len(miss)}'); [print('  ', m) for m in miss[:20]]
    if miss:
        if partial: return None
        raise SystemExit('Incomplete batch: no confirmatory decisions.')

    d = np.log(ep(H['convstem'], 99) / ep(H['vit'], 99)); u = bound(d, 1, 'upper')
    res['F1'] = dict(describe(d), ratio=float(np.exp(d.mean())), ratio_upper=float(np.exp(u)), claim=bool(u < np.log(2 / 3)))
    dh, dl = ep(H['cnn'], 99) - ep(H['vit'], 99), ep(L['cnn'], 99) - ep(L['vit'], 99)
    uh, ll = bound(dh, 2, 'upper'), bound(dl, 2, 'lower')
    res['F2'] = dict(hash10=dict(describe(dh), upper=uh), lut10=dict(describe(dl), lower=ll), claim=bool(uh < 0 and ll > 0),
                     solved_lut10={n: int((ep(L[n], 99) < CENS).sum()) for n in L})
    for kind in ('pair', 'triple'):
        res[f'F3_{kind}'] = {}
        for n in ARCH:
            R, ref = [r[0] for r in F[n, kind]], [r[0] for r in F[n, 'ref']]
            row = {}
            for when in ('final', 'best'):
                seen, held = (np.array([r[f'{when}_{k}']['joint'] for r in R]) for k in ('seen_test', f'held_{kind}'))
                g = seen - held; lo, hi = bound(g, 12, 'lower'), bound(g, 12, 'upper')
                row[when] = dict(describe(g), seen=seen.mean(), held=held.mean(), lower=lo, upper=hi,
                                 decision={str(t): 'generalizes' if hi < t else 'does not' if lo > t else 'unresolved' for t in (2, 5, 10)})
                if when == 'final': ok_seen = int((seen >= 95).sum())
            rh = np.array([r[f'final_held_{kind}']['joint'] for r in ref]).mean()
            row['factors_held'] = {f: float(np.mean([r[f'final_held_{kind}'][f] for r in R])) for f in ('shapeA', 'shapeB', 'relation')}
            row.update(seen_ge95=ok_seen, ref_held=rh, testable=bool(ok_seen >= 8 and rh >= 95))
            row['decision'] = row['final']['decision']['5'] if row['testable'] else 'not testable'; res[f'F3_{kind}'][n] = row
    res['F4'] = {}
    for n in ('vit', 'swin', 'cnn'):
        s, p, c = ep(X[n, 'auxshape'], 50), ep(X[n, 'auxpos'], 50), ep(H[n], 50); dd = np.log(s / p); hi = bound(dd, 3, 'upper')
        chk = {a: float(np.median([min(v for k, v in r[1][-1].items() if k.startswith('aux_val_acc')) for r in X[n, a]])) for a in ('auxshape', 'auxpos')}
        res['F4'][n] = dict(describe(dd), ep50=dict(shapes=s.mean(), position=p.mean(), control=c.mean()), ratio_upper=float(np.exp(hi)),
                            aux_check=chk, claim=bool(hi < 0) if min(chk.values()) >= 90 else 'invalid')
    os.makedirs(f'{out}/analysis', exist_ok=True); json.dump(res, open(f'{out}/analysis/confirmatory.json', 'w'), indent=1, default=float)
    print('F1 claim', res['F1']['claim'], 'ratio %.2f (upper %.2f)' % (res['F1']['ratio'], res['F1']['ratio_upper'])); print('F2 claim', res['F2']['claim'], res['F2']['solved_lut10'])
    for k in ('F3_pair', 'F3_triple'):
        for n, r in res[k].items(): print(k, n, r['decision'], 'gap %.2f [%.2f, %.2f]' % (r['final']['mean'], r['final']['lower'], r['final']['upper']))
    for n, r in res['F4'].items(): print('F4', n, r['claim'], r['ep50'])
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='outputs_h100'); ap.add_argument('--partial', action='store_true')
    a = ap.parse_args(); main(a.out, a.partial)
