#!/usr/bin/env python
"""Synthetic tests of the stimulus batch: every verdict, refusals, run list. No training results are read, no GPU."""
import json, math, os, re, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_stimulus as A, make_stimulus_manifest as M
n = 0
def ok(c, what):
    global n; assert c, what; n += 1; print('ok', what)
def fake(k, cnn={}, long=0, rates={}):
    """k: successes of 15 per arm; cnn: of 5 (default 5); rates: {(arm, rate): of 3}."""
    R = {}
    for r in M.RUNS:
        arch, arm, i, lr, ep = r; win = i <= (long if ep == 450 else rates.get((arm, lr), 0) if lr != M.LR else cnn.get(arm, 5) if arch == 'cnn' else k[arm]); s = M.STOP[arm]
        R[r] = dict(val=[17.] * 30 + [s - 5] * 9 + [s] if win else [17.] * ep, test=s if win else 17.)
    return R
K = lambda i, c, b, r=15, nb=15, rc=15, cc=15: dict(zip(M.ARMS, (i, c, b, r, nb, rc, cc))); V = lambda q: [q[t]['verdict'] for t in ('S1', 'S2', 'S3', 'S4', 'S5', 'S6')]; has = lambda q, w: any(w in s for s in q['say'])
# 1. outcomes
q = A.analyze(fake(K(1, 15, 15, cc=2))); ok(V(q) == ['helps', 'not needed', 'not needed', 'tolerated', 'not needed', 'hurts'] and has(q, 'main claim covers ViT; this points to the conflicting labels') and not has(q, 'real difference'), 'clear scenes enough, conflict hurts')
q = A.analyze(fake(K(1, 15, 15))); ok(V(q)[5] == 'tolerated' and has(q, 'less dependable cue'), 'clear scenes enough, conflict tolerated')
ok([V(A.analyze(fake(K(1, 15, 15, cc=c))))[5] for c in (11, 12)] == ['hurts', 'tolerated'] and V(A.analyze(fake(K(1, 13, 15, cc=10))))[5] == 'open', 'S6 at its own level')
q = A.analyze(fake(K(1, 2, 15, nb=3, cc=1))); ok(V(q) == ['open', 'helps', 'not needed', 'tolerated', 'helps', 'open'] and has(q, 'marked by brightness') and has(q, 'real difference') and has(q, 'did not learn clear scenes'), 'brightness needed, CNN learns clear scenes -> claim narrowed')
q = A.analyze(fake(K(1, 2, 15, nb=14))); ok(has(q, 'does not say that ViT needs brightness') and V(q)[4] == 'not needed', 'new layout replaces brightness')
q = A.analyze(fake(K(1, 2, 15), cnn={'clear': 3}, long=5)); ok(q['S2']['verdict'] == 'not interpreted' and q['S1']['verdict'] == 'not interpreted' and not has(q, 'real difference') and not has(q, 'brightness;'), 'CNN fails too -> no conclusion about ViT')
q = A.analyze(fake(K(1, 15, 15), cnn={'clear': 3})); ok(q['S1']['verdict'] == 'helps', 'ViT learns what the CNN does not: still interpreted')
q = A.analyze(fake(K(1, 2, 15), long=4)); ok(has(q, 'slow') and not has(q, 'did not learn'), '4 of 5 long runs -> slow'); ok(has(A.analyze(fake(K(1, 2, 15), long=3)), 'did not learn'), '3 of 5 long runs -> not learned reliably')
q = A.analyze(fake(K(1, 8, 15))); ok(V(q)[:2] == ['helps', 'helps'] and has(q, 'Both contributed') and has(q, 'not enough by themselves'), 'both contribute')
q = A.analyze(fake(K(1, 2, 3, r=15))); ok(V(q)[2] == 'helps' and has(q, 'new layout mattered'), 'layout matters')
q = A.analyze(fake(K(1, 2, 15, rc=3))); ok(V(q)[3] == 'hurts' and has(q, 'harmful'), 'conflict harmful in the repaired pictures')
q = A.analyze(fake(K(5, 7, 9, r=11, rc=10))); ok(V(q)[:4] == ['open'] * 4 and has(q, 'cause stays unknown'), 'all open')
q = A.analyze(fake(K(1, 2, 11, r=13))); ok(has(q, 'Brightness contributes but is not enough'), 'arm 3 helps but is not reliable')
q = A.analyze(fake(K(1, 2, 15), rates={('clear', '1e-4'): 3, ('clear', '1e-3'): 2})); ok(q['reliable_only_at_another_rate'] == ['clear/1e-4'], 'reliable at another rate is reported')
# 2. thresholds against an independent hypergeometric sum
def p1(x, y, n=15): return sum(math.comb(n, i) * math.comb(n, x + y - i) for i in range(x, min(n, x + y) + 1)) / math.comb(2 * n, x + y)
for x in range(16):
    for y in range(16):
        q = A.analyze(fake(K(y, x, 15)))['S1']; w = 'helps' if p1(x, y) < .0125 else 'not needed' if y >= 12 else 'open'; assert abs(q['p'] - p1(x, y)) < 1e-12 and q['verdict'] == w, (x, y, q)
ok(True, 'S1 for all 256 pairs of counts'); ok(p1(8, 1) < .0125 < p1(7, 1) and min(p1(15, y) for y in range(12, 16)) > .05, '1 against 8 is needed; "helps" and "not needed" cannot both apply')
# 3. epochs, thresholds
q = A.analyze(fake(K(1, 15, 15))); r = q['runs']['vit/clear/1/3e-4/150']; ok(r['epoch_75'] == 31 and r['last_epoch'] == 40, '75% of the ceiling'); ok(M.STOP['initial'] == M.STOP['clear_conflict'] == M.STOP['repaired_conflict'] == 79.63 and M.STOP['clear'] == M.STOP['nobright'] == 98., 'limits'); ok(100.0 * 7963 / 10000 >= 79.63 > 100.0 * 7962 / 10000, '7,963 of 10,000 counts as success')
# 4. files
def write(o, R, skip=None, change=None):
    for r, d in R.items():
        if r == skip: continue
        f = M.folder(o, *r); os.makedirs(f); arch, arm, i, lr, ep = r; s = M.SETTINGS | dict(task=f'stim_{arm}', arch=arch, seed=i, dataset_seed=300 + i, lr=float(lr), epochs_budget=ep, stop_at=M.STOP[arm], test_acc=d['test']); v = d['val']
        if change and r == change[0]: s |= change[1]; v = change[2](v)
        json.dump(s, open(f + '/result.json', 'w')); json.dump([dict(epoch=e + 1, val_acc=x) for e, x in enumerate(v)], open(f + '/history.json', 'w'))
R = fake(K(1, 15, 15)); R0 = ('vit', 'clear', 3, '3e-4', 150); same = lambda v: v
with tempfile.TemporaryDirectory() as t: write(t, R); ok(A.analyze(A.load(t)) == A.analyze(R), 'files read back to the same decisions')
for what, kw in (('missing run', dict(skip=R0)), ('other warmup', dict(change=(R0, dict(warmup=0), same))), ('other draw', dict(change=(R0, dict(dataset_seed=1), same))), ('other stop limit', dict(change=(R0, dict(stop_at=99.), same))), ('cut short', dict(change=(R0, {}, lambda v: v[:-3]))), ('ran on after success', dict(change=(R0, {}, lambda v: v + [99.])))):
    with tempfile.TemporaryDirectory() as t:
        write(t, R, **kw)
        try: A.load(t); raise RuntimeError(what)
        except SystemExit: ok(True, f'refused: {what}')
# 5. run list
L = [M.line(*r) for r in M.RUNS]; ok(len(set(L)) == 147 == 105 + 25 + 12 + 5 and len({M.folder('', *r) for r in M.RUNS}) == 147, '147 different runs and folders'); ok(open(M.HERE + '/STIM_main.txt').read().splitlines() == L, 'run list on disk matches the code')
g = lambda l, k: re.search(f'--{k} (\\S+)', l)[1]; ok(all(int(g(l, 'dataset_seed')) == 300 + int(g(l, 'seed')) for l in L) and {g(l, 'dataset_seed') for l in L} == {str(300 + i) for i in range(1, 16)}, 'draws 301-315, paired with the seeds')
print(f'ALL SYNTHETIC CHECKS PASSED ({n})')
