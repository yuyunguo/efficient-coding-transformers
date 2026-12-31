"""Synthetic tests of the plateau batch: decisions, refusals, label tables, run list. No training results are read. About one minute, no GPU."""
import json, math, os, sys, tempfile
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_plateau as A, make_plateau_manifest as M
n = 0
def ok(c, what):
    global n; assert c, what; n += 1; print('ok', what)
def hist(e, start=5):
    e = int(min(max(e, 1), 151)); return [dict(epoch=k, val_acc=10. if k < min(start, e) else 20. if k < e else 65. if k < e + 5 else 92. if k < e + 9 else 99.5) for k in range(1, min(150, e + 9) + 1)]
def fake(sd=.1, seed=0, cnn=None, rates=None, **ep):                                # ep: mean ep60 per ViT arm; arms not named: 25
    g = np.random.default_rng(seed); H = {}
    for r in M.RUNS:
        arch, arm, i, lr = r; k = arm.replace('-', '_'); m = ep.get(k, 25) if arch == 'vit' else (cnn or {}).get(k, 6)
        if lr != M.LR and rates: m = rates[lr].get(k, 25)
        H[r] = hist(round(float(m * np.exp(g.normal(0, sd)))))
    return H
V = lambda r: tuple(r[p]['verdict'] for p in ('P1', 'P2', 'P3'))
sup, out, op = 'supported', 'ruled out', 'unresolved'
# 1. verdicts, each test on its own arm
for k, j in (('structured_signal', 0), ('structured_nobit', 1), ('scrambled_low', 2)):
    r = A.analyze(fake(**{k: 12})); w = [out] * 3; w[j] = sup; ok(V(r) == tuple(w), f'only {k} faster -> {V(r)}'); p = f'P{j + 1}'; ok(r[p]['say'] == A.MAIN[p][2] and all(r[q]['say'] == A.MAIN[q][3] for q in A.MAIN if q != p), f'{p} statements')
r = A.analyze(fake()); ok(V(r) == (out,) * 3 and 'unknown' in r['conclusion'], 'no effect anywhere -> cause unknown')
r = A.analyze(fake(structured_signal=12, structured_nobit=12, scrambled_low=12)); ok(V(r) == (sup,) * 3, 'all three supported')
r = A.analyze(fake(sd=.3, structured_signal=18.5, seed=3)); ok(r['P1']['verdict'] == op and 'open' in r['P1']['say'], 'effect near the margin -> unresolved, role open')
r = A.analyze(fake(structured_signal=50, structured_nobit=151, scrambled_low=151)); ok(V(r) == (out,) * 3, 'slower or never escaping -> ruled out, never supported')
r = A.analyze(fake(structured=9, structured_signal=5)); ok(V(r) == ('not tested',) * 3 and 'shape pairs' in r['conclusion'] and 'S3_cnn_lead' not in r['P1'], 'no plateau in structured -> no main test')
# 2. limits on claims
r = A.analyze(fake(structured_signal=12, rates={'1e-4': {'structured_signal': 12}, '1e-3': {'structured_signal': 40}})); ok(r['P1']['claimed_at_rates'] == ['1e-4', '3e-4'], 'claim names only the rates where it holds')
r = A.analyze(fake(structured_signal=12, rates={'1e-4': {}, '1e-3': {'structured': 151, 'structured_signal': 151}}, sd=0)); ok(r['P1']['claimed_at_rates'] == ['3e-4'], 'a rate at which nothing learns, or nothing changes, is not named')
H = fake(structured_signal=12)
for i in M.REPS:
    for e in H['vit', 'structured-signal', i, M.LR]: e['val_acc'] = min(e['val_acc'], 85.)
ok(A.analyze(H)['P1']['criterion_exceptions'] == [90], 'effect absent at 90% is listed as an exception')
# 3. secondary tests
r = A.analyze(fake(scrambled_high=12, shift_free=12)); ok(r['S1']['verdict'] == r['S2']['verdict'] == sup and abs(r['S1']['level'] - .95) < 1e-9 and abs(r['P1']['level'] - (1 - .05 / 3)) < 1e-9, 'S1 and S2, and the error levels')
r = A.analyze(fake(structured_signal=12)); ok(r['P1']['S3_cnn_lead']['supported'] and 'S3_cnn_lead' not in r['P2'], 'S3 only for supported tests')
r = A.analyze(fake(structured_signal=12, cnn=dict(structured=20, structured_signal=9))); ok(r['P1']['verdict'] == sup and not r['P1']['S3_cnn_lead']['supported'], 'S3 not claimed when the CNN gains as much')
# 4. arithmetic of the bounds against an independent calculation, and flat-epoch counting
d = np.array([-.7, -.5, -.9, -.4, -.65]); t = 2.131847; m, s = d.mean(), math.sqrt(sum((d - d.mean()) ** 2) / 4); lo, hi = A.bounds(d, .05); ok(abs(lo - (m - t * s / 5 ** .5)) < 1e-5 and abs(hi - (m + t * s / 5 ** .5)) < 1e-5, 't bounds (table value 2.1318 for 4 degrees of freedom)')
h = [dict(epoch=k + 1, val_acc=v) for k, v in enumerate((10, 17.9, 18, 20, 23, 23.1, 22, 60, 20, 59))]; ok(A.flat(h) == 4 and A.first(h, 60) == 8 and A.first(h, 70) == 151, 'epochs at 18-23% before the first 60%')
# 5. error rates of the rule (paired log ratios, SD 0.36, n = 15)
g = np.random.default_rng(1); a = .05 / 3; rate = lambda q, w, N=4000: np.mean([A.verdict(x, a)['verdict'] == w for x in math.log(q) + .36 * g.standard_normal((N, 15))])
x = dict(false_support=rate(1, sup), support_at_059=rate(.59, sup), false_ruled_out=rate(2 / 3, out), ruled_out_at_1=rate(1, out)); ok(x['false_support'] < .017 and abs(x['support_at_059'] - .91) < .02 and x['false_ruled_out'] < .023 and abs(x['ruled_out_at_1'] - .97) < .02, f'error rates match the protocol: { {k: round(float(v), 3) for k, v in x.items()} }')
# 6. files: complete batch accepted; missing, altered or cut-short runs refused
def write(o, H, skip=None, change=None):
    for r, h in H.items():
        if r == skip: continue
        f = M.folder(o, *r); os.makedirs(f); arch, arm, i, lr = r; s = M.SETTINGS | dict(arch=arch, seed=i, dataset_seed=100 + i, label_mode=M.mode(arm, i), lr=float(lr), n_classes=10)
        if change and r == change[0]: s |= change[1]; h = change[2](h)
        json.dump(s, open(f + '/result.json', 'w')); json.dump(h, open(f + '/history.json', 'w'))
same = lambda h: h; R0 = M.RUNS[7]; H = fake(structured_signal=12)
with tempfile.TemporaryDirectory() as t: write(t, H); ok(A.analyze(A.load(t)) == A.analyze(H), 'files read back to the same decisions')
for what, kw in (('missing run', dict(skip=R0)), ('other warmup', dict(change=(R0, dict(warmup=0), same))), ('other rate', dict(change=(R0, dict(lr=1e-3), same))), ('cut short', dict(change=(R0, {}, lambda h: h[:-3]))), ('ran past 99%', dict(change=(R0, {}, lambda h: h + [dict(epoch=len(h) + 1, val_acc=99.6)])))):
    with tempfile.TemporaryDirectory() as t:
        write(t, H, **kw)
        try: A.load(t); raise RuntimeError(what)
        except SystemExit: ok(True, f'refused: {what}')
# 7. label tables, checked from the stored tables alone
T = json.load(open(M.HERE + '/plateau_labels.json')); S = [(a, b, r) for a in range(8) for b in range(8) for r in range(4)]; ok(len(T) == 91 and len({tuple(v) for v in T.values()}) == 91 and set(T) == {M.mode(a, i) for a in M.ARMS for i in M.REPS} | {'pl_hash10'}, '91 different tables, 15 per arm')
ok(T['pl_hash10'] == [(2 * a + 4 * b + r) % 10 for a, b, r in S], 'the construction reproduces hash10')
def acc(y, f):
    c = defaultdict(Counter); [c[f(s)].update([v]) for s, v in zip(S, y)]; return sum(max(k.values()) for k in c.values()) / 2.56
ent = lambda z: -sum(c / 256 * math.log2(c / 256) for c in Counter(z).values()); info = lambda y, f, g: ent([(f(s), g(s)) for s in S]) + ent([(v, g(s)) for v, s in zip(y, S)]) - ent([(v, f(s), g(s)) for v, s in zip(y, S)]) - ent([g(s) for s in S])
sh = {k: [info(y, lambda s: s[j], lambda s: s[2]) for j in (0, 1)] for k, y in T.items()}
for k, y in T.items():
    nb = 'nobit' in k; assert set(y) == set(range(0, 10, 2 if nb else 1)) and (nb or all(v % 2 == s[2] % 2 for v, s in zip(y, S))), k
    assert acc(y, lambda s: s[:2]) == (50 if nb else 25) and all(acc(y, f) == (100 if nb and j == 1 else 50) for j, f in enumerate((lambda s: (s[:2], s[2] % 2), lambda s: (s[:2], s[2] // 2), lambda s: (s[:2], s[2] in (0, 3))))), k
    assert max(acc(y, lambda s: (s[0], s[2])), acc(y, lambda s: (s[1], s[2]))) <= 50, k                                           # one shape + relation stays below the 60% criterion
    want = (.5, .5) if 'high' in k else (.062, .312) if 'signal' in k else (.071, .071); assert np.allclose(sorted(sh[k]), want, atol=.012), (k, sh[k])
ok(True, 'signals and partial solutions of every table'); ok(all([v - v % 2 for v in T[M.mode('structured', i)]] == T[M.mode('structured-nobit', i)] for i in M.REPS), 'structured-nobit is structured with the bit removed, replicate by replicate')
ok([sh[M.mode('structured-signal', i)][1] > .2 for i in M.REPS] == [i % 2 == 1 for i in M.REPS], 'informative shape: b in odd, a in even replicates')
# 8. run list
f = M.ROOT + '/outputs_h100/manifests/PLAT_main.txt'; L = [M.line(*r) for r in M.RUNS]; ok(len(L) == len(set(L)) == 154 == 90 + 40 + 24 and all(l.split('--label_mode ')[1].split()[0] in T for l in L), '154 different runs, every table exists')
if os.path.exists(f): ok(open(f).read().splitlines() == L, 'run list on disk matches the code')
print(f'ALL SYNTHETIC CHECKS PASSED ({n})')
