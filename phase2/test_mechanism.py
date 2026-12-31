"""Synthetic tests of the mechanism batch: network parts, run lists, rate choice, decisions, refusals. No training results are read. CPU, under a minute."""
import json, os, sys, tempfile
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_mechanism as A, make_mechanism_manifest as M
import train_mechanism as W
from models.modular_vit import ModularViT, make_stem
torch.set_num_threads(4); n = 0
def ok(c, what):
    global n; assert c, what; n += 1; print('ok', what)
# 1. the network: only the named part differs
P = lambda m: sum(p.numel() for p in m.parameters()); N = {a: ModularViT(*a) for a in M.TUNED + M.LOCAL}
ok({s: P(make_stem(s, 96)) for s in M.STEMS} == dict(patch=6240, patch_loud=6240, overlap=21696, deep=33088, conv_nonorm=74208, conv=74400), 'tokenizer parameters as in the protocol')
ok([P(N['patch', m].blocks[0].mix) for m in ('attn', 'local', 'conv')] == [36960, 36960, 37032] and len({P(N[a]) - P(N[a].stem) - 6 * P(N[a].blocks[0].mix) for a in N}) == 1, 'mixer parameters as in the protocol; everything else equal')
def seen(f, shape, at, seed=0):
    torch.manual_seed(seed); x = torch.randn(shape, requires_grad=True); f(x)[at].sum().backward(); return x.grad[0].abs().sum(0 if x.grad.dim() == 4 else -1) > 0
for s, k in (('patch', 8), ('patch_loud', 8), ('overlap', 15), ('deep', 8), ('conv_nonorm', 15)): g = seen(make_stem(s, 96), (1, 1, 128, 128), (0, slice(None), 8, 8)); assert g.any(1).sum() == g.any(0).sum() == k, s
ok(seen(make_stem('conv', 96), (1, 1, 128, 128), (0, slice(None), 8, 8)).all(), 'pixels seen by a token: 8, 8, 15, 8, 15 and, with GroupNorm, all')
S = {m: seen(N['patch', m].blocks[0].mix, (1, 256, 96), (0, 8 * 16 + 5)) for m in ('attn', 'local', 'conv')}; ok(S['attn'].all() and S['local'].sum() == 49 and (S['local'] == S['conv']).all(), 'attention sees 256 tokens; local attention and convolution see the same 49')
c = seen(N['patch', 'local'].blocks[0].mix, (1, 256, 96), (0, 0)); ok(c.sum() == 16 and (c == seen(N['patch', 'conv'].blocks[0].mix, (1, 256, 96), (0, 0))).all(), 'the same neighbourhood at the corner of the image')
torch.manual_seed(3); a = make_stem('patch', 96); torch.manual_seed(3); b = make_stem('patch_loud', 96); ok(torch.allclose(b.weight, 3.44 * a.weight) and torch.equal(a.bias, b.bias), 'loud patch is the patch tokenizer with larger weights')
cfg = W.T.build_cfg('compositional', 'vit', 10, 128); cfg['model'].update(W.T.PRESETS['mod_overlap_attn']); torch.manual_seed(5); m1 = W.get_model(cfg); torch.manual_seed(5); m2 = ModularViT('overlap', 'attn'); ok(all(torch.equal(p, q) for p, q in zip(m1.parameters(), m2.parameters())), 'the training wrapper builds the intended network')
cfg = W.T.build_cfg('compositional', 'vit', 10, 128); cfg['model'].update(W.T.PRESETS['vit_convstem_gn']); ok(P(W.get_model(cfg)) == 769642 and type(W.get_model(cfg)).__name__ == 'VisionTransformer', "Part B still uses the paper's models")
# 2. choice of rates
ok(M.pick({'1e-4': [30, 30], '3e-4': [30, 30], '1e-3': [40, 40]}) == '1e-4' and M.pick({'1e-4': [10, 40], '3e-4': [22, 22], '1e-3': [151, 5]}) == '1e-4', 'lowest geometric mean, ties to the lower rate')
ok(M.extension({('patch', 'attn'): {'1e-4': [9], '3e-4': [10], '1e-3': [11]}, ('conv', 'attn'): {'1e-4': [9], '3e-4': [8], '1e-3': [11]}, ('B5', 'vit'): {'0.01': [9], '0.03': [8], '0.1': [7]}}) == {('patch', 'attn'): ('3e-5',), ('B5', 'vit'): ('0.3',)}, 'one further rate only when an end of the range wins')
# 3. synthetic batches on disk
def write(out, q, e):
    s = M.spec(q); d = M.folder(out, q); os.makedirs(d, exist_ok=True); dead = s['dead'] and e > 150; L = s['dead'] if dead else min(e, s['epochs']); h = [dict(epoch=k, val_acc=10. if dead else 99.2 if k >= e else 92. if k >= .8 * e else 55. if k >= .5 * e else 20.) for k in range(1, L + 1)]
    json.dump(dict(epochs_budget=s['epochs'], opt=s['opt'], wd=s['wd'], warmup=s['warmup'], arch=s['arch'], lr=float(s['lr']), seed=s['seed'], dataset_seed=s['draw'], model_json=s['model_json'], dead_epoch=s['dead'], dead=bool(dead), label_mode='hash10', patience=0, clip=1.0, sched='cosine', stop_at=99.0, aux='none', pr_reg='none', n_classes=10), open(d + '/result.json', 'w')); json.dump(h, open(d + '/history.json', 'w'))
BASE = {('patch', 'attn'): 50, ('patch_loud', 'attn'): 50, ('overlap', 'attn'): 50, ('deep', 'attn'): 50, ('conv_nonorm', 'attn'): 17, ('conv', 'attn'): 17, ('patch', 'conv'): 50, ('conv', 'conv'): 50, ('patch', 'local'): 50, ('conv', 'local'): 17}
def batch(out, ep={}, B={}, best={}, sd=.08, seed=0):
    g = np.random.default_rng(seed); m = BASE | ep; z = lambda c: max(2, round(float(c * np.exp(g.normal(0, sd)))))
    def tune(q): r = best.get(q[1], '3e-4' if q[0] == 'A' else '0.03'); x = float(q[2]) / float(r); return 151 if x > 5 else z(30 * (1 + abs(np.log(x))))
    for q in M.tune_runs(): write(out, q, tune(q))
    for q in M.tune_runs(M.extension(M.table(out, M.tune_runs()))): write(out, q, tune(q))
    R, T, X = M.choose(out)
    for q in M.main_runs(R): write(out, q, z(m[q[1]]) if q[0] == 'A' else B.get(q[1], {'cnn': 13, 'vit': 50, 'convstem': 17}[q[1][1]]) if q[1] in B else z({'cnn': 13, 'vit': 50, 'convstem': 17}[q[1][1]]))
def run(**k):
    with tempfile.TemporaryDirectory() as t: batch(t, **k); return A.analyze(*A.load(t))
V = lambda r: [r[k]['verdict'] for k in A.TESTS]
r = run(); ok(r['gate']['verdict'] == 'faster' and V(r) == ['similar'] * 6, 'nothing but overlap with depth helps -> all similar'); ok(r['B: cnn before vit'] == r['B: convstem before vit'] == 'holds in all five recipes', 'both orders hold')
for ep, k, v in (({('patch', 'conv'): 20, ('conv', 'conv'): 20}, 'M1', 'faster'), ({('patch', 'conv'): 110, ('conv', 'conv'): 110}, 'M1', 'slower'), ({('conv', 'conv'): 18}, 'M2', 'faster'), ({('patch_loud', 'attn'): 20, ('overlap', 'attn'): 20, ('deep', 'attn'): 20}, 'S1', 'faster'), ({('overlap', 'attn'): 20}, 'S2', 'faster'), ({('deep', 'attn'): 151}, 'S3', 'slower'), ({('conv_nonorm', 'attn'): 48}, 'S4', 'faster')):
    r = run(ep=ep); ok(r[k]['verdict'] == v and r[k]['say'] == A.SAY[k][v], f'{k} {v}: {r[k]["say"][:60]}')
r = run(ep={('patch', 'conv'): 8, ('conv', 'conv'): 8}); ok(r['M2']['verdict'] == 'too fast to tell' and r['M2']['say'] == A.OPEN and r['M1']['verdict'] == 'faster', 'a fast reference is not called similar')
r = run(ep={('conv', 'attn'): 48}); ok(V(r)[2:] == ['not tested'] * 4 and V(r)[:2] == ['similar'] * 2, 'no tokenizer effect -> S tests closed, M tests still made')
r = run(ep={('overlap', 'attn'): 40}, sd=.35, seed=2); ok(r['S2']['verdict'] == 'unresolved' and r['S2']['say'] == A.OPEN, 'a moderate effect is unresolved')
r = run(best={('patch', 'attn'): '3e-5', ('B5', 'vit'): '0.3'}); ok(r['rates']['patch/attn'] == dict(rate='3e-5', end_of_range=True) and r['rates']['B5/vit']['rate'] == '0.3' and r['rates']['conv/attn'] == dict(rate='3e-4', end_of_range=False), 'extension runs are used and an end-of-range choice is flagged')
r = run(B={('B2', 'cnn'): 76, ('B2', 'vit'): 76, ('B1', 'convstem'): 50, ('B1', 'vit'): 50}); ok(r['B: cnn before vit'] == 'exceptions: B2' and r['B: convstem before vit'] == 'exceptions: B1', 'both unsolved, or equal, does not count in favour')
# 4. refusals
def refuse(what, f):
    with tempfile.TemporaryDirectory() as t:
        batch(t); f(t)
        try: A.load(t)
        except SystemExit: ok(True, 'refused: ' + what); return
        raise AssertionError(what)
R0 = {a: '3e-4' for a in M.TUNED} | {('B5', m): '0.03' for m in M.MODELS}; q = M.main_runs(R0)[3]
def edit(t, f): p = M.folder(t, q) + '/' + f[0]; x = json.load(open(p)); f[1](x); json.dump(x, open(p, 'w'))
refuse('missing run', lambda t: os.remove(M.folder(t, q) + '/result.json')); refuse('other warmup', lambda t: edit(t, ('result.json', lambda x: x.update(warmup=0)))); refuse('other network', lambda t: edit(t, ('result.json', lambda x: x.update(model_json='mod_conv_attn')))); refuse('cut short', lambda t: edit(t, ('history.json', lambda x: x.pop())))
# 5. error rates, SD 0.37, n = 15
g = np.random.default_rng(1); f = lambda q, w, a, k=3000: np.mean([A.verdict(np.log(q) + .37 * g.standard_normal(15), a, [50])['verdict'] == w for _ in range(k)])
x = [f(1, 'faster', .05 / 8), f(.6, 'faster', .05 / 8), f(1, 'similar', .05 / 8), f(2 / 3, 'similar', .05 / 8)]; ok(x[0] < .00625 and abs(x[1] - .865) < .025 and abs(x[2] - .79) < .03 and x[3] < .013, f'error rates match the protocol: {[round(float(v), 3) for v in x]}')
# 6. lists
L = M.tune_runs(); K = M.main_runs(R0); ok(len(L) == 90 and len(K) == 215 and sum(q[0] == 'A' for q in L) == 72 and sum(q[0] == 'A' for q in K) == 140, '72 + 140 runs in Part A, 18 + 75 in Part B'); ok({(q[3], q[4]) for q in K} == {(i, 100 + i) for i in range(1, 16)} and {q[4] for q in L} == {97}, 'tuning and main runs share no seed and no draw')
print(f'ALL SYNTHETIC CHECKS PASSED ({n})')
