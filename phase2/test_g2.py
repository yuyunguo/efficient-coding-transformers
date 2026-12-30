"""Synthetic checks: writes results at the exact paths train_v2.py uses (parsed from the run lists), with known truths."""
import json, os, re, shutil, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_g2_manifest as M, analyze_g2 as A

def hist(e99, best=100., eps=None):
    eps = dict(eps or {}); eps[99] = e99
    return [dict(epoch=x, val_acc=max([20.] + [q + .2 for q, e in eps.items() if e and x >= e] + ([best] if e99 and x >= e99 else []))) for x in range(1, 151)]
def put(out, line, h, r):
    g = lambda k: re.search(rf'--{k} (\S+)', line).group(1)
    d = f'{out}/{g("task")}__{g("label_mode")}__ds{g("dataset_seed")}/{g("arch")}{g("tag")}_seed{g("seed")}'; os.makedirs(d)
    json.dump(h, open(d + '/history.json', 'w')); json.dump(r, open(d + '/result.json', 'w')); return d

# --- selection rule
assert M.pick({'1e-4': hist(30), '3e-4': hist(20), '1e-3': hist(25)}) == '3e-4'
assert M.pick({'1e-4': hist(9), '3e-4': hist(9), '1e-3': hist(9)}) == '3e-4'                                  # all tied
assert M.pick({'1e-4': hist(30), '3e-4': hist(9), '1e-3': hist(9)}) == '3e-4' and M.pick({'1e-4': hist(8), '3e-4': hist(8), '1e-3': hist(9)}) == '1e-4'
assert M.pick({'1e-3': hist(9), '3e-3': hist(9), '3e-4': hist(12), '1e-4': hist(20)}) == '1e-3'               # numeric, not text order
assert M.pick({'1e-4': hist(None, eps={97: 40}), '3e-4': hist(None, eps={98: 60}), '1e-3': hist(None, eps={95: 9})}) == '3e-4'  # none solved

def lr_stage(out, task, e, best=None):
    """e(n, t, lr) -> ep99; writes the check, the extension it asks for, and returns the main run lists."""
    spec = {}
    for n in M.ARCH:
        for t in M.TYPES:
            for lr in M.GRID: put(out, M.lr_line(task, n, t, lr), hist(None, eps={90: 50}) if best else hist(e(n, t, lr)), {})
    _, _, ext = M.select(out, task, False)
    for n, t, lr in ext: put(out, M.lr_line(task, n, t, lr), hist(None, eps={90: 50}) if best else hist(e(n, t, lr)), {})
    sel, notes, _ = M.select(out, task, True); return sel, ext

def world(truth, task='compositional_g2'):
    out = tempfile.mkdtemp(); rng = np.random.default_rng(3)
    f = {'1e-4': 1.5, '3e-4': 1., '1e-3': 1.2, '3e-3': 1.4, '3e-5': 2.}
    e = lambda n, t, lr: round(20 * (f[lr] if (n, t) != ('cnn', 'lut') else {'1e-4': 1.5, '3e-4': 1.2, '1e-3': 1.}.get(lr, 1.3)))   # cnn/lut prefers 1e-3
    sel, ext = lr_stage(out, task, e); assert ext == [('cnn', 'lut', '3e-3')] and sel['cnn/lut'] == '1e-3' and sel['vit/hash10'] == '3e-4'
    sel.pop('_best_structured'); os.makedirs(out + '/manifests'); json.dump(dict(task=task, rates=sel), open(out + '/manifests/G2_rates.json', 'w'))
    L, F = M.main_batch(task, sel); assert len(F) == 10; last = None
    for l in L + F:
        n = 'do0' if 'do0_' in l else 'convstem' if 'convstemgn' in l else 'vit' if '--arch vit' in l else 'cnn'
        t = 'lut' if 'lut10g' in l else re.search(r'--label_mode (\S+)', l).group(1); j = lambda x: x and max(1, round(x * rng.uniform(.93, 1.07)))
        r = dict(test_acc=99.)
        if t == 'factored':
            gap = 0 if '--holdout_ref' in l else truth['gap'][n]; v = lambda x: dict(joint=x, shapeA=x, shapeB=x, relation=99.)
            r.update(final_seen_test=v(truth.get('seen', 99) + rng.normal(0, .2)), final_held_pair=v(99 - gap + rng.normal(0, .3))); h = hist(10)
        else: x = truth[n, t]; h = hist(j(x[99]), eps={q: j(y) for q, y in x.items() if q != 99})
        last = put(out, l, h, r)
    return out, last

lin = lambda e: {50: e / 2, 90: e * .7, 95: e * .8, 97: e * .9, 98: e * .95, 99: e}
base = {('vit', 'hash10'): lin(50), ('convstem', 'hash10'): lin(18), ('cnn', 'hash10'): lin(14), ('do0', 'hash10'): lin(14), ('convstem', 'lut'): lin(15),
        ('vit', 'lut'): lin(23), ('cnn', 'lut'): {50: 4, 90: 6, 95: 18, 97: 22, 98: 30, 99: None}, ('do0', 'lut'): lin(25), 'gap': dict(vit=30, convstem=5, cnn=1)}
out, last = world(base); R = A.main(out)
assert R['T1']['result'] == 'replicated' and R['T2']['result'] == 'crossover' and R['T2']['step2'] == dict(cnn_first_at_90=True, vit_first_at_95=False) and R['T2_dropout']['stall_attributed_to_dropout']
assert {n: r['result'] for n, r in R['T3'].items()} == dict(vit='does not', convstem='unresolved', cnn='generalizes')
os.remove(last + '/result.json')
try: A.main(out); raise AssertionError('incomplete batch accepted')
except SystemExit as x: assert 'Incomplete' in str(x)
shutil.rmtree(out)

alt = dict(base, seen=90); alt[('convstem', 'hash10')] = lin(45); alt[('cnn', 'lut')] = {50: 10, 90: 30, 95: 60, 99: None}; alt[('do0', 'lut')] = alt[('cnn', 'lut')]
out, _ = world(alt, 'compositional_g2n0'); R = A.main(out)
assert R['T1']['result'] == 'smaller than claimed or absent' and R['T2']['result'] == 'reversal' and not R['T2_dropout']['stall_attributed_to_dropout'] and all(r['result'] == 'not testable' for r in R['T3'].values()); shutil.rmtree(out)

rev = dict(base); rev[('convstem', 'hash10')] = lin(80); rev[('cnn', 'hash10')] = lin(70); out, _ = world(rev); R = A.main(out)
assert R['T1']['result'] == 'smaller than claimed; reversed' and R['T2']['result'] == 'no reversal claimed' and R['T2']['step2'] == 'not tested'; shutil.rmtree(out)

easy = dict(base); easy[('vit', 'hash10')] = lin(9); easy[('convstem', 'hash10')] = lin(4); out, _ = world(easy); assert A.main(out)['T1']['result'] == 'not testable (too easy)'; shutil.rmtree(out)

out = tempfile.mkdtemp(); sel, _ = lr_stage(out, 'compositional_g2', None, best=True); assert sel['_best_structured'] < 95; shutil.rmtree(out)      # too hard -> fallback
print('ALL SYNTHETIC CHECKS PASSED')
