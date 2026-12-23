"""Synthetic check: build result files at the exact paths K2 will write (parsed from the manifest), with known truths."""
import sys, os, json, re, tempfile, shutil, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_confirm_manifest as M, analyze_confirm as A
rng = np.random.default_rng(1); out = tempfile.mkdtemp()
GAP = {'resnet': 1, 'cnn': 1, 'convnext': 5, 'convstem': 30, 'swin': 1, 'vit': 30}     # truth, points
E99 = {('vit', 'hash10'): 50, ('convstem', 'hash10'): 17, ('cnn', 'hash10'): 13, ('swin', 'hash10'): 30, ('vit', 'lut10'): 22, ('cnn', 'lut10'): 999}
dirs = []
for n, l in M.main_batch({k: v[1] for k, v in M.A.items()}):
    g = lambda k: re.search(rf'--{k} (\S+)', l).group(1)
    mode, tag, arch, s = g('label_mode'), g('tag'), g('arch'), int(g('seed'))
    d = f'{out}/compositional__{mode}__ds{g("dataset_seed")}/{arch}{tag}_seed{s}'; os.makedirs(d); dirs.append(d)
    e = E99.get((n, mode[:5] if mode.startswith('lut') else mode), 10) * rng.uniform(.85, 1.15); e50 = e / 2; r = {}
    if 'auxshape' in tag: e50 = 6 * rng.uniform(.9, 1.1)
    if 'auxpos' in tag: e50 = (24 if n != 'cnn' else 6) * rng.uniform(.9, 1.1)             # truth: specific in vit/swin, not cnn
    if mode == 'factored':
        for w in ('final', 'best'):
            f = lambda j: dict(joint=j, shapeA=j, shapeB=j, relation=99.)
            r[f'{w}_seen_test'] = f(99 + rng.normal(0, .2))
            for k in ('pair', 'triple'): r[f'{w}_held_{k}'] = f(99 - (0 if 'ref' in tag else GAP[n]) + rng.normal(0, .5))
        if n == 'swin' and 'ref' in tag: r['final_held_triple']['joint'] = 80.                 # truth: triple not testable for swin
    h = [dict(epoch=x, val_acc=20 + 35 * (x >= e50) + 44.5 * (x >= e), **({'aux_val_acc_x': 99.} if 'aux' in tag else {})) for x in range(1, 151)]
    json.dump(r, open(d + '/result.json', 'w')); json.dump(h, open(d + '/history.json', 'w'))
R = A.main(out)
assert R['F1']['claim'] and R['F2']['claim'] and R['F2']['solved_lut10'] == {'vit': 10, 'cnn': 0}
assert {n: r['decision'] for n, r in R['F3_pair'].items()} == dict(resnet='generalizes', cnn='generalizes', convnext='unresolved', convstem='does not', swin='generalizes', vit='does not')
assert R['F3_triple']['swin']['decision'] == 'not testable'
assert [R['F4'][n]['claim'] for n in ('vit', 'swin', 'cnn')] == [True, True, False]
x = next(d for d in dirs if '_ds101'.replace('_', '__', 1) in d or 'ds101' in d); os.remove(x + '/result.json')
try: A.main(out); raise AssertionError('accepted an incomplete batch')
except SystemExit as e: print('incomplete batch refused:', e)
shutil.rmtree(out); print('ALL SYNTHETIC CHECKS PASSED')
