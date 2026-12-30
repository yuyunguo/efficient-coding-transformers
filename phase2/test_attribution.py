"""Synthetic checks of the attribution and stall decisions, using the exact paths of the run lists."""
import json, os, re, shutil, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_attribution_manifest as M, analyze_attribution as A
def put(out, l, acc, ep=None, n=150):
    g = lambda k: re.search(rf'--{k} (\S+)', l).group(1); d = f'{out}/{g("task")}__{g("label_mode")}__ds0/{g("arch")}{g("tag")}_seed{g("seed")}'; os.makedirs(d, exist_ok=True)
    json.dump(dict(test_acc=acc), open(d + '/result.json', 'w')); json.dump([dict(epoch=e, val_acc=acc if not ep or e >= ep else 20.) for e in range(1, n + 1)], open(d + '/history.json', 'w'))
def world(t, stall):
    out = tempfile.mkdtemp()
    for l in M.main_list():
        tag, a = re.search(r'--tag _(\S+)', l).group(1), re.search(r'--arch (\S+)', l).group(1)
        put(out, l, stall.get(tag[2:], 98.6) if tag[0] == 'S' else t.get((tag[:2], a), 81.5 if tag[:2] != 'A3' else 20.), 30)
    return out
gap = {('A1', 'vit'): 17., ('A1', 'swin'): 14., ('A4', 'swin'): 10.}
o = world(gap, {'do0': 99.6}); R = A.main(o); assert R['claim_holds'] and R['attribution']['vit']['cause'].startswith('too little') and R['attribution']['swin']['cause'].startswith('optimizer') and R['stall_explained_by'] == ['do0']
os.remove(f'{o}/compositional_v1__hash10__ds0/vit_A4_seed3/result.json')
try: A.main(o); raise AssertionError
except SystemExit as e: assert 'Incomplete' in str(e)
shutil.rmtree(o)
o = world({**gap, ('A2', 'swin'): 22., ('A2', 'vit'): 30., ('A4', 'vit'): 25.}, {})
try: A.main(o); raise AssertionError
except SystemExit as e: assert 'rescue' in str(e)
for n, best in (('vit', '3e-4'), ('swin', '1e-4')):
    for lr in M.GRID[n]: put(o, M.cur(n, 'compositional_v1', lr, f'_AR_lr{lr}', 42), 81. if lr == best else 40., 20)
try: A.main(o); raise AssertionError
except SystemExit as e: assert 'swin' in str(e) and 'repeat' in str(e)
for s in M.SEEDS: put(o, M.cur('swin', 'compositional_v1', '1e-4', '_A2_lr1e-4', s), 81.)
R = A.main(o); assert not R['claim_holds'] and R['attribution']['vit']['cause'].startswith('also needed') and R['attribution']['swin']['after_retuning'] and R['stall_explained_by'].startswith('none'); shutil.rmtree(o)
o = world({**gap, ('A3', 'vit'): 99.}, {}); R = A.main(o); assert R['claim_holds'] and R['attribution']['vit']['new_generator_alone_sufficient'] and not R['attribution']['swin']['new_generator_alone_sufficient']; shutil.rmtree(o)
o = world({**gap, ('A2', 'cnn'): 90.}, {}); R = A.main(o); assert not R['claim_holds'] and R['above_ceiling_check'] == ['A2/cnn']; shutil.rmtree(o)
o = world({**gap, ('A2', 'vit'): 30.}, {})                                  # A4 reaches although A2 fails, also after the rate check
for lr in M.GRID['vit']: put(o, M.cur('vit', 'compositional_v1', lr, f'_AR_lr{lr}', 42), 81. if lr == '3e-4' else 40., 20)
R = A.main(o); assert R['claim_holds'] and not R['attribution']['vit']['after_retuning']; shutil.rmtree(o)
print('ALL SYNTHETIC CHECKS PASSED')
