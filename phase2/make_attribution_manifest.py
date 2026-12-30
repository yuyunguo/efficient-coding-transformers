#!/usr/bin/env python
"""Run lists for ATTRIBUTION_PROTOCOL.md: 'main' -> ATTR_main.txt (75 runs); 'rescue' -> ATTR_rescue.txt (rate check, only for a transformer that
fails arm A2); 'repeat' -> ATTR_repeat.txt (A2 at the rate that check selects, if it differs)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_confirm_manifest as M
ARCH = {'cnn': ('--arch cnn', '3e-4', ''), 'vit': ('--arch vit', '3e-4', ''), 'swin': ('--arch swin --abs_pos', '3e-5', 'abspos_')}
GRID = {'vit': ['1e-4', '3e-4', '1e-3'], 'swin': ['1e-5', '3e-5', '1e-4']}
SEEDS, CEIL, TOL = range(1, 6), 81.63, 2.0
STALL = {'ep450': ('--epochs 450', '3e-4', ''), 'do0': ('--epochs 150', '3e-4', '--model_json cnn_do0'), 'lr1e-4': ('--epochs 150', '1e-4', ''), 'lr1e-3': ('--epochs 150', '1e-3', '')}
CUR = M.NODEAD                                         # main-study training: 150 epochs, AdamW, cosine, warmup 10, clip 1.0
ORIG = '--epochs 100 --patience 20'                    # everything else defaults to the first study's per-architecture settings
LONG = '--epochs 300 --patience 0'
def cur(n, task, lr, tag, s): return f'--task {task} --label_mode hash10 --dataset_seed 0 {CUR} {ARCH[n][0]} --lr {lr} --seed {s} --tag {tag}'
def orig(n, task, tr, tag, s): return f'--task {task} --label_mode hash10 --dataset_seed 0 {tr} --arch {n} --seed {s} --tag {tag}'


def main_list():
    L = [orig(n, 'compositional_v1', ORIG, '_A1', s) for n in ARCH for s in SEEDS]
    L += [cur(n, 'compositional_v1', ARCH[n][1], f'_A2_lr{ARCH[n][1]}', s) for n in ARCH for s in SEEDS]
    L += [orig(n, 'compositional', ORIG, '_A3', s) for n in ARCH for s in SEEDS]
    L += [orig(n, 'compositional_v1', LONG, '_A4', s) for n in GRID for s in SEEDS]
    for k, (e, lr, x) in STALL.items():
        base = CUR.replace('--epochs 150', e); assert e in base
        L += [f'--task compositional --label_mode lut10 --dataset_seed 0 {base} --arch cnn --lr {lr} --seed {s} --tag _S_{k} {x}'.strip() for s in SEEDS]
    assert len(L) == 75 == len(set(L)); return L


def path(out, task, mode, arch, tag, s): return f'{out}/{task}__{mode}__ds0/{arch}{tag}_seed{s}'
def result(out, *a): return json.load(open(path(out, *a) + '/result.json'))
def history(out, *a): return json.load(open(path(out, *a) + '/history.json'))
def reaches(acc, ceil=CEIL): return sum(x >= ceil - TOL for x in acc) >= 4
def a2(out, n, lr=None): lr = lr or ARCH[n][1]; return [result(out, 'compositional_v1', 'hash10', n, f'_A2_lr{lr}', s)['test_acc'] for s in SEEDS]
def failed(out): return [n for n in GRID if not reaches(a2(out, n))]


def pick(H):
    """Fewest epochs to the ceiling minus 2 points in validation, else highest best validation accuracy; exact ties -> lower rate."""
    K = {}
    for lr, h in H.items():
        assert len(h) == 150; e, b = M.m.epoch_to(h, CEIL - TOL), max(x['val_acc'] for x in h); K[lr] = (0, e, -b) if e else (1, -b, 0)
    return min(H, key=lambda r: (K[r], float(r)))


def rescue_rate(out, n): return pick({lr: history(out, 'compositional_v1', 'hash10', n, f'_AR_lr{lr}', 42) for lr in GRID[n]})


if __name__ == '__main__':
    st, out = sys.argv[1], 'outputs_h100' if len(sys.argv) < 3 else sys.argv[2]
    if st == 'main': L = main_list()
    elif st == 'rescue': L = [cur(n, 'compositional_v1', lr, f'_AR_lr{lr}', 42) for n in failed(out) for lr in GRID[n]]
    elif st == 'repeat':
        L = []
        for n in failed(out):
            lr = rescue_rate(out, n); print(n, 'selected', lr); L += [cur(n, 'compositional_v1', lr, f'_A2_lr{lr}', s) for s in SEEDS] if lr != ARCH[n][1] else []
    else: sys.exit(__doc__)
    os.makedirs(f'{out}/manifests', exist_ok=True); open(f'{out}/manifests/ATTR_{st}.txt', 'w').write(''.join(x + '\n' for x in L)); print(f'ATTR_{st}.txt', len(L))
