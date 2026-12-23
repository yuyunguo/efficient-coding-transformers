#!/usr/bin/env python
"""Build the run manifest for the H100 (SLURM) batch. One line = one train_v2.py invocation (args only).

Stage A (no dependencies):
  A1  LR checks (seed 42) for the new architectures: MLP, small CNN, ConvNeXt-T, ViT-S.
  A2  Platform rerun of the P2 matrix (seeds 1-5, P2 LRs) with dense checkpoints, so every reported number comes from one
      platform with clean one-run-per-GPU wall-clock, and PR trajectories exist for 5 seeds of every architecture.
  A3  Tokenization controls (seeds 1-5): conv stem with GroupNorm (replaces the BN stem), patch 16; patch 4 seed 42.
  A4  Product-label control: 256 classes (one per scene) on the compositional task, 4 core archs x 5 seeds.
  A5  Second dataset draw (dataset_seed 1), hash10, 4 core archs x seeds 1-3.
  A6  Feature and relational tasks of datasets_v2, 4 core archs x seeds 1-3.
Stage B (after A1): seeds 1-5 for the new architectures at the LR selected from A1 (fewest epochs to 99% val;
  ties -> higher test acc; runs that never reach 99% rank by best val). Grid-edge selections are flagged.

Usage: make_manifest.py A|A1|Arest  > manifest.txt     (A1 = LR checks only, Arest = A2-A6)
       make_manifest.py B --out <outputs root> > manifest_B.txt
"""
import sys, os, json, glob, argparse

COMMON = ('--epochs 150 --patience 0 --opt adamw --wd 0.05 --sched cosine --warmup 10 --clip 1.0 '
          '--dead_epoch 40 --dead_margin 1.0')
# Dense around plateau entry/escape/solution (every epoch to 50), sparse after. 0 = initialization.
SAVE = ','.join(map(str, list(range(0, 51)) + [60, 70, 80, 100, 125, 150]))
# Sparse schedule (the local dim_traj.sh one) for the ~20-30M-param new models, to bound disk (~3 GB per run).
SAVE_SPARSE = '0,1,2,3,4,5,6,8,10,12,14,16,18,20,25,30,35,40,45,50,60,70,80,100,125,150'

# P2 LRs selected by the P1 sweep on seed 42 (audit/results/p1_sweep.json, audit/P1_SWEEP_REPORT.md).
CORE = {  # name: (arch args, lr, tag infix, extra)
    'resnet': ('--arch resnet', '1e-3', '', '--stop_at 100'),
    'cnn': ('--arch cnn', '3e-4', '', ''),
    'vit': ('--arch vit', '3e-4', '', ''),
    'swin': ('--arch swin --abs_pos', '3e-5', 'abspos_', ''),
}
SWIN_MINI = ('--arch swin --abs_pos --model_json swin_mini', '1e-4', 'mini_', '')
# New architectures: LR grids. Large models get 3e-5 too (Swin-T's optimum was 3e-5).
NEW = {
    'mlp': ('--arch mlp', 'mlp_', ['1e-4', '3e-4', '1e-3']),
    'cnn_small': ('--arch cnn --model_json cnn_small', 'small_', ['1e-4', '3e-4', '1e-3']),
    'convnext': ('--arch convnext', 'convnext_', ['3e-5', '1e-4', '3e-4', '1e-3']),
    'vit_s': ('--arch vit --model_json vit_s', 'vits_', ['3e-5', '1e-4', '3e-4', '1e-3']),
}


def line(task, mode, arch_args, lr, tag, seed, extra='', ds=0, save=False):
    """save: False, True (dense SAVE) or 'sparse'."""
    s = f'--task {task} --label_mode {mode} --dataset_seed {ds} {COMMON} {arch_args} --lr {lr} --seed {seed} --tag {tag}'
    if extra: s += ' ' + extra
    if save: s += f' --save_epochs {SAVE_SPARSE if save == "sparse" else SAVE}'
    return s


def stage_a():
    L = []
    # A1: LR checks for new archs (seed 42). Tag _P1_<infix>lr<lr>.
    for name, (aa, inf, grid) in NEW.items():
        for lr in grid:
            L.append(line('compositional', 'hash10', aa, lr, f'_P1_{inf}lr{lr}', 42))
    a1, L = L, []
    # A2: P2 platform rerun with checkpoints. Longest (Swin) first so the tail is short.
    for name in ['swin', 'vit', 'cnn', 'resnet']:
        aa, lr, inf, ex = CORE[name]
        for s in range(1, 6):
            L.append(line('compositional', 'hash10', aa, lr, f'_P2_{inf}lr{lr}', s, ex, save=True))
    aa, lr, inf, ex = SWIN_MINI
    for s in range(1, 6):
        L.append(line('compositional', 'hash10', aa, lr, f'_P2_{inf}lr{lr}', s, ex))
    # A3: tokenization controls (ViT LR 3e-4). Conv-stem GN saves checkpoints (PR trajectory of the hybrid).
    for s in range(1, 6):
        L.append(line('compositional', 'hash10', '--arch vit --model_json vit_convstem_gn', '3e-4', '_P2_convstemgn_lr3e-4', s, save=True))
        L.append(line('compositional', 'hash10', '--arch vit --model_json vit_p16', '3e-4', '_P2_p16_lr3e-4', s))
    L.append(line('compositional', 'hash10', '--arch vit --model_json vit_p4', '3e-4', '_P1_p4_lr3e-4', 42, '--stop_at 99'))
    # A4: product labels (256 classes).
    for name, (aa, lr, inf, ex) in CORE.items():
        for s in range(1, 6):
            L.append(line('compositional', 'product256', aa, lr, f'_P2_{inf}lr{lr}', s, ex))
    # A5: second dataset draw.
    for name, (aa, lr, inf, ex) in CORE.items():
        for s in range(1, 4):
            L.append(line('compositional', 'hash10', aa, lr, f'_P2_{inf}lr{lr}', s, ex, ds=1))
    # A6: feature / relational tasks (their default label modes).
    for task, mode in [('feature', 'shape_orient10'), ('relational', 'relation4')]:
        for name, (aa, lr, inf, ex) in CORE.items():
            for s in range(1, 4):
                L.append(line(task, mode, aa, lr, f'_P2_{inf}lr{lr}', s, ex))
    return a1, L


def epoch_to(hist, t):
    return next((e['epoch'] for e in hist if e['val_acc'] >= t), None)


def stage_b(out):
    L, notes = [], []
    root = f'{out}/compositional__hash10__ds0'
    for name, (aa, inf, grid) in NEW.items():
        cands = []
        for lr in grid:
            d = f'{root}/{aa.split()[1]}_P1_{inf}lr{lr}_seed42'
            if not os.path.exists(f'{d}/result.json'):
                notes.append(f'{name} lr{lr}: missing result'); continue
            r = json.load(open(f'{d}/result.json')); h = json.load(open(f'{d}/history.json'))
            e99 = epoch_to(h, 99)
            best_val = max(e['val_acc'] for e in h)
            cands.append(((0, e99, -r['test_acc']) if e99 else (1, -best_val, 0), lr, e99, best_val))
        if not cands:
            notes.append(f'{name}: no LR results, skipped'); continue
        cands.sort()
        _, lr, e99, bv = cands[0]
        edge = lr in (grid[0], grid[-1])
        notes.append(f'{name}: selected lr {lr} (ep99={e99}, best val {bv:.2f})' + ('  ** GRID EDGE **' if edge else ''))
        for s in range(1, 6):
            L.append(line('compositional', 'hash10', aa, lr, f'_P2_{inf}lr{lr}', s, save=('sparse' if name in ('convnext', 'vit_s') else True)))
    return L, notes


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['A', 'A1', 'Arest', 'B']); ap.add_argument('--out', default='outputs_h100')
    a = ap.parse_args()
    if a.stage != 'B':
        a1, rest = stage_a()
        print('\n'.join({'A': a1 + rest, 'A1': a1, 'Arest': rest}[a.stage]))
    else:
        L, notes = stage_b(a.out)
        for n in notes: print('#', n, file=sys.stderr)
        print('\n'.join(L))
