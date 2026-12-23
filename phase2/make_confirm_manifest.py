#!/usr/bin/env python
"""Confirmatory batch (see CONFIRMATORY_PROTOCOL.md). Replicate i = 1..10 uses training seed i, a fresh stimulus draw
(dataset_seed 100+i, never used before) and, for held-out combinations, cell rotation k = i % 4.

  make_confirm_manifest.py lr            -> K1 (LR check, seed 42, dataset_seed 100; selection on SEEN validation only)
  make_confirm_manifest.py main --out O  -> K2 (all confirmatory arms; needs K1 finished)
ConvNeXt lines go to separate *_bf16.txt files (submit those with ECT_AMP=bf16)."""
import sys, os, json, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'cluster'))
import make_manifest as m

NODEAD = m.COMMON.split(' --dead_epoch')[0]
A = {  # name: (args, hash10-selected LR, tag infix, factored LR grid)
    'swin': ('--arch swin --abs_pos', '3e-5', 'abspos_', ['1e-5', '3e-5', '1e-4']),
    'convnext': ('--arch convnext', '3e-4', 'convnext_', ['1e-4', '3e-4', '1e-3']),
    'convstem': ('--arch vit --model_json vit_convstem_gn', '3e-4', 'convstemgn_', ['1e-4', '3e-4', '1e-3']),
    'vit': ('--arch vit', '3e-4', '', ['1e-4', '3e-4', '1e-3']),
    'cnn': ('--arch cnn', '3e-4', '', ['1e-4', '3e-4', '1e-3']),
    'resnet': ('--arch resnet', '1e-3', '', ['3e-4', '1e-3', '3e-3']),
}
REPS = range(1, 11)


def line(name, mode, lr, tag, seed, ds, extra='', dead=False):
    return (f'--task compositional --label_mode {mode} --dataset_seed {ds} {m.COMMON if dead else NODEAD} '
            f'{A[name][0]} --lr {lr} --seed {seed} --tag {tag} {extra}').strip()


def lr_check():
    return [(n, line(n, 'factored', lr, f'_K1_{A[n][2]}pair_lr{lr}', 42, 100, '--holdout pair')) for n in A for lr in A[n][3]]


def select(out):
    """Fewest epochs to 99% joint SEEN validation accuracy; else highest best seen val. Held-out numbers are not read."""
    sel, notes = {}, []
    for n, (aa, _, inf, grid) in A.items():
        c = []
        for lr in grid:
            d = f'{out}/compositional__factored__ds100/{aa.split()[1]}_K1_{inf}pair_lr{lr}_seed42/history.json'
            h = json.load(open(d))                       # a missing run is an error, not a silent skip
            e, b = m.epoch_to(h, 99), max(x['val_acc'] for x in h)
            c.append(((0, e, -b) if e else (1, -b, 0), lr, e, b))
        _, lr, e, b = min(c); sel[n] = lr
        notes.append(f'{n}: lr {lr} ep99={e} best_seen_val={b:.2f}' + ('  ** GRID EDGE: extend before K2 **' if lr in (grid[0], grid[-1]) else ''))
    return sel, notes


def main_batch(sel):
    L = []
    for n in A:                                          # F3: held-out combinations + all-combinations reference
        for i in REPS:
            for arm, ex in (('pair', '--holdout pair'), ('triple', '--holdout triple'), ('ref', '--holdout_ref')):
                L.append((n, line(n, 'factored', sel[n], f'_K2_{A[n][2]}{arm}_lr{sel[n]}', i, 100 + i, ex)))
    for n in ('swin', 'convstem', 'vit', 'cnn'):         # F1 and the controls of F4
        for i in REPS: L.append((n, line(n, 'hash10', A[n][1], f'_K2_{A[n][2]}lr{A[n][1]}', i, 100 + i)))
    for n in ('vit', 'cnn'):                             # F2: a fresh random label table per replicate
        for i in REPS: L.append((n, line(n, f'lut10s{i}', A[n][1], f'_K2_lr{A[n][1]}', i, 100 + i)))
    for n in ('swin', 'vit', 'cnn'):                     # F4: shapes vs an informative non-shape target
        for aux, t in (('shapes', 'auxshape'), ('position', 'auxpos')):
            for i in REPS: L.append((n, line(n, 'hash10', A[n][1], f'_K2_{A[n][2]}{t}1.0_lr{A[n][1]}', i, 100 + i, f'--aux {aux} --aux_weight 1.0')))
    for n, reg in (('swin', 'cap'), ('vit', 'cap'), ('cnn', 'up')):   # E1 (exploratory): the missing PR directions, original draw
        for lam in ('0.05', '0.2'):
            for i in range(1, 6): L.append((n, line(n, 'hash10', A[n][1], f'_K2_{A[n][2]}pr{reg}{lam}_lr{A[n][1]}', i, 0, f'--pr_reg {reg} --pr_lambda {lam}', dead=True)))
    return L


def write(out, name, L):
    os.makedirs(f'{out}/manifests', exist_ok=True)
    for suf, keep in (('', lambda n: n != 'convnext'), ('_bf16', lambda n: n == 'convnext')):
        x = [l for n, l in L if keep(n)]
        open(f'{out}/manifests/{name}{suf}.txt', 'w').write('\n'.join(x) + '\n'); print(f'{out}/manifests/{name}{suf}.txt', len(x))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['lr', 'main']); ap.add_argument('--out', default='outputs_h100')
    a = ap.parse_args()
    if a.stage == 'lr': write(a.out, 'K1_lr', lr_check())
    else:
        sel, notes = select(a.out); print('\n'.join(notes)); open(f'{a.out}/manifests/K1_selection.txt', 'w').write('\n'.join(notes) + '\n')
        if any('GRID EDGE' in n for n in notes): sys.exit('Selected LR on a grid edge: extend the grid first.')
        write(a.out, 'K2_main', main_batch(sel))
