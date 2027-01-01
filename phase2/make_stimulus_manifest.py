#!/usr/bin/env python
"""Run list for STIMULUS_PROTOCOL.md -> phase2/STIM_main.txt (147 runs). A run is (architecture, arm, replicate, rate, epochs)."""
import os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
ARMS = ('initial', 'clear', 'bright', 'repaired', 'nobright', 'repaired_conflict', 'clear_conflict')             # arms 1 to 7
CNN_ARMS, RATE_ARMS = ('clear', 'bright', 'nobright', 'repaired_conflict', 'clear_conflict'), ('clear', 'bright')
REPS, CNN_REPS, RATE_REPS, LONG_REPS, LR, RATES, LONG = range(1, 16), range(1, 6), range(1, 4), range(1, 6), '3e-4', ('1e-4', '1e-3'), 450
CEIL = {a: 81.63 if a == 'initial' or 'conflict' in a else 100. for a in ARMS}; STOP = {a: round(c - 2, 2) for a, c in CEIL.items()}
SETTINGS = dict(patience=0, opt='adamw', wd=.05, sched='cosine', warmup=10, clip=1.0, dead_epoch=0, aux='none', pr_reg='none', abs_pos=False, model_json=None, n_classes=10, label_mode='hash10')
RUNS = [('vit', a, i, LR, 150) for a in ARMS for i in REPS] + [('cnn', a, i, LR, 150) for a in CNN_ARMS for i in CNN_REPS] + [('vit', a, i, r, 150) for r in RATES for a in RATE_ARMS for i in RATE_REPS] + [('vit', 'clear', i, LR, LONG) for i in LONG_REPS]
tag = lambda lr, ep: f'_ST{ep if ep != 150 else ""}_lr{lr}'
def line(arch, arm, i, lr, ep): return f'--task stim_{arm} --label_mode hash10 --dataset_seed {300 + i} --epochs {ep} --patience 0 --opt adamw --wd 0.05 --sched cosine --warmup 10 --clip 1.0 --stop_at {STOP[arm]} --arch {arch} --lr {lr} --seed {i} --tag {tag(lr, ep)}'
folder = lambda out, arch, arm, i, lr, ep: f'{out}/stim_{arm}__hash10__ds{300 + i}/{arch}{tag(lr, ep)}_seed{i}'
if __name__ == '__main__':
    L = [line(*r) for r in RUNS]; assert len(set(L)) == len(L) == 147; open(f'{HERE}/STIM_main.txt', 'w').write('\n'.join(L) + '\n'); print(len(L), 'STIM_main.txt')
