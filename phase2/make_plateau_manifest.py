#!/usr/bin/env python
"""Label tables and run list for PLATEAU_PROTOCOL.md.  'tables': audit/results/plateau_rule_labels.json -> phase2/plateau_labels.json (91 tables);  'main': PLAT_main.txt (154 runs)."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
ARMS = ('structured', 'structured-nobit', 'structured-signal', 'scrambled-low', 'scrambled-high', 'shift-free')
CORE = ARMS[:4]                                                                  # arms of the three main tests: also run with the CNN and at two other rates
REPS, CNN_REPS, RATE_REPS, LR, RATES = range(1, 16), range(1, 11), range(1, 4), '3e-4', ('1e-4', '1e-3')
SETTINGS = dict(epochs_budget=150, patience=0, opt='adamw', wd=.05, sched='cosine', warmup=10, clip=1.0, stop_at=99.0, dead_epoch=0, aux='none', pr_reg='none', abs_pos=False, model_json=None)
RUNS = [('vit', a, i, LR) for a in ARMS for i in REPS] + [('cnn', a, i, LR) for a in CORE for i in CNN_REPS] + [('vit', a, i, r) for r in RATES for a in CORE for i in RATE_REPS]
mode = lambda arm, i: f'pl_{arm}_{i}'
def line(arch, arm, i, lr):
    return f'--task compositional --epochs 150 --patience 0 --opt adamw --wd 0.05 --sched cosine --warmup 10 --clip 1.0 --stop_at 99 --label_mode {mode(arm, i)} --dataset_seed {100 + i} --arch {arch} --lr {lr} --seed {i} --tag _PL_lr{lr}'
folder = lambda out, arch, arm, i, lr: f'{out}/compositional__{mode(arm, i)}__ds{100 + i}/{arch}_PL_lr{lr}_seed{i}'

def table(arm, g):                                                               # y[32a + 4b + r]; r = 2*axis + bit
    q = (lambda a, b, x: g[x][a][b]) if arm == 'shift-free' else (lambda a, b, x: (g[a][b] + x) % 5)
    return [2 * q(a, b, r // 2) + (0 if arm == 'structured-nobit' else r % 2) for a in range(8) for b in range(8) for r in range(4)]

if __name__ == '__main__':
    os.chdir(ROOT); w = sys.argv[1]
    if w == 'tables':
        Z = json.load(open('audit/results/plateau_rule_labels.json')); T = {mode(a, i): table(a, Z[f'{a}_{i}']['g']) for a in ARMS for i in REPS} | {'pl_hash10': table('structured', Z['hash10']['g'])}
        json.dump(T, open('phase2/plateau_labels.json', 'w')); print(len(T), 'tables')
    elif w == 'main':
        L = [line(*r) for r in RUNS]; assert len(set(L)) == len(L) == 154; f = 'outputs_h100/manifests/PLAT_main.txt'; open(f, 'w').write('\n'.join(L) + '\n'); print(len(L), f)
    else: raise SystemExit('tables | main')
