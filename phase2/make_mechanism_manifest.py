#!/usr/bin/env python
"""Run lists of MECHANISM_PROTOCOL.md.  tune -> MECH_tune.txt (90 runs);  ext OUT -> MECH_ext.txt (0-30);  main OUT -> MECH_rates.json, MECH_main.txt (215). Rates are chosen from tuning runs only."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); LISTS = 'phase2/mechanism_lists'
STEMS = ('patch', 'patch_loud', 'overlap', 'deep', 'conv_nonorm', 'conv')
TUNED = [(s, 'attn') for s in STEMS] + [('patch', 'conv'), ('conv', 'conv')]; LOCAL = [('patch', 'local'), ('conv', 'local')]
GRID, EDGE, TSEEDS, TDRAW = ('1e-4', '3e-4', '1e-3'), ('3e-5', '3e-3'), (51, 52, 53), 97
MODELS = {'cnn': ('cnn', None), 'vit': ('vit', None), 'convstem': ('vit', 'vit_convstem_gn')}; PUB = '3e-4'                 # published rate of all three
BASE = dict(epochs=150, opt='adamw', wd=.05, warmup=10)
RECIPES = {'B1': dict(BASE, warmup=0), 'B2': dict(BASE, epochs=75), 'B3': dict(BASE, epochs=300), 'B4': dict(BASE, wd=0.), 'B5': dict(BASE, opt='sgd', wd=5e-4)}
SGRID, SEDGE, SSEEDS = ('0.01', '0.03', '0.1'), ('0.003', '0.3'), (51, 52); BREPS = range(1, 6)
reps = lambda arm: range(1, 11) if arm[1] == 'local' else range(1, 16)

# a run: (kind, name, rate, seed, draw); kind 'A' name (tokenizer, mixer); kind 'B' name (recipe, model)
def spec(run):
    kind, name, lr, seed, draw = run; r = BASE if kind == 'A' else RECIPES[name[0]]; arch, mj = ('vit', f'mod_{name[0]}_{name[1]}') if kind == 'A' else MODELS[name[1]]
    return dict(r, arch=arch, model_json=mj, lr=lr, seed=seed, draw=draw, tag=f'_M{kind}_{name[0]}_{name[1]}_lr{lr}', dead=40 if draw == TDRAW else 0)
def line(run):
    s = spec(run); return f"--task compositional --label_mode hash10 --patience 0 --sched cosine --clip 1.0 --stop_at 99 --epochs {s['epochs']} --opt {s['opt']} --wd {s['wd']:g} --warmup {s['warmup']} --arch {s['arch']} --lr {s['lr']} --seed {s['seed']} --dataset_seed {s['draw']} --tag {s['tag']}" + (f" --model_json {s['model_json']}" if s['model_json'] else '') + (f" --dead_epoch {s['dead']}" if s['dead'] else '')
def folder(out, run): s = spec(run); return f"{out}/compositional__hash10__ds{s['draw']}/{s['arch']}{s['tag']}_seed{s['seed']}"
def history(out, run):
    """History of a finished run; stops if settings differ or the history is cut short."""
    d = folder(out, run); s = spec(run); r = json.load(open(d + '/result.json')); h = json.load(open(d + '/history.json'))
    want = dict(epochs_budget=s['epochs'], opt=s['opt'], wd=s['wd'], warmup=s['warmup'], arch=s['arch'], lr=float(s['lr']), seed=s['seed'], dataset_seed=s['draw'], model_json=s['model_json'], dead_epoch=s['dead'], label_mode='hash10', patience=0, clip=1.0, sched='cosine', stop_at=99.0, aux='none', pr_reg='none', n_classes=10)
    bad = {k: r.get(k) for k, v in want.items() if r.get(k) != v}; v = [e['val_acc'] for e in h]; dead = bool(s['dead'] and r.get('dead') and len(h) == s['dead'])
    if bad or [e['epoch'] for e in h] != list(range(1, len(h) + 1)) or max(v[:-1], default=0) >= 99 or not (v[-1] >= 99 or len(h) == s['epochs'] or dead): raise SystemExit(f'{d}: unexpected settings {bad} or incomplete history. Stopped.')
    return h
first = lambda h, t, never: next((e['epoch'] for e in h if e['val_acc'] >= t), never)

def tune_runs(rates=None): return [('A', a, r, s, TDRAW) for a in TUNED for r in (GRID if rates is None else rates.get(a, ())) for s in TSEEDS] + [('B', ('B5', m), r, s, TDRAW) for m in MODELS for r in (SGRID if rates is None else rates.get(('B5', m), ())) for s in SSEEDS]
def pick(ep):                                                                    # {rate: [ep99, ...]} -> lowest geometric mean; ties to the lower rate
    return min(sorted(ep, key=float), key=lambda r: round(float(np.mean(np.log(ep[r]))), 10))
def table(out, runs):
    T = {}
    for q in runs: T.setdefault(q[1], {}).setdefault(q[2], []).append(first(history(out, q), 99, 151))
    return T
def extension(T):                                                                # one more rate where the lowest or highest tested rate wins
    X = {}
    for n, ep in T.items():
        g, e = (GRID, EDGE) if n[0] != 'B5' else (SGRID, SEDGE); w = pick(ep)
        if w in (g[0], g[-1]): X[n] = (e[0] if w == g[0] else e[1],)
    return X
def choose(out):
    T = table(out, tune_runs()); X = extension(T)
    for n, ep in table(out, tune_runs(X)).items(): T[n] |= ep
    return {n: pick(ep) for n, ep in T.items()}, T, X
def main_runs(R):
    rate = lambda a: R[(a[0], 'attn') if a[1] == 'local' else a]
    return [('A', a, rate(a), i, 100 + i) for a in TUNED + LOCAL for i in reps(a)] + [('B', (b, m), R[b, m] if b == 'B5' else PUB, i, 100 + i) for b in RECIPES for m in MODELS for i in BREPS]

if __name__ == '__main__':
    os.chdir(os.path.dirname(HERE)); os.makedirs(LISTS, exist_ok=True); w = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else 'outputs_mechanism'
    if w == 'tune': L = tune_runs()
    elif w == 'ext': L = tune_runs(extension(table(out, tune_runs())))
    elif w == 'main':
        R, T, X = choose(out); L = main_runs(R)
        json.dump({'/'.join(n): dict(rate=R[n], at_end_of_range=R[n] in sum(X.values(), ()), ep99={r: e for r, e in sorted(T[n].items(), key=lambda z: float(z[0]))}) for n in R}, open(f'{LISTS}/MECH_rates.json', 'w'), indent=1)
    else: raise SystemExit('tune | ext | main')
    assert len({line(q) for q in L}) == len(L); open(f'{LISTS}/MECH_{w}.txt', 'w').write(''.join(line(q) + '\n' for q in L)); print(len(L), f'{LISTS}/MECH_{w}.txt')
