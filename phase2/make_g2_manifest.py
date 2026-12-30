#!/usr/bin/env python
"""Run lists for GENERATOR2_PROTOCOL.md. Reads seen-validation histories only.
  make_g2_manifest.py lr     -> G2_lr.txt (27 runs)
  make_g2_manifest.py ext    -> G2_ext.txt (one extra step for each edge choice; may be empty)
  make_g2_manifest.py main   -> G2_rates.json, G2_main.txt (140 runs) and G2_fixed.txt (3e-4 sensitivity arms; may be empty)
Options: --out outputs_h100, --task compositional_g2 (compositional_g2n0 for the no-noise fallback)."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_confirm_manifest as M
ARCH = {'vit': ('--arch vit', 'vit', ''), 'convstem': ('--arch vit --model_json vit_convstem_gn', 'vit', 'convstemgn_'), 'cnn': ('--arch cnn', 'cnn', '')}
DO0 = ('--arch cnn --model_json cnn_do0', 'cnn', 'do0_')
TYPES, GRID, FIXED, REPS = ('hash10', 'lut', 'factored'), ['1e-4', '3e-4', '1e-3'], '3e-4', range(1, 11)


def mode(t, i): return f'lut10g{i}' if t == 'lut' else t
def line(task, spec, t, i, lr, tag, seed, extra=''):
    return f'--task {task} --label_mode {mode(t, i)} --dataset_seed {200 + i} {M.NODEAD} {spec[0]} --lr {lr} --seed {seed} --tag {tag} {extra}'.strip()
def lr_line(task, n, t, lr): return line(task, ARCH[n], t, 0, lr, f'_G2LR_{ARCH[n][2]}lr{lr}', 42, '--holdout pair' if t == 'factored' else '')
def lr_hist(out, task, n, t, lr): return f'{out}/{task}__{mode(t, 0)}__ds200/{ARCH[n][1]}_G2LR_{ARCH[n][2]}lr{lr}_seed42/history.json'


def pick(H):
    """H: {rate: history}. Fewest epochs to 99% seen validation, else highest best; exact ties -> lower rate; all tied -> 3e-4."""
    K = {}
    for lr, h in H.items():
        assert len(h) == 150, f'{lr}: {len(h)} epochs, need 150'
        e, b = M.m.epoch_to(h, 99), max(x['val_acc'] for x in h); K[lr] = (0, e, -b) if e else (1, -b, 0)
    if len(H) > 1 and len(set(K.values())) == 1: return FIXED
    return min(H, key=lambda r: (K[r], float(r)))


def edge(lr, H):
    r = sorted(float(x) for x in H); return 'low' if float(lr) == r[0] else 'high' if float(lr) == r[-1] else None


def select(out, task, need_ext):
    sel, notes, ext = {}, [], []
    for n in ARCH:
        for t in TYPES:
            H = {lr: json.load(open(lr_hist(out, task, n, t, lr))) for lr in GRID}; lr = pick(H); e = edge(lr, H)
            if e:
                x = {'low': '3e-5', 'high': '3e-3'}[e]; ext.append((n, t, x))
                if need_ext: H[x] = json.load(open(lr_hist(out, task, n, t, x))); lr = pick(H); e = edge(lr, H)
            sel[f'{n}/{t}'] = lr; b = max(q['val_acc'] for q in H[lr])
            notes.append(f'{n}/{t}: lr {lr} ep99={M.m.epoch_to(H[lr], 99)} best_seen_val={b:.2f}' + ('  (GRID EDGE)' if e else ''))
            if t == 'hash10': sel.setdefault('_best_structured', 0); sel['_best_structured'] = max(sel['_best_structured'], *(max(q['val_acc'] for q in h) for h in H.values()))
    return sel, notes, ext


def main_batch(task, sel):
    L, F = [], []
    for n, s in ARCH.items():
        for t in ('hash10', 'lut'):
            for i in REPS: L.append(line(task, s, t, i, sel[f'{n}/{t}'], f'_G2_{s[2]}lr{sel[f"{n}/{t}"]}', i))
            if sel[f'{n}/{t}'] != FIXED: F += [line(task, s, t, i, FIXED, f'_G2_{s[2]}lr{FIXED}', i) for i in REPS]
        lr = sel[f'{n}/factored']
        for arm, ex in (('pair', '--holdout pair'), ('ref', '--holdout_ref')):
            for i in REPS: L.append(line(task, s, 'factored', i, lr, f'_G2_{s[2]}{arm}_lr{lr}', i, ex))
    for t in ('hash10', 'lut'):
        for i in REPS: L.append(line(task, DO0, t, i, sel[f'cnn/{t}'], f'_G2_{DO0[2]}lr{sel[f"cnn/{t}"]}', i))
    assert len(L) == 140 == len(set(L)) and not set(L) & set(F)
    return L, F


def write(out, name, L):
    os.makedirs(f'{out}/manifests', exist_ok=True); open(f'{out}/manifests/{name}.txt', 'w').write(''.join(x + '\n' for x in L)); print(f'{name}.txt', len(L))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['lr', 'ext', 'main']); ap.add_argument('--out', default='outputs_h100')
    ap.add_argument('--task', default='compositional_g2', choices=['compositional_g2', 'compositional_g2n0']); a = ap.parse_args()
    sfx = 'n0' if a.task.endswith('n0') else ''
    if a.stage == 'lr': write(a.out, f'G2{sfx}_lr', [lr_line(a.task, n, t, lr) for n in ARCH for t in TYPES for lr in GRID]); sys.exit()
    sel, notes, ext = select(a.out, a.task, a.stage == 'main'); print(*notes, sep='\n')
    if a.stage == 'ext': write(a.out, f'G2{sfx}_ext', [lr_line(a.task, *x) for x in ext]); sys.exit()
    if sel.pop('_best_structured') < 95 and not sfx: sys.exit('TOO HARD: no architecture reached 95% on structured labels. Repeat the check with --task compositional_g2n0 (protocol fallback).')
    os.makedirs(f'{a.out}/manifests', exist_ok=True); json.dump(dict(task=a.task, rates=sel), open(f'{a.out}/manifests/G2_rates.json', 'w'), indent=1)
    L, F = main_batch(a.task, sel); write(a.out, 'G2_main', L); write(a.out, 'G2_fixed', F)
