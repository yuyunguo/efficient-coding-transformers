"""Second and FINAL K1 extension (protocol amendment of 2026-12-30): Swin 1e-3, conv-stem ViT 1e-2.

  extend2_confirm_k1.py lr    -> K1_extra2.txt (2 runs)
  extend2_confirm_k1.py main  -> K1_selection.txt and the K2 lists (needs all 24 histories)

Criterion unchanged: fewest epochs to 99% joint SEEN validation accuracy, else highest best seen validation accuracy.
Exact ties go to the lower rate; if every tested rate ties, the published rate is kept. A rate still on the grid edge is used
and marked. Held-out numbers are never read."""
from pathlib import Path
import sys, json
import make_confirm_manifest as m

ROUND1 = dict(swin='3e-4', convnext='3e-3', convstem='3e-3', cnn='3e-3')
ROUND2 = dict(swin='1e-3', convstem='1e-2')
ORIGINAL = {n: list(v[3]) for n, v in m.A.items()}
GRID = {n: g + [d[n] for d in (ROUND1, ROUND2) if n in d] for n, g in ORIGINAL.items()}


def set_grid(rounds):
    for n in m.A:
        m.A[n][3][:] = ORIGINAL[n] + [d[n] for d in (ROUND1, ROUND2)[:rounds] if n in d]


def folder(out, n, lr):
    return Path(out) / 'compositional__factored__ds100' / f'{m.A[n][0].split()[1]}_K1_{m.A[n][2]}pair_lr{lr}_seed42'


def missing(out):
    bad = []
    for n in GRID:
        for lr in GRID[n]:
            f = folder(out, n, lr) / 'history.json'
            if not f.is_file() or len(json.loads(f.read_text())) != 150: bad.append(str(f))
    return bad


def select(out):
    sel, notes = {}, []
    for n, grid in GRID.items():
        c = []
        for lr in grid:
            h = json.loads((folder(out, n, lr) / 'history.json').read_text())
            e, b = m.m.epoch_to(h, 99), max(x['val_acc'] for x in h)
            c.append(((0, e, -b) if e else (1, -b, 0), float(lr), lr, e, b))
        best = min(c)
        tied = [x for x in c if x[0] == best[0]]
        flag = ''
        if len(tied) == len(c):
            best = next(x for x in c if x[2] == m.A[n][1]); flag = '  (all rates tied: published rate kept)'
        elif len(tied) > 1:
            flag = '  (tie: lower rate)'
        rates = sorted(float(x) for x in grid)
        if best[1] in (rates[0], rates[-1]): flag += '  (GRID EDGE, final: used and disclosed)'
        sel[n] = best[2]
        notes.append(f'{n}: lr {best[2]} ep99={best[3]} best_seen_val={best[4]:.2f}{flag}')
    return sel, notes


if __name__ == '__main__':
    out = 'outputs_h100'; root = Path(out) / 'manifests'
    if sys.argv[1] == 'lr':
        set_grid(1); before = m.lr_check(); set_grid(2)
        added = [r for r in m.lr_check() if r not in before]
        assert len(before) == 22 and len(added) == 2
        (root / 'K1_extra2.txt').write_text('\n'.join(l for _, l in added) + '\n'); print('K1_extra2.txt', len(added))
    elif sys.argv[1] == 'main':
        bad = missing(out)
        if bad: sys.exit('missing or not 150 epochs:\n' + '\n'.join(bad))
        sel, notes = select(out); print(*notes, sep='\n')
        batch = m.main_batch(sel)
        assert len(batch) == 330 and sum(n == 'convnext' for n, _ in batch) == 30
        (root / 'K1_selection.txt').write_text('\n'.join(notes) + '\n')
        m.write(out, 'K2_main', batch)
    else: sys.exit(__doc__)
