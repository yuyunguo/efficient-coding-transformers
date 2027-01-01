#!/usr/bin/env python
"""Checks of the seven stimulus arms without training. Every picture is decoded from its pixels by code that does not use the generator's positions, readings or labels.
Usage: check_stimulus_arms.py draw [n_train n_val n_test]   (default: the sizes used in training). Writes audit/results/stimulus_arms_ds{draw}.json"""
import hashlib, json, os, sys
from collections import Counter, defaultdict
import numpy as np, torch
from scipy.ndimage import label as components
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
from datasets.compositional_dataset import SyntheticCompositionalDataset, SHAPE_NAMES
from datasets_v2.stimulus_arms import CLASSES
from datasets_v2.tasks import CompositionalV2
ds = int(sys.argv[1]); N = dict(zip(('train', 'val', 'test'), map(int, sys.argv[2:5] if len(sys.argv) > 2 else (40000, 10000, 10000))))
pen = SyntheticCompositionalDataset(0, 128, 10, seed=0)                          # the first study's own drawing code
def first_study(a, y, x, s): t = torch.zeros(1, 128, 128); pen._draw_shape(t, SHAPE_NAMES[a], y, x, s); return t[0].numpy() > 0
# 1. every shape at every size has its own outline -> (shape, size, offset of the drawn pixels)
OUT = {}
for a in range(8):
    for s in range(10, 20):
        m = first_study(a, 50, 50, s); i, j = np.nonzero(m); k = (m[i.min():i.max() + 1, j.min():j.max() + 1].tobytes(), i.max() - i.min() + 1, j.max() - j.min() + 1)
        OUT.setdefault(k, []).append((a, s, 50 - i.min(), 50 - j.min()))
shared = [v for v in OUT.values() if len(v) > 1]; assert all(len({a for a, *_ in v}) == 1 and v[0][0] in (3, 4) for v in shared); print('outlines that fit two sizes:', len(shared), '(cross and circle only)')

def allowed(layout, s, r, y, x, D):                                              # can A stand at (y, x)? written from the protocol and the first study's code
    if layout == 'initial':
        m = s + 4; lo, hi = (m, 63 - s), (64, 127 - m - s); full = (m, 127 - m - s); Y, X = {0: (lo, full), 1: (hi, full), 2: (full, lo), 3: (full, hi)}[r]; return D == 64 and Y[0] <= y <= Y[1] and X[0] <= x <= X[1]
    return s + 6 <= D <= 40 and 40 <= y <= 88 - s and 40 <= x <= 88 - s
def readings(im, layout):
    """All (a, b, r) that explain the picture, from pixels alone."""
    c, n = components(im > 0, np.ones((3, 3))); assert n == 2, n; obj = []
    for k in (1, 2):
        i, j = np.nonzero(c == k); y, x = i.min(), j.min(); box = (c == k)[y:i.max() + 1, x:j.max() + 1]; g = set(im[c == k].tolist()); assert len(g) == 1
        fit = [(a, s, y + dy, x + dx) for a, s, dy, dx in OUT.get((box.tobytes(), *box.shape), [])]
        if i.max() == 127 or j.max() == 127: fit += [(a, s, v, u) for a in range(8) for s in range(10, 20) for dy, dx in {(0, 0), (0, -(s // 2 - int(s * (s if a == 6 else s - 1) / s / 2)))} for v, u in [(y + dy, x + dx)] if (a, s, v, u) not in fit and (first_study(a, v, u, s) == (c == k)).all()]   # cut off by the edge
        assert fit; obj.append((g.pop(), fit))
    res = set()
    for (ga, A), (gb, B) in (obj, obj[::-1]):
        if ga < gb: continue                                                     # with two gray levels the brighter object is A
        for a, s, y, x in A:
            for b, t, v, u in B:
                if s != t or (y != v) == (x != u): continue
                r = (0 if y < v else 1) if x == u else (2 if x < u else 3)
                if allowed(layout, s, r, y, x, abs(y - v) + abs(x - u)): res.add((a, b, r))
    return res

SEEN = {}
def decode(im, h, layout):                                                    # identical pictures are decoded once
    k = (h, layout); SEEN[k] = SEEN[k] if k in SEEN else readings(im, layout); return SEEN[k]

LAY = {n: 'initial' if n in ('stim_initial', 'stim_clear', 'stim_bright', 'stim_clear_conflict') else 'repaired' for n in CLASSES}; rep = dict(draw=ds, sizes=N, shared_outlines=len(shared)); keep = {}
for n, C in CLASSES.items():
    D = {s: C(k, s, ds) for s, k in N.items()}; hs = {s: [hashlib.blake2b(im.tobytes(), digest_size=12).digest() for im in d.images_u8] for s, d in D.items()}; keep[n] = D
    q = rep[n] = {}; q['pictures_shared_between_splits'] = sum(len(set(hs[x]) & set(hs[y])) for x, y in (('train', 'val'), ('train', 'test'), ('val', 'test'))); assert q['pictures_shared_between_splits'] == 0 or n in ('stim_repaired', 'stim_repaired_conflict')
    for s, d in D.items():
        R = [decode(im, h, LAY[n]) for im, h in zip(d.images_u8, hs[s])]; Y = d.labels.tolist(); rule = [sorted({(32 * a + 4 * b + r) % 10 for a, b, r in S}) for S in R]
        two = np.array([len(S) == 2 for S in R]); assert set(map(len, R)) <= {1, 2} and all(len(y) == len(S) for y, S in zip(rule, R))
        own = [f in S for f, L, S in zip(map(tuple, d.factor_array.tolist()), d.latents, R)]; assert all(own)
        conflict = 'conflict' in n; assert n == 'stim_initial' or not two.any()
        wrong = np.array([y not in c for y, c in zip(Y, rule)]); assert conflict or not wrong.any()
        if conflict:                                                             # a wrong label must be the label of the exchanged roles
            ex = lambda S: [(32 * b + 4 * a + (1, 0, 3, 2)[r]) % 10 for a, b, r in S][0]; assert all(y == ex(S) for y, S, w in zip(Y, R, wrong) if w) and wrong.sum() == round(.1837 * len(Y)) and (wrong == d.swapped).all()
        q[s] = dict(two_readings=float(two.mean()), swapped=float(wrong.mean()), ceiling=100 * float(1 - two.mean() / 2 - wrong.mean()))
        if s == 'train':                                                         # balance of size, shapes and relation (chi-square z score)
            F = np.c_[d.factor_array, [L[0] for L in d.latents]]
            q['balance_z'] = [round(float(((c := np.bincount(F[:, j] - F[:, j].min(), minlength=k)) - len(F) / k).__pow__(2).sum() / (len(F) / k) - (k - 1)) / (2 * (k - 1)) ** .5, 2) for j, k in enumerate((8, 8, 4, 10))]
            q['label_counts'] = np.bincount(Y, minlength=10).tolist()
    print(n, {s: {k: round(v, 4) for k, v in q[s].items() if v is not None} for s in N}, 'balance z', q['balance_z'], 'shared', q['pictures_shared_between_splits'], flush=True)
for s, k in N.items():
    V = CompositionalV2(k, s, ds); P = keep['stim_repaired'][s]; assert (V.images_u8 == P.images_u8).all() and (V.labels == P.labels).all() and V.latents == P.latents
    a, b, c, e = (keep[x][s] for x in ('stim_clear', 'stim_bright', 'stim_clear_conflict', 'stim_repaired_conflict')); assert a.latents == b.latents == c.latents and (a.images_u8 == c.images_u8).all() and (a.labels == b.labels).all()
    assert ((a.images_u8 > 0) == (b.images_u8 > 0)).all() and set(np.unique(b.images_u8)) == {0, 153, 255} and (P.images_u8 == e.images_u8).all()
    I = keep['stim_initial'][s]
    for im, L in list(zip(I.images_u8, I.latents))[:1000]:                      # arm 1 against the first study's drawing code
        z, a_, b_, r, y, x = L; dy, dx = ((64, 0), (-64, 0), (0, 64), (0, -64))[r]; assert ((first_study(a_, y, x, z) | first_study(b_, y + dy, x + dx, z)) == (im > 0)).all() and set(np.unique(im)) == {0, 255}
print('arm 4 = repaired generator; arms 2, 3, 7 share scenes; arms 4, 6 share pictures; arm 1 = first study\'s drawing')
rep['shared_scenes_train'] = {f'{x}|{y}': len(set(keep[x]['train'].latents) & set(keep[y]['train'].latents)) / N['train'] for x, y in (('stim_initial', 'stim_clear'), ('stim_repaired', 'stim_nobright'))}; print('scenes in common', rep['shared_scenes_train'])
json.dump(rep, open(f'audit/results/stimulus_arms_ds{ds}.json', 'w'), indent=1); print('ALL PICTURE CHECKS PASSED')
