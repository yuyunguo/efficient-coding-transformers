"""Label tables for PLATEAU_PROTOCOL.md. Every table is  y = 2*q + bit, with q = (g(a,b) + axis) mod 5 except in shift-free;  relation = 2*axis + bit.
structured: g(a,b) = (s(a) + 2 t(b)) mod 5, s and t permutations of the 8 shape indices (hash10 itself: identity).  structured-nobit: y = 2*q.
structured-signal: g(a,b) = (u(a) + v(b)) mod 5, five groups of shapes as in hash10, but for one shape of sizes 4,1,1,1,1 instead of 2,2,2,1,1, which makes the other shape informative.
shift-free: q = g_axis(a,b), two unrelated scrambled-low tables that never agree.
scrambled-*: g is an 8 x 8 table without the arithmetic, with the class counts of hash10's g and a chosen single-shape signal.
Usage: plateau_rule_labels.py [15] [all|scramble|rest]. Writes audit/results/plateau_rule_labels.json (tables g and every measured signal)."""
import itertools, json, sys
from multiprocessing import Pool
import numpy as np
A, B, R = (x.ravel() for x in np.meshgrid(range(8), range(8), range(4), indexing='ij')); BIT, AX = R % 2, R // 2
a, b = np.meshgrid(range(8), range(8), indexing='ij'); G0 = (a + 2 * b) % 5
M = np.array([[i in s for i in range(8)] for s in itertools.combinations(range(8), 4) if 0 in s]).astype(float); M2 = np.stack([M, 1 - M], 1)   # 35 even splits of 8 shapes
LEVEL = {'low': .071, 'high': .50}                                   # I(one shape; label | relation), each shape
label = lambda g, bit=True: 2 * (g[AX, A, B] if g.ndim == 3 else (g[A, B] + AX) % 5) + (BIT if bit else 0)

def H(p): p = p[p > 0]; return float(-(p * np.log2(p)).sum())
def mi(y, *keys):                                                                # I(y; keys), scene types equally likely
    k = np.zeros(256, int)
    for v in keys: k = k * 16 + v
    J = np.zeros((k.max() + 1, 10)); np.add.at(J, (k, y), 1 / 256); return H(J.sum(0)) + H(J.sum(1)) - H(J.ravel())
def acc(y, *keys):                                                               # best accuracy of a model that knows only keys
    k = np.zeros(256, int)
    for v in keys: k = k * 16 + v
    J = np.zeros((k.max() + 1, 10)); np.add.at(J, (k, y), 1 / 256); return 100 * J.max(1).sum()
XT = np.r_[0, [c * np.log2(c) for c in range(1, 65)]]
def marg(g):                                                                     # I(shape; q | axis unknown), I(shape; q | axis known), for a and b
    I = np.eye(5)[g]; out = []
    for ax in (1, 0):
        n = I.sum(ax).astype(int); m = n + np.roll(n, 1, 1)
        out += [XT[m].sum() / 128 - 4 - XT[m.sum(0)].sum() / 128 + 7, XT[n].sum() / 64 - 3 - XT[n.sum(0)].sum() / 64 + 6]
    return np.array(out)
def coarse(g):                                                                   # signal in (half of shapes a) x (half of shapes b), relation known: mean and max over 35 x 35
    c = np.einsum('iua,jvb,abq->ijuvq', M2, M2, np.eye(5)[g], optimize=True).astype(int); x = XT[c].sum((2, 3, 4)) / 64 - 4 - XT[np.bincount(g.ravel(), minlength=5)].sum() / 64 + 6
    return np.array([x.mean(), x.max()])
REF, REFC = marg(G0), coarse(G0)

def scramble(level, seed, steps=40000):
    rng = np.random.default_rng([{'high': 0, 'low': 1}[level], seed]); g = rng.permutation(G0.ravel()).reshape(8, 8); t = LEVEL[level]
    def cost(g):
        m = marg(g); e = abs(m[1] - t) + abs(m[3] - t)
        if level == 'low': e += max(0, abs(m[[0, 2]].mean() - REF[[0, 2]].mean()) - .005) + max(0, abs(m[0] - m[2]) - .032)
        else: e += max(0, abs(m[0] - m[2]) - .03)
        return e
    cur = cost(g)
    for k in range(steps):
        i, j, u, v = rng.integers(8, size=4)
        if g[i, j] == g[u, v]: continue
        g[i, j], g[u, v] = g[u, v], g[i, j]; n = cost(g)
        if n <= cur or rng.random() < np.exp((cur - n) / (.04 * (1 - k / steps) + 1e-4)): cur = n
        else: g[i, j], g[u, v] = g[u, v], g[i, j]
        if cur < .012: break
    return g, cur
def one(level, seed, tries=40):                                                  # among tries matched tables, the one closest to hash10 in coarse signal (low); first match otherwise
    best = None
    for k in range(tries if level == 'low' else 5):
        g, c = scramble(level, seed * 1000 + k); s = 10 * max(0, c - .012) + (abs(coarse(g) - REFC).sum() if level == 'low' else 0)
        if best is None or s < best[0]: best = (s, g)
        if level != 'low' and c < .012: break
    return best[1]
def structured(seed): r = np.random.default_rng([9, seed]); s, t = r.permutation(8), r.permutation(8); return G0[s][:, t]
def signal(seed):
    r = np.random.default_rng([8, seed]); u = r.permutation(np.r_[np.repeat(r.integers(5), 3), range(5)]); v = r.permutation(np.r_[r.choice(5, 3, replace=False), range(5)])
    g = (u[:, None] + v) % 5; return g if seed % 2 else g.T                      # odd replicates: shape b is informative; even: shape a
def shift_free(x, y, seed):                                                      # renumber the shapes and values of y until it differs from x in all 64 pairs
    r = np.random.default_rng([7, seed])
    while True:
        z = r.permutation(5)[y][r.permutation(8)][:, r.permutation(8)]; c = (x == z).sum()
        for _ in range(3000):
            if c == 0: return np.stack([x, z])
            w = r.integers(3); i, j = r.choice(5 if w == 2 else 8, 2, replace=False); t = z.copy()
            if w == 0: t[[i, j]] = z[[j, i]]
            elif w == 1: t[:, [i, j]] = z[:, [j, i]]
            else: t[z == i], t[z == j] = j, i
            n = (x == t).sum()
            if n <= c or r.random() < .03: z, c = t, n
def measure(g, bit=True):
    y = label(g, bit); f = {'a': A, 'b': B, 'bit': BIT, 'axis': AX}; m = {'relation': mi(y, R), 'bit': mi(y, BIT)}
    for s in 'ab': m |= {f'{s} alone': mi(y, f[s]), f'{s} given bit': mi(y, f[s], BIT) - mi(y, BIT), f'{s} given relation': mi(y, f[s], R) - mi(y, R)}
    m['coarse mean'], m['coarse max'] = map(float, coarse(g) if g.ndim == 2 else (coarse(g[0]) + coarse(g[1])) / 2); m['chance'] = np.bincount(y).max() / 2.56
    m |= {'acc ' + '+'.join(k): acc(y, *[f[x] for x in k]) for n in (1, 2, 3) for k in itertools.combinations(f, n)}; m['pair dup'] = int(sum(len(set(y[(A == i) & (B == j)])) < (4 if bit else 2) for i in range(8) for j in range(8)))
    return m
if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 15; assert (label(G0) == (2 * A + 4 * B + R) % 10).all()
    part = sys.argv[2] if len(sys.argv) > 2 else 'all'; J = [(l, i) for l in LEVEL for i in range(1, N + 1)]; f = 'audit/results/plateau_rule_scrambled.json'
    if part in ('scramble', 'all'):                                             # slow part (4 min on 7 cores)
        with Pool(7) as p: Z = p.starmap(one, J)
        json.dump({f'scrambled-{l}_{i}': g.tolist() for (l, i), g in zip(J, Z)}, open(f, 'w'))
    T = {k: np.array(v) for k, v in json.load(open(f)).items()}; I = range(1, N + 1)
    T |= {f'structured_{i}': structured(i) for i in I} | {f'structured-signal_{i}': signal(i) for i in I} | {'hash10': G0} | {f'shift-free_{i}': shift_free(T[f'scrambled-low_{i}'], T[f'scrambled-low_{i % N + 1}'], i) for i in I}
    out = {k: dict(g=g.tolist(), **measure(g)) for k, g in T.items()} | {f'structured-nobit_{i}': dict(g=T[f'structured_{i}'].tolist(), **measure(T[f'structured_{i}'], False)) for i in I}
    json.dump(out, open('audit/results/plateau_rule_labels.json', 'w'), indent=0)
    for arm in ('hash10', 'structured', 'structured-nobit', 'structured-signal', 'scrambled-low', 'scrambled-high', 'shift-free'):
        S = [v for k, v in out.items() if k.rsplit('_', 1)[0] == arm]; print(f'{arm:18s} n={len(S)}', '; '.join(f"{k} {np.mean([s[k] for s in S]):.3f} [{min(s[k] for s in S):.3f}, {max(s[k] for s in S):.3f}]" for k in ('relation', 'a given bit', 'b given bit', 'a given relation', 'b given relation', 'coarse mean', 'chance', 'acc bit', 'acc bit+axis', 'acc a+b', 'acc a+b+bit', 'acc a+bit+axis', 'acc b+bit+axis', 'pair dup')))
