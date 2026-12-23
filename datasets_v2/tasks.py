import numpy as np
from .base import V2Dataset
from .shapes import SHAPES8, draw8, draw_feature, FEATURE_SHAPES

A_VAL, B_VAL, C_VAL = 255, 153, 85          # role cues: the brightest object is always the reference/first object


def _lutK(k, seed=12345):
    """Balanced random 256->k lookup table (k must divide 256 for exact balance, except k=10 which is near-balanced).
    _lutK(10) is identical to the original _lut10."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(256)
    return {int(c): int(i % k) for i, c in enumerate(perm)}


def _lut10(seed=12345):
    """Balanced random 256->10 lookup table (negative control for the modulo rule)."""
    return _lutK(10, seed)


class FeatureV2(V2Dataset):
    task, image_size, default_mode = 'feature_v2', 32, 'shape_orient10'
    label_modes = {'shape_orient10': (lambda f: f[0] * 2 + f[1], 10)}

    def sample_latent(self, rng):
        s = int(rng.integers(0, 5)); o = int(rng.integers(0, 2))
        x = int(rng.integers(6, 26)); y = int(rng.integers(6, 26))
        p = int(rng.integers({0: 4, 1: 3, 2: 1, 3: 2, 4: 3}[s], {0: 10, 1: 6, 2: 3, 3: 5, 4: 6}[s]))
        return (s, o, x, y, p)

    def render(self, lat):
        img = np.zeros((32, 32), np.uint8); draw_feature(img, *lat); return img

    def factors(self, lat): return lat[:2]


class RelationalV2(V2Dataset):
    """Reference square (bright) and target square (dim). Label = where the TARGET is relative to the REFERENCE."""
    task, image_size, default_mode = 'relational_v2', 64, 'relation4'
    label_modes = {'relation4': (lambda f: f[0], 4)}
    DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]             # above, below, left, right

    DMAX = 20

    def sample_latent(self, rng, H=64):
        # D <= DMAX and the reference is confined to [DMAX, H-s-DMAX], so every relation is feasible from every
        # reference position: the reference's absolute position is independent of the label by construction.
        k = int(rng.integers(0, 4)); s = int(rng.integers(6, 12))
        D = int(rng.integers(s + 2, self.DMAX + 1))
        r1 = int(rng.integers(self.DMAX, H - s - self.DMAX + 1)); c1 = int(rng.integers(self.DMAX, H - s - self.DMAX + 1))
        return (k, s, D, r1, c1)

    def render(self, lat):
        k, s, D, r1, c1 = lat; dr, dc = self.DIRS[k]
        img = np.zeros((64, 64), np.uint8)
        img[r1:r1 + s, c1:c1 + s] = A_VAL
        img[r1 + dr * D:r1 + dr * D + s, c1 + dc * D:c1 + dc * D + s] = B_VAL
        return img

    def factors(self, lat): return (lat[0],)


class CompositionalV2(V2Dataset):
    """Two shapes. A (bright) and B (dim). r = where A is relative to B (0 above, 1 below, 2 left, 3 right),
    matching the v1 convention. All label modes share the same images."""
    task, image_size, default_mode = 'compositional_v2', 128, 'hash10'
    DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]             # B = A + D*dir  (A above B -> B is below A)
    _lut = _lut10()
    label_modes = {
        'hash10': (lambda f: (f[0] * 32 + f[1] * 4 + f[2]) % 10, 10),     # v1 rule, now unambiguous
        'lut10': (lambda f: CompositionalV2._lut[f[0] * 32 + f[1] * 4 + f[2]], 10),
        'product256': (lambda f: f[0] * 32 + f[1] * 4 + f[2], 256),
        # Held-out-combination test: label = scene index, but the model has 8+8+4 = 20 logits read as three softmaxes
        # (shape A, shape B, relation), so an unseen combination still has a defined, reachable answer.
        'factored': (lambda f: f[0] * 32 + f[1] * 4 + f[2], 20),
        'relation4': (lambda f: f[2], 4), 'shapeA8': (lambda f: f[0], 8), 'shapeB8': (lambda f: f[1], 8),
    }

    DMAX = 40

    def sample_latent(self, rng, H=128):
        # Same construction as RelationalV2: reference position is independent of the relation by construction.
        s = int(rng.integers(10, 20)); a = int(rng.integers(0, 8)); b = int(rng.integers(0, 8))
        r = int(rng.integers(0, 4)); D = int(rng.integers(s + 6, self.DMAX + 1))
        r1 = int(rng.integers(self.DMAX, H - s - self.DMAX + 1)); c1 = int(rng.integers(self.DMAX, H - s - self.DMAX + 1))
        return (s, a, b, r, D, r1, c1)

    def render(self, lat):
        s, a, b, r, D, r1, c1 = lat; dr, dc = self.DIRS[r]
        img = np.zeros((128, 128), np.uint8)
        draw8(img, SHAPES8[a], r1, c1, s, A_VAL); draw8(img, SHAPES8[b], r1 + dr * D, c1 + dc * D, s, B_VAL)
        return img

    def factors(self, lat): return (lat[1], lat[2], lat[3])      # (a, b, r)


# Information-dose series (Gap 2): balanced random 256->k tables. Class k holds 256/k scene types chosen at random, so the
# label carries log2(k) bits about the (shapeA, shapeB, relation) scene but no factor structure. (Note: hash-k as idx % k
# is degenerate for k = 4, 16, 64: it equals relation / drops shape A. Do not use it.)
for _k in (16, 32, 64, 128):
    _t = _lutK(_k)
    CompositionalV2.label_modes[f'lut{_k}'] = ((lambda f, _t=_t: _t[f[0] * 32 + f[1] * 4 + f[2]]), _k)

# Fresh random 256->10 tables, one per confirmatory replicate (the original lut10 is a single table).
for _j in range(1, 11):
    _t = _lutK(10, 20261223 + _j)
    CompositionalV2.label_modes[f'lut10s{_j}'] = ((lambda f, _t=_t: _t[f[0] * 32 + f[1] * 4 + f[2]]), 10)


_A_ZONE = {0: (0, 1), 1: (2, 1), 2: (1, 0), 3: (1, 2)}
_C_ZONE = {0: (2, 1), 1: (0, 1), 2: (1, 2), 3: (1, 0)}
VALID_PAIRS = [(i, j) for i in range(4) for j in range(4) if _A_ZONE[i] != _C_ZONE[j]]


class MultiStepV2(V2Dataset):
    """Chain A -r1-> B -r2-> C on a 3x3 zone grid; roles are marked by brightness (A > B > C)."""
    task, image_size, default_mode = 'multistep_v2', 192, 'hash15'
    label_modes = {'hash15': (lambda f: (f[0] * 8 * 8 * 12 + f[1] * 8 * 12 + f[2] * 12 + f[3]) % 15, 15),
                   'product6144': (lambda f: f[0] * 8 * 8 * 12 + f[1] * 8 * 12 + f[2] * 12 + f[3], 6144)}

    def sample_latent(self, rng, z=64, margin=6):
        a, b, c = (int(rng.integers(0, 8)) for _ in range(3)); pi = int(rng.integers(0, 12))
        sizes = [int(rng.integers(14, 22)) for _ in range(3)]
        r1, r2 = VALID_PAIRS[pi]
        zones = [_A_ZONE[r1], (1, 1), _C_ZONE[r2]]                       # A, B, C
        pos = []
        for (zr, zc), sz in zip(zones, sizes):
            rmin, cmin = zr * z + margin, zc * z + margin
            rmax = max(rmin + 1, (zr + 1) * z - margin - sz); cmax = max(cmin + 1, (zc + 1) * z - margin - sz)
            pos += [int(rng.integers(rmin, rmax)), int(rng.integers(cmin, cmax))]
        return (a, b, c, pi, *sizes, *pos)

    def render(self, lat):
        a, b, c, pi, sa, sb, sc, ra, ca, rb, cb, rc, cc = lat
        img = np.zeros((192, 192), np.uint8)
        draw8(img, SHAPES8[b], rb, cb, sb, 170); draw8(img, SHAPES8[a], ra, ca, sa, A_VAL)
        draw8(img, SHAPES8[c], rc, cc, sc, C_VAL)
        return img

    def factors(self, lat): return (lat[0], lat[1], lat[2], lat[3])


TASKS = {'feature': FeatureV2, 'relational': RelationalV2, 'compositional': CompositionalV2, 'multistep': MultiStepV2}


def held_out(kind, k):
    """Predicate over (a, b, r): is this combination held out? 64 of 256 cells for either kind and any k in 0..3.
    triple: the (a, b, r) triple is unseen, every pair of factor values is seen.
    pair:   the ordered shape pair (a, b) (and its reverse) is unseen in every relation; harder."""
    if kind == 'triple': return lambda f: (f[0] + f[1] + f[2] + k) % 4 == 0
    if kind == 'pair': return lambda f: (f[0] + f[1] + k) % 4 == 0
    raise KeyError(kind)


def make_dataset(task, split, num_samples, dataset_seed=0, label_mode=None, cell_filter=None):
    return TASKS[task](num_samples, split=split, dataset_seed=dataset_seed, label_mode=label_mode, cell_filter=cell_filter)
