"""The seven stimulus arms of STIMULUS_PROTOCOL.md. Scenes of the initial layout are (size, shape A, shape B, relation, row A, column A) with B 64 pixels away;
scenes of the repaired layout are those of CompositionalV2. Relation: where A is relative to B (0 above, 1 below, 2 left, 3 right)."""
import numpy as np, torch
from .base import SPLIT_BUCKETS, SPLIT_ID, bucket
from .shapes import SHAPES8, draw8
from .tasks import A_VAL, B_VAL, CompositionalV2
SWAP, DIRS, CONFLICT = (1, 0, 3, 2), CompositionalV2.DIRS, .1837                 # CONFLICT: how often the initial labels contradict the best guess (ceiling 81.63%)
label = lambda a, b, r: (a * 32 + b * 4 + r) % 10
TWINS = {SHAPES8.index('cross'), SHAPES8.index('circle')}                      # drawn identically at sizes 2k and 2k + 1, so a picture of two such shapes does not show its size
sizes = lambda s, a, b: (s - s % 2, s - s % 2 + 1) if {a, b} <= TWINS else (s,)
swap = lambda f: (f[1], f[0], SWAP[f[2]])                                        # the same picture with the roles exchanged


class Initial:
    """The first study's positions. Two readings exist when B stands where A could have stood under the opposite relation."""
    key = 'stimulus_initial'
    @staticmethod
    def span(s, r):                                                              # allowed rows and columns of A, upper ends excluded
        m = s + 4; near, far, full = (m, 64 - s), (64, 128 - m - s), (m, 128 - m - s); return [(near, full), (far, full), (full, near), (full, far)][r]
    @classmethod
    def place(cls, g, s, r): return tuple(int(g.integers(*q)) for q in cls.span(s, r))
    @classmethod
    def draw(cls, g): s, a, b, r = (int(g.integers(*q)) for q in ((10, 20), (0, 8), (0, 8), (0, 4))); return (s, a, b, r, *cls.place(g, s, r))
    @classmethod
    def redraw(cls, g, L): return (*L[:4], *cls.place(g, L[0], L[3]))
    @staticmethod
    def other(L): s, a, b, r, y, x = L; return (s, b, a, SWAP[r], y + 64 * DIRS[r][0], x + 64 * DIRS[r][1])
    @classmethod
    def two(cls, L): o = cls.other(L); return any(all(lo <= p < hi for p, (lo, hi) in zip(o[4:], cls.span(s, o[3]))) for s in sizes(*L[:3]))
    factors = staticmethod(lambda L: L[1:4]); pos = staticmethod(lambda L: (L[0], L[4], L[5], 64))


class Repaired:
    """The repaired positions: A inside [40, 88 - size], B 16 to 40 pixels away."""
    key = CompositionalV2.task; draw = staticmethod(lambda g: CompositionalV2.sample_latent(CompositionalV2, g))
    @staticmethod
    def redraw(g, L): s = L[0]; return (*L[:4], int(g.integers(s + 6, 41)), *(int(g.integers(40, 128 - s - 40 + 1)) for _ in range(2)))
    @staticmethod
    def other(L): s, a, b, r, D, y, x = L; return (s, b, a, SWAP[r], D, y + D * DIRS[r][0], x + D * DIRS[r][1])
    @classmethod
    def two(cls, L): return any(all(40 <= p <= 88 - s for p in cls.other(L)[5:]) and L[4] >= s + 6 for s in sizes(*L[:3]))
    factors = staticmethod(lambda L: L[1:4]); pos = staticmethod(lambda L: (L[0], L[5], L[6], L[4]))


# arm: layout, only scenes with one reading, gray level of B, conflicting labels
ARMS = {'initial': (Initial, False, A_VAL, False), 'clear': (Initial, True, A_VAL, False), 'bright': (Initial, True, B_VAL, False), 'repaired': (Repaired, False, B_VAL, False),
        'nobright': (Repaired, True, A_VAL, False), 'repaired_conflict': (Repaired, False, B_VAL, True), 'clear_conflict': (Initial, True, A_VAL, True)}


class StimulusArm:
    arm, image_size, num_classes, default_mode = None, 128, 10, 'hash10'
    def __init__(self, num_samples, split='train', dataset_seed=0, label_mode=None, cell_filter=None):
        assert split in SPLIT_ID and label_mode in (None, 'hash10') and cell_filter is None
        lay, clear, vb, conflict = ARMS[self.arm]; self.label_mode = 'hash10'; self.split, self.dataset_seed, self.num_samples = split, dataset_seed, num_samples
        seed = lambda k: np.random.default_rng(np.random.SeedSequence([dataset_seed, SPLIT_ID[split], k])); g, g2 = seed(7919), seed(7920)       # 7919: stream of CompositionalV2; redraws use their own
        self.latents = []; self.images_u8 = np.zeros((num_samples, 128, 128), np.uint8)
        while len(self.latents) < num_samples:
            L = lay.draw(g)
            while clear and lay.two(L): L = lay.redraw(g2, L)                    # size, shapes and relation stay; only the position changes
            K = L if lay is Repaired and vb != A_VAL else min((sizes(*M[:3])[0], *M[1:]) for M in ((L, lay.other(L)) if lay.two(L) else (L,)))  # all readings of one picture go to the same split; arms 4 and 6 keep the rule of CompositionalV2
            if bucket(lay.key, dataset_seed, K) not in SPLIT_BUCKETS[split]: continue
            s, y, x, D = lay.pos(L); a, b, r = lay.factors(L); im = self.images_u8[len(self.latents)]
            draw8(im, SHAPES8[a], y, x, s, A_VAL); draw8(im, SHAPES8[b], y + D * DIRS[r][0], x + D * DIRS[r][1], s, vb); self.latents.append(L)
        F = [lay.factors(L) for L in self.latents]; self.factor_array = np.array(F, np.int64); self.swapped = np.zeros(num_samples, bool)
        if conflict: self.swapped[seed(7921).permutation(num_samples)[:round(CONFLICT * num_samples)]] = True
        self.labels = torch.tensor([label(*(swap(f) if w else f)) for f, w in zip(F, self.swapped)], dtype=torch.long)

    images = CompositionalV2.images
    def __len__(self): return self.num_samples
    def __getitem__(self, i): return torch.from_numpy(self.images_u8[i]).float().div_(255.0).unsqueeze(0), self.labels[i]


CLASSES = {f'stim_{a}': type('Stim_' + a, (StimulusArm,), dict(arm=a, task=f'stim_{a}')) for a in ARMS}
