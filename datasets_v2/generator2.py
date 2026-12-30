"""Second compositional generator (GENERATOR2_PROTOCOL.md). Used only through phase2/train_g2.py.

Same factor structure as CompositionalV2 (8 x 8 x 4 = 256 scenes), so labels and chance levels are unchanged; the stimuli differ in:
glyphs (5x5 stroke masks instead of filled shapes), role cue (A is larger; brightness is equal and uninformative), relations (four
diagonal sectors with angular jitter instead of four axis-aligned offsets), and background (noise instead of black).
Intensity and noise are derived from the scene latent, so one scene cannot reach two splits with different noise."""
import hashlib
import numpy as np
from .base import V2Dataset
from .tasks import CompositionalV2, _lutK

GLYPHS = {'L': '10000 10000 10000 10000 11111', 'T': '11111 00100 00100 00100 00100', 'U': '10001 10001 10001 10001 11111',
          'S': '11111 10000 11111 00001 11111', 'H': '10001 10001 11111 10001 10001', 'F': '11111 10000 11110 10000 10000',
          'O': '11111 10001 10001 10001 11111', 'Y': '10001 10001 11111 00100 00100'}
NAMES = list(GLYPHS)
MASKS = np.array([[[int(c) for c in row] for row in GLYPHS[n].split()] for n in NAMES], np.uint8)
SECTORS = [(-1, 1), (-1, -1), (1, -1), (1, 1)]        # sign of (row, col) of B relative to A: upper right, upper left, lower left, lower right
CELL_A, CELL_B, NOISE_MAX, INK = (4, 5), (2, 3), 40, (150, 255)
C_LO, C_HI = 47, 81                                    # A's centre; every relation fits from every centre


class Generator2(V2Dataset):
    task, image_size, default_mode, noise_max = 'compositional_g2', 128, 'hash10', NOISE_MAX
    label_modes = {'hash10': CompositionalV2.label_modes['hash10'], 'factored': CompositionalV2.label_modes['factored']}

    @property
    def perm(self):                                    # which glyph carries which index: new for every stimulus draw
        return np.random.default_rng([self.dataset_seed, 8128]).permutation(8)

    def sample_latent(self, rng):
        a, b, r = int(rng.integers(8)), int(rng.integers(8)), int(rng.integers(4))
        ca, cb = int(rng.choice(CELL_A)), int(rng.choice(CELL_B))
        y, x = int(rng.integers(C_LO, C_HI + 1)), int(rng.integers(C_LO, C_HI + 1))
        t, D = np.deg2rad(45 + rng.uniform(-20, 20)), rng.uniform(32, 42)
        sy, sx = SECTORS[r]
        return (a, b, r, ca, cb, y, x, sy * int(round(D * np.sin(t))), sx * int(round(D * np.cos(t))))

    def render(self, lat):
        a, b, r, ca, cb, y, x, dy, dx = lat
        rng = np.random.default_rng(int.from_bytes(hashlib.blake2b(repr(lat).encode(), digest_size=8).digest(), 'little'))
        img = rng.integers(0, self.noise_max + 1, (128, 128), np.uint8); ink = int(rng.integers(INK[0], INK[1] + 1)); p = self.perm
        for g, c, cy, cx in ((p[a], ca, y, x), (p[b], cb, y + dy, x + dx)):
            m = np.kron(MASKS[g], np.ones((c, c), np.uint8)).astype(bool); y0, x0 = cy - 5 * c // 2, cx - 5 * c // 2
            assert y0 >= 0 and x0 >= 0 and y0 + 5 * c <= 128 and x0 + 5 * c <= 128
            img[y0:y0 + 5 * c, x0:x0 + 5 * c][m] = ink
        return img

    def factors(self, lat): return lat[:3]


for _j in range(0, 11):                                # fresh arbitrary tables; 0 = learning-rate check
    _t = _lutK(10, 20261230 + 100 + _j)
    Generator2.label_modes[f'lut10g{_j}'] = ((lambda f, _t=_t: _t[f[0] * 32 + f[1] * 4 + f[2]]), 10)


class Generator2NoNoise(Generator2):
    """Fallback fixed in the protocol: used only if no architecture reaches 95% on structured labels in the learning-rate check."""
    task, noise_max = 'compositional_g2n0', 0
