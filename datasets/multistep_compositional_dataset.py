import torch
from torch.utils.data import Dataset
import numpy as np
import hashlib


SHAPE_NAMES = [
    'vertical_bar', 'horizontal_bar', 'diagonal', 'cross',
    'circle', 'square', 'triangle_up', 'triangle_down',
]

RELATIONS = ['above', 'below', 'left', 'right']

# B is always at center zone (row=1, col=1) of a 3×3 zone grid.
# A_ZONE[r1]: zone for A given "A is in position r1 of B"
A_ZONE = {
    0: (0, 1),  # A above B
    1: (2, 1),  # A below B
    2: (1, 0),  # A left of B
    3: (1, 2),  # A right of B
}

# C_ZONE[r2]: zone for C given "B is in position r2 of C"
# (equivalently, C is in the opposite direction from B)
C_ZONE = {
    0: (2, 1),  # B above C → C is below B
    1: (0, 1),  # B below C → C is above B
    2: (1, 2),  # B left of C → C is right of B
    3: (1, 0),  # B right of C → C is left of B
}

# Exclude (r1, r2) pairs where A and C would occupy the same zone.
# This removes 4 collinear-reverse cases (e.g., A above B and C above B).
VALID_PAIRS = [
    (r1, r2)
    for r1 in range(4)
    for r2 in range(4)
    if A_ZONE[r1] != C_ZONE[r2]
]  # 12 pairs

N_PAIRS = len(VALID_PAIRS)


class SyntheticMultiStepCompositionalDataset(Dataset):
    """
    Multi-step compositional dataset.

    Three shapes A, B, C are arranged in a two-hop spatial chain:
    A --r1--> B --r2--> C.

    The image is a 192×192 grayscale canvas divided into a 3×3 zone grid.
    B occupies the center zone; A and C occupy non-conflicting adjacent zones
    determined by (r1, r2).

    Generative space: 8 × 8 × 8 × 12 = 6,144 configurations.
    Label: hash into num_classes (default 15, chance ≈ 6.7%).
    """

    def __init__(self, num_samples: int = 50000, image_size: int = 192,
                 num_classes: int = 15, split: str = 'train',
                 seed: int | None = None):
        assert image_size % 3 == 0, "image_size must be divisible by 3"
        self.num_samples = num_samples
        self.image_size = image_size
        self.num_classes = num_classes
        self.zone_size = image_size // 3
        self.split = split
        self.rng = np.random.RandomState(
            seed if seed is not None else int(hashlib.sha256(split.encode()).hexdigest()[:8], 16)
        )
        self.images, self.labels = self._generate()

    def _generate(self):
        H = W = self.image_size
        images = torch.zeros(self.num_samples, 1, H, W)
        labels = torch.zeros(self.num_samples, dtype=torch.long)

        for i in range(self.num_samples):
            a = self.rng.randint(0, len(SHAPE_NAMES))
            b = self.rng.randint(0, len(SHAPE_NAMES))
            c = self.rng.randint(0, len(SHAPE_NAMES))
            pair_idx = self.rng.randint(0, N_PAIRS)
            r1, r2 = VALID_PAIRS[pair_idx]

            label = (
                a * 8 * 8 * N_PAIRS
                + b * 8 * N_PAIRS
                + c * N_PAIRS
                + pair_idx
            ) % self.num_classes
            labels[i] = label

            img = torch.zeros(1, H, W)
            size_a = self.rng.randint(14, 22)
            size_b = self.rng.randint(14, 22)
            size_c = self.rng.randint(14, 22)

            # B at center zone (1, 1)
            self._draw_in_zone(img, SHAPE_NAMES[b], 1, 1, size_b)
            # A at A_ZONE[r1]
            az_r, az_c = A_ZONE[r1]
            self._draw_in_zone(img, SHAPE_NAMES[a], az_r, az_c, size_a)
            # C at C_ZONE[r2]
            cz_r, cz_c = C_ZONE[r2]
            self._draw_in_zone(img, SHAPE_NAMES[c], cz_r, cz_c, size_c)

            images[i] = img

        return images, labels

    def _draw_in_zone(self, img: torch.Tensor, shape_name: str,
                      zone_row: int, zone_col: int, obj_size: int) -> None:
        z = self.zone_size
        margin = 6
        r_min = zone_row * z + margin
        r_max = (zone_row + 1) * z - margin - obj_size
        c_min = zone_col * z + margin
        c_max = (zone_col + 1) * z - margin - obj_size
        r_max = max(r_min + 1, r_max)
        c_max = max(c_min + 1, c_max)
        r = self.rng.randint(r_min, r_max)
        c = self.rng.randint(c_min, c_max)
        self._draw_shape(img, shape_name, r, c, obj_size)

    def _draw_shape(self, img: torch.Tensor, name: str,
                    r: int, c: int, size: int) -> None:
        s = self.image_size
        if name == 'vertical_bar':
            width = max(2, size // 4)
            img[0, r:r + size, c:c + width] = 1.0
        elif name == 'horizontal_bar':
            height = max(2, size // 4)
            img[0, r:r + height, c:c + size] = 1.0
        elif name == 'diagonal':
            thickness = max(2, size // 5)
            for d in range(size):
                ri, ci = r + d, c + d
                if 0 <= ri < s and 0 <= ci < s:
                    img[0, ri:min(s, ri + thickness),
                           ci:min(s, ci + thickness)] = 1.0
        elif name == 'cross':
            arm = size // 2
            t = max(2, size // 5)
            cx, cy = r + size // 2, c + size // 2
            img[0, max(0, cx - arm):min(s, cx + arm),
                   max(0, cy - t // 2):min(s, cy + t // 2 + 1)] = 1.0
            img[0, max(0, cx - t // 2):min(s, cx + t // 2 + 1),
                   max(0, cy - arm):min(s, cy + arm)] = 1.0
        elif name == 'circle':
            radius = size // 2
            cx, cy = r + radius, c + radius
            for di in range(-radius, radius + 1):
                for dj in range(-radius, radius + 1):
                    if di * di + dj * dj <= radius * radius:
                        xi, yj = cx + di, cy + dj
                        if 0 <= xi < s and 0 <= yj < s:
                            img[0, xi, yj] = 1.0
        elif name == 'square':
            img[0, r:r + size, c:c + size] = 1.0
        elif name == 'triangle_up':
            for row in range(size):
                frac = (row + 1) / size
                half_w = int(frac * size / 2)
                mid_c = c + size // 2
                ri = r + row
                if 0 <= ri < s:
                    img[0, ri, max(0, mid_c - half_w):
                            min(s, mid_c + half_w + 1)] = 1.0
        elif name == 'triangle_down':
            for row in range(size):
                frac = 1.0 - (row + 1) / size
                half_w = int(frac * size / 2)
                mid_c = c + size // 2
                ri = r + row
                if 0 <= ri < s:
                    img[0, ri, max(0, mid_c - half_w):
                            min(s, mid_c + half_w + 1)] = 1.0

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        return self.images[idx], self.labels[idx]
