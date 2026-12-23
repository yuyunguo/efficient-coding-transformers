import torch
from torch.utils.data import Dataset
import numpy as np
import hashlib


SHAPE_NAMES = [
    'vertical_bar', 'horizontal_bar', 'diagonal', 'cross',
    'circle', 'square', 'triangle_up', 'triangle_down',
]

RELATIONS = ['above', 'below', 'left', 'right']


class SyntheticCompositionalDataset(Dataset):
    def __init__(self, num_samples=40000, image_size=128, num_classes=10,
                 split='train', seed=None):
        self.num_samples = num_samples
        self.image_size = image_size
        self.num_classes = num_classes
        self.split = split
        self.rng = np.random.RandomState(
            seed if seed is not None else int(hashlib.sha256(split.encode()).hexdigest()[:8], 16))
        self.images, self.labels = self._generate()

    def _generate(self):
        H = W = self.image_size
        images = torch.zeros(self.num_samples, 1, H, W)
        labels = torch.zeros(self.num_samples, dtype=torch.long)

        for i in range(self.num_samples):
            obj_size = self.rng.randint(10, 20)
            a = self.rng.randint(0, len(SHAPE_NAMES))
            b = self.rng.randint(0, len(SHAPE_NAMES))
            r = self.rng.randint(0, len(RELATIONS))
            label = (a * 8 * 4 + b * 4 + r) % 10
            labels[i] = label

            img = torch.zeros(1, H, W)
            margin = obj_size + 4
            half = H // 2

            if r == 0:
                r1, c1 = self.rng.randint(margin, half - obj_size), \
                          self.rng.randint(margin, W - margin - obj_size)
                r2, c2 = r1 + half, c1
            elif r == 1:
                r1, c1 = self.rng.randint(half, H - margin - obj_size), \
                          self.rng.randint(margin, W - margin - obj_size)
                r2, c2 = r1 - half, c1
            elif r == 2:
                r1, c1 = self.rng.randint(margin, H - margin - obj_size), \
                          self.rng.randint(margin, half - obj_size)
                r2, c2 = r1, c1 + half
            else:
                r1, c1 = self.rng.randint(margin, H - margin - obj_size), \
                          self.rng.randint(half, W - margin - obj_size)
                r2, c2 = r1, c1 - half

            r1 = np.clip(r1, 0, H - obj_size)
            c1 = np.clip(c1, 0, W - obj_size)
            r2 = np.clip(r2, 0, H - obj_size)
            c2 = np.clip(c2, 0, W - obj_size)

            self._draw_shape(img, SHAPE_NAMES[a], r1, c1, obj_size)
            self._draw_shape(img, SHAPE_NAMES[b], r2, c2, obj_size)
            images[i] = img

        return images, labels

    def _draw_shape(self, img, name, r, c, size):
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

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]
