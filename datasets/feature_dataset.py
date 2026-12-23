import torch
from torch.utils.data import Dataset
import numpy as np
import hashlib


SHAPE_TYPES = ['edge', 'corner', 'dot', 'cross', 'ring']


class SyntheticFeatureDataset(Dataset):
    def __init__(self, num_samples=50000, image_size=32, num_classes=10,
                 split='train', seed=None):
        self.num_samples = num_samples
        self.image_size = image_size
        self.num_classes = num_classes
        self.split = split
        self.rng = np.random.RandomState(
            seed if seed is not None else int(hashlib.sha256(split.encode()).hexdigest()[:8], 16))
        self.images, self.labels = self._generate()

    def _generate(self):
        images = torch.zeros(self.num_samples, 1, self.image_size, self.image_size)
        labels = torch.zeros(self.num_samples, dtype=torch.long)
        for i in range(self.num_samples):
            shape_idx = self.rng.randint(0, len(SHAPE_TYPES))
            orient = self.rng.randint(0, 2)
            label = (shape_idx // 2) * 2 + orient
            label = min(label, self.num_classes - 1)
            labels[i] = label
            img = torch.zeros(1, self.image_size, self.image_size)
            self._draw_shape(img, SHAPE_TYPES[shape_idx], orient)
            images[i] = img
        return images, labels

    def _draw_shape(self, img, shape_type, orient):
        s = self.image_size
        margin = 6

        if shape_type == 'edge':
            x = self.rng.randint(margin, s - margin)
            y = self.rng.randint(margin, s - margin)
            length = self.rng.randint(4, 10)
            if orient == 0:
                img[0, max(0, x):min(s, x + length), y] = 1.0
            else:
                img[0, x, max(0, y):min(s, y + length)] = 1.0

        elif shape_type == 'corner':
            x = self.rng.randint(margin, s - margin)
            y = self.rng.randint(margin, s - margin)
            size = self.rng.randint(3, 6)
            if orient == 0:
                img[0, x:x + size, y] = 1.0
                img[0, x, y:y + size] = 1.0
            else:
                img[0, x:x + size, y + size - 1] = 1.0
                img[0, x, y:y + size] = 1.0

        elif shape_type == 'dot':
            x = self.rng.randint(margin, s - margin)
            y = self.rng.randint(margin, s - margin)
            r = self.rng.randint(1, 3)
            for di in range(-r, r + 1):
                for dj in range(-r, r + 1):
                    if di * di + dj * dj <= r * r:
                        xi, yj = x + di, y + dj
                        if 0 <= xi < s and 0 <= yj < s:
                            img[0, xi, yj] = 1.0

        elif shape_type == 'cross':
            x = self.rng.randint(margin, s - margin)
            y = self.rng.randint(margin, s - margin)
            arm = self.rng.randint(2, 5)
            if orient == 0:
                for d in range(-arm, arm + 1):
                    if 0 <= x + d < s:
                        img[0, x + d, y] = 1.0
                    if 0 <= y + d < s:
                        img[0, x, y + d] = 1.0
            else:
                for d in range(-arm, arm + 1):
                    if 0 <= x + d < s and 0 <= y + d < s:
                        img[0, x + d, y + d] = 1.0
                    if 0 <= x + d < s and 0 <= y - d < s:
                        img[0, x + d, y - d] = 1.0

        elif shape_type == 'ring':
            cx = self.rng.randint(margin, s - margin)
            cy = self.rng.randint(margin, s - margin)
            r_outer = self.rng.randint(3, 6)
            r_inner = max(1, r_outer - 1 - orient)
            for di in range(-r_outer, r_outer + 1):
                for dj in range(-r_outer, r_outer + 1):
                    dist2 = di * di + dj * dj
                    xi, yj = cx + di, cy + dj
                    if 0 <= xi < s and 0 <= yj < s:
                        if dist2 <= r_outer * r_outer and dist2 > r_inner * r_inner:
                            img[0, xi, yj] = 1.0

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]
