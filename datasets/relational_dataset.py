import torch
from torch.utils.data import Dataset
import numpy as np
import hashlib


CONFIGS = [
    ('above', -1, 0),
    ('below', 1, 0),
    ('left', 0, -1),
    ('right', 0, 1),
]


class SyntheticRelationalDataset(Dataset):
    def __init__(self, num_samples=30000, image_size=64, num_classes=4,
                 split='train', seed=None):
        if num_classes != 4:
            raise ValueError("Relational dataset requires exactly 4 classes "
                             "(above, below, left, right)")
        self.num_samples = num_samples
        self.image_size = image_size
        self.num_classes = 4
        self.split = split
        self.rng = np.random.RandomState(
            seed if seed is not None else int(hashlib.sha256(split.encode()).hexdigest()[:8], 16))
        self.images, self.labels = self._generate()

    def _generate(self):
        H = W = self.image_size
        images = torch.zeros(self.num_samples, 1, H, W)
        labels = torch.zeros(self.num_samples, dtype=torch.long)

        for i in range(self.num_samples):
            config_idx = self.rng.randint(0, 4)
            labels[i] = config_idx
            _, drow, dcol = CONFIGS[config_idx]

            obj_size = self.rng.randint(6, 12)
            img = torch.zeros(1, H, W)
            half = H // 2
            center_r = self.rng.randint(half // 2, half - obj_size)
            center_c = self.rng.randint(obj_size + 2, W - obj_size - 2)

            r1 = center_r
            c1 = center_c
            r2 = center_r + drow * half
            c2 = center_c + dcol * half

            r1 = max(0, min(r1, H - obj_size))
            c1 = max(0, min(c1, W - obj_size))
            r2 = max(0, min(r2, H - obj_size))
            c2 = max(0, min(c2, W - obj_size))

            img[0, r1:r1 + obj_size, c1:c1 + obj_size] = 1.0
            img[0, r2:r2 + obj_size, c2:c2 + obj_size] = 1.0
            images[i] = img

        return images, labels

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]
