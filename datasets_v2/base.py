"""Common machinery: latent-hash split buckets, independent RNG streams, uint8 storage."""
import hashlib
import numpy as np, torch
from torch.utils.data import Dataset

SPLIT_BUCKETS = {'train': range(0, 8), 'val': (8,), 'test': (9,)}
SPLIT_ID = {'train': 0, 'val': 1, 'test': 2}


def bucket(task, dataset_seed, latent):
    key = f'{task}|{dataset_seed}|{latent}'.encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), 'little') % 10


class V2Dataset(Dataset):
    """Subclasses define: task, image_size, sample_latent(rng), render(latent)->uint8 HxW,
    factors(latent)->tuple[int], label_modes {name: (fn(factors)->int, n_classes)}, default_mode."""
    task = None
    image_size = None
    label_modes = {}
    default_mode = None

    def __init__(self, num_samples, split='train', dataset_seed=0, label_mode=None, cell_filter=None):
        assert split in SPLIT_ID
        self.split, self.dataset_seed, self.num_samples = split, dataset_seed, num_samples
        self.label_mode = label_mode or self.default_mode
        fn, self.num_classes = self.label_modes[self.label_mode]
        rng = np.random.default_rng(np.random.SeedSequence([dataset_seed, SPLIT_ID[split], 7919]))
        ok = SPLIT_BUCKETS[split]
        imgs = np.zeros((num_samples, self.image_size, self.image_size), np.uint8)
        facs, lats = [], []
        n = tried = 0
        while n < num_samples:
            lat = self.sample_latent(rng); tried += 1
            if bucket(self.task, dataset_seed, lat) not in ok:
                continue
            if cell_filter is not None and not cell_filter(self.factors(lat)):   # held-out-combination splits
                continue
            imgs[n] = self.render(lat); facs.append(self.factors(lat)); lats.append(lat); n += 1
        self.images_u8 = imgs
        self.factor_array = np.asarray(facs, dtype=np.int64)
        self.latents = lats
        self.labels = torch.tensor([fn(f) for f in facs], dtype=torch.long)
        self.acceptance = num_samples / tried

    def relabel(self, mode):
        fn, k = self.label_modes[mode]
        self.label_mode, self.num_classes = mode, k
        self.labels = torch.tensor([fn(f) for f in self.factor_array], dtype=torch.long)
        return self

    @property
    def images(self):                       # float view for code that expects (N,1,H,W) tensors
        return torch.from_numpy(self.images_u8).float().div_(255.0).unsqueeze(1)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, i):
        return torch.from_numpy(self.images_u8[i]).float().div_(255.0).unsqueeze(0), self.labels[i]
