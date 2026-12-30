"""The first study's ambiguous generator, wrapped for train_v2.py. Images and labels come from the original class, unchanged.
dataset_seed 0 reproduces the first study's own training and validation draws; the test split is new. Accuracy ceiling: 81.63%."""
import torch
from datasets.compositional_dataset import SyntheticCompositionalDataset


class Generator1Original:
    task, image_size, num_classes, default_mode = 'compositional_v1', 128, 10, 'hash10'

    def __init__(self, num_samples, split='train', dataset_seed=0, label_mode=None, cell_filter=None):
        assert split in ('train', 'val', 'test') and dataset_seed == 0 and label_mode in (None, 'hash10') and cell_filter is None
        d = SyntheticCompositionalDataset(num_samples, 128, 10, split=split)      # default seed = hash of the split name, as in the first study
        self.label_mode, self.labels = 'hash10', d.labels
        self.images_u8 = (d.images[:, 0] * 255).to(torch.uint8).numpy()
