import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.cnn import SimpleCNN
from models.resnet import ResNet18
from models.vit import VisionTransformer
from models.swin import SwinTransformer
from datasets.feature_dataset import SyntheticFeatureDataset
from datasets.relational_dataset import SyntheticRelationalDataset
from datasets.compositional_dataset import SyntheticCompositionalDataset
from datasets.multistep_compositional_dataset import SyntheticMultiStepCompositionalDataset
from training.train_model import train_model


def get_dataset(config, split='train', seed=None):
    dataset_type = config['dataset']['type']
    n = config['dataset'].get('train_samples' if split == 'train' else 'val_samples',
                               10000)
    if dataset_type == 'feature':
        return SyntheticFeatureDataset(
            num_samples=n,
            image_size=config['dataset']['image_size'],
            num_classes=config['dataset']['num_classes'],
            split=split,
            seed=seed
        )
    elif dataset_type == 'relational':
        return SyntheticRelationalDataset(
            num_samples=n,
            image_size=config['dataset']['image_size'],
            num_classes=config['dataset']['num_classes'],
            split=split,
            seed=seed
        )
    elif dataset_type == 'compositional':
        return SyntheticCompositionalDataset(
            num_samples=n,
            image_size=config['dataset']['image_size'],
            num_classes=config['dataset']['num_classes'],
            split=split,
            seed=seed
        )
    elif dataset_type == 'multistep_compositional':
        return SyntheticMultiStepCompositionalDataset(
            num_samples=n,
            image_size=config['dataset']['image_size'],
            num_classes=config['dataset']['num_classes'],
            split=split,
            seed=seed
        )
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")


def get_model(config):
    architecture = config['model']['architecture']
    num_classes = config['dataset']['num_classes']
    in_channels = config['dataset'].get('in_channels', 1)

    if architecture == 'cnn':
        return SimpleCNN(num_classes=num_classes,
                         in_channels=in_channels,
                         image_size=config['dataset']['image_size'],
                         hidden_dim=config['model'].get('hidden_dim', None),
                         channels=config['model'].get('channels', None),
                         dropout=config['model'].get('dropout', 0.5))
    elif architecture == 'resnet':
        return ResNet18(num_classes=num_classes, in_channels=in_channels)
    elif architecture == 'vit':
        num_heads = config['model'].get('num_heads', 6)
        if isinstance(num_heads, list):
            num_heads = 6
        return VisionTransformer(
            img_size=config['dataset']['image_size'],
            patch_size=config['model'].get('patch_size', 8),
            in_channels=in_channels,
            num_classes=num_classes,
            embed_dim=config['model'].get('embed_dim', 192),
            depth=config['model'].get('depth', 6),
            num_heads=num_heads,
            stem=config['model'].get('stem', 'patch'),
            fused_attn=config['model'].get('fused_attn', False)
        )
    elif architecture == 'swin':
        return SwinTransformer(
            img_size=config['dataset']['image_size'],
            in_channels=in_channels,
            num_classes=num_classes,
            embed_dim=config['model'].get('embed_dim', 96),
            depths=config['model'].get('depths', [2, 2, 6, 2]),
            num_heads=config['model'].get('num_heads', [3, 6, 12, 24]),
            window_size=config['model'].get('window_size', 7),
            patch_size=config['model'].get('patch_size', 4),
            abs_pos=config['model'].get('abs_pos', False)
        )
    elif architecture == 'mlp':
        from models.mlp import MLP
        return MLP(num_classes=num_classes, in_channels=in_channels, image_size=config['dataset']['image_size'],
                   hidden_dim=config['model'].get('hidden_dim', 512), depth=config['model'].get('depth', 3))
    elif architecture == 'convnext':
        from models.convnext import ConvNeXt
        return ConvNeXt(num_classes=num_classes, in_channels=in_channels,
                        variant=config['model'].get('variant', 'convnext_tiny'),
                        drop_path_rate=config['model'].get('drop_path_rate', 0.0))
    else:
        raise ValueError(f"Unknown architecture: {architecture}")


def main():
    import yaml
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--model', type=str, required=True, help='Model architecture')
    parser.add_argument('--gpu', type=int, default=0, help='GPU device')
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    config['model']['architecture'] = args.model
    
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    print('Loading datasets...')
    train_dataset = get_dataset(config, split='train')
    val_dataset = get_dataset(config, split='val')
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    print(f'Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}')
    
    print('Creating model...')
    model = get_model(config)
    model = model.to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f'Model parameters: {num_params:,}')
    
    checkpoint_dir = f"checkpoints/{config['dataset']['name']}_{args.model}"
    print(f'Checkpoint directory: {checkpoint_dir}')
    
    print('Starting training...')
    model = train_model(config, model, train_loader, val_loader, device, checkpoint_dir)
    
    print('Training finished!')


if __name__ == '__main__':
    main()
