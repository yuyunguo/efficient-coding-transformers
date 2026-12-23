import torch.nn as nn
import timm


class ConvNeXt(nn.Module):
    """ConvNeXt (Liu et al., 2022) from timm, trained from scratch (no pretrained weights), 1 input channel.
    ConvNeXt-T (depths 3-3-9-3, dims 96-768, ~28M params) was designed as the convolutional counterpart of Swin-T, so it
    is the natural size- and recipe-matched modern CNN for our Swin. Uses LayerNorm, not BatchNorm."""
    def __init__(self, num_classes=10, in_channels=1, variant='convnext_tiny', drop_path_rate=0.0):
        super().__init__()
        self.net = timm.create_model(variant, pretrained=False, num_classes=num_classes, in_chans=in_channels,
                                     drop_path_rate=drop_path_rate)

    def forward(self, x):
        return self.net(x)

    def get_intermediate_features(self, x):
        """Output of each of the 4 stages (B, C, H, W), analogous to Swin's 4 stages."""
        x = self.net.stem(x); feats = []
        for s in self.net.stages:
            x = s(x); feats.append(x)
        return feats
