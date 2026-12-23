import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange


class PatchEmbedding(nn.Module):
    def __init__(self, img_size=32, patch_size=8, in_channels=1, embed_dim=192):
        super(PatchEmbedding, self).__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size,
                              stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        x = rearrange(x, 'b c h w -> b (h w) c')
        return x


class ConvStem(nn.Module):
    """Three stride-2 3x3 convs (BN+ReLU after the first two): 8x downsampling, so the same token grid as patch_size=8.
    A small convolutional stem in the spirit of Xiao et al. (2021), not their exact stride-16 design.
    norm='bn' (default, original runs) or 'gn' (GroupNorm, 8 groups: no running statistics, so train and eval modes
    compute the same function; added after BN eval-mode instability was found in the conv-stem runs)."""
    def __init__(self, img_size=128, in_channels=1, embed_dim=192, norm='bn'):
        super().__init__()
        assert img_size % 8 == 0, img_size
        assert norm in ('bn', 'gn'), norm
        self.num_patches = (img_size // 8) ** 2
        N = (lambda c: nn.BatchNorm2d(c)) if norm == 'bn' else (lambda c: nn.GroupNorm(8, c))
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 2, 1), N(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, 2, 1), N(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, embed_dim, 3, 2, 1))

    def forward(self, x):
        return rearrange(self.proj(x), 'b c h w -> b (h w) c')


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=6, dropout=0.0, fused=False):
        super(MultiHeadAttention, self).__init__()
        self.fused = fused  # memory-efficient SDPA kernel; same math, but returns no attention weights
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=False)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.fused:
            x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout.p if self.training else 0.0)
            x = self.dropout(self.proj(x.transpose(1, 2).reshape(B, N, C)))
            return x, None
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.dropout(x)
        return x, attn


class MLP(nn.Module):
    def __init__(self, embed_dim, mlp_ratio=4.0, dropout=0.0):
        super(MLP, self).__init__()
        hidden_dim = int(embed_dim * mlp_ratio)
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_ratio=4.0, dropout=0.0, fused_attn=False):
        super(TransformerBlock, self).__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads, dropout, fused=fused_attn)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_ratio, dropout)

    def forward(self, x):
        attn_out, attn_weights = self.attn(self.norm1(x))
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, attn_weights


class VisionTransformer(nn.Module):
    def __init__(self, img_size=32, patch_size=8, in_channels=1, num_classes=10,
                 embed_dim=192, depth=6, num_heads=6, mlp_ratio=4.0, dropout=0.0, stem='patch', fused_attn=False):
        super(VisionTransformer, self).__init__()
        # stem='conv' replaces only the tokenizer; the transformer, CLS token and pos embedding are unchanged.
        assert stem in ('patch', 'conv', 'conv_gn'), stem
        self.patch_embed = (ConvStem(img_size, in_channels, embed_dim, norm='gn' if stem == 'conv_gn' else 'bn')
                            if stem.startswith('conv') else PatchEmbedding(img_size, patch_size, in_channels, embed_dim))
        num_patches = self.patch_embed.num_patches
        
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)
        
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout, fused_attn=fused_attn)
            for _ in range(depth)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x, return_attn=False):
        B = x.shape[0]
        x = self.patch_embed(x)
        
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        
        attn_weights_list = []
        for block in self.blocks:
            x, attn = block(x)
            if return_attn:
                attn_weights_list.append(attn)
        
        x = self.norm(x)
        logits = self.head(x[:, 0])
        
        if return_attn:
            return logits, attn_weights_list
        return logits

    def get_intermediate_features(self, x):
        features = []
        B = x.shape[0]
        x = self.patch_embed(x)
        
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        
        for i, block in enumerate(self.blocks):
            x, _ = block(x)
            if i in [0, 2, 4]:
                features.append(x.clone().detach())
        
        x = self.norm(x)
        features.append(x.clone().detach())
        
        return features
