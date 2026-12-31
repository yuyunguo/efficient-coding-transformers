"""One network, exchangeable parts (MECHANISM_PROTOCOL.md). Everything except `stem` and `mixer` is identical: 16 x 16 tokens, learned positions,
pre-norm blocks, MLP, mean pooling over tokens (no CLS token, which a convolution could not read)."""
import torch, torch.nn as nn, torch.nn.functional as F
from models.vit import MLP

# Starting signal: SD across images of a token value at initialization (64 images of draw 97, mean over 20 seeds). The factors raise every tokenizer to the
# level of the paper's convolutional stem; 'patch' and 'conv' are the paper's own tokenizers, unchanged. MIX does the same for the output of the first mixer.
GAIN = {'patch': 1.0, 'conv': 1.0, 'patch_loud': 3.44, 'overlap': 3.16, 'deep': 25.0, 'conv_nonorm': 23.03}; MIX = 2.47

def make_stem(kind, C, ch=1):
    m = build_stem('patch' if kind == 'patch_loud' else kind, C, ch); last = m if isinstance(m, nn.Conv2d) else m[-1]
    with torch.no_grad(): last.weight.mul_(GAIN[kind])
    return m
def build_stem(kind, C, ch):
    if kind == 'patch': return nn.Conv2d(ch, C, 8, 8)                              # no overlap, one linear layer
    if kind == 'overlap': return nn.Conv2d(ch, C, 15, 8, 7)                        # overlap, one linear layer; same 15-pixel field as 'conv'
    assert kind in ('deep', 'conv_nonorm', 'conv'), kind                           # three layers with ReLU: no overlap; overlap; overlap and GroupNorm
    k, p = (2, 0) if kind == 'deep' else (3, 1); N = (lambda c: nn.GroupNorm(8, c)) if kind == 'conv' else (lambda c: nn.Identity())   # GroupNorm pools over the whole image
    return nn.Sequential(nn.Conv2d(ch, 32, k, 2, p), N(32), nn.ReLU(), nn.Conv2d(32, 64, k, 2, p), N(64), nn.ReLU(), nn.Conv2d(64, C, k, 2, p))

class Attention(nn.Module):
    def __init__(s, C, heads, grid, window=None):
        super().__init__(); s.h = heads; s.qkv = nn.Linear(C, 3 * C, bias=False); s.proj = nn.Linear(C, C); m = None
        if window:                                                                 # each token sees the same window x window neighbourhood as the convolution
            r = torch.arange(grid); d = (r[:, None] - r[None]).abs() <= window // 2; m = (d[:, None, :, None] & d[None, :, None, :]).reshape(grid ** 2, grid ** 2)
        s.register_buffer('mask', m, persistent=False)
    def forward(s, x):
        B, N, C = x.shape; q, k, v = s.qkv(x).reshape(B, N, 3, s.h, C // s.h).permute(2, 0, 3, 1, 4)
        return s.proj(F.scaled_dot_product_attention(q, k, v, attn_mask=s.mask).transpose(1, 2).reshape(B, N, C))

class ConvMixer(nn.Module):
    """Linear - GELU - depthwise k x k - linear; hidden width chosen to match the parameters of Attention."""
    def __init__(s, C, grid, k=7):
        super().__init__(); m = round((4 * C * C + C - C) / (2 * C + k * k + 2)); s.g = grid; s.a = nn.Linear(C, m); s.d = nn.Conv2d(m, m, k, 1, k // 2, groups=m); s.b = nn.Linear(m, C)
        with torch.no_grad(): s.b.weight.mul_(MIX); s.b.bias.mul_(MIX)
    def forward(s, x):
        B, N, C = x.shape; x = F.gelu(s.a(x)).transpose(1, 2).reshape(B, -1, s.g, s.g); return s.b(s.d(x).flatten(2).transpose(1, 2))

class Block(nn.Module):
    def __init__(s, C, heads, ratio, grid, mixer):
        super().__init__(); s.n1 = nn.LayerNorm(C); s.n2 = nn.LayerNorm(C); s.mlp = MLP(C, ratio)
        s.mix = ConvMixer(C, grid) if mixer == 'conv' else Attention(C, heads, grid, {'attn': None, 'local': 7}[mixer])
    def forward(s, x): x = x + s.mix(s.n1(x)); return x + s.mlp(s.n2(x))

class ModularViT(nn.Module):
    def __init__(s, stem='patch', mixer='attn', num_classes=10, img_size=128, embed_dim=96, depth=6, num_heads=6, mlp_ratio=4.0):
        super().__init__(); g = img_size // 8; s.stem = make_stem(stem, embed_dim); s.pos = nn.Parameter(torch.zeros(1, g * g, embed_dim)); nn.init.trunc_normal_(s.pos, std=.02)
        s.blocks = nn.Sequential(*[Block(embed_dim, num_heads, mlp_ratio, g, mixer) for _ in range(depth)]); s.norm = nn.LayerNorm(embed_dim); s.head = nn.Linear(embed_dim, num_classes)
    def forward(s, x): return s.head(s.norm(s.blocks(s.stem(x).flatten(2).transpose(1, 2) + s.pos)).mean(1))
