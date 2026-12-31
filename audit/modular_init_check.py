"""Starting signal of every tokenizer and mixer in models/modular_vit.py. 'fit' prints the factors; default checks that the stored factors work. CPU, under a minute."""
import sys; sys.path.insert(0, '.')
import torch, numpy as np, models.modular_vit as V
from datasets_v2 import make_dataset
torch.set_num_threads(4); x = torch.from_numpy(make_dataset('compositional', 'val', 64, 97, 'hash10', None).images_u8).float().div(255).unsqueeze(1); fit = 'fit' in sys.argv
if fit: V.GAIN = dict.fromkeys(V.GAIN, 1.); V.MIX = 1.
seeds = range(20) if fit else range(100, 120); T, M = {}, {}
with torch.no_grad():
    for k in V.GAIN:
        v = []
        for s in seeds: torch.manual_seed(s); v.append(V.make_stem(k, 96)(x).std(0).mean().item())
        T[k] = np.mean(v)
    for mx in ('attn', 'local', 'conv'):
        v = []
        for s in seeds: torch.manual_seed(s); m = V.ModularViT('patch', mx); b = m.blocks[0]; v.append(b.mix(b.n1(m.stem(x).flatten(2).transpose(1, 2) + m.pos)).std().item())
        M[mx] = np.mean(v)
print('tokenizer signal', {k: round(float(v), 4) for k, v in T.items()}, '\nmixer output', {k: round(float(v), 4) for k, v in M.items()})
if fit: print('GAIN', {k: 1. if k in ('patch', 'conv') else round(float(T['conv'] / v), 2) for k, v in T.items()}, 'MIX', round(float(M['attn'] / M['conv']), 2))
else:
    assert all(abs(v / T['conv'] - 1) < .1 for k, v in T.items() if k != 'patch') and max(M.values()) / min(M.values()) < 1.1; print('starting signals match within 10%')
