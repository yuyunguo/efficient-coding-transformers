#!/usr/bin/env python
"""train_v2.py with the exchangeable network of MECHANISM_PROTOCOL.md added as presets mod_{tokenizer}_{mixer} (use with --arch vit). train_v2.py is not modified."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_v2 as T
from models.modular_vit import GAIN, ModularViT
for _s in GAIN:
    for _m in ('attn', 'local', 'conv'): T.PRESETS[f'mod_{_s}_{_m}'] = {'mod': (_s, _m)}
_get = T.get_model
def get_model(cfg):
    if 'mod' not in cfg['model']: return _get(cfg)
    s, m = cfg['model']['mod']; assert cfg['model']['embed_dim'] == 96; return ModularViT(s, m, cfg['dataset']['num_classes'], cfg['dataset']['image_size'])
T.get_model = get_model
if __name__ == '__main__': T.main()
