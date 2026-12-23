#!/bin/bash
# One-time environment setup on the cluster (run on the login node; needs internet for pip).
# Local reference environment: Python 3.12.5, torch 2.11.0, timm 1.0.26, numpy 2.3.5, einops 0.8.2, PyYAML 6.0.3.
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/config.sh
[ -n "$MODULES" ] && module load $MODULES
python3 -m venv "$VENV"
source "$VENV/bin/activate"
pip install --upgrade pip
pip install torch==2.11.0 torchvision==0.26.0 --index-url "$TORCH_INDEX" \
  || { echo "torch 2.11.0 not on $TORCH_INDEX; installing latest torch from it"; pip install torch torchvision --index-url "$TORCH_INDEX"; }
pip install -r cluster/requirements.txt
python - <<'EOF'
import torch, timm, numpy, einops, yaml
print('torch', torch.__version__, 'cuda build', torch.version.cuda, '| timm', timm.__version__, '| numpy', numpy.__version__)
print('CUDA visible on this node:', torch.cuda.is_available(), '(False is normal on a login node without GPUs)')
EOF
echo "Environment ready at $VENV. Next: sbatch-free check with  bash cluster/submit.sh preflight"
