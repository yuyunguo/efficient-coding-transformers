# Cluster settings: the ONLY file you should need to edit. Sourced by every cluster/*.sh / *.sbatch script.
# Lines marked EDIT are guesses; leave a value empty ("") to omit that sbatch flag.

export PARTITION=""          # EDIT: H100 partition, e.g. "gpu" or "h100"
export ACCOUNT=""            # EDIT: --account, if your cluster requires one
export QOS=""                # EDIT: --qos, if required
export GRES="gpu:1"          # EDIT if the cluster names the GPU type, e.g. "gpu:h100:1"
export CPUS=4
export MEM="32G"
export TIME_LIMIT="08:00:00" # per run; Swin-T 150 epochs is expected ~1 h on an H100, 8 h is a generous cap
export MAX_CONCURRENT=8      # array throttle (%N): GPUs used at once

# Python environment. setup_env.sh creates $VENV; set MODULES to whatever your site needs first (or leave empty).
export MODULES=""            # EDIT: e.g. "python/3.12 cuda/12.6"
export VENV="$HOME/venvs/ect"
# Torch wheel index: cu126 works with drivers >= 560. Use cu128/cu130 if the cluster driver is new enough.
export TORCH_INDEX="https://download.pytorch.org/whl/cu126"

# Where results go (relative to the repo root on the cluster). Kept separate from the local outputs_v2/.
export OUT="outputs_h100"
