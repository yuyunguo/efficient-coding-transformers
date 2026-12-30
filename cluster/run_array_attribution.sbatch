#!/bin/bash
# One SLURM array task = one manifest line = one training run on one GPU (one run per GPU keeps wall-clock clean).
# Submitted by cluster/submit.sh, which sets --array, partition, etc. from cluster/config.sh.
# Required env: MANIFEST (path to manifest file). Idempotent: train_v2.py skips runs whose result.json exists,
# so resubmitting a manifest only redoes missing/failed runs.
#SBATCH --job-name=ect
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --requeue
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source cluster/config.sh
[ -n "$MODULES" ] && module load $MODULES
source "$VENV/bin/activate"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")
[ -z "$ARGS" ] && { echo "no manifest line for task $SLURM_ARRAY_TASK_ID"; exit 0; }
get() { echo "$ARGS" | sed -n "s/.*--$1 \([^ ]*\).*/\1/p"; }
NAME="$(get task)__$(get label_mode)__ds$(get dataset_seed)__$(get arch)$(get tag)_seed$(get seed)"
mkdir -p "$OUT/logs"
LOG="$OUT/logs/$NAME.log"
{
  echo "== $(date -Is) host=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
  echo "== args: $ARGS"
} >> "$LOG"
python phase2/train_attribution.py --out "$OUT" $ARGS >> "$LOG" 2>&1
rc=$?
echo "== exit=$rc $(date -Is)" >> "$LOG"
echo "$(date -Is) $NAME exit=$rc" >> "$OUT/logs/_done.txt"
exit $rc
