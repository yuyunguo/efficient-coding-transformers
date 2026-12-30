#!/bin/bash
# Submit a run list of ATTRIBUTION_PROTOCOL.md. Finished runs are skipped.
#   bash cluster/submit_attribution.sh outputs_h100/manifests/ATTR_main.txt
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/config.sh
mkdir -p "$OUT/logs" "$OUT/manifests" "$OUT/slurm"

FLAGS=(--gres="$GRES" --cpus-per-task="$CPUS" --mem="$MEM" --time="$TIME_LIMIT")
[ -n "$PARTITION" ] && FLAGS+=(--partition="$PARTITION")
[ -n "$ACCOUNT" ] && FLAGS+=(--account="$ACCOUNT")
[ -n "$QOS" ] && FLAGS+=(--qos="$QOS")

py() { [ -n "$MODULES" ] && module load $MODULES; source "$VENV/bin/activate"; python "$@"; }

submit_manifest() {  # $1 manifest, rest: extra sbatch flags. Prints job id.
  local m=$1; shift; local n; n=$(grep -c . "$m")
  [ "$n" -eq 0 ] && { echo "empty manifest $m" >&2; return 1; }
  sbatch --parsable "${FLAGS[@]}" "$@" --array=0-$((n - 1))%"$MAX_CONCURRENT" \
    --output="$OUT/slurm/%x_%A_%a.out" --export=ALL,MANIFEST="$m" cluster/run_array_attribution.sbatch
}

submit_manifest "${1:?run list}" --job-name=ect_attr
