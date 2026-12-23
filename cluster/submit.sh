#!/bin/bash
# Submit the batch. Run from anywhere; operates in the repo root.
#   bash cluster/submit.sh preflight   # 1 GPU job: env check + 1-epoch smoke/timing of every architecture (~10 min)
#   bash cluster/submit.sh all         # stage A (LR checks + 92 runs), then stage B auto-submitted after the LR checks
#   bash cluster/submit.sh B           # (re)build and submit stage B by hand (if the auto step could not run sbatch)
#   bash cluster/submit.sh retry FILE  # resubmit a manifest; finished runs are skipped automatically
#   bash cluster/submit.sh status      # queue + progress counts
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
    --output="$OUT/slurm/%x_%A_%a.out" --export=ALL,MANIFEST="$m" cluster/run_array.sbatch
}

case "${1:-}" in
  preflight)
    sbatch "${FLAGS[@]}" --time=01:00:00 --job-name=ect_preflight --output="$OUT/slurm/preflight_%j.out" cluster/preflight.sbatch
    echo "Watch: tail -f $OUT/slurm/preflight_*.out" ;;
  all)
    py cluster/make_manifest.py A1 > "$OUT/manifests/A1.txt"
    py cluster/make_manifest.py Arest > "$OUT/manifests/Arest.txt"
    j1=$(submit_manifest "$OUT/manifests/A1.txt" --job-name=ect_A1)
    j2=$(submit_manifest "$OUT/manifests/Arest.txt" --job-name=ect_A)
    # Stage B selector: tiny job (requests a GPU only because some GPU partitions require one) after all LR checks end (any exit state). It builds manifest B and submits it.
    jb=$(sbatch --parsable "${FLAGS[@]}" --gres="$GRES" --time=00:20:00 --job-name=ect_selectB \
         --dependency=afterany:"$j1" --output="$OUT/slurm/selectB_%j.out" --wrap="bash cluster/submit.sh B")
    echo "A1 (LR checks, $(grep -c . "$OUT/manifests/A1.txt") runs): job $j1"
    echo "A  (main,      $(grep -c . "$OUT/manifests/Arest.txt") runs): job $j2"
    echo "B selector (after $j1): job $jb  -> submits stage B (20 runs)"
    echo "$j1 $j2 $jb" > "$OUT/manifests/jobids_A.txt" ;;
  B)
    py cluster/make_manifest.py B --out "$OUT" > "$OUT/manifests/B.txt" 2> "$OUT/manifests/B_selection.txt"
    cat "$OUT/manifests/B_selection.txt"
    jB=$(submit_manifest "$OUT/manifests/B.txt" --job-name=ect_B)
    echo "B ($(grep -c . "$OUT/manifests/B.txt") runs): job $jB" | tee -a "$OUT/manifests/B_selection.txt" ;;
  retry)
    submit_manifest "${2:?manifest file}" --job-name=ect_retry ;;
  status)
    squeue -u "$USER" -o "%.18i %.12j %.8T %.10M %R" | head -40
    total=$(cat "$OUT"/manifests/{A1,Arest,B}.txt 2>/dev/null | grep -c . || true)
    done_n=$(find "$OUT" -name result.json | wc -l)
    fail_n=$(grep -c "exit=[^0]" "$OUT/logs/_done.txt" 2>/dev/null || true)
    echo "finished runs: $done_n / $total in manifests   nonzero exits: ${fail_n:-0}" ;;
  *) sed -n '2,8p' "$0"; exit 1 ;;
esac
