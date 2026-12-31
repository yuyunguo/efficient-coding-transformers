#!/bin/bash
# Run PLAT_main.txt on one GPU, replicate by replicate, N at a time. Finished runs are skipped, so it can be restarted.
#   bash phase2/run_plateau_local.sh PLAT_main.txt outputs_plateau 2
set -u
cd "$(dirname "$0")/.."; LIST=$1; export OUT=$2; N=${3:-1}; mkdir -p "$OUT/logs"; export OMP_NUM_THREADS=3
one() { local n; n=$(echo "$1" | sed -E 's/.*--label_mode ([^ ]+).*--arch ([^ ]+) --lr ([^ ]+).*/\1_\2_\3/'); python phase2/train_plateau.py --out "$OUT" $1 > "$OUT/logs/$n.log" 2>&1; echo "$(date -Is) $n exit=$?" >> "$OUT/logs/_done.txt"; }
export -f one
awk '{for(i=1;i<=NF;i++) if($i=="--seed") print $(i+1)"\t"$0}' "$LIST" | sort -s -n -k1,1 | cut -f2- | tr '\n' '\0' | xargs -0 -P "$N" -I{} bash -c 'one "$1"' _ {}
