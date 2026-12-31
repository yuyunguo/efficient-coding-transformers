#!/bin/bash
# All runs of MECHANISM_PROTOCOL.md, Parts A and B, on one GPU, N at a time: tuning, extension, main. Finished runs are skipped, so it can be restarted.
#   bash phase2/run_mechanism_local.sh outputs_mechanism 2
set -u
cd "$(dirname "$0")/.."; export OUT=$1; N=${2:-1}; mkdir -p "$OUT/logs"; export OMP_NUM_THREADS=3
one() { local n; n=$(echo "$1" | sed -E 's/.*--seed ([^ ]+) --dataset_seed ([^ ]+) --tag _([^ ]+).*/\3_seed\1_ds\2/'); python phase2/train_mechanism.py --out "$OUT" $1 > "$OUT/logs/$n.log" 2>&1; echo "$(date -Is) $n exit=$?" >> "$OUT/logs/_done.txt"; }
export -f one
batch() { python phase2/make_mechanism_manifest.py "$1" "$OUT" || exit 1; local l=phase2/mechanism_lists/MECH_$1.txt
  awk '{for(i=1;i<=NF;i++) if($i=="--seed") print $(i+1)"\t"$0}' "$l" | sort -s -n -k1,1 | cut -f2- | tr '\n' '\0' | xargs -0 -r -P "$N" -I{} bash -c 'one "$1"' _ {}; }
batch tune; batch ext; batch main
