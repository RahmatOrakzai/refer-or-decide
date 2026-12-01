#!/bin/bash
# Run a list of resplit jobs (lines: <input> <adjust> <covars>), N at a time.
# Usage: runq.sh <jobs.txt> <derived_dir> <out_dir> [N]
JOBS=$1; DER=$2; OUT=$3; N=${4:-3}
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DER OUT
while read inp mode cv; do
  [ -z "$inp" ] && continue
  [ -f "$OUT/rs_${inp}_${mode}_${cv}.npz" ] && continue
  echo "$inp $mode $cv"
done < "$JOBS" | xargs -P "$N" -L1 bash -c 'python3 resplits.py "$DER" "$OUT/rs_$0_$1_$2.npz" $0 $1 $2 > "$OUT/log_$0_$1_$2.txt" 2>&1'
