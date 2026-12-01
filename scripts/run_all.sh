#!/bin/bash
# Development-set analyses of the paper, in order. No locked-test participant is used
# (common.load_dev asserts it). Usage: bash run_all.sh <derived_dir> <out_dir> <results_dir> <fig_dir>
set -e
DER=$1; OUT=$2; RES=$3; FIG=$4; mkdir -p "$OUT" "$FIG"; cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
# 1. Discrimination (Table I, ASR CV)
python3 cv.py "$DER" "$OUT" ctrl "Demographics only|DEMO|none|demo|0" "Interviewer only|INV|none|demo|0" \
  "Speech length only|LEN|none|demo|0" "Silence-only audio|SIL|none|demo|0" "F|F|none|demo|0" "F leaky|F|none|demo|1" \
  "F-adj|F|within|demo|0" "F-adj+inv|F|within|demo+inv|0"
python3 cv.py "$DER" "$OUT" text "T BERT pause|BERT-pause|none|demo|0" "T BERT plain|BERT-plain|none|demo|0" \
  "T-adj BERT|BERT-pause|within|demo|0" "T pause|T-pause|none|demo|0" "T plain|T-plain|none|demo|0" \
  "T-adj|T-pause|within|demo|0" "T-adj+inv|T-pause|within|demo+inv|0" "T main|T-main|none|demo|0" \
  "T-adj main|T-main|within|demo|0" "T-adj plain|T-plain|within|demo|0"
python3 cv.py "$DER" "$OUT" asr "T asr-oracle|T-asr-oracle|none|demo|0" "T-adj asr-oracle|T-asr-oracle|within|demo|0" \
  "T asr-nodiar|T-asr-nodiar|none|demo|0" "T-adj asr-nodiar|T-asr-nodiar|within|demo|0"
python3 cv_table.py "$DER" "$OUT"
python3 probe.py "$DER" "$OUT/probe_demo.csv"
python3 severity.py "$DER" "$OUT"
# 2. 200 development resplits per model, then referral (Table II, class-wise budgets)
bash run_resplits.sh resplit_jobs.txt "$DER" "$OUT" 3
for f in "$OUT"/rs_*.npz; do n=$(basename "$f" .npz); python3 referral.py "$f" "$OUT/ref_${n#rs_}" --classwise; done
# 3. Minimum speech, calibration size, Delaware adjusted model
python3 minspeech.py "$OUT"
cp "$OUT/ref_T-pause_within_demo_curve.csv" "$OUT/referral_risk_curve_T-adj.csv"
cp "$OUT/ref_F_within_demo_curve.csv" "$OUT/referral_risk_curve_F-adj.csv"
(cd "$OUT" && python3 "$OLDPWD/calibration_size.py" . T-adj F-adj && python3 "$OLDPWD/calibration_size_sim.py" . calibration_size_simulation.csv T-adj F-adj)
python3 delaware_adj.py "$DER" "$OUT"
# 4. Figures (RES holds the locked-test and external result CSVs from run_locked_test.py and run_external.py)
python3 make_figures.py "$OUT" "$RES" "$FIG"
