# Revision analyses (December 2026)

These scripts produce every development-set number in the revised manuscript. They replace
`run_referral.py` and `run_referral_classwise.py`, whose resplits drew on all 246 participants,
including the 50 locked-test participants.

Leakage guards:
- `common.load_dev()` keeps development recordings only and asserts that none of the 50 locked-test
  participants (`pitt_splits.csv`, split == test) remains. Every script loads data through it.
- `resplits.py` asserts that train, calibration and test participants are disjoint in every resplit.
- `delaware_adj.py` trains on development participants only, with the same assertion.

Adjustment (`common.adjust`, mode `within`): fit u ~ (z - mean z) + y on the training rows and remove
only the covariate term. Primary covariates are age, education and sex (`demo`); `demo+inv` adds the six
interviewer counts as a sensitivity analysis. Mode `controls` reproduces the original controls-only fit.

Order of runs (`DER` = derived data folder, `OUT` = output folder):
1. `cv.py DER OUT <job> "label|input|adjust|covars|leaky" ...` then `cv_table.py` (Table I, ASR CV, OOF predictions).
2. `runq.sh jobs1.txt DER OUT` (and jobs2, jobs3): 200 development resplits per model.
3. `referral.py OUT/rs_<...>.npz OUT/ref_<...> [--classwise]`: Table II, class-wise budgets.
4. `minspeech.py`, `probe.py`, `delaware_adj.py`.
5. `../calibration_size.py` and `../calibration_size_sim.py` on the new `ref_*_curve.csv` files.
6. `figs.py ROOT RESULTS_DIR`: figures.

The locked-test results in the paper come from the original `run_locked_test.py` run of the
pre-specified model and were not recomputed.
