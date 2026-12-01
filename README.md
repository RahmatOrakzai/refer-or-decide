# Refer or Decide: code, splits and protocol

Code for "Refer or Decide: What Risk Certification Can and Cannot Establish for Speech-Based Dementia
Screening". It covers participant-grouped evaluation with shortcut controls, linear nuisance adjustment,
Learn-then-Test (LTT) referral, the calibration-size analysis, the external corpora and the Whisper
pipeline.

**No data is included.** DementiaBank (TalkBank) audio and transcripts are available to registered
members only. Get the Pitt, Lu and Delaware corpora from https://dementia.talkbank.org under its terms
of use. This repository holds only recording identifiers, split assignments, scripts and the protocol.

## Contents
- `protocol/protocol.md`: the pre-specified evaluation protocol (written before the locked test was
  opened; not registered with a third party). It includes the change log and Addenda A–C; Addendum C
  is declared post hoc.
- `splits/pitt_splits.csv`, `splits/protocol_folds.csv`: participant-level split and fold assignments
  per recording (TalkBank media id). `locked_test` marks the 50 held-out participants, and
  `fold_r0..r9` give the ten repeats of grouped 5-fold CV. Diagnosis labels are left out; they come
  from the corpus metadata.
- `scripts/`: every script used for the paper (see the pipeline below).

## Pipeline (run from a folder holding the derived tables)
1. `make_splits.py`, `make_protocol_folds.py`, `age_match.py`: participant-level splits, CV folds and
   the age/education-matched subset.
2. `extract_chat_features.py`: participant features (F) and interviewer counts from CHAT.
   `make_par_text.py`, `make_main_tier_text.py`: participant text (with and without pause tokens,
   word prefixes, main tier) for Pitt, Lu and Delaware. `make_asr_text.py`: Whisper text (oracle and
   no diarisation).
3. `embed_text.py`, `embed_columns.py`, `validate_embeddings.py`: frozen RoBERTa/BERT mean-pooled
   embeddings.
4. `run_all.sh <derived> <out> <results> <figs>`: every development-set analysis, in order:
   - `cv.py`, `cv_table.py`: 10x participant-grouped 5-fold CV (Table I, ASR table, OOF predictions).
   - `probe.py`: demographic information left in the embeddings after adjustment.
   - `severity.py`: severity bands and prevalence-adjusted predictive values (post hoc).
   - `run_resplits.sh`, `resplits.py`, `referral.py`: 200 participant resplits of the development set;
     conformal, Mondrian conformal, plug-in, LTT (Bonferroni, fixed sequence, per-education) and
     separate false-omission / false-discovery budgets.
   - `minspeech.py`: minimum-speech rule. `calibration_size.py`, `calibration_size_sim.py`: calibration
     size needed. `delaware_adj.py`: adjusted model on Delaware.
   - `make_figures.py`: paper figures.
5. `run_external.py`: Lu and Delaware discrimination and certificate transfer (trained on development
   participants only).
6. `run_finetune.py`: fine-tuned RoBERTa reference (one repeat).
7. `run_locked_test.py`: one-time locked-test evaluation of the pre-specified model. It refuses to run
   twice without `--force`. `locked_and_threshold_analyses.py`: its bootstrap intervals, visit-gap
   analysis and predictive values of the certified threshold.

## Leakage safeguards
`common.load_dev()` keeps development recordings only and asserts that none of the 50 locked-test
participants remains; every development analysis loads data through it. `resplits.py` and `cv.py`
assert that training and evaluation participants never overlap. The adjustment (`common.adjust`) is
fitted on training rows only, within diagnostic groups (u ~ z + y; only the z term is removed), with
age, education and sex as covariates; `demo+inv` adds the six interviewer counts as a sensitivity
analysis.

Seeds: resplit r uses `numpy.random.default_rng(r)`. The locked-test split uses seed 2026, and
bootstraps use seed 0.
