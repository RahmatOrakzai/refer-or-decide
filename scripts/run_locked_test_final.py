"""Locked-test evaluation of the final pipeline (within-class demographic adjustment).

Same procedure as the protocol's locked-test run: train on 60% of development participants, calibrate the
referral layer (Bonferroni LTT, delta = 0.10, grid 0.95..0.55) on the other 40% (one visit per participant),
evaluate once on the 50 locked-test participants (one visit per participant primary; all visits secondary).
No locked-test participant enters training, adjustment, tuning or calibration (asserted).

Usage: python run_locked_test_final.py <derived> <out_dir> <input> <adjust> <covars> <tag>
"""
import sys, numpy as np, pandas as pd
from scipy.stats import binom, beta
from sklearn.metrics import roc_auc_score
from common import get_X, covars, adjust, fit_predict

der, out, inp, mode, cv, tag = sys.argv[1:7]
ids = {"media_id": str, "participant_id": str}
m = pd.read_csv(f"{der}/pitt_master_recordings.csv", dtype=ids)
f = pd.read_csv(f"{der}/chat_features.csv", dtype={"media_id": str})
fo = pd.read_csv(f"{der}/protocol_folds.csv", dtype=ids)[["media_id", "locked_test"]]
sp = pd.read_csv(f"{der}/pitt_splits.csv", dtype=ids)
d = m.merge(f, on="media_id").merge(fo, on="media_id")
d = d[d.transcript_found == True].reset_index(drop=True)
d["male"] = (d.sex == "male").astype(float)
locked_p = set(sp.loc[sp.split == "test", "participant_id"])
locked = d.participant_id.isin(locked_p).values
assert (locked == d.locked_test.astype(str).eq("True").values).all() and len(locked_p) == 50

X = get_X(d, der, inp); Z = covars(d, cv); y = d.label.values; g = d.participant_id.values
GRID = np.round(np.arange(0.95, 0.5, -0.05), 2); DELTA = 0.10; ALPHAS = [0.05, 0.10, 0.15, 0.20]

dev_p = d.participant_id[~locked].unique()
rng = np.random.default_rng(2026); perm = rng.permutation(dev_p); calp = set(perm[: int(0.4 * len(perm))])
tr = np.where(~locked & ~d.participant_id.isin(calp))[0]
one = d.groupby("participant_id").sample(1, random_state=2026).index.values
cal = np.array([i for i in one if g[i] in calp]); te1 = np.array([i for i in one if locked[i]]); teall = np.where(locked)[0]
assert not (set(g[tr]) & locked_p) and not (set(g[cal]) & locked_p) and not (set(g[tr]) & set(g[cal]))

Xa = adjust(X, Z, y, tr, mode)            # adjustment fitted on training rows only
p = np.full(len(d), np.nan); idx = np.r_[cal, teall]; p[idx] = fit_predict(Xa, y, g, tr, idx)
pred = (p >= 0.5).astype(int); conf = np.maximum(p, 1 - p); err = pred != y
edu_hi = d.education_years.values > 12; age_hi = d.age_at_visit.values >= 70
STRATA = {"education <=12": ~edu_hi, "education >12": edu_hi, "age <70": ~age_hi, "age >=70": age_hi}

def ltt(c, e, alpha, mode="bonferroni"):
    lam_ok = None
    for lam in GRID:
        s = c >= lam; n, k = s.sum(), e[s].sum(); pv = binom.cdf(k, n, alpha) if n else 1.0
        if mode == "bonferroni":
            if pv <= DELTA / len(GRID): lam_ok = lam
        elif pv <= DELTA: lam_ok = lam
        else: break
    return lam_ok

def conformal(cal, te, alpha):
    inc = {}
    for k in (0, 1):
        sc = 1 - p if k == 1 else p
        s = np.sort(sc[cal][y[cal] == k]); n = len(s); j = int(np.ceil((n + 1) * (1 - alpha)))
        q = s[j - 1] if j <= n else np.inf; inc[k] = sc[te] <= q
    return inc[0], inc[1]

def ub(k, n):  # one-sided 95% exact (Clopper-Pearson) upper bound
    return beta.ppf(0.95, k + 1, n - k) if k < n else 1.0

rows = []
for tname, te in (("one visit", te1), ("all visits", teall)):
    auc = roc_auc_score(y[te], p[te])
    for alpha in ALPHAS:
        i0, i1 = conformal(cal, te, alpha); cov = np.where(y[te] == 1, i1, i0); single = i0 ^ i1
        rows.append({"test": tname, "method": "conformal", "alpha": alpha, "auc": auc, "n_auto": int(single.sum()),
                     "auto_rate": single.mean(), "err_auto": (single & ~cov).sum() / max(single.sum(), 1)})
        for mname, cells, lmode in (("LTT-bonferroni", {"all": np.ones(len(d), bool)}, "bonferroni"),
                             ("LTT-fixed-sequence", {"all": np.ones(len(d), bool)}, "fixed"),
                             ("LTT-bonferroni-per-education", {"lo": ~edu_hi, "hi": edu_hi}, "bonferroni")):
            auto = np.zeros(len(te), bool); lams = []
            for cell in cells.values():
                cc = cal[cell[cal]]; lam = ltt(conf[cc], err[cc], alpha, lmode); lams.append(lam)
                if lam is not None: auto |= cell[te] & (conf[te] >= lam)
            e = err[te]; k, n = int(e[auto].sum()), int(auto.sum())
            r = {"test": tname, "method": mname, "alpha": alpha, "auc": auc, "lambda": lams, "n_auto": n,
                 "auto_rate": auto.mean(), "n_err": k, "err_auto": k / n if n else np.nan, "ub95": ub(k, n) if n else np.nan,
                 "sens_auto": (~e[auto & (y[te] == 1)]).mean() if (auto & (y[te] == 1)).any() else np.nan,
                 "spec_auto": (~e[auto & (y[te] == 0)]).mean() if (auto & (y[te] == 0)).any() else np.nan}
            for sn, sm in STRATA.items():
                a2 = auto & sm[te]; r[f"err[{sn}]"] = e[a2].mean() if a2.any() else np.nan
            rows.append(r)
R = pd.DataFrame(rows); R.to_csv(f"{out}/locked_test_final_{tag}.csv", index=False)
pd.DataFrame({"media_id": d.media_id.values[teall], "participant_id": g[teall], "label": y[teall], "p": p[teall],
              "in_one_visit_set": np.isin(teall, te1), "visit": d.visit.values[teall]}).to_csv(f"{out}/locked_test_final_predictions_{tag}.csv", index=False)
print(tag, "n_train", len(tr), "n_cal", len(cal), "cal controls", int((y[cal] == 0).sum()), "n_test", len(te1))
pd.set_option("display.width", 250)
print(R.drop(columns=[c for c in R.columns if c.startswith("err[")]).round(3).to_string(index=False))
