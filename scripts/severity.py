"""Severity bands and prevalence-adjusted predictive values (post hoc) from the development OOF predictions.
Usage: python severity.py <derived> <out_dir>   (needs <out_dir>/oof_new.csv from cv_table.py)"""
import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from common import load_dev
der, OUT = sys.argv[1:3]
d = load_dev(der); o = pd.read_csv(f"{OUT}/oof_new.csv", dtype={"media_id": str}); d = d.merge(o, on="media_id")
ctl = d[d.label == 0]; dem = d[d.label == 1]
def boot(sub, col):
    pid = sub.participant_id.unique(); ix = {g: np.where(sub.participant_id.values == g)[0] for g in pid}; rng = np.random.default_rng(0); v = []
    for _ in range(2000):
        s = np.concatenate([ix[g] for g in rng.choice(pid, len(pid))])
        if len(np.unique(sub.label.values[s])) == 2: v.append(roc_auc_score(sub.label.values[s], sub[col].values[s]))
    return f"{roc_auc_score(sub.label, sub[col]):.3f} [{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]"
rows = []
for nm, m in [("MMSE 24-30", dem.mmse >= 24), ("MMSE 20-23", (dem.mmse >= 20) & (dem.mmse < 24)), ("MMSE 10-19", (dem.mmse >= 10) & (dem.mmse < 20)),
              ("MMSE <10", dem.mmse < 10), ("CDR 0.5-1", dem.cdr <= 1), ("CDR >=2", dem.cdr >= 2)]:
    sub = pd.concat([dem[m], ctl]); rows.append({"band": nm, "n": int(m.sum()), "T-adj": boot(sub, "T-adj"), "F-adj": boot(sub, "F-adj")})
pd.DataFrame(rows).to_csv(f"{OUT}/severity.csv", index=False); print(pd.DataFrame(rows).to_string(index=False))
first = d.loc[d.groupby("participant_id").visit.idxmin()]; rows = []
for nm, dd in [("recording", d), ("participant (first visit)", first), ("MMSE >=24 vs controls", pd.concat([dem[dem.mmse >= 24], ctl]))]:
    p = (dd["T-adj"] >= 0.5).values; y = (dd.label == 1).values; se = (p & y).sum() / y.sum(); sp = (~p & ~y).sum() / (~y).sum()
    ppv = lambda pr: se * pr / (se * pr + (1 - sp) * (1 - pr)); npv = lambda pr: sp * (1 - pr) / (sp * (1 - pr) + (1 - se) * pr)
    rows.append({"level": nm, "prevalence": y.mean(), "sens": se, "spec": sp, "PPV10": ppv(.1), "PPV5": ppv(.05), "NPV5": npv(.05)})
pd.DataFrame(rows).to_csv(f"{OUT}/predictive_values.csv", index=False); print(pd.DataFrame(rows).round(3).to_string(index=False))
