"""Discrimination table from cv.py outputs. Usage: python cv_table.py <derived> <out_dir>"""
import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from common import load_dev
der, OUT = sys.argv[1:3]; d = load_dev(der); y = d.label.values; g = d.participant_id.values
P = {}
for job in ["ctrl", "text", "asr"]:
    z = np.load(f"{OUT}/cv_{job}.npz", allow_pickle=True)
    assert (z["media_id"] == d.media_id.values).all()
    for l, p in zip(z["labels"], z["P"]): P[str(l)] = p
pid = np.unique(g); ix = {q: np.where(g == q)[0] for q in pid}; rng = np.random.default_rng(0)
BS = [np.concatenate([ix[q] for q in rng.choice(pid, len(pid))]) for _ in range(2000)]
first = d.first_visit_only.astype(str).eq("True").values; matched = d.age_matched.astype(str).eq("True").values
age = d.age_at_visit.values; edu = d.education_years.values
rows = []
for l, M in P.items():
    p = M.mean(0); per = [roc_auc_score(y, q) for q in M]
    v = [roc_auc_score(y[s], p[s]) for s in BS if len(np.unique(y[s])) == 2]
    w = 1 / pd.Series(g).map(pd.Series(g).value_counts()).values
    rows.append({"model": l, "AUC": roc_auc_score(y, p), "lo": np.percentile(v, 2.5), "hi": np.percentile(v, 97.5),
                 "per_mean": np.mean(per), "per_min": np.min(per), "per_max": np.max(per),
                 "matched": roc_auc_score(y[matched], p[matched]), "edu<=12": roc_auc_score(y[edu <= 12], p[edu <= 12]),
                 "edu>12": roc_auc_score(y[edu > 12], p[edu > 12]), "age<70": roc_auc_score(y[age < 70], p[age < 70]),
                 "age>=70": roc_auc_score(y[age >= 70], p[age >= 70]), "first": roc_auc_score(y[first], p[first]),
                 "pweighted": roc_auc_score(y, p, sample_weight=w), "seed0": per[0]})
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/cv_table.csv", index=False)
pd.set_option("display.width", 250); print(R.round(3).to_string(index=False))
def paired(a, b):
    pa, pb = P[a].mean(0), P[b].mean(0); rng2 = np.random.default_rng(1)
    dd = []
    for _ in range(2000):
        s = np.concatenate([ix[q] for q in rng2.choice(pid, len(pid))])
        if len(np.unique(y[s])) == 2: dd.append(roc_auc_score(y[s], pa[s]) - roc_auc_score(y[s], pb[s]))
    return f"{roc_auc_score(y, pa) - roc_auc_score(y, pb):+.3f} [{np.percentile(dd, 2.5):+.3f}, {np.percentile(dd, 97.5):+.3f}]"
def logit(p): p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))
fus = 1 / (1 + np.exp(-(logit(P["F-adj"].mean(0)) + logit(P["T-adj"].mean(0))) / 2)); P["fusion"] = fus[None, :]
print("fusion AUC", round(roc_auc_score(y, fus), 3), "matched", round(roc_auc_score(y[matched], fus[matched]), 3))
for a, b in [("F", "F-adj"), ("F", "F-adj+inv"), ("F leaky", "F"), ("T pause", "T-adj"), ("T pause", "T-adj+inv"), ("T pause", "T plain"), ("fusion", "F-adj"), ("T-adj asr-oracle", "T asr-oracle"), ("T-adj asr-nodiar", "T asr-nodiar")]:
    print(a, "minus", b, paired(a, b))
# random one visit per participant AUC
rng3 = np.random.default_rng(0); pT = P["T-adj"].mean(0); v = []
for _ in range(200):
    one = d.groupby("participant_id").sample(1, random_state=int(rng3.integers(1e9))).index.values; v.append(roc_auc_score(y[one], pT[one]))
print("T-adj one random visit", round(np.mean(v), 3), np.percentile(v, [2.5, 97.5]).round(3))
pd.DataFrame({"media_id": d.media_id, "T-adj": pT, "F-adj": P["F-adj"].mean(0), "T": P["T pause"].mean(0)}).to_csv(f"{OUT}/oof_new.csv", index=False)
