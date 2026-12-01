"""10 x participant-grouped 5-fold CV on development participants (protocol folds). Discrimination table.
Usage: python cv.py <derived> <out_dir> <jobname> <spec> ...   spec = label|input|adjust|covars|leaky
"""
import sys, os, json, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
from common import load_dev, get_X, covars, adjust, fit_predict, DEMO, INV
der, out, job = sys.argv[1:4]; specs = sys.argv[4:]
d = load_dev(der); y = d.label.values; g = d.participant_id.values
sil = pd.read_csv(f"{der}/silence_features.csv", dtype={"media_id": str})
def Xof(inp):
    if inp == "DEMO": return d[DEMO].values.astype(float)
    if inp == "INV": return d[INV].values.astype(float)
    if inp == "LEN": return d[["par_span_s"]].values.astype(float)
    if inp == "SIL":
        s = d[["media_id"]].merge(sil, on="media_id", how="left"); return s.drop(columns=["media_id"]).select_dtypes("number").values.astype(float)
    return get_X(d, der, inp)
res = {}
for spec in specs:
    label, inp, mode, cv, leaky = spec.split("|")
    X = Xof(inp); Z = covars(d, cv); P = np.zeros((10, len(d)))
    for r in range(10):
        if leaky == "1":
            splits = list(StratifiedKFold(5, shuffle=True, random_state=r).split(X, y))
        else:
            fc = d[f"fold_r{r}"].values; splits = [(np.where(fc != k)[0], np.where(fc == k)[0]) for k in range(5)]
        for tr, te in splits:
            if leaky != "1": assert not (set(g[tr]) & set(g[te]))
            Xa = adjust(X, Z, y, tr, mode)
            P[r, te] = fit_predict(Xa, y, g, tr, te)
    res[label] = P; print(label, round(roc_auc_score(y, P.mean(0)), 3), round(np.mean([roc_auc_score(y, q) for q in P]), 3), flush=True)
np.savez_compressed(f"{out}/cv_{job}.npz", labels=np.array(list(res)), P=np.stack(list(res.values())), y=y, media_id=d.media_id.values)
