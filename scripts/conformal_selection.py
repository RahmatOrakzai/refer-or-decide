"""Conformal selection baseline (Jin & Candes, JMLR 2023): select test participants whose prediction is correct,
controlling the expected share of wrong decisions among those selected (FDR <= alpha) by BH on clipped conformal
p-values. Uses the saved development resplits. Usage: python conformal_selection.py <rs_npz> <out_csv>"""
import sys, numpy as np, pandas as pd
z = np.load(sys.argv[1], allow_pickle=True); P, CAL, TE, y = z["P"], z["cal"], z["te"], z["y"]
rows = []
for rep in range(P.shape[0]):
    p = P[rep].astype(float); cal, te = CAL[rep], TE[rep]
    conf = np.maximum(p, 1 - p); err = (p >= 0.5).astype(int) != y
    n, m = len(cal), len(te)
    nullc = conf[cal][err[cal]]                                # calibration participants the model got wrong
    pv = np.array([(1 + (nullc >= c).sum()) / (n + 1) for c in conf[te]])
    for alpha in (0.05, 0.10, 0.15, 0.20):
        o = np.sort(pv); ok = np.where(o <= alpha * np.arange(1, m + 1) / m)[0]
        sel = pv <= (o[ok[-1]] if len(ok) else -1)
        rows.append({"rep": rep, "alpha": alpha, "auto_rate": sel.mean(), "certified": sel.any(),
                     "err_auto": err[te][sel].mean() if sel.any() else np.nan})
R = pd.DataFrame(rows)
A = R.groupby("alpha").apply(lambda g: pd.Series({"auto": g.auto_rate.mean(), "cert": g.certified.mean(),
     "auto_if_cert": g[g.certified].auto_rate.mean(), "V": (g.err_auto.fillna(0) > g.name).mean(),
     "V_if_cert": (g[g.certified].err_auto > g.name).mean(), "mean_err_if_cert": g[g.certified].err_auto.mean(),
     "mean_FDP": g.err_auto.fillna(0).mean()}))
A.to_csv(sys.argv[2]); print(A.round(3))
