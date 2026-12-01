"""Referral analyses from saved resplit predictions (development participants only).
Usage: python referral.py <rs_npz> <out_prefix> [--classwise]"""
import sys, numpy as np, pandas as pd
from scipy.stats import binom
z = np.load(sys.argv[1], allow_pickle=True); out = sys.argv[2]
P, CAL, TE, y, edu, age, mmse = z["P"], z["cal"], z["te"], z["y"], z["edu"], z["age"], z["mmse"]
edu_hi = edu > 12; age_hi = age >= 70
STRATA = {"education <=12": ~edu_hi, "education >12": edu_hi, "age <70": ~age_hi, "age >=70": age_hi}
GRID = np.round(np.arange(0.95, 0.5, -0.05), 2); DELTA = 0.10; ALPHAS = [0.05, 0.10, 0.15, 0.20]

def conformal(p, cal, te, alpha, mond=None):
    inc0 = np.zeros(len(te), bool); inc1 = np.zeros(len(te), bool)
    cells = [np.ones(len(p), bool)] if mond is None else [mond, ~mond]
    for cell in cells:
        c_cal, t_sel = cal[cell[cal]], cell[te]
        for k, inc in ((0, inc0), (1, inc1)):
            sc = np.where(k == 1, 1 - p, p)
            s = np.sort(sc[c_cal][y[c_cal] == k]); n = len(s); j = int(np.ceil((n + 1) * (1 - alpha)))
            q = s[j - 1] if j <= n else np.inf
            inc[t_sel] = sc[te][t_sel] <= q
    return inc0, inc1

def ltt(conf, err, alpha, mode):
    lam_ok = None
    for lam in GRID:
        s = conf >= lam; n, k = s.sum(), err[s].sum()
        if mode == "plugin":            # naive: empirical calibration error <= alpha, no correction
            if n and k / n <= alpha: lam_ok = lam
            continue
        pval = binom.cdf(k, n, alpha) if n else 1.0
        if mode == "bonferroni":
            if pval <= DELTA / len(GRID): lam_ok = lam
        elif pval <= DELTA: lam_ok = lam
        else: break
    return lam_ok

rows, curve, cw = [], [], []
for rep in range(P.shape[0]):
    p = P[rep].astype(float); cal, te = CAL[rep], TE[rep]
    pred = (p >= 0.5).astype(int); conf = np.maximum(p, 1 - p); err = pred != y
    from sklearn.metrics import roc_auc_score
    base = {"rep": rep, "auc_test": roc_auc_score(y[te], p[te]), "n_cal": len(cal), "n_test": len(te), "n_cal_controls": int((y[cal] == 0).sum())}
    for lam in GRID:
        s_ = conf[te] >= lam
        curve.append({"rep": rep, "lambda": lam, "auto_rate": s_.mean(), "err_auto": err[te][s_].mean() if s_.any() else np.nan})
    for alpha in ALPHAS:
        for mname, mond in (("conformal", None), ("conformal-mondrian-edu", edu_hi)):
            i0, i1 = conformal(p, cal, te, alpha, mond)
            cov = np.where(y[te] == 1, i1, i0); single = i0 ^ i1
            rows.append({**base, "method": mname, "alpha": alpha, "certified": True, "auto_rate": single.mean(),
                         "err_auto": (single & ~cov).sum() / single.sum() if single.any() else np.nan,
                         "cov_dementia": cov[y[te] == 1].mean(), "cov_control": cov[y[te] == 0].mean()})
        for mname, cells, mode in (("LTT-bonferroni", {"all": np.ones(len(p), bool)}, "bonferroni"),
                                   ("LTT-fixed-sequence", {"all": np.ones(len(p), bool)}, "fixed-sequence"),
                                   ("LTT-bonferroni-per-education", {"lo": ~edu_hi, "hi": edu_hi}, "bonferroni"),
                                   ("plug-in", {"all": np.ones(len(p), bool)}, "plugin")):
            auto = np.zeros(len(te), bool); anycert = False
            for cell in cells.values():
                c_cal = cal[cell[cal]]; lam = ltt(conf[c_cal], err[c_cal], alpha, mode)
                if lam is not None: auto |= cell[te] & (conf[te] >= lam); anycert = True
            e = err[te]
            r = {**base, "method": mname, "alpha": alpha, "certified": anycert, "auto_rate": auto.mean(),
                 "err_auto": e[auto].mean() if auto.any() else np.nan,
                 "sens_auto": (~e[auto & (y[te] == 1)]).mean() if (auto & (y[te] == 1)).any() else np.nan,
                 "spec_auto": (~e[auto & (y[te] == 0)]).mean() if (auto & (y[te] == 0)).any() else np.nan}
            for sn, sm in STRATA.items():
                a2 = auto & sm[te]; r[f"auto[{sn}]"] = a2.sum() / max(sm[te].sum(), 1); r[f"err_auto[{sn}]"] = e[a2].mean() if a2.any() else np.nan
            rows.append(r)
    if "--classwise" in sys.argv:
        SEV = {"MMSE >=24": mmse >= 24, "MMSE 20-23": (mmse >= 20) & (mmse < 24), "MMSE <20": mmse < 20}
        def certify(pc, yc, alpha, side):
            lam_ok = None
            for lam in GRID:
                s = (pc <= 1 - lam) if side == "neg" else (pc >= lam); n = int(s.sum())
                k = int((yc[s] == 1).sum()) if side == "neg" else int((yc[s] == 0).sum())
                if n and binom.cdf(k, n, alpha) <= DELTA / (2 * len(GRID)): lam_ok = lam
            return lam_ok
        for a_fn in [0.05, 0.10, 0.15, 0.20]:
            for a_fp in [0.20, 0.30]:
                lam_n = certify(p[cal], y[cal], a_fn, "neg"); lam_p = certify(p[cal], y[cal], a_fp, "pos")
                an = (p[te] <= 1 - lam_n) if lam_n is not None else np.zeros(len(te), bool)
                ap = (p[te] >= lam_p) if lam_p is not None else np.zeros(len(te), bool)
                r = {**base, "alpha_fn": a_fn, "alpha_fp": a_fp, "cert_neg": lam_n is not None, "cert_pos": lam_p is not None,
                     "auto_neg_rate": an.mean(), "auto_pos_rate": ap.mean(),
                     "FOR": (y[te][an] == 1).mean() if an.any() else np.nan, "FDR": (y[te][ap] == 0).mean() if ap.any() else np.nan}
                for sn, sm in SEV.items():
                    ds = sm[te] & (y[te] == 1)
                    r[f"missed[{sn}]"] = (an & ds).sum() / ds.sum() if ds.any() else np.nan
                    r[f"caught[{sn}]"] = (ap & ds).sum() / ds.sum() if ds.any() else np.nan
                cw.append(r)
R = pd.DataFrame(rows); R.to_csv(out + "_resplits.csv", index=False); pd.DataFrame(curve).to_csv(out + "_curve.csv", index=False)
agg = []
for (m, a), g in R.groupby(["method", "alpha"], sort=False):
    c = g[g.certified]
    agg.append({"method": m, "alpha": a, "auc": g.auc_test.mean(), "auto_rate": g.auto_rate.mean(), "share_certified": g.certified.mean(),
                "auto_if_cert": c.auto_rate.mean(), "auto_if_cert_median": c.auto_rate.median(),
                "V_all": (g.err_auto.fillna(0) > a).mean(), "V_if_cert": (c.err_auto.fillna(0) > a).mean() if len(c) else np.nan,
                "n_cert": len(c), "err_if_cert": c.err_auto.mean(), "sens_auto": g.get("sens_auto", pd.Series(dtype=float)).mean(),
                "spec_auto": g.get("spec_auto", pd.Series(dtype=float)).mean(),
                "cov_dem": g.get("cov_dementia", pd.Series(dtype=float)).mean(), "cov_ctl": g.get("cov_control", pd.Series(dtype=float)).mean(),
                **{c_: g[c_].mean() for c_ in g.columns if c_.startswith("err_auto[")}})
A = pd.DataFrame(agg); A.to_csv(out + "_summary.csv", index=False)
print("n_cal", R.n_cal.iloc[0], "n_test", R.n_test.iloc[0], "cal controls mean", round(R.drop_duplicates("rep").n_cal_controls.mean(), 1),
      "range", R.n_cal_controls.min(), R.n_cal_controls.max(), "AUC", round(R.drop_duplicates("rep").auc_test.mean(), 3))
pd.set_option("display.width", 250); print(A[A.alpha >= 0.1][["method", "alpha", "auto_rate", "share_certified", "auto_if_cert", "V_all", "V_if_cert", "n_cert", "err_if_cert"]].round(3).to_string(index=False))
if cw:
    C = pd.DataFrame(cw); C.to_csv(out + "_classwise_resplits.csv", index=False)
    ag = []
    for (fn, fp), g in C.groupby(["alpha_fn", "alpha_fp"]):
        ag.append({"alpha_fn": fn, "alpha_fp": fp, "share_cert_neg": g.cert_neg.mean(), "share_cert_pos": g.cert_pos.mean(),
                   "auto_neg_all": g.auto_neg_rate.mean(), "auto_pos_all": g.auto_pos_rate.mean(),
                   "auto_pos_if_cert": g[g.cert_pos].auto_pos_rate.mean(), "FDR_if_cert": g.FDR.mean(), "FOR_if_cert": g.FOR.mean(),
                   "V_FDR_all": (g.FDR.fillna(0) > fp).mean(), "V_FOR_all": (g.FOR.fillna(0) > fn).mean(),
                   **{c_: g[c_].mean() for c_ in g.columns if c_.startswith(("missed", "caught"))}})
    G = pd.DataFrame(ag); G.to_csv(out + "_classwise_summary.csv", index=False); print(G.round(3).to_string(index=False))
