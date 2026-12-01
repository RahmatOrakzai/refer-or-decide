"""Probe: how much demographic information is linearly decodable from T embeddings within each diagnostic group,
before and after adjustment. Development participants only."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, sys.path[0])
from common import *
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import r2_score
der, out = sys.argv[1:3]
d = load_dev(der); y = d.label.values; g = d.participant_id.values
U = get_X(d, der, "T-pause"); Z = covars(d, "demo"); Zi = SimpleImputer(strategy="median").fit_transform(Z)
tr = np.arange(len(y))
V = {"raw": adjust(U, Z, y, tr, "none"), "controls-only fit (original)": adjust(U, Z, y, tr, "controls"),
     "within-class fit (revised)": adjust(U, Z, y, tr, "within")}
def probe(X, t, m, binary):
    if binary:
        est = make_pipeline(StandardScaler(), PCA(64, random_state=0), LogisticRegression(C=0.1, max_iter=3000))
        p = cross_val_predict(est, X[m], t[m], groups=g[m], cv=GroupKFold(5), method="predict_proba")[:, 1]
        return roc_auc_score(t[m], p)
    est = make_pipeline(StandardScaler(), PCA(64, random_state=0), RidgeCV(alphas=np.logspace(-2, 4, 13)))
    return r2_score(t[m], cross_val_predict(est, X[m], t[m], groups=g[m], cv=GroupKFold(5)))
rows = []
for j, nm in enumerate(DEMO):
    for grp, m in (("controls", y == 0), ("dementia", y == 1)):
        rows.append({"covariate": nm, "group": grp, "metric": "AUC" if nm == "male" else "R2",
                     **{k: probe(X, Zi[:, j], m, nm == "male") for k, X in V.items()}})
R = pd.DataFrame(rows); print(R.round(3).to_string(index=False)); R.to_csv(out, index=False)
