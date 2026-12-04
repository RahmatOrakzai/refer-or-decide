"""Probe: how much demographic information is linearly decodable from T embeddings within each diagnostic group,
before and after adjustment. Development participants only. The adjustment is refitted inside every training fold
(participant-grouped 5-fold CV), so the probe never sees an adjustment fitted on its own test rows."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, sys.path[0])
from common import *
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score
der, out = sys.argv[1:3]
d = load_dev(der); y = d.label.values; g = d.participant_id.values
U = get_X(d, der, "T-pause"); Z = covars(d, "demo"); Zi = SimpleImputer(strategy="median").fit_transform(Z)
MODES = {"raw": "none", "controls-only fit": "controls", "within-class fit": "within"}
folds = list(GroupKFold(5).split(U, y, g))
def est(binary):
    last = LogisticRegression(C=0.1, max_iter=3000) if binary else RidgeCV(alphas=np.logspace(-2, 4, 13))
    return make_pipeline(StandardScaler(), PCA(64, random_state=0), last)
rows = []
for j, nm in enumerate(DEMO):
    binary = nm == "male"; t = Zi[:, j]
    for grp, gm in (("controls", y == 0), ("dementia", y == 1)):
        r = {"covariate": nm, "group": grp, "metric": "AUC" if binary else "R2"}
        for lab, mode in MODES.items():
            pred = np.full(len(y), np.nan)
            for tr, te in folds:
                Xa = adjust(U, Z, y, tr, mode)                       # adjustment fitted on the training fold only
                a, b = tr[gm[tr]], te[gm[te]]
                m = est(binary).fit(Xa[a], t[a])
                pred[b] = m.predict_proba(Xa[b])[:, 1] if binary else m.predict(Xa[b])
            r[lab] = roc_auc_score(t[gm], pred[gm]) if binary else r2_score(t[gm], pred[gm])
        rows.append(r)
R = pd.DataFrame(rows); print(R.round(2).to_string(index=False)); R.to_csv(out, index=False)
