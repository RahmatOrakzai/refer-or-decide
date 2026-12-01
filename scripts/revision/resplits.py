"""200 participant-level resplits (50/25/25) of the DEVELOPMENT participants; saves predictions for later analysis.
Usage: python resplits.py <derived> <out_npz> <input> <adjust: none|within|controls> <covars: demo|demo+inv> [reps]"""
import sys, numpy as np
from common import load_dev, get_X, covars, adjust, fit_predict
der, out, inp, mode, cv = sys.argv[1:6]; reps = int(sys.argv[6]) if len(sys.argv) > 6 else 200
d = load_dev(der); X = get_X(d, der, inp); Z = covars(d, cv); y = d.label.values; g = d.participant_id.values
pids = d.participant_id.unique(); P = np.full((reps, len(d)), np.nan, np.float32); CAL = []; TE = []
for rep in range(reps):
    rng = np.random.default_rng(rep); perm = rng.permutation(pids); n = len(perm)
    trp, calp = set(perm[: n // 2]), set(perm[n // 2: 3 * n // 4])
    tr = np.where(d.participant_id.isin(trp))[0]
    one = d.groupby("participant_id").sample(1, random_state=rep).index.values
    cal = np.array([i for i in one if g[i] in calp]); te = np.array([i for i in one if g[i] not in trp and g[i] not in calp])
    assert not (set(g[tr]) & set(g[cal])) and not (set(g[tr]) & set(g[te])) and not (set(g[cal]) & set(g[te]))
    Xa = adjust(X, Z, y, tr, mode); idx = np.r_[cal, te]
    P[rep, idx] = fit_predict(Xa, y, g, tr, idx); CAL.append(cal); TE.append(te)
    if rep % 20 == 0: print(inp, mode, cv, "rep", rep, flush=True)
np.savez_compressed(out, P=P, cal=np.array(CAL), te=np.array(TE), y=y, media_id=d.media_id.values,
                    participant_id=g, edu=d.education_years.values, age=d.age_at_visit.values, mmse=d.mmse.values)
print("done", out)
