"""Shared data loading and model fitting for the revision. Development participants only (locked test excluded and asserted)."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

DEMO = ["age_at_visit", "education_years", "male"]
INV = ["inv_turns", "inv_words", "inv_turns_after_start", "inv_word_share", "inv_prompts_anything_else", "inv_encouragement"]
PAR = ["par_words", "par_ttr", "par_mlu_words", "par_filled_pauses", "par_fragments", "par_repetitions",
       "par_retracings", "par_unintelligible", "par_info_units", "par_info_unit_tokens", "par_words_per_min",
       "par_pauses_gt_0_5s", "par_pauses_gt_2s", "par_mean_pause_s", "par_phonation_ratio", "par_span_s"]
INPUTS = {  # name -> (npz, key) or "F"
    "F": "F",
    "T-pause": ("emb_roberta-base.npz", "text_pause"),
    "T-plain": ("emb_roberta-base.npz", "text_plain"),
    "T-main": ("emb_roberta-base_pittmain.npz", "text"),
    "T-asr-oracle": ("emb_roberta-base_pittasr.npz", "text_asr_oracle"),
    "T-asr-nodiar": ("emb_roberta-base_pittasr_nodiar.npz", "text_asr_nodiar"),
    "BERT-pause": ("emb_bert-base-uncased.npz", "text_pause"),
    "BERT-plain": ("emb_bert-base-uncased.npz", "text_plain"),
    **{f"T-k{k}": ("emb_roberta-base_prefixes.npz", f"k{k}") for k in (10, 20, 30, 50, 75, 100)},
}


def load_dev(der):
    ids = {"media_id": str, "participant_id": str}
    m = pd.read_csv(f"{der}/pitt_master_recordings.csv", dtype=ids)
    f = pd.read_csv(f"{der}/chat_features.csv", dtype={"media_id": str})
    fo = pd.read_csv(f"{der}/protocol_folds.csv", dtype=ids).drop(columns=["participant_id", "label", "visit"])
    sp = pd.read_csv(f"{der}/pitt_splits.csv", dtype=ids)
    d = m.merge(f, on="media_id").merge(fo, on="media_id").merge(sp[["media_id", "first_visit_only", "age_matched"]], on="media_id")
    d = d[d.transcript_found == True]
    d = d[~d.locked_test.astype(str).eq("True")].reset_index(drop=True)
    # leakage guard: no locked participant (pitt_splits split == test) may remain
    locked_p = set(sp.loc[sp.split == "test", "participant_id"])
    assert len(locked_p) == 50 and not (set(d.participant_id) & locked_p), "locked participant in development data"
    d["male"] = (d.sex == "male").astype(float)
    return d


def get_X(d, der, name):
    spec = INPUTS[name]
    if spec == "F":
        return d[PAR].values.astype(float)
    z = np.load(f"{der}/{spec[0]}", allow_pickle=True)
    idx = pd.Series(range(len(z["media_id"])), index=z["media_id"])
    return z[spec[1]][idx[d.media_id].values]


def covars(d, which):
    return d[DEMO + (INV if which == "demo+inv" else [])].values.astype(float)


def adjust(X, Z, y, tr, mode):
    """Fit on training rows only. mode: none | within | controls (the original, controls-only fit)."""
    Xa = SimpleImputer(strategy="median").fit(X[tr]).transform(X)
    if mode == "none":
        return Xa
    Zi = SimpleImputer(strategy="median").fit(Z[tr]).transform(Z)
    Zc = Zi - Zi[tr].mean(0)
    if mode == "controls":
        c = tr[y[tr] == 0]
        return Xa - LinearRegression().fit(Zc[c], Xa[c]).predict(Zc)
    # within-class: u = b0 + B z + g y, remove only B z (B estimated within diagnostic groups)
    lr = LinearRegression().fit(np.c_[Zc[tr], y[tr]], Xa[tr])
    return Xa - Zc @ lr.coef_[:, :Z.shape[1]].T


def pipe(C, reduce):
    steps = [StandardScaler()] + ([PCA(64, random_state=0)] if reduce else [])
    return make_pipeline(*steps, LogisticRegression(C=C, max_iter=3000))


def fit_predict(Xa, y, g, tr, pred_idx):
    reduce = Xa.shape[1] > 100
    best, bestC = -1, 1
    for C in [0.01, 0.1, 1, 10]:
        sc = [roc_auc_score(y[tr][b], pipe(C, reduce).fit(Xa[tr][a], y[tr][a]).predict_proba(Xa[tr][b])[:, 1])
              for a, b in StratifiedGroupKFold(3, shuffle=True, random_state=0).split(Xa[tr], y[tr], g[tr])]
        if np.mean(sc) > best:
            best, bestC = np.mean(sc), C
    return pipe(bestC, reduce).fit(Xa[tr], y[tr]).predict_proba(Xa[pred_idx])[:, 1]
