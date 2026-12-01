"""Minimum-speech rule (per-length, joint and fixed-sequence certification). Usage: python minspeech.py <out_dir>"""
import sys, numpy as np, pandas as pd
from scipy.stats import binom
from sklearn.metrics import roc_auc_score
OUT=sys.argv[1]; GRID=np.round(np.arange(0.95,0.5,-0.05),2); D=0.10
def cert(conf,err,alpha,level,fs=False):
    lam_ok=None
    for lam in GRID:
        s=conf>=lam; n,k=s.sum(),err[s].sum(); pv=binom.cdf(k,n,alpha) if n else 1.0
        if fs:
            if pv<=D: lam_ok=lam
            else: break
        elif pv<=level: lam_ok=lam
    return lam_ok
rows=[]
for k,f in [(10,'T-k10'),(20,'T-k20'),(30,'T-k30'),(50,'T-k50'),(75,'T-k75'),(100,'T-k100'),('all','T-plain')]:
    z=np.load(f"{OUT}/rs_{f}_within_demo.npz",allow_pickle=True); y=z['y']; r={'words':k}
    aucs=[]; res={m:{a:[] for a in (0.15,0.2)} for m in ('per','joint','fs')}; viol={m:{a:[] for a in (0.15,0.2)} for m in ('per','joint','fs')}
    for rep in range(200):
        p=z['P'][rep].astype(float); cal,te=z['cal'][rep],z['te'][rep]; conf=np.maximum(p,1-p); err=(p>=0.5)!=y
        aucs.append(roc_auc_score(y[te],p[te]))
        for a in (0.15,0.2):
            for m,lev,fs in (('per',D/9,False),('joint',D/63,False),('fs',D,True)):
                lam=cert(conf[cal],err[cal],a,lev,fs); auto=conf[te]>=lam if lam is not None else np.zeros(len(te),bool)
                res[m][a].append(auto.mean()); viol[m][a].append(err[te][auto].mean()>a if auto.any() else False)
    r['AUC']=np.mean(aucs)
    for m in res:
        for a in (0.15,0.2): r[f'{m}{a}']=np.mean(res[m][a]); r[f'V_{m}{a}']=np.mean(viol[m][a])
    rows.append(r)
R=pd.DataFrame(rows); R.to_csv(f"{OUT}/min_speech_summary.csv",index=False); print(R.round(3).to_string(index=False))
print('ratio to full per0.2', (R['per0.2']/R['per0.2'].iloc[-1]).round(2).tolist())
