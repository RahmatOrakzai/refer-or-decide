"""Paper figures. Usage: python make_figures.py <out_dir> <results_dir> <fig_dir>"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import binom
O, fig = sys.argv[1], sys.argv[3]  # results of this pipeline, figure output dir
C={"blue":"#2a78d6","orange":"#eb6834","aqua":"#1baf7a","ink":"#2b2b2a","muted":"#8a8984","grid":"#e4e3de","grey":"#9a9a96"}
plt.rcParams.update({"font.family":"serif","font.size":8,"axes.edgecolor":C["muted"],"axes.labelcolor":C["ink"],"xtick.color":C["muted"],"ytick.color":C["muted"],
 "axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":C["grid"],"grid.linewidth":0.5,"lines.linewidth":1.6,"legend.frameon":False,"savefig.bbox":"tight","pdf.fonttype":42})
W=3.45
def save(n): plt.savefig(f"{fig}/{n}.pdf"); plt.savefig(f"{O}/{n}.png",dpi=150); plt.close()
# Fig ledger (supplement)
T=pd.read_csv(f"{O}/cv_table.csv").set_index("model")
keep=[("Demographics only","Demographics only"),("Interviewer only","Interviewer only"),("Speech length only","Speech length only"),("F","F: speech features"),
      ("F-adj","F-adj: adjusted for demographics"),("F-adj+inv","F-adj: + interviewer counts"),("T pause","T: RoBERTa text"),("T-adj","T-adj: adjusted for demographics"),("T-adj+inv","T-adj: + interviewer counts")]
f,ax=plt.subplots(figsize=(W,2.7))
for i,(k,lab) in enumerate(keep[::-1]):
    r=T.loc[k]; col=C["muted"] if i>=6 else C["blue"]
    ax.plot([r.lo,r.hi],[i,i],color=col,lw=1.2); ax.plot(r.AUC,i,"o",color=col,ms=5,mec="white",mew=1); ax.plot(r.matched,i,"D",color=C["orange"],ms=4,mec="white",mew=.8)
ax.set_yticks(range(len(keep))); ax.set_yticklabels([k[1] for k in keep[::-1]]); ax.axvline(.5,color=C["muted"],lw=.8,ls=":"); ax.set_xlim(.45,1); ax.set_xlabel("AUC (participant-grouped CV, 95% CI)")
ax.plot([],[],"o",color=C["ink"],label="All development recordings"); ax.plot([],[],"D",color=C["orange"],label="Age/education-matched subset")
ax.legend(loc="upper center",bbox_to_anchor=(.35,-.2),ncol=2,fontsize=6.5); ax.grid(axis="y",visible=False); save("fig1_shortcut_ledger")
# Fig 2
R=pd.read_csv(f"{O}/ref_T-pause_within_demo_resplits.csv"); cu=pd.read_csv(f"{O}/ref_T-pause_within_demo_curve.csv").groupby("lambda")[["auto_rate","err_auto"]].mean().sort_values("auto_rate")
f,axs=plt.subplots(1,2,figsize=(2*W,2.4)); ax=axs[0]
ax.plot(cu.auto_rate,cu.err_auto,color=C["muted"],lw=1.2,label="Every threshold (realised)")
for meth,col,mk,lab in (("conformal",C["orange"],"s","Conformal"),("plug-in",C["grey"],"v","Plug-in threshold"),("LTT-bonferroni",C["blue"],"o","LTT (Bonferroni)"),("LTT-fixed-sequence",C["aqua"],"^","LTT (fixed sequence)")):
    g=R[R.method==meth].groupby("alpha").agg(a=("auto_rate","mean"),e=("err_auto",lambda s:s[s.notna()].mean())); g=g[g.a>0.005]
    ax.plot(g.a,g.e,mk,color=col,ms=6,mec="white",mew=1,label=lab,ls="none")
    if meth=="conformal":
        for al,r in g.iterrows(): ax.annotate(f"α={al:.2f}",(r.a,r.e),xytext=(-30,4),textcoords="offset points",fontsize=5.5,color=C["ink"])
ax.set_xlim(0,1); ax.set_xlabel("Automatic-decision rate"); ax.set_ylabel("Error among automatic decisions"); ax.set_title("(a) T-adj: error vs. cases decided",fontsize=8,color=C["ink"]); ax.legend(fontsize=5.5,loc="upper left")
ax=axs[1]; al=[0.05,0.10,0.15,0.20]; wb=0.17
for j,(meth,col,lab) in enumerate((("conformal",C["orange"],"Conformal"),("plug-in",C["grey"],"Plug-in"),("LTT-bonferroni",C["blue"],"LTT (Bonferroni)"),("LTT-fixed-sequence",C["aqua"],"LTT (fixed seq.)"))):
    v=[(R[(R.method==meth)&(R.alpha==a)].err_auto.fillna(0)>a).mean() for a in al]
    ax.bar(np.arange(4)+(j-1.5)*(wb+.02),v,wb,color=col,label=lab,edgecolor="white",linewidth=.5)
ax.axhline(.1,color=C["ink"],lw=.8,ls="--"); ax.text(3.5,.115,"δ = 0.10",ha="right",fontsize=6,color=C["ink"])
ax.set_xticks(range(4)); ax.set_xticklabels([f"α={a:.2f}" for a in al]); ax.grid(axis="x",visible=False); ax.set_ylabel("Resplits with error > α"); ax.set_ylim(0,.8)
ax.set_title("(b) T-adj: how often the budget is broken",fontsize=8,color=C["ink"]); ax.legend(fontsize=5.5,loc="upper right"); save("fig2_risk_vs_automatic_rate")
# Fig 3 calibration size
f,ax=plt.subplots(figsize=(W,2.3))
for fn,col,lab in (("ref_F_within_demo_curve","#eb6834","F-adj"),("ref_T-pause_within_demo_curve","#2a78d6","T-adj")):
    cu=pd.read_csv(f"{O}/{fn}.csv").groupby("lambda")[["auto_rate","err_auto"]].mean(); xs,ys=[],[]
    for alpha in np.round(np.arange(0.06,0.251,0.01),2):
        best=None
        for lam,(a,e) in cu.iterrows():
            if not e<alpha: continue
            for n in range(20,5001,5):
                nd=int(round(n*a))
                if nd<1: continue
                k=int(binom.ppf(0.1/9,nd,alpha))
                while k>=0 and binom.cdf(k,nd,alpha)>0.1/9: k-=1
                if k>=0 and binom.cdf(k,nd,e)>=0.8: best=n if best is None else min(best,n); break
        if best: xs.append(alpha); ys.append(best)
    ax.plot(xs,ys,color=col,label=lab); ax.annotate(lab,(xs[-1],ys[-1]),xytext=(3,0),textcoords="offset points",fontsize=6.5,color=C["ink"],va="center")
ax.axhline(196,color=C["muted"],lw=.8,ls="--"); ax.text(.072,170,"all development participants (196)",ha="left",fontsize=6,color=C["muted"])
ax.set_yscale("log"); ax.set_xlabel("Error budget α"); ax.set_ylabel("Calibration participants needed"); ax.set_xlim(.055,.27); save("fig3_calibration_size")
# Fig 4 min speech (supplement)
ms=pd.read_csv(f"{O}/min_speech_summary.csv"); x=[10,20,30,50,75,100,125]
f,axs=plt.subplots(2,1,figsize=(W,3.2),sharex=True); axs[0].plot(x,ms.AUC,"o-",color=C["blue"],ms=4); axs[0].set_ylabel("AUC")
for col,c,lab in (("per0.2",C["blue"],"Bonferroni, per length"),("fs0.2",C["aqua"],"Fixed sequence, per length"),("joint0.2",C["orange"],"Bonferroni, joint over lengths")):
    axs[1].plot(x,ms[col],"o-",color=c,ms=4,label=lab)
axs[1].set_ylabel("Certified automatic rate\n(α = 0.20)"); axs[1].set_xlabel("Participant words used"); axs[1].set_xticks(x); axs[1].set_xticklabels(["10","20","30","50","75","100","all"])
axs[1].legend(fontsize=6,loc="upper center",bbox_to_anchor=(.45,-.32),ncol=2); save("fig4_minimum_speech")
# Fig 6 classwise
need=lambda a: int(np.ceil(np.log(0.1/18)/np.log(1-a)))
f,axs=plt.subplots(1,2,figsize=(2*W,2.5)); f.subplots_adjust(wspace=0.32); ax=axs[0]; aa=np.arange(0.04,0.31,0.005)
ax.plot(aa*100,[need(a) for a in aa],color=C["ink"],lw=1.3)
for a in (0.05,0.10,0.15,0.20): ax.plot(a*100,need(a),"o",color=C["ink"],ms=4); ax.annotate(str(need(a)),(a*100,need(a)),xytext=(4,3),textcoords="offset points",fontsize=6.5)
cw=pd.read_csv(f"{O}/ref_T-pause_within_demo_classwise_resplits.csv").drop_duplicates("rep")
mc=cw.n_cal_controls.mean(); ax.axhspan(cw.n_cal_controls.min(),cw.n_cal_controls.max(),color=C["blue"],alpha=.12,lw=0)
ax.axhline(mc,color=C["blue"],lw=1,ls="--"); ax.text(3.3,mc*0.62,f"controls per 49-participant calibration set (mean {mc:.1f})",ha="left",fontsize=6,color=C["blue"])
ax.axhline(32,color=C["orange"],lw=1,ls=":"); ax.text(3.3,34.0,"locked-test calibration controls (32)",ha="left",fontsize=6,color=C["orange"])
ax.set_yscale("log"); ax.set_xlabel("False-omission budget α_FN (%)"); ax.set_ylabel("Error-free confident negatives needed"); ax.set_title("(a) Cases needed to certify clearance",fontsize=8,color=C["ink"])
ax=axs[1]; labs=["miss\n≤5%","miss\n≤10%","miss\n≤15%","miss\n≤20%","alarm\n≤20%","alarm\n≤30%"]
for j,(fn,col,lab) in enumerate((("ref_F_within_demo_classwise_summary",C["grey"],"F-adj"),("ref_T-pause_within_demo_classwise_summary",C["blue"],"T-adj"))):
    G=pd.read_csv(f"{O}/{fn}.csv")
    v=[G[G.alpha_fn==a].share_cert_neg.iloc[0] for a in (0.05,0.10,0.15,0.20)]+[G[G.alpha_fp==a].share_cert_pos.iloc[0] for a in (0.2,0.3)]
    ax.bar(np.arange(6)+(j-.5)*.36,v,.34,color=col,label=lab,edgecolor="white")
    for i,vv in enumerate(v):
        if vv==0: ax.plot(i+(j-.5)*.36,0.004,"_",color=col,ms=8,mew=2)
ax.set_xticks(range(6)); ax.set_xticklabels(labs,fontsize=6.5); ax.set_ylim(0,1); ax.set_ylabel("Resplits certifying a threshold"); ax.grid(axis="x",visible=False)
ax.set_title("(b) Only the false-alarm side is certifiable",fontsize=8,color=C["ink"]); ax.legend(fontsize=6,loc="upper left"); save("fig6_classwise_certification")
print("ok")
# Fig 5 transfer: Pitt CV points from the revised development-only runs; locked and external points unchanged (development-trained)
import re
RS=sys.argv[2]  # locked-test and external result CSVs
def _a(s): return [float(v) for v in re.findall(r"[0-9.]+", s)][:3]
em=pd.read_csv(f"{RS}/external/external_discrimination.csv"); ea=pd.read_csv(f"{RS}/external_asr/external_discrimination.csv")
lm=pd.read_csv(f"{RS}/locked_test_T-adj.csv"); la=pd.read_csv(f"{RS}/asr/locked_test_Tadj-asr-oracle.csv")
lk=lambda L: L[L.test=="one visit per participant"].auc.iloc[0]
ov=lambda E,c: _a(E[(E.corpus==c)&(E.model=="T (plain text)")]["AUC one visit per participant"].iloc[0])
rows=[("Pitt CV\n(T-adj)",[T.loc["T-adj main",k] for k in ("AUC","lo","hi")],[T.loc["T-adj asr-oracle",k] for k in ("AUC","lo","hi")]),
      ("Pitt locked test\n(pre-specified)",[lk(lm)]*3,[lk(la)]*3),("Lu\n(dementia)",ov(em,"Lu"),ov(ea,"Lu")),("Delaware\n(MCI)",ov(em,"Delaware"),ov(ea,"Delaware"))]
f,ax=plt.subplots(figsize=(W,2.3))
for i,(lab,m_,a_) in enumerate(rows):
    for dx,v,col in ((-.12,m_,C["blue"]),(.12,a_,C["orange"])):
        ax.plot([i+dx]*2,[v[1],v[2]],color=col,lw=1.2); ax.plot(i+dx,v[0],"o",color=col,ms=5,mec="white",mew=1)
ax.plot([],[],"o",color=C["blue"],label="Trained on manual transcripts"); ax.plot([],[],"o",color=C["orange"],label="Trained on Whisper transcripts")
ax.axhline(.5,color=C["muted"],lw=.8,ls=":"); ax.set_ylim(.45,1); ax.set_xticks(range(4)); ax.set_xticklabels([r[0] for r in rows],fontsize=6.5); ax.grid(axis="x",visible=False)
ax.set_ylabel("AUC (95% CI where available)"); ax.legend(fontsize=6,loc="lower left"); save("fig5_transfer"); print("fig5", rows)
