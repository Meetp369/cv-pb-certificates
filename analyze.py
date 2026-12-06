import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pbselect import LAMS, BLUE, LBLUE, GREY, RED, GREEN, ORANGE
import os
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"results")+os.sep
R=json.load(open(OUT+"results.json"))
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":150,"savefig.bbox":"tight"})
names=list(R); short={"Breast cancer":"Breast cancer","Digits 0-4 vs 5-9":"Digits 0–4 vs 5–9","Wine (class 0 vs rest)":"Wine","Synthetic, 10% label noise":"Synthetic (10% noise)"}
M={"cvpb":("CV-PB (proposed)",BLUE,"o"),"pbs":("PB-Select (proposed)",GREEN,"s"),"ho":("Hold-out 80/20",RED,"^")}
def st(runs,k):
    v=np.array([r[k] for r in runs],float); return v.mean(), v.std(ddof=1)/np.sqrt(len(v))
summary={}
for nm in names:
    for n,runs in R[nm].items():
        d={}
        for k in ["cvpb_err","pbs_err","ho_err","oracle_err","cvpb_bound","pbs_bound","ho_bound","rad_bound","cvpb_gibbs","pbs_gibbs","abl_zero","abl_dd","abl_fixed_sigma","t_cert_path","t_cv","cvpb_det_bound","abl_gibbs_x2"]:
            d[k]=st(runs,k)
        d["viol_cvpb"]=np.mean([r["cvpb_gibbs"]>r["cvpb_bound"] for r in runs])
        d["viol_pbs"]=np.mean([r["pbs_gibbs"]>r["pbs_bound"] for r in runs])
        d["dd_share"]=np.mean([r["cvpb_prior"]=="data-dep" for r in runs])
        d["vc"]=runs[0]["vc_bound"]; d["vc_in"]=runs[0]["vc_bound_input"]; d["reps"]=len(runs)
        # paired difference CVPB vs HO
        diff=np.array([r["ho_err"]-r["cvpb_err"] for r in runs]); d["diff_ho"]=(diff.mean(), diff.std(ddof=1)/np.sqrt(len(diff)))
        summary[(nm,int(n))]=d
# ---- Fig 2: error vs n
fig,axes=plt.subplots(1,4,figsize=(11,2.8))
for ax,nm in zip(axes,names):
    ns=sorted(int(n) for n in R[nm])
    for k,(lab,c,mk) in M.items():
        mu=[summary[(nm,n)][k+"_err"][0]*100 for n in ns]; se=[summary[(nm,n)][k+"_err"][1]*100 for n in ns]
        ax.errorbar(ns,mu,yerr=se,marker=mk,ms=4,color=c,lw=1.4,capsize=2,label=lab)
    ax.plot(ns,[summary[(nm,n)]["oracle_err"][0]*100 for n in ns],"k--",lw=0.9,label="Oracle (best λ on test set)")
    ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks(ns); ax.set_xticklabels(ns); ax.set_title(short[nm],fontsize=9); ax.set_xlabel("training size n")
axes[0].set_ylabel("test error (%)"); axes[0].legend(fontsize=7,frameon=False)
fig.savefig(OUT+"fig2_error_vs_n.png"); plt.close(fig)
# ---- Fig 3: certificates vs n
fig,axes=plt.subplots(1,4,figsize=(11,2.8))
for ax,nm in zip(axes,names):
    ns=sorted(int(n) for n in R[nm])
    for k,(lab,c,mk) in M.items():
        ax.plot(ns,[summary[(nm,n)][k+"_bound"][0] for n in ns],marker=mk,ms=4,color=c,lw=1.4,label=lab+" certificate")
    ax.plot(ns,[summary[(nm,n)]["cvpb_det_bound"][0] for n in ns],"o--",ms=3,color=LBLUE,lw=1,label="CV-PB, deterministic model")
    ax.plot(ns,[summary[(nm,n)]["rad_bound"][0] for n in ns],"d:",ms=3.5,color=GREY,lw=1,label="Rademacher margin bound")
    ax.plot(ns,[summary[(nm,n)]["cvpb_gibbs"][0] for n in ns],"k--",lw=0.9,label="true error, CV-PB Gibbs predictor")
    ax.axhline(1,color=ORANGE,lw=0.8,ls=":")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.minorticks_off(); ax.set_xticks(ns); ax.set_xticklabels(ns); ax.set_yticks([0.01,0.03,0.1,0.3,1,3]); ax.set_yticklabels(["0.01","0.03","0.1","0.3","1","3"]); ax.set_title(short[nm],fontsize=9); ax.set_xlabel("training size n")
    ax.set_ylim(0.01,4)
axes[0].set_ylabel("bound on error (log)"); axes[0].legend(fontsize=6.5,frameon=False,loc="lower left")
fig.savefig(OUT+"fig3_certificates.png"); plt.close(fig)
# ---- Fig 1: trade-off scatter (n=100 and 400 / max)
fig,axes=plt.subplots(1,4,figsize=(11,2.9))
for ax,nm in zip(axes,names):
    ns=sorted(int(n) for n in R[nm])
    for k,(lab,c,mk) in M.items():
        xs=[summary[(nm,n)][k+"_bound"][0] for n in ns]; ys=[summary[(nm,n)][k+"_err"][0]*100 for n in ns]
        ax.plot(xs,ys,"-",color=c,lw=0.8,alpha=.5)
        ax.scatter(xs,ys,s=[12+0.12*n for n in ns],color=c,marker=mk,label=lab,zorder=3)
        ax.annotate(f"n={ns[-1]}",(xs[-1],ys[-1]),xytext=(3,-8),textcoords="offset points",fontsize=6,color=c)
    ax.set_title(short[nm],fontsize=9); ax.set_xlabel("certificate (bound on error)")
axes[0].set_ylabel("test error (%)"); axes[0].legend(fontsize=7,frameon=False)
fig.savefig(OUT+"fig1_tradeoff.png"); plt.close(fig)
# ---- Fig 4: certificate and test error along lambda path (n=200)
fig,axes=plt.subplots(1,4,figsize=(11,2.7))
for ax,nm in zip(axes,names):
    n=str(200 if "200" in R[nm] else 100)
    B=np.mean([r["bounds"] for r in R[nm][n]],0); E=np.mean([r["test_errs"] for r in R[nm][n]],0)
    ax.plot(LAMS,B,"o-",ms=3,color=GREEN,label="PB certificate")
    ax2=ax; ax2.plot(LAMS,E,"s-",ms=3,color="k",label="test error")
    cvl=np.array([r["cvpb_lam"] for r in R[nm][n]]); pbl=np.array([r["pbs_lam"] for r in R[nm][n]])
    ax.axvline(np.exp(np.mean(np.log(cvl))),color=BLUE,ls="--",lw=1,label="CV choice (geo-mean)")
    ax.axvline(np.exp(np.mean(np.log(pbl))),color=GREEN,ls=":",lw=1.2,label="PB-Select choice")
    ax.set_xscale("log"); ax.set_title(f"{short[nm]} (n={n})",fontsize=9); ax.set_xlabel("ridge λ")
axes[0].set_ylabel("error / bound"); axes[0].legend(fontsize=6.5,frameon=False)
fig.savefig(OUT+"fig4_lambda_path.png"); plt.close(fig)
# ---- Fig 5: ablation
fig,ax=plt.subplots(figsize=(7.4,3.0))
labs=["Fixed σ (no posterior tuning)","Zero-mean prior only","Data-dependent prior only","Combined (CV-PB, Gibbs)","Deterministic: 2 × Gibbs","Deterministic: margin derandomisation"]
keys=["abl_fixed_sigma","abl_zero","abl_dd","cvpb_bound","abl_gibbs_x2","cvpb_det_bound"]; cols=[GREY,LBLUE,"#60a5fa",BLUE,"#fca5a5",RED]
for i,nn in enumerate([100,400]):
    vals=[np.mean([summary[(nm,nn)][k][0] for nm in names if (nm,nn) in summary]) for k in keys]
    xs=np.arange(6)+i*7
    ax.bar(xs,vals,color=cols,width=0.8)
    for x,v in zip(xs,vals): ax.text(x,v+0.01,f"{v:.2f}",ha="center",fontsize=7)
    ax.text(xs.mean(),-0.12,f"n = {nn}",ha="center",fontsize=9,transform=ax.get_xaxis_transform())
ax.set_xticks([]); ax.set_ylabel("certificate (mean over datasets)")
from matplotlib.patches import Patch
ax.legend([Patch(color=c) for c in cols],labs,fontsize=7,frameon=False,loc="upper left",bbox_to_anchor=(1.0,1.0))
ax.set_ylim(0,1.12)
fig.savefig(OUT+"fig5_ablation.png"); plt.close(fig)
# ---- print tables
for (nm,n),d in summary.items():
    f=lambda k:f"{d[k][0]*100:.1f}±{d[k][1]*100:.1f}"
    print(f"{nm[:12]:12s} {n:4d} | err CVPB {f('cvpb_err')} PBS {f('pbs_err')} HO {f('ho_err')} orc {d['oracle_err'][0]*100:.1f} | diffHO {d['diff_ho'][0]*100:.2f}±{d['diff_ho'][1]*100:.2f} | "
          f"B cvpb {d['cvpb_bound'][0]:.3f} pbs {d['pbs_bound'][0]:.3f} ho {d['ho_bound'][0]:.3f} rad {d['rad_bound'][0]:.2f} vc {d['vc']} vcin {d['vc_in']:.2f} | det {d['cvpb_det_bound'][0]:.3f} 2G {d['abl_gibbs_x2'][0]:.3f} gibbs cvpb {d['cvpb_gibbs'][0]:.3f} pbsg {d['pbs_gibbs'][0]:.3f} viol {d['viol_cvpb']:.2f}/{d['viol_pbs']:.2f} dd {d['dd_share']:.2f} | t {d['t_cert_path'][0]*1000:.0f}ms cv {d['t_cv'][0]*1000:.0f}ms")

# aggregate numbers
import itertools
keys=list(summary)
d_ho=[summary[k]["diff_ho"] for k in keys]
print("settings",len(keys),"CVPB better than HO in",sum(x[0]>0 for x in d_ho),"; >2se in",sum(x[0]>2*x[1] for x in d_ho))
rel=[1-summary[k]["cvpb_err"][0]/summary[k]["ho_err"][0] for k in keys]; print("mean rel err reduction vs HO %.1f%%"%(100*np.mean(rel)), "range",np.round(np.min(rel)*100,1),np.round(np.max(rel)*100,1))
gap=[(summary[k]["cvpb_err"][0]-summary[k]["oracle_err"][0])*100 for k in keys]; print("CVPB-oracle gap pts mean %.2f max %.2f"%(np.mean(gap),np.max(gap)))
gap2=[(summary[k]["pbs_err"][0]-summary[k]["oracle_err"][0])*100 for k in keys]; print("PBS-oracle gap mean %.2f"%np.mean(gap2))
ratio=[summary[k]["rad_bound"][0]/summary[k]["cvpb_bound"][0] for k in keys]; print("rad/cvpb ratio %.2f-%.2f"%(min(ratio),max(ratio)))
print("cvpb bound range",min(summary[k]["cvpb_bound"][0] for k in keys),max(summary[k]["cvpb_bound"][0] for k in keys))
print("pbs bound range",min(summary[k]["pbs_bound"][0] for k in keys),max(summary[k]["pbs_bound"][0] for k in keys))
print("viol",max(summary[k]["viol_cvpb"] for k in keys),max(summary[k]["viol_pbs"] for k in keys))
for k in keys:
    if k[1]==200:
        rr=R[k[0]][str(k[1])]
        print("lam", k, np.exp(np.mean(np.log([r["pbs_lam"] for r in rr]))), np.exp(np.mean(np.log([r["cvpb_lam"] for r in rr]))))

names_order=list(R)
rows=[]
for nm in names_order:
    for n in sorted(int(x) for x in R[nm]):
        d=summary[(nm,n)]
        e=lambda k:f"{d[k][0]*100:.1f}"
        b=lambda k:f"{d[k][0]:.2f}"
        rows.append(f"{short[nm]} & {n} & \\textbf{{{e('cvpb_err')}}} & {e('pbs_err')} & {e('ho_err')} & {e('oracle_err')} & {b('cvpb_bound')} & {b('pbs_bound')} & {b('ho_bound')} & {b('rad_bound')} & {b('cvpb_det_bound')} \\\\")
open(OUT+"table_main.tex","w").write("\n".join(rows))
