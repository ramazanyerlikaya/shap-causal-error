"""Table 3 (Wilcoxon), Figure 5 (sens) and summary.json. The reference is the total effect T_j; direct effects are handled in rev2b_stats.py."""
import pandas as pd, numpy as np, json, sys, os
from scipy.stats import wilcoxon, friedmanchisquare, kendalltau, spearmanr
from statsmodels.stats.multitest import multipletests
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R=H+"/res/"; FG=H+"/figs/"; TB=H+"/tables/"; os.makedirs(FG,exist_ok=True); os.makedirs(TB,exist_ok=True)
MO=["direct","confounding","latent","mediation","collider","mixed"]; MN=dict(zip(MO,["Direct","Confounding","Latent conf.","Mediation","Collider","Mixed"]))
ME=["Corr","SHAP-int","SHAP-cond","CausalSV","GCM-true","GCM-PC","GCM-GES","GCM-LiNGAM","GCM-NOTEARS"]
NM={"Corr":"Correlation","SHAP-int":"Interventional SHAP","SHAP-cond":"Conditional SHAP","CausalSV":"Causal Shapley (true)","GCM-true":"GCM (true graph)","GCM-PC":"GCM (PC)","GCM-GES":"GCM (GES)","GCM-LiNGAM":"GCM (LiNGAM)","GCM-NOTEARS":"GCM (NOTEARS)"}
COL={"Corr":"#999999","SHAP-int":"#D55E00","SHAP-cond":"#E69F00","CausalSV":"#009E73","GCM-true":"#0072B2","GCM-PC":"#56B4E9","GCM-GES":"#CC79A7","GCM-LiNGAM":"#7A5195","GCM-NOTEARS":"#333333"}
plt.rcParams.update({"font.family":"serif","font.serif":["DejaVu Serif"],"font.size":7.5,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.6,"pdf.fonttype":42,"legend.frameon":False})
out={"reference":"total effect T_j, version 4 (T_j and D_j on the same 15 values)"}
d=pd.read_csv(R+"main.csv"); e=d[d.n==1000]
def boot(x,B=5000):
    r=np.random.default_rng(0); x=np.asarray(x,float); m=x[r.integers(0,len(x),(B,len(x)))].mean(1); return np.quantile(m,[.025,.975])
u=e.groupby(["method","motif","scm"])[["tv","false","rho","d_tv","top1","r2","prop","shd"]].mean().reset_index()   # SCM = unit, seeds averaged
# --- Wilcoxon (paired over 50 SCMs), Holm over all tests in the table
P=u.pivot(index=["motif","scm"],columns="method",values="tv"); T=[]
pairs=[("SHAP-int","GCM-true"),("SHAP-cond","GCM-true"),("SHAP-int","SHAP-cond"),("SHAP-int","GCM-PC"),("SHAP-int","GCM-GES"),("SHAP-int","GCM-LiNGAM"),("SHAP-int","GCM-NOTEARS")]
for a,b in pairs:
    for mo in MO:
        x=P.loc[mo][a]-P.loc[mo][b]; w=wilcoxon(x); r=x.abs().rank(); rb=(r[x>0].sum()-r[x<0].sum())/r.sum(); lo,hi=boot(x)
        T.append(dict(a=a,b=b,motif=mo,diff=x.mean(),lo=lo,hi=hi,p=w.pvalue,rb=rb))
T=pd.DataFrame(T); T["ph"]=multipletests(T.p,method="holm")[1]; T.to_csv(R+"wilcoxon.csv",index=False)
L=[]
for a,b in pairs:
    row=[f"{NM[a].replace('Interventional','Int.').replace('Conditional','Cond.')} $-$ {NM[b].replace('Interventional','Int.').replace('Conditional','Cond.')}"]
    for mo in MO:
        q=T[(T.a==a)&(T.b==b)&(T.motif==mo)].iloc[0]; s="^{***}" if q.ph<.001 else "^{**}" if q.ph<.01 else "^{*}" if q.ph<.05 else ""
        row.append(f"${q['diff']:+.3f}{s}$ ({q.rb:+.2f})")
    L.append(" & ".join(row)+r" \\")
open(TB+"tab_wil.tex","w").write("\n".join(L))
out["friedman"]={mo:tuple(map(float,friedmanchisquare(*[P.loc[mo][m] for m in ME]))) for mo in MO}
# --- fig: SHD -> error and break-even
g=d[d.method.isin(ME[5:])].copy(); s=d[d.method=="SHAP-int"].set_index(["motif","scm","n","seed"]).tv; g["shap"]=s.loc[pd.MultiIndex.from_frame(g[["motif","scm","n","seed"]])].values
g["win"]=g.tv<g.shap; g["k"]=g.shd.clip(upper=8).astype(int)
c=g.groupby("k").agg(tv=("tv","mean"),shap=("shap","mean"),win=("win","mean"),n=("tv","size")); out["shd"]=c.round(3).reset_index().to_dict("records")
out["prop_shd_rho"]=[float(z) for z in spearmanr(g.shd,g["prop"])]; out["prop_f1_rho"]=float(spearmanr(g.f1,g["prop"]).statistic)
gg=g[g.n==1000]; out["disc"]=gg.groupby("method")[["shd","f1","prop","tv","win"]].agg("mean").round(3).to_dict("index"); out["disc_sd"]=gg.groupby(["method","seed"])[["shd","f1","prop","tv"]].mean().groupby("method").std().round(3).to_dict("index")
out["win_motif"]=gg.groupby(["method","motif"]).win.mean().unstack()[MO].round(2).to_dict("index")
out["shd_motif"]=gg.groupby(["method","motif"]).shd.mean().unstack()[MO].round(2).to_dict("index")
out["exact"]=float((g.shd==0).mean())
# same SHD, different damage: SHD==2 by motif
out["shd2"]=g[g.shd==2].groupby("motif")["prop"].agg(["mean","median","size"]).round(2).to_dict("index")
out["lingam"]=gg[gg.method=="GCM-LiNGAM"].groupby(["nonlinear","noise"]).tv.mean().round(3).unstack().to_dict("index")
out["r2"]=e[e.method=="SHAP-int"].groupby("motif").r2.mean().round(3).to_dict(); out["nl"]=e.groupby(["method","nonlinear"]).tv.mean().unstack().round(3).to_dict("index")
out["top1"]=e.groupby(["method","motif"]).top1.mean().unstack()[MO].round(3).to_dict("index")
# --- sensitivity
def curve(df,x,meths,k="tv"):
    a=df[df.method.isin(meths)].groupby(["method",x,"seed"])[k].mean().groupby(["method",x]).agg(["mean","std"]); return a
def tau(df,x,meths):
    M=df[df.method.isin(meths)].groupby(["method",x]).tv.mean().unstack(); ref={"n":1000,"sigma":1.0}[x]; return {str(c):round(float(kendalltau(M[c],M[ref]).statistic),3) for c in M}
fs=[("n","n.csv","Sample size $n$"),("sigma","sigma.csv","Noise scale $\\sigma$")]
if all(os.path.exists(R+f) for f in("n.csv","sigma.csv","alpha.csv")):
    fig,ax=plt.subplots(1,3,figsize=(7.16,2.0),constrained_layout=True); MS=["SHAP-int","SHAP-cond","GCM-true","GCM-PC","GCM-GES","GCM-LiNGAM","GCM-NOTEARS"]
    for z,(x,f,lab) in enumerate(fs):
        D=pd.concat([d if x=="n" else e,pd.read_csv(R+f)]); A=curve(D,x,MS); out["sens_"+x]={f"{m}|{v}":[round(float(r["mean"]),3),round(float(r["std"]),3)] for (m,v),r in A.iterrows()}; out["tau_"+x]=tau(D,x,MS)
        out["sensm_"+x]=D[D.method.isin(["SHAP-int","SHAP-cond"])].groupby(["method","motif",x]).tv.mean().unstack().round(3).reset_index().to_dict("records")
        for m in MS: q=A.loc[m]; ax[z].errorbar(q.index,q["mean"],q["std"],color=COL[m],marker="o",ms=2.3,lw=1,elinewidth=.6,capsize=1.5,label=NM[m])
        ax[z].set_xscale("log"); v=sorted(D[x].unique()); ax[z].set_xticks(v,[f"{q:g}" for q in v]); ax[z].minorticks_off(); ax[z].set(xlabel=lab,ylim=(0,1.02))
    ax[0].set_ylabel("TV distance"); al=pd.read_csv(R+"alpha.csv"); al=al[al.method=="GCM-PC"]
    for mo,c_,mk in zip(MO,["#999999","#D55E00","#E69F00","#009E73","#0072B2","#CC79A7"],"osv^Dp"):
        q=al[al.motif==mo].groupby(["alpha","seed"]).tv.mean().groupby("alpha").agg(["mean","std"]); ax[2].errorbar(q.index,q["mean"],q["std"],color=c_,marker=mk,ms=2.5,lw=1,elinewidth=.6,capsize=1.5,label=MN[mo])
    ax[2].set_xscale("log"); v=sorted(al.alpha.unique()); ax[2].set_xticks(v,[f"{q:g}" for q in v]); ax[2].minorticks_off(); ax[2].set(xlabel="PC significance level $\\alpha$",ylim=(0,1.02)); ax[2].legend(fontsize=5.6,ncol=2,loc="upper left")
    h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,loc="outside upper center",ncol=7,fontsize=6.2,handlelength=1.3,columnspacing=1)
    fig.savefig(FG+"sens.pdf"); plt.close(fig)
    out["alpha"]=al.groupby("alpha")[["tv","shd","prop"]].mean().round(3).to_dict("index"); q=al.groupby(["motif","alpha"]).tv.mean().unstack(); out["alpha_motif"]=q.round(3).to_dict("index")
    out["tau_alpha"]={str(c):round(float(kendalltau(q[c],q[.05]).statistic),3) for c in q}
if os.path.exists(R+"mlp.csv"):
    m=pd.read_csv(R+"mlp.csv"); out["mlp"]=m.groupby(["method","motif"]).tv.mean().unstack()[MO].round(3).to_dict("index"); out["mlp_r2"]=m[m.method=="SHAP-int"].groupby("motif").r2.mean().round(3).to_dict()
    out["mlp_sd"]=m.groupby(["method","motif","seed"]).tv.mean().groupby(["method","motif"]).std().unstack()[MO].round(3).to_dict("index")
    a=m[m.method=="SHAP-int"].groupby(["motif","scm"]).tv.mean(); b=P["GCM-true"]; out["mlp_wil"]={mo:float(wilcoxon(a.loc[mo]-b.loc[mo]).pvalue) for mo in MO}
if os.path.exists(R+"sachs.csv"):
    s=pd.read_csv(R+"sachs.csv"); a=s[s.kind=="attr"]; out["sachs"]={k:{m:[round(float(v.mean()),3),round(float(v.std()),3)] for m,v in a.groupby(["method","seed"])[k].mean().groupby("method")} for k in("false","top1","empty")}
    t=a.groupby(["target","method"])[["false","top1","chance","nanc","r2"]].mean(); out["sachs_t"]={k:{str(c):{str(i):round(float(z),3) for i,z in col.items()} for c,col in t[k].unstack().items()} for k in("false","chance","nanc","r2")}
    gr=s[s.kind=="graph"].groupby("method")[["shd","f1","edges"]]; out["sachs_g"]={k:v.round(3).to_dict("index") for k,v in dict(mean=gr.mean(),sd=gr.std()).items()}
    tt=a.groupby(["target","method"])["false"].mean().unstack(); out["sachs_wil"]={m:float(wilcoxon((tt["SHAP-int"]-tt[m]).dropna()).pvalue) for m in tt if m!="SHAP-int"}; out["sachs_chance"]=[float(a.groupby("target").chance.mean().mean())]+[float(wilcoxon((tt[m]-a.groupby("target").chance.mean()).dropna()).pvalue) for m in tt]; out["sachs_n"]=len(tt)
if os.path.exists(R+"refute.csv"):
    r=pd.read_csv(R+"refute.csv"); r["err"]=(r.est-r.true).abs(); r["pl"]=r.placebo.abs(); r["rc"]=(r.rcc-r.est).abs(); r["su"]=(r.subset-r.est).abs(); out["refute"]=r.groupby("motif")[["err","pl","rc","su"]].mean().round(3).to_dict("index"); out["refute_n"]=r.groupby("motif").size().to_dict()
json.dump(out,open(R+"summary.json","w"),indent=1); print(json.dumps(out,indent=None)[:14000])
