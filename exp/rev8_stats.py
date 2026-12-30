"""Statistics of the eighth revision: reach of added edges, RESIT, single DAGs of PC and GES, second type of interaction."""
import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import contextlib, io
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
R=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"res")+"/"; MO=["direct","confounding","latent","mediation","collider","mixed"]; K=["motif","scm"]
def ci(x,d=3): r=np.random.default_rng(0); x=np.asarray(x,float); return [round(float(v),d) for v in np.quantile(x[r.integers(0,len(x),(5000,len(x)))].mean(1),[.025,.975])]
def pr(x,d=3): x=np.asarray(x,float); return round(float(x.mean()),d),ci(x,d),(f"p={wilcoxon(x).pvalue:.2g}" if np.any(x!=0) else "zero"),f"n={len(x)}"
def by(u): return u.groupby(["method","motif"]).mean().unstack()[MO].assign(all=u.groupby("method").mean()).round(3).to_string()
m=pd.read_csv(R+"main.csv"); m=m[m.n==1000]; sh=m[m.method=="SHAP-int"].set_index(K+["seed"]).tv
print("== propagated error of added edges"); S=pd.read_csv(R+"edge_errors.csv")
for n,x in(("added, all",S[S.hata=="Ekleme"]),("added, effects change",S[(S.hata=="Ekleme")&(S.sapma>0)]),("repeated",S[S.hata.str.startswith("Hata yok")])): u=x.groupby(["motif","model"])[["sapma","tv"]].mean(); print(n,len(x),u.mean().round(4).to_dict(),ci(u.sapma))
print("== RESIT"); b=pd.read_csv(R+"resit.csv"); b["s"]=sh.loc[pd.MultiIndex.from_frame(b[K+["seed"]])].to_numpy(); b["w"]=b.tv<b.s
print(b.groupby(["alpha","nonlinear"])[["shd","f1","tv","mae","w","empty","s"]].mean().round(3).to_string()); print(b.groupby("alpha")[["shd","f1","tv","mae","w","empty"]].mean().round(3).to_string()); print(b.groupby(["alpha","nonlinear","motif"]).tv.mean().unstack()[MO].round(3).to_string()); print(b.groupby(["alpha","nonlinear","motif"]).shd.mean().unstack()[MO].round(2).to_string()); print(b.groupby(["alpha","nonlinear","noise"])[["shd","tv","w"]].mean().unstack().round(3).to_string())
G=m[m.method.isin(["GCM-GES","GCM-PC"])].pivot(index=K+["seed"],columns="method",values="tv")
for al,x in b.groupby("alpha"):
    x=x.set_index(K+["seed"])
    for nl in(0,1): y=x[x.nonlinear==nl]; g=G.loc[y.index]; print(al,"nonlinear" if nl else "linear","minus SHAP",pr((y.tv-y.s).groupby(K).mean()),"minus GES",pr((y.tv-g["GCM-GES"]).groupby(K).mean()),"minus PC",pr((y.tv-g["GCM-PC"]).groupby(K).mean()))
    y=x[(x.nonlinear==1)]; z=(y.tv-y.s).groupby(K).mean(); h=multipletests([wilcoxon(z[mo]).pvalue for mo in MO],method="holm")[1]; print(al,"nonlinear by motif",[(mo,*pr(z[mo])[:2],f"{q:.2g}") for mo,q in zip(MO,h)]); y=x[x.nonlinear==1]; e=y[y["empty"]==False]; print("nonzero only",round(e.tv.mean(),3),round(e.s.mean(),3)); q=(y.tv-y.s).groupby(K).mean(); q=q[q.index.get_level_values(0)!="collider"]; print("nonlinear without collider",pr(q)); q=q[q.index.get_level_values(0)!="latent"]; print("... and without latent",pr(q))
print("== single DAGs"); d=pd.read_csv(R+"dags.csv"); d["empty"]=d["empty"].astype(bool); d["s"]=sh.loc[pd.MultiIndex.from_frame(d[K+["seed"]])].to_numpy(); D=["method"]+K+["seed"]; g=d.groupby(D); q=g.agg(n=("ndag","first"),avg=("tv_avg","first"),shares=("tv_shares","first"),mean=("tv","mean"),lo=("tv","min"),hi=("tv","max"),sd=("tv",lambda x:x.std(ddof=0)),z=("empty","mean"),rav=("reg_avg","first"),rmean=("regret","mean"),rlo=("regret","min"),rhi=("regret","max"),s=("s","first")).reset_index()
q["range"]=q.hi-q.lo; q["part"]=(q.z>0)&(q.z<1); q["wa"]=q.avg<q.s; q["wm"]=q["mean"]<q.s; q["amb"]=(q.lo<q.s)&(q.hi>=q.s); q["rr"]=q.rhi-q.rlo; chk=m[m.method.isin(["GCM-PC","GCM-GES"])].set_index(["method"]+K+["seed"]).tv; print("average against main run, mean and max abs difference",(q.set_index(D).avg-chk).abs().mean().round(5),(q.set_index(D).avg-chk).abs().max().round(4))
print(q.groupby("method")[["avg","shares","mean","lo","hi","sd","range","wa","wm","amb","part","rav","rmean","rlo","rhi","s"]].mean().round(3).to_string()); x=q[q.n>1]; print("several DAGs"); print(x.groupby("method")[["n","avg","shares","mean","lo","hi","range","wa","wm","amb","part","rav","rmean","rlo","rhi","rr"]].mean().round(3).to_string()); print("sets",x.groupby("method").size().to_dict(),"with some but not all zero DAGs",q.groupby("method").part.sum().to_dict()); print("range quantiles",x.groupby("method").range.quantile([.5,.75,.9]).unstack().round(3).to_string()); print("regret differs in",x.groupby("method").rr.apply(lambda v:(v>1e-9).mean()).round(3).to_dict())
for me,y in q.groupby("method"): u=y.groupby(K)[["avg","mean","rav","rmean","s"]].mean(); print(me,"mean of single DAGs minus average",pr(u["mean"]-u.avg),"minus SHAP",pr(u["mean"]-u.s),"regret",pr(u.rmean-u.rav,4))
print("== interaction X_a X_b^2"); b=pd.read_csv(R+"inter2.csv"); u=b.groupby(["method"]+K); print("R2",b.r2.mean().round(3),b.r2_add.mean().round(3)); print(by(u.tv.mean())); print(by(u.mae.mean())); c=pd.read_csv(R+"inter.csv").groupby(["method"]+K).tv.mean(); U=u.tv.mean(); M0=m.groupby(["method"]+K).tv.mean()
for me in("SHAP-int","SHAP-cond","GCM-true","GCM-PC","GCM-GES"): print(me,"minus additive model",pr(U[me]-M0[me]),"product minus additive model",pr(c[me]-M0[me]))
for a in("GCM-true","GCM-true boosted","GCM-GES","GCM-PC"): print(a,"minus SHAP",pr(U[a]-U["SHAP-int"]))
print("boosted minus spline",pr(U["GCM-true boosted"]-U["GCM-true"])); t=pd.read_csv(R+"inter2.csv"); import json
o=m[m.method=="SHAP-int"].set_index(K+["seed"]).truth
for nm,f in(("X_a X_b","inter.csv"),("X_a X_b^2","inter2.csv")): y=pd.read_csv(R+f); y=y[(y.method=="SHAP-int")&y.ix.notna()].set_index(K+["seed"]); sh_=lambda a:np.array(json.loads(a))/sum(json.loads(a)); print(nm,"shift of the true shares against the additive SCM (TV)",round(np.mean([.5*np.abs(sh_(y.truth[i])-sh_(o[i])).sum() for i in y.index]),3))
print("== RESIT implementation"); c=pd.read_csv(R+"check_resit.csv"); print(len(c),"identical",(c["diff"]==0).sum(),"mean",c["diff"].mean(),"max",c["diff"].max())
