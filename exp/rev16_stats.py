"""Statistics of the sixteenth revision: RESIT by motif, learned graphs without NOTEARS, protein data by method, light tunnel with additive-spline SHAP,
edges learned with a hidden color, refutation tests on the confounded feature, one wrong edge with a boosting GCM."""
import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd; from scipy.stats import wilcoxon; pd.set_option("display.width",220); R=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"res",""); K=["motif","scm"]; MO=["direct","confounding","latent","mediation","collider","mixed"]
def rd(f,**k): p=R+f; return pd.read_csv(p if os.path.exists(p) else p+".gz",**k)
def ci(v): r=np.random.default_rng(0); v=np.asarray(v); return np.quantile(v[r.integers(0,len(v),(5000,len(v)))].mean(1),[.025,.975]).round(3).tolist()
h=rd("sign.csv"); h=h[h.method=="SHAP-int"].groupby(K)[["mae","regret"]].mean(); r=rd("resit_regret.csv").groupby(K)[["mae","regret"]].mean()
print("== RESIT and interventional SHAP by motif")
for c in("mae","regret"):
    d=(r[c]-h[c]); print(c,"RESIT",r[c].groupby("motif").mean()[MO].round(3).tolist(),"without collider",round(r[c].drop("collider").mean(),3),"SHAP",h[c].groupby("motif").mean()[MO].round(3).tolist()); print("   difference",round(d.mean(),3),ci(d),"without collider",round(d.drop("collider").mean(),3),ci(d.drop("collider"))); print("   by motif",{m:(round(d.loc[m].mean(),3),ci(d.loc[m])) for m in MO})
m=rd("main.csv"); N=rd("n.csv"); g=pd.concat([m,N]).drop_duplicates(["motif","scm","seed","n","method"]); g=g[g.n.isin([250,1000,4000])]
if (g.sigma.nunique()>1): g=g[g.sigma==1]
q=["motif","scm","seed","n"]; s=g[g.method=="SHAP-int"].set_index(q).tv; d=g[g.method.isin(["GCM-PC","GCM-GES","GCM-LiNGAM","GCM-NOTEARS"])].copy(); d["w"]=d.tv<s.loc[pd.MultiIndex.from_frame(d[q])].to_numpy()
for n,x in(("all four",d),("without NOTEARS",d[d.method!="GCM-NOTEARS"])): print("==",n,len(x),"graphs, correct",round((x.shd==0).mean(),3)); print(x.groupby("shd").agg(graphs=("w","size"),wins=("w","mean"),tv=("tv","mean")).round(3).head(8).to_string())
a=rd("sachs.csv"); print("== protein data"); print(a[a.kind=="graph"].groupby("method").shd.mean().round(1).to_dict()); b=a[a.kind!="graph"]; print(b.groupby("method")[["false","chance","empty"]].mean().round(3).to_string())
t=rd("tunnel_splines.csv"); G=["cond","target","sensor","seed"]; w=t.pivot(index=G,columns="model",values="tv"); print("== light tunnel, SHAP by model"); print(t.groupby(["cond","model"])[["tv","regret"]].mean().round(4).to_string()); print("splines better than boosting",(w["additive splines"]<w["boosting"]).groupby("cond").sum().to_dict())
c=rd("chamber.csv"); c=c[c.kind.isna()]; z=c.pivot_table(index=G,columns="method",values="tv"); print("data sets closer than SHAP with splines"); print(z.lt(w["additive splines"],axis=0).groupby("cond").sum().T.to_string())
u=rd("tunnel_graphs.csv"); print("== hidden color: share of the 72 data sets with each edge"); print(u.groupby("method")[[x for x in u if "_" in x]].mean().round(3).T.to_string())
u=u.merge(c[c.cond=="hidden"].assign(method=c.method.str.replace("GCM-",""))[["target","sensor","seed","method","tv"]],on=["target","sensor","seed","method"]); u["into_Y"]=(u.sensor_to_Y+u.current_to_Y)>0; print(u.groupby(["method","into_Y"]).tv.agg(["size","mean"]).round(3).to_string())
x=rd("refute_x1.csv"); x["error"]=(x.true-x.est).abs(); x["d_rcc"]=(x.rcc-x.est).abs(); x["d_subset"]=(x.subset-x.est).abs(); x["placebo"]=x.placebo.abs(); print("== refutation tests on X1, latent motif"); print(x.groupby("estimator")[["strongest","error","placebo","d_rcc","d_subset"]].mean().round(4).to_string(),"mean |true|",x.assign(t=x.true.abs()).groupby("estimator").t.mean().round(3).to_dict())
S=m[(m.n==1000)&(m.method=="SHAP-int")].set_index(K+["seed"]).tv; print("== one wrong edge, same noise draws: splines and boosting as mechanisms of the GCM"); T={}
for n,f in(("splines","edges_crn.csv"),("boosting","edges_gbm.csv")):
    e=rd(f,keep_default_na=False); e["wins"]=e.tv<S.loc[pd.MultiIndex.from_frame(e[K+["seed"]])].to_numpy(); e["sh"]=S.loc[pd.MultiIndex.from_frame(e[K+["seed"]])].to_numpy(); v=e.groupby(["kind"]+K)[["tv","mae","regret","wins","sh"]].mean(); T[n]=v; print(n,len(e)); print(v.groupby("kind").mean().round(4).to_string()); print({k:(ci(v.tv.loc[k]),"minus SHAP",round((v.tv-v.sh).loc[k].mean(),3),ci((v.tv-v.sh).loc[k])) for k in("None","Added","Removed","Reversed")})
    print("   added minus none",round((v.tv.loc["Added"]-v.tv.loc["None"]).mean(),4),ci((v.tv.loc["Added"]-v.tv.loc["None"]).dropna())); print("   by motif"); print(v.tv.groupby(["kind","motif"]).mean().unstack()[MO].round(3).to_string())
    p=[wilcoxon((v.tv.loc[a]-v.tv.loc[b]).dropna()).pvalue for a,b in(("Added","Removed"),("Added","Reversed"),("Removed","Reversed"))]; print("   paired tests",p)
    y=e[e.kind=="Added"]; print("   added edges into Y / elsewhere",y.groupby("at_y").tv.mean().round(4).to_dict())
