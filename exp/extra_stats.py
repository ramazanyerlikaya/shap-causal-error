"""Statistics of the additional experiments."""
import pandas as pd, numpy as np, os, json
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
R=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"res")+"/"
def ci(x):
    r=np.random.default_rng(0); x=np.asarray(x,float); return np.quantile(x[r.integers(0,len(x),(5000,len(x)))].mean(1),[.025,.975]).round(3)
s=pd.read_csv(R+"sign.csv"); u=s.groupby(["method","motif","scm"])[["mae","rmse","bias","sign_ok","sign_wrong","smae","regret","rand","best"]].mean().reset_index()
print("== sign"); print(u.groupby("method")[["mae","rmse","bias","sign_ok","sign_wrong","smae","regret","rand","best"]].mean().round(3).to_string()); print("n_big total",s[s.method=="SHAP-int"].n_big.sum())
for c in ("mae","sign_ok","sign_wrong","regret"): print(c); print(u.pivot_table(index="method",columns="motif",values=c).round(3).to_string())
for me,g in u.groupby("method"): print(me,"mae",ci(g.mae),"rmse",ci(g.rmse),"regret",ci(g.regret),"sign",ci(g.sign_ok))
for c in("mae","regret"):
    w=u.pivot(index=["motif","scm"],columns="method",values=c); print(c,{k:(round((w["SHAP-int"]-w[k]).mean(),3),f"{wilcoxon(w['SHAP-int'],w[k]).pvalue:.1g}") for k in w if k!="SHAP-int"})
print("== multi"); a=pd.read_csv(R+"multi.csv"); print(len(a),a.groupby(["kind","k"]).size().to_dict())
p=a.groupby(["motif","scm","kind","k"])[["tv","prop","empty"]].mean().reset_index(); w=p.pivot(index=["motif","scm"],columns=["kind","k"],values="tv"); ok=w.dropna(); print("SCMs with all nine cells",len(ok)); q=p.set_index(["motif","scm"]).loc[ok.index].reset_index()
t=q.groupby(["kind","k"])[["tv","prop","empty"]].mean().round(3); t["ci"]=[ci(g.tv) for _,g in q.groupby(["kind","k"])]; print(t)
sh=u[u.method=="SHAP-int"]; m=pd.read_csv(R+"main.csv"); m=m[(m.n==1000)&(m.method=="SHAP-int")]; b=m.groupby(["motif","scm"]).tv.mean(); print("SHAP on same SCMs",b.loc[ok.index].mean().round(3)); 
a=a.merge(m[["motif","scm","seed","tv"]].rename(columns={"tv":"s"}),on=["motif","scm","seed"]); a["w"]=a.tv<a.s; W=a.groupby(["motif","scm","kind","k"]).w.mean().reset_index().set_index(["motif","scm"]).loc[ok.index]; print(W.groupby(["kind","k"]).w.mean().round(3).to_dict())
print("3 added vs 1 removed / reversed",ok["Added"][3].mean().round(3),ok["Removed"][1].mean().round(3),wilcoxon(ok["Added"][3],ok["Removed"][1]).pvalue,(ok["Added"][3]<ok["Removed"][1]).mean().round(3))
v=a[~a["empty"]].groupby(["motif","scm","kind","k"]).tv.mean().reset_index(); print("nonzero vectors only, SCM means",v.groupby(["kind","k"]).tv.agg(["mean","size"]).round(3).to_string())
E=a.groupby(["motif","scm","kind","k"])[["w","empty"]].mean().groupby(["kind","k"]).mean(); print("equal weight per SCM",(100*E).round(2).to_string()); print("equal weight per graph",(100*a.groupby(["kind","k"])[["w","empty"]].mean()).round(2).to_string())
print("== coll"); a=pd.read_csv(R+"coll.csv"); v=a.groupby(["cond","scm","method"])[["tv","false","r2"]].mean().reset_index(); O=["control","common effect of causes","effect of target","combined"]
print(v.pivot_table(index="cond",columns="method",values="tv").loc[O].round(3).to_string()); print(v[v.method=="SHAP-int"].groupby("cond").r2.mean().loc[O].round(3).to_dict())
for me in("SHAP-int","SHAP-cond","GCM-GES","GCM-true"):
    x=v[v.method==me].pivot(index="scm",columns="cond",values="tv"); print(me,{o:list(ci(x[o])) for o in O}); pr=[("common effect of causes","control"),("effect of target","control"),("combined","control"),("combined","effect of target")]; pv=[wilcoxon(x[i],x[j]).pvalue for i,j in pr]; print("  ",[(i,j,round((x[i]-x[j]).mean(),3),f"{h:.1g}") for (i,j),h in zip(pr,multipletests(pv,method="holm")[1])])
for o in O:
    for me in("SHAP-int","SHAP-cond"): print(o,me,np.mean([json.loads(z) for z in a[(a.cond==o)&(a.method==me)].share],0).round(3))
print("== mc"); a=pd.read_csv(R+"mc.csv"); print(a.groupby(["m","kind"])[["prop","tv","dtv"]].mean().round(4).to_string()); print(a.groupby(["m","kind"]).size().to_dict())
z=a.groupby(["motif","scm","m","kind"]).prop.mean().unstack(); 
for k in(200,500,1000,4000): x=z.xs(k,level="m").dropna(); print(k,len(x),f"{wilcoxon(x['Added'],x['Repeat']).pvalue:.1g}")
print("== notears"); a=pd.read_csv(R+"notears.csv"); print(a.groupby(["data","lam","thr"])[["shd","f1","empty","tv"]].mean().round(3).to_string()); q=a[(a.data=="standardized")&(a.lam==.05)&(a.thr==.2)&(a.scm%2==0)]; print("same linear, standardized",q[["shd","f1","empty"]].mean().round(3).to_dict()); print(a[(~a["empty"])&(a.data=="standardized")].groupby(["lam","thr"]).tv.mean().round(3).to_dict())
