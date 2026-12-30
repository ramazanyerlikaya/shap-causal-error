"""Statistics of the seventh revision. Sections whose result file is missing are skipped."""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np, json, os, sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import wilcoxon, mannwhitneyu
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
R=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"res")+"/"; MO=["direct","confounding","latent","mediation","collider","mixed"]; K=["motif","scm"]
has=lambda f:os.path.exists(R+f)
def ci(x,d=3): r=np.random.default_rng(0); x=np.asarray(x,float); return [round(float(v),d) for v in np.quantile(x[r.integers(0,len(x),(5000,len(x)))].mean(1),[.025,.975])]
def pr(x,d=3): x=np.asarray(x,float); return round(float(x.mean()),d),ci(x,d),(f"p={wilcoxon(x).pvalue:.2g}" if np.any(x!=0) else "zero"),f"n={len(x)}"
def by(u): return u.groupby(["method","motif"]).mean().unstack()[MO].assign(all=u.groupby("method").mean(),nocoll=u[u.index.get_level_values("motif")!="collider"].groupby("method").mean()).round(3).to_string()
m=pd.read_csv(R+"main.csv"); m=m[m.n==1000]; sh=m[m.method=="SHAP-int"].set_index(K+["seed"]).tv
print("== MAE and regret by motif"); u=pd.read_csv(R+"sign.csv").groupby(["method"]+K)[["mae","regret"]].mean()
for k in("mae","regret"):
    print(k); print(by(u[k]))
    for a in("GCM-GES","GCM-PC"):
        z=u[k][a]-u[k]["SHAP-int"]; q=[pr(z[mo]) for mo in MO]; h=multipletests([wilcoxon(z[mo]).pvalue for mo in MO],method="holm")[1]; print(a,"minus SHAP",[(mo,*x[:2],f"Holm {y:.2g}") for mo,x,y in zip(MO,q,h)],"without collider",pr(z[z.index.get_level_values(0)!="collider"]))
print("== linear and nonlinear SCMs"); print(m.groupby(["method","nonlinear"])[["tv","shd","prop"]].mean().unstack().round(3).to_string()); w=m.pivot(index=K+["seed","nonlinear"],columns="method",values="tv")
for a in("GCM-PC","GCM-GES","GCM-LiNGAM","GCM-NOTEARS"):
    for nl in(0,1): d=(w[a]-w["SHAP-int"]).xs(nl,level="nonlinear"); print(a,"nonlinear" if nl else "linear","minus SHAP",pr(d.groupby(K).mean()),"wins",round((d<0).mean(),3))
g=m[m.method.isin(["GCM-PC","GCM-GES"])].groupby(["method","nonlinear"]+K).shd.mean()
for a in("GCM-PC","GCM-GES"): print(a,"SHD linear against nonlinear (unpaired)",f"p={mannwhitneyu(g[a][0],g[a][1]).pvalue:.2g}")
print("== regression without the TV=1 convention"); x=m.merge(pd.read_csv(R+"errtypes.csv"),on=K+["seed","method"]); from core import SCM
true={(a,b):SCM(a,b,b%2==1).obs_graph() for a,b in x[K].drop_duplicates().itertuples(index=False)}; x["edges"]=[true[a,b].number_of_edges() for a,b in zip(x.motif,x.scm)]; x["parents"]=[true[a,b].in_degree("Y") for a,b in zip(x.motif,x.scm)]; T=["missing","extra","reversed","undirected"]
for nm,z in (("all",x),("nonzero effects",x[~x["empty"].astype(bool)]),("without NOTEARS",x[x.method!="GCM-NOTEARS"]),("without NOTEARS, nonzero",x[(x.method!="GCM-NOTEARS")&~x["empty"].astype(bool)])):
    C=pd.get_dummies(z[["method","motif","noise"]],drop_first=True).astype(float).join(z[["nonlinear","edges","parents"]].astype(float)); gr=pd.factorize(z.motif+z.scm.astype(str))[0]; fit=lambda X:sm.OLS(z["prop"],sm.add_constant(X.astype(float))).fit(cov_type="cluster",cov_kwds={"groups":gr})
    a=fit(C.join(z[T])); b=fit(C.join(z[T+["at_y"]])); c=fit(C.join(z[["shd2"]])); print(nm,len(z),"at ceiling",round(z["empty"].mean(),3),"R2 types",round(a.rsquared,3),"R2 SHD",round(c.rsquared,3),{k:(round(a.params[k],3),*a.conf_int().loc[k].round(3)) for k in T},"at_y",round(b.params["at_y"],3),b.conf_int().loc["at_y"].round(3).tolist())
print("== wins and TV by SHD without zero vectors, three sample sizes"); f=pd.read_csv(R+"main.csv"); s=f[f.method=="SHAP-int"].set_index(K+["n","seed"]).tv; d=f[f.shd.notna()&(f.method!="GCM-true")].copy(); d["s"]=s.loc[pd.MultiIndex.from_frame(d[K+["n","seed"]])].to_numpy(); d["w"]=d.tv<d.s; d["b"]=d.shd.clip(upper=6)
print(pd.concat({"tv all":d.groupby("b").tv.mean(),"tv nonzero":d[~d["empty"].astype(bool)].groupby("b").tv.mean(),"tv no NOTEARS":d[d.method!="GCM-NOTEARS"].groupby("b").tv.mean(),"wins all":d.groupby("b").w.mean(),"wins nonzero":d[~d["empty"].astype(bool)].groupby("b").w.mean(),"wins no NOTEARS":d[d.method!="GCM-NOTEARS"].groupby("b").w.mean(),"share zero":d.groupby("b")["empty"].mean()},axis=1).round(3).to_string())
print("== added edges by motif"); S=pd.read_csv(R+"edge_errors.csv"); A=S[S.hata=="Ekleme"].groupby(["motif","model"])[["tv_dogru","tv"]].mean(); 
for mo in MO: print(mo,A.loc[mo].mean().round(4).to_dict(),pr((A.tv-A.tv_dogru)[mo],4))
print("== protein data, top-1 on nonzero fits"); q=pd.read_csv(R+"sachs.csv"); q=q[q.kind=="attr"].copy(); q["base"]=1-q.chance; e=q.assign(z=q["empty"].astype(float)).groupby(["seed","target"]).z.transform("max")==0; agg=dict(top1=("top1","mean"),even=("base","mean"),fits=("top1","size"))
print(q[q["empty"].astype(float)==0].groupby("method").agg(**agg).round(3).to_string()); print("nonzero for all"); print(q[e].groupby("method").agg(**agg).round(3).to_string())
if has("sachs2.csv"):
    print("== unperturbed cells"); q=pd.read_csv(R+"sachs2.csv"); g=q[q.kind=="graph"]; print(g.groupby(["cells","method"])[["shd","f1","edges"]].agg(["mean","std"]).round(2).to_string()); a=q[q.kind=="attr"]; z=a.groupby(["cells","method","seed"])[["false","top1","empty"]].mean().groupby(["cells","method"]).agg(["mean","std"]).round(3); print(z.to_string()); print("zero fits",a.groupby(["cells","method"])["empty"].sum().unstack(0).to_string()); print("R2",a.drop_duplicates(["cells","seed","target"]).groupby("cells").r2.mean().round(3).to_dict()); print("even split",a.drop_duplicates("target").chance.mean())
if has("pick.csv"):
    print("== hidden confounder, regret on the eight shared actions"); p=pd.read_csv(R+"pick.csv"); o=pd.read_csv(R+"hide3.csv"); o=o[o.cond=="hidden"].merge(p,on=["scm","seed","method"]); print("reproduces hide3",(o.regret-o.regret_common).abs().max())
    for c in("regret_common","regret_all"): v=o.groupby(["method","scm"])[c].mean(); print(c,v.groupby("method").mean().round(3).to_dict(),"GCM minus SHAP",pr(v["GCM-true"]-v["SHAP-int"]))
    print("chosen feature",p.groupby("method")[[c for c in p if c.startswith("pick_")]].mean().round(3).to_dict("index"))
    for j in("X1","X3"): p["err_"+j]=p["pred_"+j]-p["true_"+j]; p["abs_"+j]=p["err_"+j].abs(); p["wrong_"+j]=np.sign(p["pred_"+j])!=np.sign(p["true_"+j]); p["over_"+j]=p["pred_"+j].abs()-p["true_"+j].abs()
    p["abs_X2"]=p.pred_X2.abs(); cs=["abs_X1","wrong_X1","over_X1","abs_X3","wrong_X3","abs_X2"]; print(p.groupby("method")[cs].mean().round(3).to_string()); v=p.groupby(["method","scm"])[["abs_X1","wrong_X1","over_X1","abs_X3"]].mean().astype(float)
    for c in v: print(c,"GCM minus SHAP",pr(v[c]["GCM-true"]-v[c]["SHAP-int"]))
    for me,x in p.groupby("method"):
        for j in("X1","X2","X3"): y=x[x["pick_"+j]>0]; print(me,"picks",j,len(y),"mean regret",round(y.regret.mean(),3),"share of total regret",round(y.regret.sum()/x.regret.sum(),3))
    y=p.pivot(index=["scm","seed"],columns="method",values="regret"); print("data sets: GCM worse",(y["GCM-true"]>y["SHAP-int"]+1e-9).sum(),"SHAP worse",(y["GCM-true"]<y["SHAP-int"]-1e-9).sum(),"equal",(abs(y["GCM-true"]-y["SHAP-int"])<=1e-9).sum()); x=p.pivot(index=["scm","seed"],columns="method",values="wrong_X1").astype(bool); print("regret when the sign of X1 is wrong / right",{me:(round(y[me][x[me]].mean(),3),round(y[me][~x[me]].mean(),3),int(x[me].sum())) for me in y})
if has("base.csv"):
    print("== additive predictor and Shapley-based causal baselines"); b=pd.read_csv(R+"base.csv"); z=pd.concat([b,m[m.method.isin(["SHAP-int","SHAP-cond","GCM-true","CausalSV"])]]); 
    for c in("tv","d_tv"): print(c); print(by(z.groupby(["method"]+K)[c].mean()))
    b["mae0"]=b.mae; print(by(b.groupby(["method"]+K).mae.mean())); m["mae"]=[np.abs(np.array(json.loads(a))-np.array(json.loads(t))).mean() for a,t in zip(m.attr,m.truth)]; print("Causal Shapley MAE, main",m[m.method=="CausalSV"].groupby(K).mae.mean().mean().round(4)); U=z.groupby(["method"]+K).tv.mean(); print("r2 additive",b[b.method=="SHAP-int additive"].r2.mean().round(3),"boosting",b[b.method=="Causal Shapley"].r2.mean().round(3))
    for a,c in(("SHAP-int additive","SHAP-int"),("SHAP-int additive","GCM-true"),("do-Shapley","GCM-true"),("do-Shapley","Causal Shapley"),("SHAP-int","do-Shapley")): t=U[a]-U[c]; h=multipletests([wilcoxon(t[mo]).pvalue for mo in MO],method="holm")[1]; print(a,"minus",c,pr(t),[(mo,*pr(t[mo])[:2],f"{y:.2g}") for mo,y in zip(MO,h)])
if has("err.csv"):
    print("== one wrong edge, other estimators"); b=pd.read_csv(R+"err.csv"); b["kind"]=b.kind.fillna("None"); s=b[b.method=="SHAP-int"].set_index(K+["seed"]).tv; b=b[b.method!="SHAP-int"].copy(); b["s"]=s.loc[pd.MultiIndex.from_frame(b[K+["seed"]])].to_numpy(); b["d"]=b.tv-b.s; b["w"]=b.tv<b.s; print(b.groupby(["method","kind"]).size().unstack().to_string()); v=b.groupby(["method","kind"]+K)[["tv","d","w","empty"]].mean()
    for me in("GCM","do-Shapley","Causal Shapley"):
        t0=v.loc[me].loc["None"].tv
        for kd in("None","Added","Removed","Reversed"): q=v.loc[me].loc[kd]; print(me,kd,"TV",round(q.tv.mean(),3),ci(q.tv),"increase",pr(q.tv-t0),"minus SHAP",pr(q.d),"wins",round(q.w.mean(),3),"zero",round(q["empty"].mean(),3))
    print(b.groupby(["method","kind"]+K).tv.mean().groupby(["method","kind","motif"]).mean().unstack()[MO].round(3).to_string()); y=b[b.kind.isin(["Removed","Reversed"])].groupby(["method","kind","at_y"]+K).tv.mean().groupby(["method","kind","at_y"]).mean().round(3); print(y.unstack().to_string())
if has("addon.csv"):
    print("== added edge on top of another error"); b=pd.read_csv(R+"addon.csv"); b["d"]=b.tv-b.tv_base; b["dt"]=b.tv_true_added-b.tv_true; print(len(b),"graphs, reach Y",round(b.reaches.mean(),3)); bins=[-1,-.05,-.01,.01,.05,1]
    for nm,z in(("all",b),("reaches Y",b[b.reaches])):
        for kd,x in z.groupby("kind"):
            q=x.groupby(K)[["tv_base","tv","d"]].mean(); p=x[x.tv_true_added.notna()].groupby(K)[["d","dt"]].mean(); print(nm,kd,len(x),q[["tv_base","tv"]].mean().round(4).to_dict(),"change",pr(q.d,4),"same edge on the true graph",pr(p.dt,4),"difference",pr(p.d-p.dt,4),"share worse by >0.05",round((x.d>.05).mean(),3),"better by >0.05",round((x.d<-.05).mean(),3))
            print("   by motif",x.groupby(["motif"]+["scm"]).d.mean().groupby("motif").mean().reindex(MO).round(3).to_dict()); 
            for ay,y in x.groupby("at_y"): print("   first error touches Y" if ay else "   elsewhere",len(y),pr(y.groupby(K).d.mean(),4))
if has("inter.csv"):
    print("== product term"); b=pd.read_csv(R+"inter.csv"); print("with product",b.ix.notna().mean().round(3),"R2",b.r2.mean().round(3),b.r2_add.mean().round(3)); u=b.groupby(["method"]+K); print(by(u.tv.mean())); print(by(u.mae.mean())); q=b[b.ix.notna()]; U=q.groupby(["method"]+K).tv.mean(); M0=m.groupby(["method"]+K).tv.mean(); ix=U["SHAP-int"].index; print("SCMs with product",len(ix)); print("only these, tv",{k:(round(U[k].mean(),3),round(M0[k].loc[ix].mean(),3) if k in M0.index.get_level_values(0) else None) for k in U.index.get_level_values(0).unique()})
    for a in("GCM-true","GCM-true boosted","GCM-GES","GCM-PC"): t=U[a]-U["SHAP-int"]; mo_=[x for x in MO]; h=multipletests([wilcoxon(t[mo]).pvalue for mo in mo_],method="holm")[1]; print(a,"minus SHAP",pr(t),[(mo,*pr(t[mo])[:2],f"{y:.2g}") for mo,y in zip(mo_,h)])
    print("boosted minus spline",pr(U["GCM-true boosted"]-U["GCM-true"]))
if has("kci.csv"):
    print("== PC with a kernel test"); b=pd.read_csv(R+"kci.csv"); n5=pd.read_csv(R+"n.csv"); n5=n5[n5.n==500]; b["s"]=n5[n5.method=="SHAP-int"].set_index(K+["seed"]).tv.loc[pd.MultiIndex.from_frame(b[K+["seed"]])].to_numpy(); b["w"]=b.tv<b.s; print(b.groupby(["method","nonlinear"])[["shd","f1","tv","mae","w","empty","sec"]].mean().round(3).to_string()); print(b.groupby("method")[["shd","f1","tv","w"]].mean().round(3).to_string()); print(b.groupby(["method","nonlinear","motif"]).tv.mean().unstack()[MO].round(3).to_string())
    o=n5[n5.method=="GCM-PC"].set_index(K+["seed"]).shd; z=b[b.method=="PC, Fisher z"].set_index(K+["seed"]).shd; print("Fisher run equals n.csv",(z==o.loc[z.index]).all())
    for nl,x in b.groupby("nonlinear"): v=x.groupby(["method"]+K)[["tv","shd"]].mean(); s=x.groupby(K).s.mean(); print("nonlinear" if nl else "linear","kernel minus Fisher TV",pr(v.tv["PC, kernel"]-v.tv["PC, Fisher z"]),"SHD",pr(v.shd["PC, kernel"]-v.shd["PC, Fisher z"]),"kernel minus SHAP",pr(v.tv["PC, kernel"]-s))
print("== removal against reversal of the same edge"); E=S[S.ok.notna()&(S.hata!="Ekleme")]; a=E.groupby(["motif","model","hata"]).tv.mean().unstack(); q=E.pivot_table(index=["motif","model","tekrar","ok"],columns="hata",values="tv").dropna(); d=(q["Ters çevirme"]-q["Silme"]).groupby(["motif","model"]).mean()
print("raw means",S[S.ok.notna()].groupby(["motif","model","hata"]).tv.mean().groupby("hata").mean().round(5).to_dict(),"SHAP",round(S.groupby(["motif","model"]).tv_shap.mean().mean(),5)); print("removals",(E.hata=="Silme").sum(),"pairs",len(q),"paired difference",pr(d)); print("SCMs: equal",(d==0).sum(),(d==0).groupby("motif").sum().to_dict(),"reversal worse",(d>0).sum(),"better",(d<0).sum(),"smallest nonzero",d[d!=0].abs().min().round(5)); assert ((a["Ters çevirme"]==a["Silme"])==(d==0)).all()
print("zero handling",{z:f"{wilcoxon(d,zero_method=z).pvalue:.2g}" for z in("wilcox","pratt")})
print("== Monte Carlo, data set level"); u=pd.read_csv(R+"mc.csv").groupby(["motif","scm","m","kind"])["prop"].mean().unstack("kind"); print(u.groupby("m").agg(["mean",lambda x:x.quantile(.95),"max"]).round(3).to_string())
