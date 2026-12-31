"""Statistics of the twelfth revision: one wrong edge with common random numbers (TV, MAE, regret), model families in the light tunnel, conditional SHAP
with a second estimator, regret of RESIT, intervals for the learned graphs, interactions between dependent parents, FCI and true causes."""
import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from extra5 import *; pd.set_option("display.width",220); R=RES; K=["motif","scm"]
def ci(v): r=np.random.default_rng(0); v=np.asarray(v); return np.quantile(v[r.integers(0,len(v),(5000,len(v)))].mean(1),[.025,.975]).round(3).tolist()
m=pd.read_csv(R+"main.csv"); m=m[m.n==1000]; e=pd.read_csv(R+"edges_crn.csv",keep_default_na=False); s=pd.read_csv(R+"sign.csv"); h=s[s.method=="SHAP-int"].set_index(K+["seed"]); sh=m[m.method=="SHAP-int"].set_index(K+["seed"]).tv
ix=pd.MultiIndex.from_frame(e[K+["seed"]]); e["wins"]=e.tv<sh.loc[ix].to_numpy(); u=e.groupby(["kind"]+K)[["tv","mae","regret","delta","wins"]].mean(); print("== one wrong edge, common random numbers"); print(e.kind.value_counts().to_dict()); print(u.groupby("kind").mean().round(3).to_string())
for k in("None","Added","Removed","Reversed"): print(k,{c:ci(u.loc[k][c]) for c in("tv","mae","regret")})
z=u.regret.groupby(["kind","motif"]).mean().unstack(0); z["SHAP-int"]=h.regret.groupby("motif").mean(); print("regret by motif"); print(z.round(3).to_string()); print("without the collider motif",z.drop("collider").mean().round(3).to_dict()); print("SHAP-int MAE and regret",round(h.mae.mean(),3),round(h.regret.mean(),3))
t=pd.read_csv(R+"tunnel_models.csv"); print("== light tunnel, interventional SHAP by model"); print(t.groupby(["cond","model"])[["tv","false","share_S","r2"]].mean().round(3).to_string())
c=pd.read_csv(R+"cond_check.csv"); print("== conditional SHAP, two estimators, first seed"); print(c.pivot_table(index="method",columns="motif",values="tv").assign(all=c.groupby("method").tv.mean()).round(3).to_string())
r=pd.read_csv(R+"resit_regret.csv"); s["nonlinear"]=s.scm%2; print("== RESIT, linear (0) and nonlinear (1)"); print(r.groupby("nonlinear")[["tv","mae","regret","sign_wrong"]].mean().round(3).to_string()); print("SHAP-int",s[s.method=="SHAP-int"].groupby("nonlinear")[["mae","regret","sign_wrong"]].mean().round(3).to_dict("index"))
v=m.groupby(["method"]+K).tv.mean(); print("== learned graphs, 95% intervals over SCMs"); [print(a,round(v[a].mean(),3),ci(v[a]),"minus SHAP",round((v[a]-v["SHAP-int"]).mean(),3),ci(v[a]-v["SHAP-int"])) for a in("GCM-PC","GCM-GES","GCM-LiNGAM","GCM-NOTEARS","SHAP-int")]
print("== mixed graphs with an effect of Y",sum(len(nx.descendants(SCM("mixed",i,i%2==1).g,"Y"))>0 for i in range(50)))
for f,cl in(("inter",IntSCM),("inter2",IntSCM2)):
    d=pd.read_csv(R+f+".csv"); D={}
    for mo,i in d[K].drop_duplicates().itertuples(index=False):
        q=cl(mo,i,i%2==1); A=lambda x:nx.ancestors(q.g,x)|{x}; D[(mo,i)]=bool(q.ix) and bool(A(q.ix[0])&A(q.ix[1]))
    d=d[[D[k] for k in zip(d.motif,d.scm)]]; print("==",f,"dependent parents,",sum(D.values()),"SCMs",d.groupby("method").tv.mean().round(3).to_dict())
f=pd.read_csv(R+"fci.csv",keep_default_na=False); print("== FCI, share of true causes with a certain edge into Y",f[f.cause].groupby("cond").fci.apply(lambda x:(x=="-->").mean()).round(4).to_dict())
