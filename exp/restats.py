"""Re-analysis of the main results: leave-one-motif-out, wins by algorithm and SHD, NOTEARS zero vectors,
SCM-level intervals, regression with controls and out-of-sample R2."""
import pandas as pd, numpy as np, statsmodels.api as sm, os, sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import wilcoxon
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LinearRegression
R=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"res")+"/"; m=pd.read_csv(R+"main.csv"); e=m[m.n==1000]; K=["motif","scm","seed"]
U=e.groupby(["motif","scm","method"]).tv.mean().unstack(); P=U.groupby("motif").mean()
def ci(x):
    r=np.random.default_rng(0); x=np.asarray(x,float); return np.quantile(x[r.integers(0,len(x),(5000,len(x)))].mean(1),[.025,.975])
print("== leave one motif out"); 
for x in [None]+list(P.index):
    p=P if x is None else P.drop(x); u=U if x is None else U.drop(x); print(x,p[["SHAP-int","SHAP-cond","GCM-GES","GCM-PC","GCM-LiNGAM"]].mean().round(3).to_dict(),"p GES-SHAP",f"{wilcoxon(u['GCM-GES'],u['SHAP-int']).pvalue:.2g}")
sh=m[m.method=="SHAP-int"][K+["n","tv"]].rename(columns={"tv":"s"}); d=m[m.shd.notna()&(m.method!="GCM-true")].merge(sh,on=K+["n"]); d["w"]=d.tv<d.s
print("== wins by algorithm"); print(d.assign(b=d.shd.clip(upper=5)).pivot_table(index="method",columns="b",values="w").round(2)); 
print("without NOTEARS"); q=d[d.method!="GCM-NOTEARS"]; print(q.assign(b=q.shd.clip(upper=5)).groupby("b").w.agg(["mean","size"]).round(3).T)
print("== zero vectors"); z=e[e.method.str.startswith("GCM-")].assign(z=lambda x:x["empty"].astype(bool)); print(z.groupby("method").z.mean().round(3).to_dict(), z[~z.z].groupby("method").tv.mean().round(3).to_dict())
g=e[e.method=="GCM-NOTEARS"]; g=g.merge(sh[sh.n==1000],on=K); q=g[~g["empty"].astype(bool)]; print("NOTEARS nonzero data sets",len(q),"TV=1 but not empty",int((e[e.method=="GCM-NOTEARS"].tv>=.9999999).sum()-e[e.method=="GCM-NOTEARS"]["empty"].sum())); print("NOTEARS nonzero: tv",q.tv.mean().round(3),"SHAP same data",q.s.mean().round(3),"wins",(q.tv<q.s).mean().round(3))
print("== regression")
x=e.merge(pd.read_csv(R+"errtypes.csv"),on=K+["method"]).copy(); from core import SCM
true={(a,b):SCM(a,b,b%2==1).obs_graph() for a,b in x[["motif","scm"]].drop_duplicates().itertuples(index=False)}
x["edges"]=[true[a,b].number_of_edges() for a,b in zip(x.motif,x.scm)]; x["parents"]=[true[a,b].in_degree("Y") for a,b in zip(x.motif,x.scm)]
T=["missing","extra","reversed","undirected"]; C=pd.get_dummies(x[["method","motif","noise"]],drop_first=True).astype(float).join(x[["nonlinear","edges","parents"]].astype(float)); g=pd.factorize(x.motif+x.scm.astype(str))[0]; y=x["prop"]
S={"SHD":x[["shd2"]],"types":x[T],"controls":C,"controls+SHD":C.join(x[["shd2"]]),"controls+types":C.join(x[T]),"controls+types+at_y":C.join(x[T+["at_y"]])}
for n,X in S.items():
    X=X.astype(float); r=sm.OLS(y,sm.add_constant(X)).fit(cov_type="cluster",cov_kwds={"groups":g}); o=np.zeros(len(y))
    for a,b in GroupKFold(10).split(X,y,g): o[b]=LinearRegression().fit(X.iloc[a],y.iloc[a]).predict(X.iloc[b])
    print(n,"R2",round(r.rsquared,3),"out-of-sample",round(1-((y-o)**2).sum()/((y-y.mean())**2).sum(),3)); 
    if "types" in n: print("   ",{k:(round(r.params[k],3),*r.conf_int().loc[k].round(3)) for k in T+["at_y"] if k in r.params})
