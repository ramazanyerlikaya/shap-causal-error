"""Descriptive figures added in the sixth revision: parts of the TV distance, ratio of the two references, errors in the direct motif, wins and losses of GES."""
import pandas as pd, numpy as np, json, os
R=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"res")+"/"; K=["motif","scm"]
m=pd.read_csv(R+"main.csv"); m=m[m.n==1000]
def parts(a,t):
    p=np.array(json.loads(a)); q=np.array(json.loads(t)); p=p/p.sum(); q=q/q.sum(); return p[q==0].sum(), np.maximum(p-q,0)[q>0].sum()
print("== TV = share on features without effect + excess share on features with effect")
for me in("SHAP-int","SHAP-cond"):
    s=m[m.method==me].copy(); s[["none","excess"]]=[parts(a,t) for a,t in zip(s.attr,s.truth)]; assert (s.none+s.excess-s.tv).abs().max()<1e-4
    print(me); print(s.groupby("motif")[["tv","none","excess"]].mean().round(4).to_string())
print("== TV to total / TV to direct, interventional SHAP")
u=m[m.method=="SHAP-int"].groupby(K)[["tv","d_tv"]].mean(); r=np.random.default_rng(0)
for mo in("confounding","mediation"):
    x=u.loc[mo].to_numpy(); b=x[r.integers(0,len(x),(5000,len(x)))].mean(1); q=b[:,0]/b[:,1]; print(mo,"ratio",round(x[:,0].mean()/x[:,1].mean(),3),np.quantile(q,[.025,.975]).round(3),"closer to direct",(x[:,1]<x[:,0]-1e-9).sum(),"ties",(abs(x[:,1]-x[:,0])<=1e-9).sum(),"more than twice",(x[:,0]>2*x[:,1]).sum())
print("== direct motif, one wrong edge"); S=pd.read_csv(R+"edge_errors.csv"); S=S[S.ok.notna()&(S.motif=="direct")]; S["win"]=S.tv<S.tv_shap
print(S.groupby("hata").agg(graphs=("tv","size"),true=("tv_dogru","mean"),changed=("tv","mean"),shap=("tv_shap","mean"),wins=("win","sum")).round(4).to_string()); g=S.groupby(["hata","model"])[["tv_dogru","tv","tv_shap"]].mean(); print("SCM means",g.groupby("hata").mean().round(4).to_string()); a=g.loc["Ekleme"]; print("added better than SHAP in SCMs",(a.tv<a.tv_shap).sum())
print("== GES against interventional SHAP"); w=m[m.method.isin(["GCM-GES","SHAP-int"])].pivot(index=K+["seed"],columns="method",values="tv"); d=w["SHAP-int"]-w["GCM-GES"]; print("wins",(d>0).sum(),"mean advantage",round(d[d>0].mean(),4),"losses",(d<0).sum(),"mean disadvantage",round(-d[d<0].mean(),4),"ties",(d==0).sum())
c=pd.read_csv(R+"wilcoxon.csv"); print(c[(c.a+c.b).str.contains("cond")&(c.a+c.b).str.contains("int")].to_string())
n=pd.read_csv(R+"check_notears.csv"); print("gCastle",len(n),"unique",len(n.drop_duplicates(["motif","scm","sample_seed"])),"sum",n.shd_between.sum(),"identical",n.same.sum(),"max",n.shd_between.max())
