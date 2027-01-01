"""Statistics of the fifteenth revision: regret of PC and GES against interventional SHAP, change of the Shapley values after one wrong edge,
share of the two sensors in the light tunnel, rounding of the regret with a hidden color."""
import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd; R=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"res",""); K=["motif","scm"]
def rd(f,**k): p=R+f; return pd.read_csv(p if os.path.exists(p) else p+".gz",**k)
def ci(v): r=np.random.default_rng(0); v=np.asarray(v); return np.quantile(v[r.integers(0,len(v),(5000,len(v)))].mean(1),[.025,.975]).round(3).tolist()
g=rd("sign.csv"); t=g.groupby(K+["method"]).regret.mean().unstack(); print("== regret minus regret of interventional SHAP")
for m in("GCM-PC","GCM-GES"):
    d=t[m]-t["SHAP-int"]; print(m,"all motifs",round(d.mean(),4),ci(d),"by motif",d.groupby("motif").mean().round(3).to_dict()); d=d.drop("collider"); print("   without the collider motif",round(d.mean(),4),ci(d))
print("== correct sign, mean over data sets",round(g[g.method=="SHAP-int"].sign_ok.mean(),4))
e=rd("err.csv",keep_default_na=False); print("== absolute change of the TV distance after one wrong edge")
for m,q in e.groupby("method"):
    u=q.merge(q[q.kind=="None"],on=K+["seed"]); u["d"]=(u.tv_x-u.tv_y).abs(); u=u[u.kind_x!="None"]
    if u.d.max()>0: print(m,u.groupby("kind_x").d.agg(["size","mean","max",lambda x:(x>.05).sum()]).round(4).to_string(header=False))
a=rd("chamber.csv"); a=a[a.kind.isna()]; print("== light tunnel: TV, share of features without effect, regret"); print(a.groupby(["cond","method"])[["tv","false","regret"]].mean().round(4).to_string())
