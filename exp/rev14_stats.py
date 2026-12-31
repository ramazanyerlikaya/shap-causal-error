"""Statistics of the fourteenth revision: added edges into Y with and without a hidden common cause, sample size without the collider motif,
RESIT on the 25 nonlinear SCMs per motif, dependent parents in the interaction test."""
import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from extra2 import *; from scipy.stats import wilcoxon; from statsmodels.stats.multitest import multipletests; R=RES; K=["motif","scm"]
def rd(f):
    p=R+f; return pd.read_csv(p if os.path.exists(p) else p+".gz")
d=rd("edges_crn.csv"); d["edge"]=d.edge.fillna(""); a=d[(d.kind=="Added")&d.edge.str.replace(" ","").str.endswith(">Y")]; b=d[d.kind.isna()]
print("== edges added into Y, common random numbers: all motifs",round(a.tv.mean(),3),len(a)); print(pd.DataFrame(dict(true_graph=b.groupby("motif").tv.mean(),added_into_Y=a.groupby("motif").tv.mean())).round(3).to_string()); print(a[a.motif=="latent"].groupby("edge").tv.agg(["size","mean"]).round(3).to_string())
x=a[(a.motif=="latent")&(a.edge.str.startswith("X2"))].groupby("scm").tv.mean()-b[b.motif=="latent"].groupby("scm").tv.mean(); r=np.random.default_rng(0); v=x.to_numpy(); print("latent, X2 into Y: difference",round(v.mean(),3),np.quantile(v[r.integers(0,len(v),(5000,len(v)))].mean(1),[.025,.975]).round(3))
m=pd.concat([rd("main.csv"),rd("n.csv")]); m=m[m.method.isin(["SHAP-int","GCM-GES"])]; q=m.groupby(["n","method","motif","scm"]).tv.mean().groupby(["n","method","motif"]).mean().unstack(); q["all"]=q.mean(axis=1); q["without_collider"]=q.drop(columns=["all","collider"]).mean(axis=1); print("== sample size"); print(q.round(3).to_string())
m=rd("main.csv"); m=m[(m.n==1000)&(m.method=="SHAP-int")&(m.scm%2==1)].groupby(K).tv.mean(); s=rd("resit.csv"); s=s[(s.alpha==.01)&(s.nonlinear==1)].groupby(K).tv.mean(); e=(s-m).rename("d").reset_index(); P=[wilcoxon(g.d).pvalue for _,g in e.groupby("motif")]; o=e.groupby("motif").d.agg(["size","mean"]); o["holm"]=multipletests(P,method="holm")[1]; print("== RESIT minus interventional SHAP, nonlinear SCMs"); print(o.to_string())
