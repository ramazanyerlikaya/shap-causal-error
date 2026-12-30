"""Statistics of the eleventh revision: data sets without any effect, types of discovery error by algorithm, graphs of the light tunnel, baseline of the
collider experiment, interactions by motif and distance to direct effects, FCI, refutation tests of the GCM, reference effects of the light tunnel."""
import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import json; from extra5 import *; pd.set_option("display.width",220); R=RES; K=["motif","scm"]
m=pd.read_csv(R+"main.csv"); m=m[(m.n==1000)&m.method.str.startswith("GCM-")&(m.method!="GCM-true")].copy()
u=[np.abs(.2-np.array(json.loads(t))/sum(json.loads(t))).sum()/2 for t in m.truth]; m["tv_even_split"]=np.where(m["empty"].astype(bool),u,m.tv); print("== share of data sets without any effect; TV with TV=1 and with an even split for these data sets"); print(m.assign(empty=m["empty"].astype(float)).groupby("method")[["empty","tv","tv_even_split"]].mean().round(3).to_string())
e=pd.read_csv(R+"errtypes.csv"); c=["missing","extra","reversed","undirected"]; s=e.groupby("method")[c].sum(); print("== types of discovery error (%)"); print((100*s.div(s.sum(1),axis=0)).round(1).to_string()); a=e[e.method!="GCM-NOTEARS"][c].sum(); print("without NOTEARS",(100*a/a.sum()).round(1).to_dict())
q=pd.read_csv(R+"chamber.csv"); q=q[q.method.str.startswith("GCM-")&(q.method!="GCM-true")]; print("== learned graphs, light tunnel"); print(q.groupby(["cond","method"])[["shd","f1","empty","tv"]].mean().round(2).to_string())
o=pd.read_csv(R+"coll.csv"); print("== collider experiment, interventional SHAP"); print(o[o.method=="SHAP-int"].groupby("cond")[["tv","false","r2"]].mean().round(3).to_string())
n=pd.read_csv(R+"n.csv"); n=n[(n.n==500)&(n.method=="SHAP-int")]; print("== SHAP at n=500, linear and nonlinear",n.groupby("nonlinear").tv.mean().round(3).to_dict())
def direct(s,P,sq):
    """average direct effect: the partner in an interaction is averaged over its marginal distribution (mean 0, mean square 1)"""
    r=[]
    for j in s.F:
        g=np.quantile(P[j],(np.arange(15)+.5)/15); h=s.w[(j,"Y")]*FUN[s.f[(j,"Y")]](g) if (j,"Y") in s.w else 0*g
        if sq and s.ix and j==s.ix[0]: h=h+s.wi*g
        h=h/s.st["Y"][1]; r.append(np.abs(h-h.mean()).mean())
    return np.array(r)
for f,cl,sq in(("inter",IntSCM,0),("inter2",IntSCM2,1)):
    d=pd.read_csv(R+f+".csv"); print("==",f); print(d.pivot_table(index="method",columns="motif",values="tv").round(3).to_string()); D={}
    for mo,i in d[K].drop_duplicates().itertuples(index=False): s=cl(mo,i,i%2==1); D[(mo,i)]=direct(s,s.sample(20000,1),sq)
    z=d[d.method=="SHAP-int"].copy(); z["d"]=[metrics(np.array(json.loads(a)),D[(mo,i)])["tv"] for a,mo,i in zip(z.attr,z.motif,z.scm)]; print("SHAP-int, distance to the average direct effects",z.groupby("motif").d.mean().round(3).to_dict())
d=pd.read_csv(R+"fci.csv",keep_default_na=False); print("== edge between a feature and Y")
for a in("fci","PC","GES"): print(a); print(pd.crosstab([d.cond,d.feature,d.cause],d[a],normalize="index").round(2).to_string())
d=pd.read_csv(R+"refgcm.csv"); z=d.assign(err=(d.est-d.true).abs(),rcc=(d.rcc-d.est).abs(),subset=(d.subset-d.est).abs(),repeat=(d["repeat"]-d.est).abs()); print("== refutation tests of the GCM"); print(z.groupby("motif")[["true","err","placebo","rcc","subset","repeat"]].mean().round(3).to_string())
a=pd.read_csv(R+"truthcheck.csv"); print("== light tunnel: reference from splines and from 15 bins, largest and mean difference",round((a.spline-a.bins).abs().max(),4),round((a.spline-a.bins).abs().mean(),4)); print(pd.read_csv(R+"tunnel_linear.csv").round(3).to_string())
