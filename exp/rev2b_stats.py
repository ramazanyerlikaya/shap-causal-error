"""Statistics of the second set of additional experiments."""
import warnings; warnings.filterwarnings("ignore")
from rev2_stats import ci,pr,R,MO
import pandas as pd, numpy as np, json
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
print("\n######## second part")
a=pd.read_csv(R+"hide.csv"); C=["mae","tv","e_X1","e_X2","e_X3","e_N","regret","regret_avail","r2"]; u=a.groupby(["cond","method","scm"])[C].mean().reset_index(); print(u.groupby(["cond","method"])[C].mean().round(3).to_string())
ab=a.assign(**{k:a[k].abs() for k in("e_X1","e_X2","e_X3","e_N")}).groupby(["cond","method"])[["e_X1","e_X2","e_X3","e_N"]].mean().round(3); print("abs",ab.to_string())
for me in u.method.unique():
    for c in("mae","tv","regret"): x=u[u.method==me].pivot(index="scm",columns="cond",values=c); print(me,c,"obs",ci(x.observed),"hid",ci(x.hidden),"hidden-observed",pr(x.hidden-x.observed))
av=(a.regret-a.regret_avail).groupby([a.cond,a.method]).mean().unstack(0).round(3); print("loss of options",av.to_string())
print("== D+L"); c=pd.read_csv(R+"coll.csv"); assert not c.duplicated(["cond","scm","seed","method"]).any(); v=c.groupby(["cond","scm","method"])[["tv","r2","false"]].mean().reset_index(); O=["control","common effect of causes","effect of target","D and L","combined"]
print(v.pivot_table(index="cond",columns="method",values="tv").loc[O].round(3).to_string()); print(v[v.method=="SHAP-int"].groupby("cond").r2.mean().round(3).to_dict()); res=[]
for me in("SHAP-int","SHAP-cond","GCM-PC","GCM-GES","GCM-true"):
    x=v[v.method==me].pivot(index="scm",columns="cond",values="tv")
    for o in O[1:]: d=x[o]-x.control; res.append((me,o,round(d.mean(),3),ci(d),wilcoxon(d).pvalue))
    i=x["D and L"]-x["effect of target"]-x["common effect of causes"]+x.control; print(me,"interaction",pr(i)); print(me,"K+L minus D+L",pr(x.combined-x["D and L"]))
s=[r for r in res if r[0].startswith("SHAP")]; h=multipletests([r[4] for r in s],method="holm")[1]
for r,q in zip(s,h): print(r[:4],f"Holm8 {q:.1g}")
for r in res[8:]: print(r[:4],f"raw {r[4]:.1g}")
for o in O: print(o,"int share",np.mean([json.loads(z) for z in c[(c.cond==o)&(c.method=="SHAP-int")].share],0).round(3))
print("== orientation"); o=pd.read_csv(R+"orient.csv"); e=o[o.what=="edge"]; z=e.groupby(["motif","scm"])[["true","rev","avg","rem"]].mean(); print(len(e),len(z),z.mean().round(3).to_dict(),{k:ci(z[k]) for k in z},"rev-avg",pr(z.rev-z.avg),"avg better in",(z.avg<z.rev).mean()); 
sh=pd.read_csv(R+"main.csv"); sh=sh[(sh.n==1000)&(sh.method=="SHAP-int")].groupby(["motif","scm"]).tv.mean(); print("avg minus SHAP",pr(z.avg-sh.loc[z.index]))
for k in("PC","GES"):
    q=o[o.what==k]; print(k,"SHD to DAG",q.shd_dag.mean().round(2),"SHD to CPDAG",q.shd_cpdag.mean().round(2),"equal to CPDAG",(q.shd_cpdag==0).mean().round(3),"equal DAG",(q.shd_dag==0).mean().round(3),"several DAGs",(q.nmem>1).mean().round(3),"mean range",q[q.nmem>1].width.mean().round(3),"max range",q[q.nmem>1].maxwidth.mean().round(3),"top changes",(q[q.nmem>1].tops>1).mean().round(3),"capped",(q.nmem==12).mean().round(3)); print(q.groupby("motif")[["shd_dag","shd_cpdag"]].mean().round(2).T.to_string())
print("== direct effect on common grid"); d=pd.read_csv(R+"dcheck.csv"); T=np.array([json.loads(x) for x in d["T"]]); D=np.array([json.loads(x) for x in d.D]); q=(d.motif=="direct").values|(d.motif=="latent").values|(d.motif=="collider").values; print("max |T-D| direct/latent/collider",np.abs(T-D)[q].max())
Dm={(a,b):x for a,b,x in zip(d.motif,d.scm,D)}; m=pd.read_csv(R+"main.csv"); m=m[m.n==1000].copy()
def tv(a,t): a=np.array(json.loads(a)); return 1. if a.sum()<1e-9 else .5*np.abs(a/a.sum()-t/t.sum()).sum()
m["dd"]=[tv(a,Dm[(x,y)]) for a,x,y in zip(m.attr,m.motif,m.scm)]; m["diff"]=m.tv-m.dd; print(m.pivot_table(index="method",columns="motif",values="dd")[MO].round(3).to_string()); w=m.groupby(["method","motif","scm"])["diff"].mean(); out=[]
for me in("SHAP-int","SHAP-cond","CausalSV","GCM-true"):
    for mo in MO: x=w[me][mo]; out.append((me,mo,x.mean(),*ci(x),(x>0).mean(),wilcoxon(x).pvalue)); print(me,mo,round(x.mean(),3),ci(x),"share>0",round((x>5e-5).mean(),2),"ties",int((abs(x)<=5e-5).sum()),f"{wilcoxon(x).pvalue:.1g}")
pd.DataFrame(out,columns=["method","motif","d","lo","hi","share","p"]).to_csv(R+"direct_total.csv",index=False)
