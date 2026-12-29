"""Statistics of the third revision."""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np, json, os, sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
R=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"res")+"/"; MO=["direct","confounding","latent","mediation","collider","mixed"]
def ci(x,d=3):
    r=np.random.default_rng(0); x=np.asarray(x,float); return [round(float(v),d) for v in np.quantile(x[r.integers(0,len(x),(5000,len(x)))].mean(1),[.025,.975])]
def pr(x,d=3): x=np.asarray(x,float); return round(float(x.mean()),d),ci(x,d),f"p={wilcoxon(x).pvalue:.2g}" if np.any(x!=0) else "zero"
K=["motif","scm"]
print("== decision score"); a=pd.read_csv(R+"decide3.csv"); s=pd.read_csv(R+"sign.csv").merge(a,on=K+["seed","method"]); print("reproduces stored regret, max abs diff",(s.regret-s.centred).abs().max())
u=a.groupby(["method"]+K)[["centred","common","changed"]].mean().reset_index(); print(u.groupby("method")[["centred","common","changed"]].mean().round(4).to_string()); print("changed share of data sets",a.groupby("method").changed.mean().round(3).to_dict())
for me in u.method.unique(): x=u[u.method==me]; print(me,"common-centred",pr(x.common-x.centred,4))
print(u.pivot_table(index="method",columns="motif",values="centred")[MO].round(3).to_string()); print(u.pivot_table(index="method",columns="motif",values="common")[MO].round(3).to_string()); print(a.pivot_table(index="method",columns="motif",values="changed")[MO].round(3).to_string())
sh=pd.read_csv(R+"sign.csv"); sh=sh[sh.method=="SHAP-int"].groupby(K).regret.mean(); w=u.pivot(index=K,columns="method",values="common"); print("SHAP minus GES, common score",pr(sh.loc[w.index]-w["GCM-GES"]))
print("== hiding, action sets"); h=pd.read_csv(R+"hide3.csv"); v=h.groupby(["cond","method","scm"])[["regret_all","regret_avail","regret_common","regret_common_c","picks_C"]].mean().reset_index(); print(v.groupby(["cond","method"]).mean(numeric_only=True).drop(columns="scm").round(3).to_string())
o=pd.read_csv(R+"hide.csv").merge(h,on=["cond","scm","seed","method"]); print("reproduces hide.csv",(o.regret-o.regret_all).abs().max())
for me in v.method.unique():
    for c in("regret_all","regret_avail","regret_common","regret_common_c"):
        x=v[v.method==me].pivot(index="scm",columns="cond",values=c)
        if x.notna().all().all(): print(me,c,"hidden-observed",pr(x.hidden-x.observed))
print("== same eight actions: Holm over 5"); Z=h.groupby(["cond","method","scm"]).regret_common.mean().unstack(0); pv={me:wilcoxon(z.hidden-z.observed).pvalue for me,z in Z.groupby("method")}; print({k:f"{q:.3g}" for k,q in zip(pv,multipletests(list(pv.values()),method="holm")[1])})
print("== hiding: Holm over 15, difference of changes"); b=pd.read_csv(R+"hide.csv").groupby(["cond","method","scm"])[["mae","tv","regret"]].mean().reset_index(); P=[]
for me in b.method.unique():
    for c in("mae","tv","regret"): x=b[b.method==me].pivot(index="scm",columns="cond",values=c); P.append((me,c,(x.hidden-x.observed).mean(),wilcoxon(x.hidden-x.observed).pvalue))
for p,q in zip(P,multipletests([p[3] for p in P],method="holm")[1]): print(p[0],p[1],round(p[2],3),f"raw {p[3]:.2g} Holm {q:.2g}")
t=b.pivot(index="scm",columns=["cond","method"],values="tv"); print("dTV int - dTV cond",pr((t["hidden","SHAP-int"]-t["observed","SHAP-int"])-(t["hidden","SHAP-cond"]-t["observed","SHAP-cond"]))); print("hidden int-cond",pr(t["hidden","SHAP-int"]-t["hidden","SHAP-cond"])); print("share of SCMs with larger TV",(t["hidden","SHAP-int"]>t["observed","SHAP-int"]).mean()); g=b.pivot(index="scm",columns=["cond","method"],values="regret"); print("hidden regret GCM-true minus int",pr(g["hidden","GCM-true"]-g["hidden","SHAP-int"]))
print("== removed edges"); S=pd.read_csv(R+"edge_errors.csv"); S=S[S.ok.notna()].copy(); S["kind"]=S.hata.map({"Ekleme":"Added","Silme":"Removed","Ters çevirme":"Reversed"}); S["d"]=S.tv-S.tv_shap; S["w"]=S.tv<S.tv_shap; D=S.groupby(["kind","motif","model"])[["d","w"]].mean().reset_index()
for k,x in D.groupby("kind"): print(k,round(x.d.mean(),4),ci(x.d,4),"quartiles",x.d.quantile([.25,.5,.75]).round(3).tolist(),"wins SCM mean",round(x.w.mean(),3),"wins over graphs",round(S[S.kind==k].w.mean(),3),"worse in",round((x.d>0).mean(),3))
def ciS(x,g,B=5000):                      # bootstrap that keeps 50 SCMs per motif
    r=np.random.default_rng(0); m=np.mean([v[r.integers(0,len(v),(B,len(v)))].mean(1) for v in (x[g==q].to_numpy() for q in MO)],0); return np.quantile(m,[.025,.975]).round(4).tolist()
for k,x in D.groupby("kind"): print(k,"stratified by motif",ciS(x.d,x.motif))
for mo in MO: print(mo,{k:(round(D[(D.kind==k)&(D.motif==mo)].d.mean(),3),*ci(D[(D.kind==k)&(D.motif==mo)].d)) for k in("Added","Removed","Reversed")})
print("== valid vectors"); m=pd.read_csv(R+"main.csv"); m=m[(m.n==1000)&m.method.str.startswith("GCM-")]; m["z"]=m["empty"].astype(bool); f=pd.read_csv(R+"main.csv"); f=f[(f.n==1000)&(f.method=="SHAP-int")][K+["seed","tv"]].rename(columns={"tv":"s"}); m=m.merge(f,on=K+["seed"])
for me,x in m.groupby("method"): y=x[~x.z]; print(me,"valid",round(100-100*x.z.mean(),1),"TV valid",round(y.tv.mean(),3),"SHAP same",round(y.s.mean(),3))
q=m[m.method.isin(["GCM-PC","GCM-GES","GCM-LiNGAM"])]; ok=q.groupby(K+["seed"]).z.max(); ok=ok[~ok].reset_index()[K+["seed"]]; print("SCMs left",len(ok.drop_duplicates(K)),"data sets by motif",ok.groupby("motif").size().to_dict()); print("all three valid",len(ok),q.merge(ok,on=K+["seed"]).groupby("method").tv.mean().round(3).to_dict(),f.merge(ok,on=K+["seed"]).s.mean().round(3))
print("== extensions"); e=pd.read_csv(R+"ext.csv"); print(e.groupby(["n","alpha","sigma","method","status"]).size().unstack(fill_value=0).to_string()); print("undirected max",e.groupby("method").undirected.max().to_dict(),"complete search",e.complete.all(),"capped",e[(e.n==1000)&(e.alpha==.05)&(e.sigma==1)].groupby("method").candidates.apply(lambda x:(x>12).sum()).to_dict())
c=e[e.status=="cycle"]; print("cyclic outputs",len(c),"edges removed",(c.edges-c.edges_kept).value_counts().to_dict()); assert (e[e.status!="cycle"].edges==e[e.status!="cycle"].edges_kept).all()
print("== Markov-equivalent pairs"); from core import SCM
o=pd.read_csv(R+"orient.csv"); o=o[o.what=="edge"]; G={(x,y):SCM(x,y,y%2==1).obs_graph() for x,y in o[K].drop_duplicates().itertuples(index=False)}
def cov(x,y,ed): a,b=ed.split("->"); g=G[x,y]; return set(g.predecessors(b))-{a}==set(g.predecessors(a))
o["cov"]=[cov(x,y,d) for x,y,d in zip(o.motif,o.scm,o.edge)]; print(o.groupby("cov").size().to_dict(),o[o["cov"]].groupby("motif").size().to_dict()); z=o[o["cov"]].groupby(K)[["true","rev","avg"]].mean(); print("covered",len(z),z.mean().round(3).to_dict(),pr(z.rev-z.avg)); z=o[~o["cov"]].groupby(K)[["true","rev","avg"]].mean(); print("not covered",len(z),z.mean().round(3).to_dict())
z=o[o["cov"]&o.edge.str.contains("Y")].groupby(K)[["true","rev","avg"]].mean(); print("covered at Y",len(z),z.mean().round(3).to_dict())
print("== T vs D"); d=pd.read_csv(R+"dcheck.csv")
for mo in("direct","latent","collider"): q=d[d.motif==mo]; print(mo,"max",max(np.abs(np.array(json.loads(a))-np.array(json.loads(b))).max() for a,b in zip(q["T"],q.D)).round(4))
print("== SHAP versus direct effect, absolute scale"); M=pd.read_csv(R+"main.csv").query("n==1000 and method=='SHAP-int'"); Dm={(a,b):np.array(json.loads(x)) for a,b,x in zip(d.motif,d.scm,d.D)}
M["ma"]=[np.abs(np.array(json.loads(a))-Dm[x,y]).mean() for a,x,y in zip(M.attr,M.motif,M.scm)]; M["mt"]=[np.abs(np.array(json.loads(a))-np.array(json.loads(t))).mean() for a,t in zip(M.attr,M.truth)]; print(M.groupby("motif")[["ma","mt"]].mean().round(3).to_string())
print("== protein data"); c=pd.read_csv(R+"sachs.csv"); g=c[c.kind=="graph"]; print(g[["seed","method","shd","edges","undirected","status","candidates","used","edges_kept"]].to_string()); print(g.groupby("method")[["shd","f1"]].agg(["mean","std"]).round(4).to_string())
x=c[c.kind=="attr"]; y=x.groupby(["method","seed"])[["false","top1"]].mean().groupby("method").agg(["mean","std"]).round(4); y["zero"]=x.groupby("method")["empty"].sum(); print(y.to_string()); print("R2",x.drop_duplicates(["seed","target"]).r2.mean().round(5)); ch=x.groupby("target").chance.first(); print("chance",ch.mean()); print({me:f"{wilcoxon(q.groupby('target').false.mean()-ch).pvalue:.2f}" for me,q in x.groupby("method")})
bad=x[x["empty"]>0][["seed","target"]].drop_duplicates(); q=x.merge(bad,on=["seed","target"],how="left",indicator=True); q=q[q._merge=="left_only"]; print("fits valid for all",len(q)//x.method.nunique(),q.groupby("method").false.mean().round(3).to_dict(),"chance",q.drop_duplicates(["seed","target"]).chance.mean().round(3))
v=x[x["empty"]==0]; print("valid pairs, share and even split on the same pairs"); print(v.groupby(["method","seed"])[["false","chance"]].mean().groupby("method").mean().join(v.groupby("method").size().rename("pairs")).round(4).to_string())
w=x.pivot(index=["seed","target"],columns="method",values="attr"); print("top feature equal, 100 vs 200 test cells",np.mean([max(json.loads(a),key=json.loads(a).get)==max(json.loads(b),key=json.loads(b).get) for a,b in zip(w["SHAP-int"],w["SHAP-int-100"])]))
