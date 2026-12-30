"""Statistics of the light-tunnel experiment (Causal Chambers)."""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np, os, json
R=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"res")+"/"
pd.set_option("display.width",220)
print("== zero effects: interventions on the electronics of one sensor"); c=pd.read_csv(R+"chamber_checks.csv"); print(c[c.own][["changed","exp","shift","sd_ratio"]].round(3).to_string()); o=c[~c.own]; print("other sensors",len(o),"max |shift|",o["shift"].abs().max().round(3),"mean",o["shift"].abs().mean().round(3),"|z|>1.96 share",((o["shift"]/o.se).abs()>1.96).mean().round(3),"|z| max",(o["shift"]/o.se).abs().max().round(2))
print("== color interventions against effects from the randomized rows"); t=pd.read_csv(R+"chamber_colors.csv"); t["per_sd"]=t["shift"]/t.dx; print(t.round(3).to_string()); print("same order of colors",sum((g.set_index("color")["shift"].rank()==g.set_index("color").effect.rank()).all() for _,g in t.groupby("y")),"of 6; strongest same",sum(g.loc[g["shift"].idxmax(),"color"]==g.loc[g.effect.idxmax(),"color"] for _,g in t.groupby("y")))
print("== reverse prediction"); print(pd.read_csv(R+"chamber_reverse.csv").round(3).to_string())
b=pd.read_csv(R+"chamber.csv"); e=b[b.method=="error"]; b=b[b.method!="error"]; K=["target","sensor"]
print("true shares",{k:np.round(np.mean([np.array(json.loads(a))/sum(json.loads(a)) for a in g.truth],0),3).tolist() for k,g in b[b.method=="SHAP-int"].groupby("cond")}); print("attribution shares, SHAP-int",{k:np.round(np.mean([np.array(json.loads(a))/sum(json.loads(a)) for a in g.attr],0),3).tolist() for k,g in b[b.method=="SHAP-int"].groupby("cond")}); print("hidden",b[(b.cond=="hidden")&(b.method=="SHAP-int")].hidden.value_counts().to_dict(),"R2",b[b.method=="SHAP-int"].groupby("cond").r2.agg(["mean","min"]).round(3).to_dict())
u=b.groupby(["cond","method"]+K)[["tv","tv4","false","mae","regret","top1","shd","f1","empty"]].mean(); s=b.groupby(["cond","method","seed"])[["tv","tv4","false"]].mean().groupby(["cond","method"]).std().round(4)
for k in("causes","sensors","hidden"): print(k); print(u.loc[k].groupby("method").mean().join(u.loc[k].groupby("method").tv.agg(["min","max"])).round(3).to_string()); print("seed sd",s.loc[k].tv.max(),s.loc[k].tv4.max())
w=b.pivot_table(index=["cond"]+K+["seed"],columns="method",values="tv"); w4=b.pivot_table(index=["cond"]+K+["seed"],columns="method",values="tv4")
for k in("causes","sensors","hidden"): x=w.loc[k]; print(k,"data sets with smaller TV than SHAP-int",{me:int((x[me]<x["SHAP-int"]).sum()) for me in x if me!="SHAP-int"},"of",len(x))
for me in("SHAP-int","SHAP-cond","GCM-true","Causal Shapley","do-Shapley"): d=w4.loc["hidden"][me]-w4.loc["sensors"][me]; print("hiding,",me,"shared four",round(w4.loc["sensors"][me].mean(),3),"->",round(w4.loc["hidden"][me].mean(),3),"higher in",int((d>0).sum()),"of",len(d))
y=b[b.cond=="sensors"].groupby(["method","target"]).tv.mean().unstack().round(3); print(y.to_string())
sh=w.loc["sensors"]["SHAP-int"]; e=e.copy(); e["s"]=sh.loc[pd.MultiIndex.from_frame(e[K+["seed"]])].to_numpy(); e["w"]=e.tv<e.s; e["empty"]=e["empty"].astype(bool); print("== one wrong edge",len(e)); q=e.groupby(["kind"]+K)[["tv","w","empty","mae","regret"]].mean().groupby("kind").mean().round(3); q["n"]=e.groupby("kind").size(); print(q.to_string()); print(e.groupby(["kind","at_y"]).agg(tv=("tv","mean"),w=("w","mean"),n=("tv","size")).round(3).to_string())
e["edge2"]=[a if not a.count("red")+a.count("green")+a.count("blue") else "" for a in e.edge]; f=e[e.kind.isin(["Removed","Reversed"])&e.at_y]; 
def rk(r): t=json.loads(r.truth); c=[x for x in r.edge.split("->") if x!="Y"][0]; return int(np.argsort(np.argsort([-v for v in t[:3]]))[["red","green","blue"].index(c)])+1
f=f.assign(rank=f.apply(rk,axis=1)); print("by rank of the affected cause (1=strongest)"); print(f.groupby(["kind","rank"]).agg(tv=("tv","mean"),w=("w","mean")).round(3).to_string())
