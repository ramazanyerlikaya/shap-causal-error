"""Statistics of the tenth revision: Shapley baselines with common random numbers, single wrong edges by motif, learned graphs on linear and
nonlinear SCMs and without empty graphs, refutation tests."""
import pandas as pd, numpy as np, os
R=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"res")+"/"; pd.set_option("display.width",220); K=["motif","scm"]
b=pd.read_csv(R+"base.csv"); u=b.groupby(["method"]+K)[["tv","d_tv","mae"]].mean()
print("== Shapley baselines: TV by motif"); t=u.tv.groupby(["method","motif"]).mean().unstack(); t["all"]=u.tv.groupby("method").mean(); print(t.round(3).to_string())
for me in("Causal Shapley","do-Shapley"): print(me,"largest change of a motif mean with 200 instead of 50 draws",(t.loc[me+" 200 draws"]-t.loc[me]).abs().max().round(4))
print("== one wrong edge by motif: share and number of graphs better than SHAP"); e=pd.read_csv(R+"edge_errors.csv"); e=e[e.edge.notna()].copy(); e["better"]=e.better_than_shap.astype(float); print(e.groupby(["kind","motif"]).better.agg(["mean","sum","size"]).unstack(0).round(3).to_string())
m=pd.read_csv(R+"main.csv"); m=m[m.n==1000].copy(); s=m[m.method=="SHAP-int"].set_index(K+["seed"]).tv; m["s"]=s.loc[pd.MultiIndex.from_frame(m[K+["seed"]])].to_numpy(); g=m[m.shd.notna()&(m.method!="GCM-true")]
print("== learned graphs, linear (0) and nonlinear (1) SCMs"); print(g.groupby(["nonlinear","method"]).agg(tv=("tv","mean"),shap=("s","mean"),empty=("empty","mean")).round(3).to_string())
print("== learned graphs without data sets in which no effect is found"); h=g[~g["empty"].astype(bool)]; print(h.groupby("method").agg(tv=("tv","mean"),shap=("s","mean"),n=("tv","size")).round(3).to_string())
print("== refutation tests (mean absolute change; placebo: mean absolute effect)"); r=pd.read_csv(R+"refute.csv")
for c in("placebo","rcc","subset"): r["r_"+c]=(r[c]-(0 if c=="placebo" else r.est)).abs()
r["err"]=(r.est-r.true).abs(); print(r.groupby("motif")[["err","r_placebo","r_rcc","r_subset"]].mean().round(4).to_string(),len(r))
