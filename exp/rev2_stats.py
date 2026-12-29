"""Paired statistics from the stored results (second revision)."""
import pandas as pd, numpy as np, json, os
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
R=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"res")+"/"; MO=["direct","confounding","latent","mediation","collider","mixed"]
def ci(x):
    r=np.random.default_rng(0); x=np.asarray(x,float); return [round(float(v),3) for v in np.quantile(x[r.integers(0,len(x),(5000,len(x)))].mean(1),[.025,.975])]
def pr(x): x=np.asarray(x,float); return round(float(x.mean()),3),ci(x),f"p={wilcoxon(x).pvalue:.1g}" if np.any(x!=0) else "zero"
m=pd.read_csv(R+"main.csv"); e=m[m.n==1000]
print("== mean share, signed and absolute deviation, confounding / mediation (percent)")
for mo in("confounding","mediation"):
    q=e[e.motif==mo]
    for me in("SHAP-int","SHAP-cond","CausalSV","GCM-true"):
        A=np.array([json.loads(a) for a in q[q.method==me].attr]); T=np.array([json.loads(a) for a in q[q.method==me].truth]); A=A/A.sum(1,keepdims=True); T=T/T.sum(1,keepdims=True)
        if me=="SHAP-int": print(mo,"truth",(100*T.mean(0)).round(1))
        print(mo,me,(100*A.mean(0)).round(1),"abs dev",(100*np.abs(A-T).mean(0)).round(1))
print("== regret, sign by motif"); s=pd.read_csv(R+"sign.csv"); s["zero"]=1-s.sign_ok-s.sign_wrong
print("eligible features",s[s.method=="SHAP-int"].groupby("motif").n_big.sum().to_dict(),"data sets without eligible",s[(s.method=="SHAP-int")&(s.n_big==0)].groupby("motif").size().to_dict())
u=s.groupby(["method","motif","scm"])[["sign_ok","sign_wrong","zero","regret","rand"]].mean().reset_index()
print(u.groupby("method")[["sign_ok","sign_wrong","zero"]].mean().round(3).to_string()); print(u.pivot_table(index="method",columns="motif",values="regret")[MO].round(3).to_string()); print(u.pivot_table(index="method",columns="motif",values="zero")[MO].round(3).to_string())
w=u.pivot(index=["motif","scm"],columns="method",values="regret")
for k in("GCM-GES","GCM-PC","GCM-LiNGAM","SHAP-cond","GCM-true"): print("regret SHAP-int minus",k,pr(w["SHAP-int"]-w[k]))
for mo in("confounding","latent","mediation"): print(mo,"int-cond",pr((w["SHAP-int"]-w["SHAP-cond"]).loc[mo]),"int-GES",pr((w["SHAP-int"]-w["GCM-GES"]).loc[mo]))
print("== edge errors versus SHAP"); S=pd.read_csv(R+"edge_errors.csv"); K=["motif","model"]; EN={"Ekleme":"Added","Silme":"Removed","Ters çevirme":"Reversed"}; S=S[S.ok.notna()].copy(); S["kind"]=S.hata.map(EN); S["d"]=S.tv-S.tv_shap; S["ek"]=S.tv-S.tv_dogru
P=S.groupby(K+["kind"]).d.mean().unstack(); pv=[wilcoxon(P[k]).pvalue for k in EN.values()]; h=multipletests(pv,method="holm")[1]
for k,x in zip(EN.values(),h): print(k,round(P[k].mean(),3),ci(P[k]),f"Holm {x:.1g}","share of SCMs worse",(P[k]>0).mean().round(3))
print(P.groupby("motif").mean().loc[MO].round(3).to_string())
print("== place, paired within SCM"); S["pos"]=np.where(S.ok.str.endswith("->Y"),"into",np.where(S.ok.str.startswith("Y->"),"out","else")); S["y"]=S.pos!="else"
for k in EN.values():
    x=S[S.kind==k].groupby(K+["y"]).ek.mean().unstack(); z=x.dropna(); print(k,"SCMs touch",x[True].notna().sum(),"elsewhere",x[False].notna().sum(),"both",len(z),"touch",z[True].mean().round(3),"else",z[False].mean().round(3),"diff",pr(z[True]-z[False]))
    p=S[S.kind==k].groupby(K+["pos"]).ek.mean().unstack(); print("   ",p.mean().round(3).to_dict(),p.notna().sum().to_dict())
print("== same edge removed and reversed"); a=S[S.kind=="Removed"].merge(S[S.kind=="Reversed"],on=K+["tekrar","ok"],suffixes=("_r","_v")); a["dd"]=a.tv_v-a.tv_r; z=a.groupby(K)[["tv_r","tv_v","dd"]].mean(); print(len(a),len(z),z.mean().round(3).to_dict(),pr(z.dd)); print(z.groupby("motif").dd.mean().round(3).to_dict()); nr=S[S.kind=="Removed"].merge(a[K+["tekrar","ok"]],on=K+["tekrar","ok"],how="left",indicator=True); print("removed edges not reversible",(nr._merge=="left_only").sum())
print("== multi denominators"); a=pd.read_csv(R+"multi.csv"); g=a.groupby(["kind","k"]); print(pd.DataFrame(dict(graphs=g.size(),sets=a.drop_duplicates(["kind","k","motif","scm","seed"]).groupby(["kind","k"]).size(),scms=a.drop_duplicates(["kind","k","motif","scm"]).groupby(["kind","k"]).size())).to_string())
print("== zero vectors"); e=e.assign(z=e["empty"].astype(bool)); print(e.groupby("method").z.agg(["sum","size"]).T.to_string())
c=pd.read_csv(R+"sachs.csv"); c=c[c.kind=="attr"]; print("sachs zero",c.groupby("method")["empty"].agg(["sum","size"]).T.to_string()); print(c.groupby("method").apply(lambda q:q[q["empty"]>0][["seed","target"]].values.tolist()).to_dict()); q=c.groupby(["method","target"]).false.apply(lambda v:v.notna().sum()).unstack(); print((q==0).sum(1).to_dict())
r=c[c.method=="SHAP-int"].groupby("target").chance.first(); print("targets",r.round(2).to_dict())
g=S.drop_duplicates(["motif","model"]); n=pd.read_csv(R+"main.csv").drop_duplicates(["motif","scm"]).groupby(["noise"]).size(); print("noise",n.to_dict())
