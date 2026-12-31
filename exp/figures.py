"""Table 2 and Figures 2 (direct_total), 3 (edges) and 4 (shd). This is the only script that writes them.
The numbers behind every panel of Figure 3 are saved in res/fig3.csv."""
import pandas as pd, numpy as np, json, os, re, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R=H+"/res/"; F=H+"/figs/"; os.makedirs(F,exist_ok=True)
plt.rcParams.update({"font.family":"serif","font.size":7.5,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.6,"legend.frameon":False})
MO=["direct","confounding","latent","mediation","collider","mixed"]; NM={"Corr":"Correlation","SHAP-int":"Interventional SHAP","SHAP-cond":"Conditional SHAP","CausalSV":"Causal Shapley (true)","GCM-true":"GCM (true graph)","GCM-PC":"GCM (PC)","GCM-GES":"GCM (GES)","GCM-LiNGAM":"GCM (LiNGAM)","GCM-NOTEARS":"GCM (NOTEARS)"}
def ci(x):
    r=np.random.default_rng(0); x=np.asarray(x,float); return np.quantile(x[r.integers(0,len(x),(5000,len(x)))].mean(1),[.025,.975])
m=pd.read_csv(R+"main.csv"); e=m[m.n==1000].copy(); u=e.groupby(["method","motif","scm"]).tv.mean(); f=lambda v:f"{v:.3f}".replace("0.",".",1)
prac=[k for k in NM if k not in("CausalSV","GCM-true")]; M=u.groupby(["method","motif"]).mean().unstack(); L=[]
for k in NM:
    row=[NM[k]]
    for mo in MO:
        a,b=ci(u[k][mo]); t=f(M.loc[k,mo]); t=r"\textbf{"+t+"}" if k in prac and M.loc[prac,mo].idxmin()==k else t; row.append(t+r" {\scriptsize["+f(a)+", "+f(b)+"]}")
    L.append(" & ".join(row)+r" \\"+(r"\addlinespace[2pt]" if k in("Corr","SHAP-cond","GCM-true") else ""))
open(R+"tab_tv.tex","w").write("\n".join(L)); print("\n".join(L)); print("max seed SD",e.groupby(["method","motif","seed"]).tv.mean().groupby(["method","motif"]).std().unstack().round(3).max(axis=1).to_dict())
e["zero"]=e["empty"].astype(bool); g=e[e.method.str.startswith("GCM-")]; print("zero",g.groupby("method").zero.mean().round(3).to_dict()); print(g[g.method=="GCM-NOTEARS"].groupby("motif").zero.mean().round(3).to_dict()); print("tv nonzero",g[~g.zero].groupby("method").tv.mean().round(3).to_dict())
s=m[m.method=="SHAP-int"][["motif","scm","seed","n","tv"]].rename(columns={"tv":"s"}); q=g[(g.method=="GCM-NOTEARS")&~g.zero].merge(s,on=["motif","scm","seed","n"]); print("NOTEARS nonzero SHAP",q.s.mean(),(q.tv<q.s).mean())
# figure: errors of learned graphs
d=m[m.shd.notna()&(m.method!="GCM-true")].merge(s,on=["motif","scm","seed","n"]); d["w"]=d.tv<d.s; d["b"]=d.shd.clip(upper=6)
fig,ax=plt.subplots(1,2,figsize=(3.5,2.05),constrained_layout=True); z=d.groupby("b"); x=z.tv.mean(); ax[0].fill_between(x.index,z.tv.quantile(.25),z.tv.quantile(.75),color="#56B4E9",alpha=.3,lw=0); ax[0].plot(x.index,x,"-o",ms=3,lw=1.2,color="#0072B2",label="GCM, learned"); ax[0].plot(x.index,z.s.mean(),"--s",ms=3,lw=1.2,color="#D55E00",label="Int. SHAP")
ax[0].set(xlabel="SHD",ylabel="TV distance",ylim=(0,1)); ax[0].legend(fontsize=6,loc="upper left")
for k,c,mk in(("GCM-PC","#56B4E9","o"),("GCM-GES","#CC79A7","s"),("GCM-LiNGAM","#7A5195","^"),("GCM-NOTEARS","#333333","v")): w=d[d.method==k].groupby("b").w.agg(["mean","size"]); w=w[w["size"]>=20]; ax[1].plot(w.index,100*w["mean"],"-"+mk,ms=3,lw=1,color=c,label=k[4:])
ax[1].axhline(50,color="k",ls=":",lw=.7); ax[1].set(xlabel="SHD",ylabel="Wins against SHAP (%)",ylim=(0,103)); ax[1].legend(fontsize=5.5,loc="upper right",handlelength=1.3,borderaxespad=0)
for a in ax: a.set_xticks([0,2,4,6],["0","2","4","6+"])
fig.savefig(F+"shd.pdf")
# figure: controlled errors
S=pd.read_csv(R+"edge_errors.csv"); S["extra"]=S.tv-S.tv_true; HT=["Added","Removed","Reversed"]; EN=["Added","Removed","Reversed"]; C=["#009E73","#0072B2","#D55E00"]
P=S.groupby(["motif","model","kind"]).tv.mean().reset_index(); b=S.groupby(["motif","model"])[["tv_true","tv_shap"]].mean().mean(); fig,ax=plt.subplots(1,3,figsize=(7.16,2.05),constrained_layout=True)
for i,(h,c) in enumerate(zip(HT,C)): x=P[P.kind==h].tv; lo,hi=ci(x); ax[0].bar(i,x.mean(),.6,color=c); ax[0].plot([i,i],[lo,hi],"k",lw=.8); ax[0].text(i,hi+.007,f"{x.mean():.3f}",ha="center",fontsize=6.5)
ax[0].set_xticks(range(3),EN); ax[0].set(ylabel="TV distance",ylim=(0,.36),title="(a) One error"); # panel (b): only SCMs in which both places occur
Q=S[S.edge.notna()].groupby(["motif","model","kind","at_y"]).extra.mean().unstack().dropna().stack().rename("extra").reset_index()
for k,(fl,c,l) in enumerate([(True,"#1F4E79","Touches $Y$"),(False,"#A9C4DE","Elsewhere")]):
    for i,h in enumerate(HT): x=Q[(Q.kind==h)&(Q.at_y==fl)].extra; lo,hi=ci(x); X=i+(k-.5)*.38; ax[1].bar(X,x.mean(),.36,color=c,label=l if i==0 else None); ax[1].plot([X,X],[lo,hi],"k",lw=.8)
ax[1].set_xticks(range(3),EN); ax[1].set(ylabel="Increase in TV distance",ylim=(0,.52),title="(b) Place of the error"); ax[1].legend(fontsize=6.5,loc="upper left")
a=pd.read_csv(R+"multi.csv").groupby(["motif","scm","kind","k"]).tv.mean().reset_index()
for h,c,mk in zip(EN,C,"osD"): g=[a[(a.kind==h)&(a.k==k)].tv for k in(1,2,3)]; y=[x.mean() for x in g]; I=np.array([ci(x) for x in g]).T; ax[2].errorbar([1,2,3],y,yerr=[y-I[0],I[1]-y],color=c,marker=mk,ms=3.5,lw=1.2,capsize=2,label=h)
ax[2].set_xticks([1,2,3]); ax[2].set(xlabel="Errors of the same type (SHD)",ylabel="TV distance",ylim=(0,.82),title="(c) Number of errors"); ax[2].legend(fontsize=6.5,loc="upper left")
for x in(ax[0],ax[2]): x.axhline(b.tv_shap,color="#555",ls="--",lw=.8); x.axhline(b.tv_true,color="k",ls=":",lw=.8)
ax[2].text(3.05,b.tv_shap+.012,"Int. SHAP",fontsize=6,ha="right"); ax[0].text(-.35,b.tv_shap+.005,"Int. SHAP",fontsize=6.2)
for x in ax: x.title.set_fontsize(7.5)
fig.savefig(F+"edges.pdf")

rows=[dict(panel="a",kind=h,group="all",x=1,scms=len(q:=P[P.kind==h]),mean=q.tv.mean(),lo=ci(q.tv)[0],hi=ci(q.tv)[1]) for h in HT]
rows+=[dict(panel="b",kind=h,group="touches Y" if fl else "elsewhere",x=1,scms=len(q:=Q[(Q.kind==h)&(Q.at_y==fl)]),mean=q.extra.mean(),lo=ci(q.extra)[0],hi=ci(q.extra)[1]) for h in HT for fl in(True,False)]
rows+=[dict(panel="c",kind=h,group="all",x=k,scms=len(q:=a[(a.kind==h)&(a.k==k)]),mean=q.tv.mean(),lo=ci(q.tv)[0],hi=ci(q.tv)[1]) for h in EN for k in(1,2,3)]
T3=pd.DataFrame(rows).replace(dict(zip(HT,EN))); T3.to_csv(R+"fig3.csv",index=False); print(T3.round(4).to_string())
g=T3[T3.panel=="b"]; k=lambda h,fl:set(map(tuple,Q[(Q.kind==h)&(Q.at_y==fl)][["motif","model"]].to_numpy())); assert all(k(h,True)==k(h,False) for h in HT), "panel (b) must use the same SCMs in both groups"
d=pd.read_csv(R+"direct_total.csv"); fig,ax=plt.subplots(figsize=(3.5,1.9),constrained_layout=True)
for i,(k,c,l) in enumerate((("SHAP-int","#D55E00","Interventional SHAP"),("SHAP-cond","#E69F00","Conditional SHAP"),("GCM-true","#0072B2","GCM (true graph)"))):
    q=d[d.method==k].set_index("motif").loc[MO]; x=np.arange(6)+(i-1)*.22; ax.errorbar(x,q.d,yerr=[(q.d-q.lo).clip(lower=0),(q.hi-q.d).clip(lower=0)],fmt="osD"[i],ms=3.5,color=c,capsize=2,lw=1,label=l)
ax.axhline(0,color="k",lw=.6); ax.set_xticks(range(6),["Direct","Conf.","Latent","Mediat.","Collider","Mixed"],fontsize=6.8); ax.set(ylabel="TV to total $-$ TV to direct",ylim=(-.3,.27)); ax.legend(fontsize=6,ncol=3,loc="upper center",columnspacing=.8,handletextpad=.2,bbox_to_anchor=(.5,1.17))
fig.savefig(F+"direct_total.pdf")
