import sys; import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from core import *
import json, time
from joblib import Parallel, delayed
B="https://raw.githubusercontent.com/FenTechSolutions/CausalDiscoveryToolbox/ff46dbca3d91f2dba30e6ae54986eea30c9b331f/cdt/data/resources/"
import hashlib, io, urllib.request
SHA={"cyto_full_data.csv":"fc331dcd0bc1d8765986b88cd1d23dd5a3f52e4ffc299fdf96de9d522ddf01aa","cyto_full_target.csv":"398bc137b2669432ef12e0c57d3783fa876c1c7e2377577d3e75410f085485f6"}
def load(f):
    b=urllib.request.urlopen(B+f).read(); assert hashlib.sha256(b).hexdigest()==SHA[f],f+" has changed"; return pd.read_csv(io.BytesIO(b))
D=load("cyto_full_data.csv"); T=load("cyto_full_target.csv"); V=list(D.columns)
D=np.log1p(D)   # all raw values are nonnegative; scaling follows inside each split
G=nx.DiGraph(); G.add_nodes_from(V); G.add_edges_from(map(tuple,T.values)); A0=nx.to_numpy_array(G,nodelist=V).astype(int)
def job(seed,ntr=2000,rows_used=None):
    """rows_used: None = all 7,466 cells; an integer m = only the first m rows"""
    gcm.util.general.set_random_seed(seed); r=np.random.default_rng(seed); ix=r.permutation(rows_used or len(D)); tr=D.iloc[ix[:ntr]].reset_index(drop=True); te=D.iloc[ix[ntr:ntr+200]]; rows=[]; assert not set(ix[:ntr])&set(ix[ntr:ntr+200])
    mu,sd=tr.mean(),tr.std(); tr=(tr-mu)/sd; te=(te-mu)/sd          # training cells only
    GR={}
    for alg in ["PC","GES","LiNGAM","NOTEARS"]:
        A=discover(alg,tr.to_numpy(),.01); GR[alg],inf=members(A,V,cap=12,seed=seed,info=True); inf.pop("members"); n_edges=inf.pop("edges"); rows.append(dict(kind="graph",**inf,seed=seed,method=alg,shd=shd(A,A0),f1=edge_f1(A,A0),edges=int(((A+A.T)>0).sum()//2)))
    for y in V:
        anc=nx.ancestors(G,y); F=[v for v in V if v!=y]
        if not anc or len(anc)==len(F): continue
        z=np.array([v in anc for v in F]); X=tr[F].to_numpy(); Xe=te[F].to_numpy(); f=fit_model("gbm",X,tr[y].to_numpy(),seed)
        r2=float(r2_score(te[y],f.predict(Xe))); at={}
        at["SHAP-int"]=np.abs(shap_interventional(f,"gbm",X,Xe,seed)).mean(0); at["SHAP-int-100"]=np.abs(shap_interventional(f,"gbm",X,Xe[:100],seed)).mean(0); at["SHAP-cond"]=np.abs(shap_conditional(f,X,Xe[:100])).mean(0)
        at["Corr"]=np.abs(tr.corr()[y][F].to_numpy()); c={}
        for alg in GR: at["GCM-"+alg]=np.mean([gcm_effects(g,tr,F,y=y,cache=c) for g in GR[alg]],0)
        for m,a in at.items():
            p=a/a.sum() if a.sum()>1e-12 else None
            rows.append(dict(kind="attr",seed=seed,target=y,nanc=len(anc),method=m,false=np.nan if p is None else p[~z].sum(),chance=(~z).mean(),top1=0. if p is None else float(z[a.argmax()]),empty=float(p is None),r2=r2,attr=json.dumps(dict(zip(F,np.round(a,4).tolist())))))
    return rows
if __name__=="__main__":
    RAW=load("cyto_full_data.csv"); print("raw min",RAW.min().min(),"zeros",int((RAW==0).sum().sum()),"missing",int(RAW.isna().sum().sum()))
    t=time.time(); R=Parallel(2)(delayed(job)(s) for s in range(3)); d=pd.DataFrame([x for r in R for x in r]); d.to_csv(RES+"sachs.csv",index=False)
    print("edges",A0.sum(),"DAG",nx.is_directed_acyclic_graph(G),list(nx.simple_cycles(G)),sorted(G.edges),"n",len(D),round(time.time()-t),"s")
    print(d[d.kind=="graph"].groupby("method")[["shd","f1","edges"]].agg(["mean","std"]).round(2)); print("mean over the targets within each sample, then over the samples (as in Table 12)"); print(d[d.kind=="attr"].groupby(["method","seed"])[["false","top1","empty","r2","chance"]].mean().groupby("method").mean().round(3))
