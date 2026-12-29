import sys; import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from core import *
import time, json
from joblib import Parallel, delayed
ALGS=["PC","GES","LiNGAM","NOTEARS"]
def one(motif,sid,n,seed,sigma=1.0,alpha=.05,model="gbm",what=("shap","csv","true","disc"),algs=ALGS,tag="main"):
    s=SCM(motif,sid,sid%2==1,sigma); df=s.sample(n,1000*sid+seed); F=s.F; rows=[]
    gcm.util.general.set_random_seed(seed)
    base=dict(tag=tag,motif=motif,scm=sid,nonlinear=sid%2,noise=s.noise,n=n,seed=seed,sigma=sigma,alpha=alpha,model=model)
    tot=np.array([s.total[j] for j in F]); dr=np.array([s.direct[j] for j in F])
    def add(meth,a,**k):
        rows.append({**base,"method":meth,**metrics(a,tot),"empty":empty(a),**{"d_"+x:y for x,y in metrics(a,dr).items()},"attr":json.dumps([round(float(x),5) for x in a]),"truth":json.dumps([round(float(x),5) for x in tot]),**k})
    if "shap" in what:
        te=s.sample(1000,1000*sid+seed+500); X=df[F].to_numpy(); Xe=te[F].to_numpy(); f=fit_model(model,X,df["Y"].to_numpy(),seed)
        r2=float(r2_score(te["Y"],f.predict(Xe)))
        add("SHAP-int",np.abs(shap_interventional(f,model,X,Xe[:200],seed)).mean(0),r2=r2)
        add("SHAP-cond",np.abs(shap_conditional(f,X,Xe[:200])).mean(0),r2=r2)
        add("Corr",np.abs(df.corr()["Y"][F].to_numpy()))
        if "csv" in what: add("CausalSV",np.abs(causal_shapley(f,s.obs_graph(),df,F,Xe[:100],seed)).mean(0),r2=r2)
    cache={}
    if "true" in what: add("GCM-true",gcm_effects(s.obs_graph(),df,F,cache=cache))
    if "disc" in what:
        N=s.nodes; g=s.obs_graph(); B=nx.to_numpy_array(g,nodelist=N).astype(int); ref=gcm_effects(g,df,F,cache=cache)
        for alg in algs:
            try: A=discover(alg,df[N].to_numpy(),alpha)
            except Exception as e: rows.append({**base,"method":"GCM-"+alg,"err":str(e)[:80]}); continue
            L,inf=members(A,N,info=True); a=np.mean([gcm_effects(h,df,F,cache=cache) for h in L],0)
            add("GCM-"+alg,a,shd=shd(A,B),f1=edge_f1(A,B),nmem=len(L),n_undirected=inf["undirected"],ext_status=inf["status"],candidates=inf["candidates"],members=inf["members"] if alg in("PC","GES") else "",prop=float(np.abs(a-ref).sum()/max(ref.sum(),1e-9)))
    return rows
def grid(jobs,out,nj=JOBS):
    t=time.time(); R=Parallel(n_jobs=nj,batch_size=4,verbose=1)(delayed(one)(**j) for j in jobs)
    pd.DataFrame([r for x in R for r in x]).to_csv(out,index=False); print(out,len(jobs),"jobs",round(time.time()-t),"s",flush=True)
if __name__=="__main__":
    O=RES+""; os.makedirs(O,exist_ok=True); S=range(N_SCM); part=sys.argv[1]
    if part=="test": 
        for m in MOTIFS:
            for sid in (0,1):
                t=time.time(); r=pd.DataFrame(one(m,sid,1000,0)); print(m,sid,round(time.time()-t,1)); print(r[["method","rho","tv","false","d_rho","shd","prop","r2"]].round(2).to_string())
    NS=[int(x) for x in sys.argv[2].split(",")] if len(sys.argv)>2 else [250,1000,4000]
    if part=="main": grid([dict(motif=m,sid=i,n=n,seed=k) for n in NS for k in range(3) for m in MOTIFS for i in S],O+"main.csv")
    if part=="mlp": grid([dict(motif=m,sid=i,n=1000,seed=k,model="mlp",what=("shap",),tag="mlp") for k in range(3) for m in MOTIFS for i in S],O+"mlp.csv")
    if part=="alpha": grid([dict(motif=m,sid=i,n=1000,seed=k,alpha=a,what=("disc",),algs=["PC"],tag="alpha") for a in (.001,.01,.05,.1,.2) for k in range(3) for m in MOTIFS for i in S],O+"alpha.csv")
    if part=="sigma": grid([dict(motif=m,sid=i,n=1000,seed=k,sigma=z,what=("shap","true","disc"),tag="sigma") for z in (.25,.5,2.) for k in range(3) for m in MOTIFS for i in S],O+"sigma.csv")
    if part=="n": grid([dict(motif=m,sid=i,n=n,seed=k,what=("shap","true","disc"),tag="n") for n in (500,2000) for k in range(3) for m in MOTIFS for i in S],O+"n.csv")
