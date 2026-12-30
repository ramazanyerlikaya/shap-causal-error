"""Fifth set of additional experiments (eighth revision): RESIT, a discovery method for nonlinear additive noise models (resit),
the attributions of the single DAGs behind the averages of PC and GES (dags), and an interaction that does not cancel in the reference (inter2)."""
import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from extra4 import *
from causallearn.search.FCMBased.lingam.hsic import hsic_test_gamma
def resid(X,k,P): return X[:,k]-(add_model(X[:,P],X[:,k]).predict(X[:,P]) if P else 0.)
def hsic(e,Z): return hsic_test_gamma(e.reshape(-1,1),Z)            # (statistic, p-value)
def resit_graph(X,alpha):
    """RESIT, Peters et al. (2014), Algorithm 1, with additive splines as regression (same family as the GCM mechanisms) and the HSIC test.
    Phase 1: the variable whose residual depends least on the others is put last. Phase 2: an edge is removed if the residuals without it
    are still independent of all candidate parents. check_resit.py compares this function with the RESIT class of the lingam package."""
    S=list(range(X.shape[1])); A=np.zeros((len(S),)*2,int); pa={}
    while len(S)>1:
        k=min(S,key=lambda k:hsic(resid(X,k,[i for i in S if i!=k]),X[:,[i for i in S if i!=k]])[0]); S.remove(k); pa[k]=list(S)
    for k,C in pa.items():
        for l in list(C):
            if hsic(resid(X,k,[i for i in pa[k] if i!=l]),X[:,C])[1]>alpha: pa[k]=[i for i in pa[k] if i!=l]
    for k,C in pa.items(): A[C,k]=1
    return A
def resit(motif,i,k):
    s=SCM(motif,i,i%2==1); df=s.sample(1000,1000*i+k); gcm.util.general.set_random_seed(k); F=s.F; N=s.nodes; tot=np.array([s.total[j] for j in F]); g=s.obs_graph(); B=nx.to_numpy_array(g,nodelist=N).astype(int); X=df[N].to_numpy(); X=(X-X.mean(0))/X.std(0); c={}; R=[]
    for al in (.01,.05):
        t=time.time(); A=resit_graph(X,al); t=time.time()-t; L=members(A,N); a=np.mean([gcm_effects(h,df,F,cache=c) for h in L],0)
        R.append(row(dict(motif=motif,scm=i,seed=k,nonlinear=i%2,noise=s.noise,alpha=al),"RESIT",a,tot,shd=shd(A,B),f1=edge_f1(A,B),sec=t))
    return R
def dags(motif,i,k):
    s,df,F,tot=setup(motif,i,k); T2=true_curves(s); N=s.nodes; c={}; R=[]
    for alg in ("PC","GES"):
        L=members(discover(alg,df[N].to_numpy()),N); Z=[curves(h,df,F,cache=c) for h in L]; E=[eff(z) for z in Z]; av=np.mean(E,0); C=np.mean(Z,0)
        sh=[e/e.sum() for e in E if not empty(e)]; b=dict(motif=motif,scm=i,seed=k,method="GCM-"+alg,ndag=len(L),tv_avg=metrics(av,tot)["tv"],reg_avg=decide(C[:,LO],C[:,HI],T2),tv_shares=metrics(np.mean(sh,0),tot)["tv"] if sh else 1.)
        for q,(z,e) in enumerate(zip(Z,E)): R.append({**b,"dag":q,"tv":metrics(e,tot)["tv"],"empty":empty(e),"top":int(e.argmax()) if not empty(e) else -1,"regret":decide(z[:,LO],z[:,HI],T2)})
    return R
class IntSCM2(IntSCM):
    """X_a * X_b^2 instead of X_a * X_b: the average over X_b is E[X_b^2]=1 and not 0, so that the term enters the effect of X_a"""
    def run(s,eps,do=None,fit=False):
        V={}
        for v in s.order:
            if do and v in do: V[v]=do[v]; continue
            pa=list(s.g.predecessors(v)); x=sum((s.w[(p,v)]*FUN[s.f[(p,v)]](V[p]) for p in pa),0)+(s.sigma if pa else 1.)*eps[v]
            if v=="Y" and s.ix: x=x+s.wi*V[s.ix[0]]*V[s.ix[1]]**2
            if fit: s.st[v]=(x.mean(),x.std())
            V[v]=(x-s.st[v][0])/s.st[v][1]
        return V
def inter2(motif,i,k):
    s=IntSCM2(motif,i,i%2==1); df,X,Xe,ye=data(s,i,k); F=s.F; y=df["Y"].to_numpy(); tot=np.array([s.total[j] for j in F]); b=dict(motif=motif,scm=i,seed=k,ix="*".join(s.ix or ())); R=[]; g=s.obs_graph(); c={}; N=s.nodes
    f=fit_model("gbm",X,y,k); r2=float(r2_score(ye,f.predict(Xe))); r2a=float(r2_score(ye,add_model(X,y).predict(Xe)))
    R+=[row(b,"SHAP-int",np.abs(shap_interventional(f,"gbm",X,Xe[:200],k)).mean(0),tot,r2=r2,r2_add=r2a,truth=json.dumps(tot.round(5).tolist())),row(b,"SHAP-cond",np.abs(shap_conditional(f,X,Xe[:200])).mean(0),tot),row(b,"GCM-true",gcm_effects(g,df,F,cache=c),tot),row(b,"GCM-true boosted",effects_boosted(g,df,F),tot)]
    for alg in ("PC","GES"): R.append(row(b,"GCM-"+alg,np.mean([gcm_effects(h,df,F,cache=c) for h in members(discover(alg,df[N].to_numpy()),N)],0),tot))
    return R
if __name__=="__main__":
    n=int(sys.argv[2]) if len(sys.argv)>2 else N_SCM; p=sys.argv[1]; full=[(m,i,k) for k in range(3) for m in MOTIFS for i in range(n)]
    f={"resit":resit,"dags":dags,"inter2":inter2}[p]; t=time.time(); X=Parallel(JOBS,batch_size=1)(delayed(f)(*j) for j in full); pd.DataFrame([r for x in X for r in x]).to_csv(RES+p+".csv",index=False); print(p,len(full),"jobs",round(time.time()-t),"s",flush=True)
