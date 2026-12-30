"""Fourth set of additional experiments (seventh revision): an additive predictor and Shapley-based causal baselines on the true graph (base),
the same baselines on graphs with one wrong edge (err), an added edge on top of a removed or reversed one (addon),
a product term in the equation of Y (inter), PC with a kernel test (kci), and the choices behind the regret with a hidden confounder (pick)."""
import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from extra import *
def add_model(X,y): return make_pipeline(StandardScaler(),SplineTransformer(n_knots=5,degree=3,extrapolation="linear"),Ridge(1.)).fit(X,y)   # same family as the GCM mechanisms
def graph_shapley(f,g,df,F,Xe,seed,M=50):
    """Two Shapley attributions from one GCM fitted on graph g, all 2^5 coalitions, M draws of the noise terms.
    model:   v(S)=E[f(X)|do(X_S=x_S)] (causal Shapley values);  outcome: v(S)=E[Y|do(X_S=x_S)] (do-Shapley values, plug-in estimate).
    The same M draws are used for every test point and coalition (common random numbers). With independent draws the noise of
    v(S+j)-v(S) does not cancel, and |phi_j| turns it into a positive attribution even for features without any effect.
    The noise of Y itself is integrated out (mu)."""
    r=np.random.default_rng(seed); S0=fit_gcm(g,df); order=list(nx.topological_sort(g)); nT=len(Xe); n=nT*M; d=len(F); vf=np.empty((2**d,nT)); vy=np.empty((2**d,nT)); res={}
    for x in order:
        pa=sorted(g.predecessors(x)); me=S0.causal_mechanism(x); e=(df[x].to_numpy()-me.prediction_model.predict(df[pa].to_numpy()).ravel()) if pa else df[x].to_numpy(); res[x]=(pa,me,e,np.tile(r.choice(e,M),nT))
    for b,S in enumerate(subsets(d)):
        V={}
        for x in order:
            if x in F and F.index(x) in S: V[x]=np.repeat(Xe[:,F.index(x)],M); continue
            pa,me,e,ep=res[x]
            if pa: mu=me.prediction_model.predict(np.column_stack([V[p] for p in pa])).ravel(); V[x]=mu+ep
            else: mu=np.full(n,e.mean()); V[x]=ep
            if x=="Y": vy[b]=mu.reshape(nT,M).mean(1)
        vf[b]=f.predict(np.column_stack([V[x] for x in F])).reshape(nT,M).mean(1)
    return np.abs(shapley_from_v(vf,d)).mean(0),np.abs(shapley_from_v(vy,d)).mean(0)
def row(b,me,a,tot,**z): m=metrics(a,tot); return {**b,"method":me,"tv":m["tv"],"false":m["false"],"top1":m["top1"],"mae":float(np.abs(np.asarray(a)-tot).mean()),"empty":empty(a),"attr":json.dumps([round(float(x),5) for x in a]),**z}
def data(s,i,k):
    df=s.sample(1000,1000*i+k); gcm.util.general.set_random_seed(k); te=s.sample(1000,1000*i+k+500); return df,df[s.F].to_numpy(),te[s.F].to_numpy(),te["Y"].to_numpy()
def base(motif,i,k):
    s=SCM(motif,i,i%2==1); df,X,Xe,ye=data(s,i,k); F=s.F; y=df["Y"].to_numpy(); tot=np.array([s.total[j] for j in F]); dr=np.array([s.direct[j] for j in F]); b=dict(motif=motif,scm=i,seed=k); R=[]
    f=fit_model("gbm",X,y,k); h=add_model(X,y); r2=float(r2_score(ye,f.predict(Xe))); r2a=float(r2_score(ye,h.predict(Xe)))
    for me,a in (("SHAP-int additive",np.abs(shap_interventional(h,"add",X,Xe[:200],k)).mean(0)),("SHAP-cond additive",np.abs(shap_conditional(h,X,Xe[:200])).mean(0))): R.append(row(b,me,a,tot,d_tv=metrics(a,dr)["tv"],r2=r2a))
    for z,M in (("",50),(" 200 draws",200)):                     # the second line checks the number of draws
        c,o=graph_shapley(f,s.obs_graph(),df,F,Xe[:200],k,M); R+=[row(b,"Causal Shapley"+z,c,tot,d_tv=metrics(c,dr)["tv"],r2=r2),row(b,"do-Shapley"+z,o,tot,d_tv=metrics(o,dr)["tv"])]
    return R
def singles(g):
    N=sorted(g.nodes); L=[]
    for a,b in sorted(g.edges):
        h=g.copy(); h.remove_edge(a,b); L.append(("Removed",(a,b),h)); h=h.copy(); h.add_edge(b,a); L.append(("Reversed",(a,b),h))
    for a in N:
        for b in N:
            if a!=b and not g.has_edge(a,b) and not g.has_edge(b,a): h=g.copy(); h.add_edge(a,b); L.append(("Added",(a,b),h))
    return [x for x in L if nx.is_directed_acyclic_graph(x[2])]
def err(motif,i,k,per=3):
    """up to `per` random graphs of every error type for each data set"""
    s=SCM(motif,i,i%2==1); df,X,Xe,_=data(s,i,k); F=s.F; tot=np.array([s.total[j] for j in F]); f=fit_model("gbm",X,df["Y"].to_numpy(),k); g=s.obs_graph(); r=np.random.default_rng([i,k,MOTIFS.index(motif),41]); L=singles(g); R=[]; c={}
    b=dict(motif=motif,scm=i,seed=k); R.append(row({**b,"kind":"None","edge":"","at_y":False},"SHAP-int",np.abs(shap_interventional(f,"gbm",X,Xe[:200],k)).mean(0),tot))
    pick=[("None",("",""),g)]
    for t in ("Added","Removed","Reversed"):
        Z=[x for x in L if x[0]==t]; pick+=[Z[z] for z in r.permutation(len(Z))[:per]]
    for t,e,h in pick:
        q={**b,"kind":t,"edge":"->".join(e),"at_y":"Y" in e}; u,o=graph_shapley(f,h,df,F,Xe[:200],k); R+=[row(q,"Causal Shapley",u,tot),row(q,"do-Shapley",o,tot),row(q,"GCM",gcm_effects(h,df,F,cache=c),tot)]
    return R
def addon(motif,i,k,nb=3,na=3):
    s=SCM(motif,i,i%2==1); df,X,Xe,_=data(s,i,k); F=s.F; tot=np.array([s.total[j] for j in F]); g=s.obs_graph(); r=np.random.default_rng([i,k,MOTIFS.index(motif),43]); c={}; R=[]; L=singles(g); T0=metrics(gcm_effects(g,df,F,cache=c),tot)["tv"]
    for t in ("Removed","Reversed"):
        Z=[x for x in L if x[0]==t]
        for z in r.permutation(len(Z))[:nb]:
            _,e,h=Z[z]; a0=gcm_effects(h,df,F,cache=c); A=[x for x in singles(h) if x[0]=="Added" and set(x[1])!=set(e)]        # not the pair that was changed
            for q in r.permutation(len(A))[:na]:
                _,e2,h2=A[q]; anc=nx.ancestors(h2,"Y")|{"Y"}; a=gcm_effects(h2,df,F,cache=c); G2=g.copy(); G2.add_edge(*e2); ok=nx.is_directed_acyclic_graph(G2)
                R.append(dict(motif=motif,scm=i,seed=k,kind=t,base_edge="->".join(e),added="->".join(e2),at_y="Y" in e,reaches=e2[1] in anc,valid_on_true=ok,tv_true=T0,tv_base=metrics(a0,tot)["tv"],tv=metrics(a,tot)["tv"],tv_true_added=metrics(gcm_effects(G2,df,F,cache=c),tot)["tv"] if ok else np.nan))
    return R
class IntSCM(SCM):
    """the same SCM with an additional product of two observed parents of Y; all other weights, functions and noise types are unchanged"""
    def _pop(s,r):
        q=np.random.default_rng([MOTIFS.index(s.motif),s.no,47]); P=[p for p in sorted(s.g.predecessors("Y")) if p not in s.H]
        s.ix=tuple(str(x) for x in q.permutation(P)[:2]) if len(P)>1 else None; s.wi=q.choice([-1,1])*q.uniform(.5,1.5); super()._pop(r)
    def __init__(s,motif,no,nonlinear): s.motif,s.no=motif,no; super().__init__(motif,no,nonlinear)
    def run(s,eps,do=None,fit=False):
        V={}
        for v in s.order:
            if do and v in do: V[v]=do[v]; continue
            pa=list(s.g.predecessors(v)); x=sum((s.w[(p,v)]*FUN[s.f[(p,v)]](V[p]) for p in pa),0)+(s.sigma if pa else 1.)*eps[v]
            if v=="Y" and s.ix: x=x+s.wi*V[s.ix[0]]*V[s.ix[1]]
            if fit: s.st[v]=(x.mean(),x.std())
            V[v]=(x-s.st[v][0])/s.st[v][1]
        return V
def boosted(): return gcm.ml.SklearnRegressionModel(GradientBoostingRegressor(n_estimators=200,max_depth=3,learning_rate=.08,subsample=.8,random_state=0))
def effects_boosted(g,df,F,m=200):
    """gcm_effects with gradient boosting for the mechanism of Y, so that interactions can be learned"""
    out=np.zeros(len(F)); anc=nx.ancestors(g,"Y"); sub=subgraph(g,anc|{"Y"}); M=gcm.StructuralCausalModel(sub)
    for v in sub: M.set_causal_mechanism(v,(gcm.AdditiveNoiseModel(boosted() if v=="Y" else spline()) if sub.in_degree(v) else gcm.EmpiricalDistribution()))
    gcm.fit(M,df[list(sub.nodes)])
    for i,j in enumerate(F):
        if j in anc:
            it=iter(np.repeat(np.quantile(df[j],Q),m)); y=gcm.interventional_samples(M,{j:lambda _,it=it:next(it)},num_samples_to_draw=GRID*m)["Y"].to_numpy().reshape(GRID,m).mean(1); out[i]=np.abs(y-y.mean()).mean()
    return out
def inter(motif,i,k):
    s=IntSCM(motif,i,i%2==1); df,X,Xe,ye=data(s,i,k); F=s.F; y=df["Y"].to_numpy(); tot=np.array([s.total[j] for j in F]); b=dict(motif=motif,scm=i,seed=k,ix="*".join(s.ix or ())); R=[]; g=s.obs_graph(); c={}; N=s.nodes
    f=fit_model("gbm",X,y,k); r2=float(r2_score(ye,f.predict(Xe))); r2a=float(r2_score(ye,add_model(X,y).predict(Xe)))
    R+=[row(b,"SHAP-int",np.abs(shap_interventional(f,"gbm",X,Xe[:200],k)).mean(0),tot,r2=r2,r2_add=r2a,truth=json.dumps(tot.round(5).tolist())),row(b,"SHAP-cond",np.abs(shap_conditional(f,X,Xe[:200])).mean(0),tot),row(b,"GCM-true",gcm_effects(g,df,F,cache=c),tot),row(b,"GCM-true boosted",effects_boosted(g,df,F),tot)]
    for alg in ("PC","GES"): R.append(row(b,"GCM-"+alg,np.mean([gcm_effects(h,df,F,cache=c) for h in members(discover(alg,df[N].to_numpy()),N)],0),tot))
    return R
def kci(motif,i,k=0,n=500):
    """n=500, because the time of the kernel test grows with the cube of n; the data are those of n.csv"""
    s=SCM(motif,i,i%2==1); df=s.sample(n,1000*i+k); gcm.util.general.set_random_seed(k); F=s.F; N=s.nodes; tot=np.array([s.total[j] for j in F]); g=s.obs_graph(); B=nx.to_numpy_array(g,nodelist=N).astype(int); X=df[N].to_numpy(); X=(X-X.mean(0))/X.std(0); c={}; R=[]
    for nm,kw in (("PC, Fisher z",{}),("PC, kernel",dict(indep_test="kci"))):
        t=time.time(); A=adj_cl(pc(X,alpha=.05,show_progress=False,**kw).G); t=time.time()-t; a=np.mean([gcm_effects(h,df,F,cache=c) for h in members(A,N)],0); R.append(row(dict(motif=motif,scm=i,seed=k,nonlinear=i%2,noise=s.noise),nm,a,tot,shd=shd(A,B),f1=edge_f1(A,B),sec=t))
    return R
def pick(i,k):
    """hidden confounder: predicted and true values of the eight interventions on the shared features"""
    from extra3 import curves_raw,cen,ends,shap_ends
    s,df,F,tot=setup("confounding",i,k); T2=dict(zip(F,true_curves(s))); te=s.sample(1000,1000*i+k+500); r=np.random.default_rng([i,k,31]); df=df.assign(N2=r.normal(size=len(df))); te=te.assign(N2=r.normal(size=len(te)))
    FF=["N2","X1","X2","X3","N"]; X=df[FF].to_numpy(); Xe=te[FF].to_numpy()[:200]; f=fit_model("gbm",X,df["Y"].to_numpy(),k); T=np.array([T2.get(j,(0.,0.)) for j in FF])[1:]; g=nx.DiGraph([e for e in s.E if "C" not in e]); g.add_nodes_from(FF+["Y"]); R=[]
    for me,P in (("SHAP-int",shap_ends(shap_interventional(f,"gbm",X,Xe,k),Xe,X)),("GCM-true",ends(cen(curves_raw(g,df,FF))))):
        P=P[1:]; z=P>=P.max()-1e-12; R.append(dict(scm=i,seed=k,method=me,regret=float(T.max()-T[z].mean()),**{"pick_"+j:float(z[q].any()) for q,j in enumerate(FF[1:])},**{"pred_"+j:float(P[q,1]-P[q,0]) for q,j in enumerate(FF[1:])},**{"true_"+j:float(T[q,1]-T[q,0]) for q,j in enumerate(FF[1:])}))
    return R
if __name__=="__main__":
    n=int(sys.argv[2]) if len(sys.argv)>2 else N_SCM; p=sys.argv[1]; full=[(m,i,k) for k in range(3) for m in MOTIFS for i in range(n)]
    J={"base":(base,full),"err":(err,full),"addon":(addon,full),"inter":(inter,full),"kci":(kci,full),"pick":(pick,[(i,k) for k in range(3) for i in range(n)])}[p]
    t=time.time(); X=Parallel(JOBS,batch_size=1)(delayed(J[0])(*j) for j in J[1]); pd.DataFrame([r for x in X for r in x]).to_csv(RES+p+".csv",index=False); print(p,len(J[1]),"jobs",round(time.time()-t),"s",flush=True)
