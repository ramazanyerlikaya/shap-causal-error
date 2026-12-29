"""Third set of additional experiments: decision scores with and without feature-specific centering (decide3),
the same eight actions with and without access to the confounder (hide3), validity of the DAG extensions (ext)."""
from extra import *
def curves_raw(g,df,F,m=200,cache=None):
    """like curves(), but on the scale of E[Y|do(X_j=q)] minus the sample mean of Y, one constant for all features"""
    out=np.zeros((len(F),GRID)); anc=nx.ancestors(g,"Y")
    if not anc: return out
    key=tuple(sorted(e for e in g.edges if e[1] in anc|{"Y"}))
    if cache is not None and key in cache: return cache[key]
    sub=subgraph(g,anc|{"Y"}); M=fit_gcm(sub,df[list(sub.nodes)]); b=df["Y"].mean()
    for i,j in enumerate(F):
        if j in anc:
            it=iter(np.repeat(np.quantile(df[j],Q),m))
            out[i]=gcm.interventional_samples(M,{j:lambda _,it=it:next(it)},num_samples_to_draw=GRID*m)["Y"].to_numpy().reshape(GRID,m).mean(1)-b
    if cache is not None: cache[key]=out
    return out
def true_grid(s,seed=5,m=20000):
    r=np.random.default_rng([seed,99]); eps={v:s._eps(m,r) for v in s.order}; V=s.run(eps); b=V["Y"].mean(); out=np.zeros((len(s.F),GRID))
    for i,j in enumerate(s.F):
        if j in nx.ancestors(s.g,"Y"):
            for z,q in enumerate(Q): out[i,z]=s.run(eps,do={j:np.full(m,np.quantile(V[j],q))})["Y"].mean()-b
    return out
cen=lambda C:C-C.mean(1,keepdims=True)
ends=lambda C:C[:,[LO,HI]]
def reg(P,T,use=None):
    use=np.ones(len(P),bool) if use is None else use; P,T=P[use],T[use]; pick=P>=P.max()-1e-12
    return float(T.max()-T[pick].mean()), pick
def shap_ends(ph,Xe,X):
    P=np.zeros((ph.shape[1],2))
    for j in range(ph.shape[1]):
        m=make_pipeline(StandardScaler(),SplineTransformer(n_knots=5,degree=3,extrapolation="linear"),Ridge(1.)).fit(Xe[:,[j]],ph[:,j]); P[j]=m.predict(np.quantile(X[:,j],[.1,.9])[:,None])
    return P
def decide3(motif,i,k):
    s,df,F,tot=setup(motif,i,k); G=true_grid(s); T=true_curves(s); R=[]; base=dict(motif=motif,scm=i,seed=k)
    rc,_=reg(ends(cen(G)),T); R.append({**base,"method":"True curves","centred":rc,"common":reg(ends(G),T)[0],"changed":float(rc>1e-12)})
    c={}; g=s.obs_graph(); N=s.nodes; te=s.sample(1000,1000*i+k+500)
    L=[("GCM-true",[g])]+[("GCM-"+a,members(discover(a,df[N].to_numpy()),N)) for a in ALG]
    for me,H in L:
        C=np.mean([curves_raw(h,df,F,cache=c) for h in H],0); a,pa=reg(ends(cen(C)),T); b,pb=reg(ends(C),T)
        R.append({**base,"method":me,"centred":a,"common":b,"changed":float((pa!=pb).any())})
    return R
def hide3(i,k):
    s,df,F,tot=setup("confounding",i,k); T2=dict(zip(F,true_curves(s))); te=s.sample(1000,1000*i+k+500); r=np.random.default_rng([i,k,31]); R=[]
    df=df.assign(N2=r.normal(size=len(df))); te=te.assign(N2=r.normal(size=len(te)))
    for cond,FF in (("observed",["C","X1","X2","X3","N"]),("hidden",["N2","X1","X2","X3","N"])):
        X=df[FF].to_numpy(); Xe=te[FF].to_numpy()[:200]; f=fit_model("gbm",X,df["Y"].to_numpy(),k); T=np.array([T2.get(j,(0.,0.)) for j in FF]); com=np.array([False]+[True]*4); allT=np.array(list(T2.values()))
        def add(me,P,Pc=None):
            a,pick=reg(P,T); b,_=reg(P,T,com); R.append(dict(cond=cond,scm=i,seed=k,method=me,regret_all=float(allT.max()-T[pick].mean()),regret_avail=a,regret_common=b,regret_common_c=np.nan if Pc is None else reg(Pc,T,com)[0],picks_C=float(pick[0].any()) ))
        add("SHAP-int",shap_ends(shap_interventional(f,"gbm",X,Xe,k),Xe,X)); add("SHAP-cond",shap_ends(shap_conditional(f,X,Xe),Xe,X))
        g=s.obs_graph() if cond=="observed" else nx.DiGraph([e for e in s.E if "C" not in e]); g.add_nodes_from(FF+["Y"]); c={}; N=FF+["Y"]
        for me,H in [("GCM-true",[g])]+[("GCM-"+a,members(discover(a,df[N].to_numpy()),N)) for a in ("PC","GES")]:
            C=np.mean([curves_raw(h,df,FF,cache=c) for h in H],0); add(me,ends(cen(C)),ends(C))
    return R
def ext(motif,i,k,n=1000,alpha=.05,sigma=1.):
    """validity of the output of PC/GES as a set of DAGs, and what the repair of cycles removes"""
    s=SCM(motif,i,i%2==1,sigma); X=s.sample(n,1000*i+k)[s.nodes].to_numpy(); N=s.nodes; R=[]; B=nx.to_numpy_array(s.obs_graph(),nodelist=N).astype(int)
    for alg in (("PC","GES") if alpha==.05 else ("PC",)):
        A=discover(alg,X,alpha); L,inf=members(A,N,info=True); sh=[shd(nx.to_numpy_array(h,nodelist=N).astype(int),B) for h in L]
        R.append(dict(motif=motif,scm=i,seed=k,n=n,alpha=alpha,sigma=sigma,method="GCM-"+alg,**inf,shd=shd(A,B),shd_mem=float(np.mean(sh))))
    return R
SET=[(1000,.05,1.)]+[(n,.05,1.) for n in(250,500,2000,4000)]+[(1000,a,1.) for a in(.001,.01,.1,.2)]+[(1000,.05,z) for z in(.25,.5,2.)]
if __name__=="__main__":
    n=int(sys.argv[2]) if len(sys.argv)>2 else N_SCM; p=sys.argv[1]; full=[(m,i,k) for k in range(3) for m in MOTIFS for i in range(n)]
    J={"decide3":(decide3,full),"hide3":(hide3,[(i,k) for k in range(3) for i in range(n)]),"ext":(ext,[(*x,*c) for c in SET for x in full])}[p]
    t=time.time(); X=Parallel(JOBS,batch_size=2)(delayed(J[0])(*j) for j in J[1]); pd.DataFrame([r for x in X for r in x]).to_csv(RES+p+".csv",index=False); print(p,len(J[1]),"jobs",round(time.time()-t),"s",flush=True)
