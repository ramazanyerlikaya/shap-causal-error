"""Second set of additional experiments: hiding the confounder in the same SCMs (hide),
undirected versus wrongly directed edge and CPDAG comparison (orient)."""
from extra import *
from causallearn.utils.DAG2CPDAG import dag2cpdag
from causallearn.graph.Dag import Dag
from causallearn.graph.GraphNode import GraphNode
def grid_direct(s): return np.array([s.direct[j] for j in s.F])
def hide(i,k):
    s,df,F,tot=setup("confounding",i,k); T2=true_curves(s); te=s.sample(1000,1000*i+k+500); r=np.random.default_rng([i,k,31]); R=[]; TT=dict(zip(F,tot)); T2=dict(zip(F,T2))
    df=df.assign(N2=r.normal(size=len(df))); te=te.assign(N2=r.normal(size=len(te))); com=["X1","X2","X3","N"]
    for cond,FF in (("observed",["C","X1","X2","X3","N"]),("hidden",["N2","X1","X2","X3","N"])):
        X=df[FF].to_numpy(); Xe=te[FF].to_numpy()[:200]; f=fit_model("gbm",X,df["Y"].to_numpy(),k); r2=float(r2_score(te["Y"],f.predict(te[FF].to_numpy())))
        t=np.array([TT.get(j,0.) for j in com]); tr=np.array([T2.get(j,(0.,0.)) for j in FF]); allT=np.array(list(T2.values()))
        def add(me,a,L,H):
            c=np.array([a[FF.index(j)] for j in com]); P=np.column_stack([L,H]); pick=P>=P.max()-1e-12
            R.append(dict(cond=cond,scm=i,seed=k,method=me,r2=r2,mae=np.abs(c-t).mean(),tv=.5*np.abs(c/max(c.sum(),1e-12)-t/t.sum()).sum() if c.sum()>1e-12 else 1.,e_X1=c[0]-t[0],e_X2=c[1]-t[1],e_X3=c[2]-t[2],e_N=c[3]-t[3],
              regret=float(allT.max()-tr[pick].mean()),regret_avail=float(tr.max()-tr[pick].mean())))
        for me,ph in (("SHAP-int",shap_interventional(f,"gbm",X,Xe,k)),("SHAP-cond",shap_conditional(f,X,Xe))):
            L,H=np.zeros(5),np.zeros(5)
            for j in range(5):
                m=make_pipeline(StandardScaler(),SplineTransformer(n_knots=5,degree=3,extrapolation="linear"),Ridge(1.)).fit(Xe[:,[j]],ph[:,j]); L[j],H[j]=m.predict(np.quantile(X[:,j],[.1,.9])[:,None])
            add(me,np.abs(ph).mean(0),L,H)
        g=s.obs_graph() if cond=="observed" else nx.DiGraph([e for e in s.E if "C" not in e]); g.add_nodes_from(FF+["Y"]); c={}; C=curves(g,df,FF,cache=c); add("GCM-true",eff(C),C[:,LO],C[:,HI]); N=FF+["Y"]
        for alg in ("PC","GES"):
            Z=[curves(h,df,FF,cache=c) for h in members(discover(alg,df[N].to_numpy()),N)]; C=np.mean(Z,0); add("GCM-"+alg,np.mean([eff(z) for z in Z],0),C[:,LO],C[:,HI])
    return R
def cpdag(B):
    n=[GraphNode(f"v{i}") for i in range(len(B))]; d=Dag(n)
    for a,b in zip(*np.nonzero(B)): d.add_directed_edge(n[a],n[b])
    return adj_cl(dag2cpdag(d))
def orient(motif,i,k):
    s,df,F,tot=setup(motif,i,k); g=s.obs_graph(); c={}; N=s.nodes; B=nx.to_numpy_array(g,nodelist=N).astype(int); ref=gcm_effects(g,df,F,cache=c); R=[]
    for a,b in sorted(g.edges):
        h=g.copy(); h.remove_edge(a,b); h2=h.copy(); h2.add_edge(b,a)
        if not nx.is_directed_acyclic_graph(h2): continue
        w=gcm_effects(h2,df,F,cache=c); m=gcm_effects(h,df,F,cache=c); R.append(dict(what="edge",motif=motif,scm=i,seed=k,edge=f"{a}->{b}",true=metrics(ref,tot)["tv"],rev=metrics(w,tot)["tv"],avg=metrics((ref+w)/2,tot)["tv"],rem=metrics(m,tot)["tv"]))
    P=cpdag(B)
    for alg in ("PC","GES"):
        A=discover(alg,df[N].to_numpy()); M=members(A,N); E=np.array([gcm_effects(h,df,F,cache=c) for h in M]); w=(E.max(0)-E.min(0)); R.append(dict(what=alg,motif=motif,scm=i,seed=k,shd_dag=shd(A,B),shd_cpdag=shd(A,P),nmem=len(M),width=w.mean(),maxwidth=w.max(),tops=len({int(e.argmax()) for e in E if e.sum()>0}),undirected=int(((A==1)&(A.T==1)).sum()//2)))
    return R
def dcheck(motif,i):
    s=SCM(motif,i,i%2==1); d=grid_direct(s); return [dict(motif=motif,scm=i,noise=s.noise,D=json.dumps([float(x) for x in d]),T=json.dumps([s.total[j] for j in s.F]))]
if __name__=="__main__":
    n=int(sys.argv[2]) if len(sys.argv)>2 else N_SCM; p=sys.argv[1]
    J={"hide":(hide,[(i,k) for k in range(3) for i in range(n)]),"orient":(orient,[(m,i,k) for k in range(3) for m in MOTIFS for i in range(n)]),"dcheck":(dcheck,[(m,i) for m in MOTIFS for i in range(n)])}[p]
    t=time.time(); X=Parallel(JOBS,batch_size=2)(delayed(J[0])(*j) for j in J[1]); pd.DataFrame([r for x in X for r in x]).to_csv(RES+p+".csv",index=False); print(p,len(J[1]),"jobs",round(time.time()-t),"s",flush=True)
