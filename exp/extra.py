"""Additional experiments: signed effects and intervention regret (sign), several errors of one type (multi),
collider decomposition (coll), Monte Carlo convergence (mc), NOTEARS settings (notears)."""
import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from core import *
import time, json
from joblib import Parallel, delayed
Q=(np.arange(GRID)+.5)/GRID; LO,HI=1,13                      # grid points at the 10% and 90% quantile
ALG=("PC","GES","LiNGAM","NOTEARS")
def true_curves(s,seed=5,m=20000):
    """E[Y|do(X_j=q)] at the 10% and 90% marginal quantiles, common random numbers"""
    r=np.random.default_rng([seed,99]); eps={v:s._eps(m,r) for v in s.order}; V=s.run(eps); out={}
    for j in s.F:
        if j not in nx.ancestors(s.g,"Y"): out[j]=(0.,0.); continue
        b=V["Y"].mean(); out[j]=tuple(float(s.run(eps,do={j:np.full(m,np.quantile(V[j],q))})["Y"].mean()-b) for q in (.1,.9))
    return np.array([out[j] for j in s.F])
def curves(g,df,F,m=200,cache=None):
    """interventional response curves [feature, grid] under graph g, centred; zero for non-ancestors"""
    out=np.zeros((len(F),GRID)); anc=nx.ancestors(g,"Y")
    if not anc: return out
    key=tuple(sorted(e for e in g.edges if e[1] in anc|{"Y"}))
    if cache is not None and key in cache: return cache[key]
    sub=subgraph(g,anc|{"Y"}); M=fit_gcm(sub,df[list(sub.nodes)])
    for i,j in enumerate(F):
        if j in anc:
            it=iter(np.repeat(np.quantile(df[j],Q),m))
            y=gcm.interventional_samples(M,{j:lambda _,it=it:next(it)},num_samples_to_draw=GRID*m)["Y"].to_numpy().reshape(GRID,m).mean(1); out[i]=y-y.mean()
    if cache is not None: cache[key]=out
    return out
def eff(c): return np.abs(c).mean(1)
def setup(motif,i,k):
    s=SCM(motif,i,i%2==1); df=s.sample(1000,1000*i+k); gcm.util.general.set_random_seed(k); return s,df,s.F,np.array([s.total[j] for j in s.F])
def decide(L,H,T2):
    """regret of the single intervention (feature, level) with the highest predicted outcome; ties are averaged"""
    P=np.column_stack([L,H]); pick=P>=P.max()-1e-12; return float(T2.max()-T2[pick].mean())
def sign(motif,i,k):
    s,df,F,tot=setup(motif,i,k); T2=true_curves(s); ts=T2[:,1]-T2[:,0]; te=s.sample(1000,1000*i+k+500); X=df[F].to_numpy(); Xe=te[F].to_numpy()[:200]
    f=fit_model("gbm",X,df["Y"].to_numpy(),k); R=[]
    def add(me,a,L,H):
        a=np.asarray(a); d=H-L; big=np.abs(ts)>.1
        R.append(dict(motif=motif,scm=i,seed=k,method=me,mae=np.abs(a-tot).mean(),rmse=((a-tot)**2).mean()**.5,bias=(a-tot).mean(),n_big=int(big.sum()),sign_ok=float((np.sign(d[big])==np.sign(ts[big])).mean()),
          sign_wrong=float((d[big]*ts[big]<0).mean()),smae=np.abs(d-ts).mean(),regret=decide(L,H,T2),rand=float(T2.max()-T2.mean()),best=float(T2.max())))
    for me,ph in (("SHAP-int",shap_interventional(f,"gbm",X,Xe,k)),("SHAP-cond",shap_conditional(f,X,Xe))):
        L,H=np.zeros(5),np.zeros(5)
        for j in range(5):
            m=make_pipeline(StandardScaler(),SplineTransformer(n_knots=5,degree=3,extrapolation="linear"),Ridge(1.)).fit(Xe[:,[j]],ph[:,j]); L[j],H[j]=m.predict(np.quantile(X[:,j],[.1,.9])[:,None])
        add(me,np.abs(ph).mean(0),L,H)
    c={}; g=s.obs_graph(); C=curves(g,df,F,cache=c); add("GCM-true",eff(C),C[:,LO],C[:,HI]); N=s.nodes
    for alg in ALG:
        Z=[curves(h,df,F,cache=c) for h in members(discover(alg,df[N].to_numpy()),N)]; C=np.mean(Z,0); add("GCM-"+alg,np.mean([eff(z) for z in Z],0),C[:,LO],C[:,HI])
    return R
def perturb(g,kind,k,r,tries=60):
    E=sorted(g.edges); N=sorted(g.nodes); free=[(a,b) for a in N for b in N if a!=b and not g.has_edge(a,b) and not g.has_edge(b,a)]
    for _ in range(tries):
        h=g.copy()
        if kind=="Added":
            if len(free)<2*k: return None
            p=[free[z] for z in r.permutation(len(free))[:k]]
            if len({frozenset(x) for x in p})<k: continue
            h.add_edges_from(p)
        else:
            if len(E)<k: return None
            p=[E[z] for z in r.permutation(len(E))[:k]]; h.remove_edges_from(p)
            if kind=="Reversed": h.add_edges_from((b,a) for a,b in p)
        if nx.is_directed_acyclic_graph(h): return h,p
    return None
def multi(motif,i,k,draws=5):
    s,df,F,tot=setup(motif,i,k); g=s.obs_graph(); c={}; ref=gcm_effects(g,df,F,cache=c); r=np.random.default_rng([i,k,MOTIFS.index(motif),3]); R=[]
    for kind in ("Added","Removed","Reversed"):
        for q in (1,2,3):
            seen=set()
            for _ in range(draws):
                z=perturb(g,kind,q,r)
                if z is None: break
                h,p=z; key=frozenset(p)
                if key in seen: continue
                seen.add(key); a=gcm_effects(h,df,F,cache=c)
                R.append(dict(motif=motif,scm=i,seed=k,kind=kind,k=q,tv=metrics(a,tot)["tv"],empty=a.sum()<1e-12,prop=np.abs(a-ref).sum()/ref.sum(),at_y=sum("Y" in e for e in p)))
    return R
class ColSCM(SCM):
    """Same X1, X2, Y in all five conditions (same weights, functions, noise draws); five features each."""
    C={"control":(["X1","X2","N1","N2","N3"],[]),"common effect of causes":(["X1","X2","L","N1","N2"],[("X1","L"),("X2","L")]),
       "effect of target":(["X1","X2","D","N1","N2"],[("Y","D")]),"D and L":(["X1","X2","D","L","N1"],[("Y","D"),("X1","L"),("X2","L")]),
       "combined":(["X1","X2","K","L","N1"],[("X1","K"),("Y","K"),("X1","L"),("X2","L")])}
    def __init__(s,cond,seed,nonlinear):
        r=np.random.default_rng([seed,int(nonlinear),4242]); A=[("X1","Y"),("X2","Y"),("X1","K"),("Y","K"),("X1","L"),("X2","L"),("Y","D")]
        W={e:r.choice([-1,1])*r.uniform(.5,1.5) for e in A}; W[("Y","D")]=W[("Y","K")]; kinds=["tanh","sq","sin"] if nonlinear else ["lin"]; f={e:str(r.choice(kinds)) for e in A}; f[("Y","D")]=f[("Y","K")]
        s.F,ex=s.C[cond]; s.H=[]; s.E=A[:2]+ex; s.nodes=s.F+["Y"]; s.sigma=1.; s.g=nx.DiGraph(s.E); s.g.add_nodes_from(s.nodes); s.order=list(nx.lexicographical_topological_sort(s.g))
        s.w={e:W[e] for e in s.E}; s.f={e:f[e] for e in s.E}; s.noise=str(r.choice(["gauss","uniform","laplace"])); s.st={}; s._pop(np.random.default_rng([seed,1]))
    slot={"X1":0,"X2":1,"Y":2,"K":3,"D":3,"L":4,"N1":5,"N2":6,"N3":7}
    def _popeps(s,n,r):                                 # same calibration of X1, X2 and Y in all conditions
        z=r.integers(2**31); return {v:s._eps(n,np.random.default_rng([z,s.slot[v]])) for v in s.order}
    def sample(s,n,seed):
        V=s.run({v:s._eps(n,np.random.default_rng([seed,777,n,s.slot[v]])) for v in s.order}); return pd.DataFrame({k:V[k] for k in s.nodes})
def coll(cond,i,k):
    s=ColSCM(cond,i,i%2==1); df=s.sample(1000,1000*i+k); te=s.sample(1000,1000*i+k+500); gcm.util.general.set_random_seed(k); F=s.F; X=df[F].to_numpy(); Xe=te[F].to_numpy(); tot=np.array([s.total[j] for j in F])
    f=fit_model("gbm",X,df["Y"].to_numpy(),k); r2=float(r2_score(te["Y"],f.predict(Xe))); R=[]; N=s.nodes; g=s.obs_graph(); B=nx.to_numpy_array(g,nodelist=N).astype(int); c={}
    def add(me,a,**z): R.append(dict(cond=cond,scm=i,seed=k,method=me,r2=r2,**metrics(a,tot),share=json.dumps([round(float(x),4) for x in np.abs(a)/max(np.abs(a).sum(),1e-12)]),**z))
    add("SHAP-int",np.abs(shap_interventional(f,"gbm",X,Xe[:200],k)).mean(0)); add("SHAP-cond",np.abs(shap_conditional(f,X,Xe[:200])).mean(0)); add("GCM-true",gcm_effects(g,df,F,cache=c))
    for alg in ("PC","GES"):
        A=discover(alg,df[N].to_numpy()); add("GCM-"+alg,np.mean([gcm_effects(h,df,F,cache=c) for h in members(A,N)],0),shd=shd(A,B))
    return R
def mc(motif,i,k=0):
    s,df,F,tot=setup(motif,i,k); g=s.obs_graph(); N=sorted(g.nodes); R=[]; ref={}
    H=[("Repeat",g)]
    for a in N:
        for b in N:
            if a!=b and not g.has_edge(a,b) and not g.has_edge(b,a):
                h=g.copy(); h.add_edge(a,b); an=nx.ancestors(h,"Y")
                if nx.is_directed_acyclic_graph(h) and b in an|{"Y"}: H.append(("Added",h))       # only edges that can reach Y
    r=np.random.default_rng([i,7]); H=H[:1]+[H[1+z] for z in r.permutation(len(H)-1)[:4]]
    for m in (200,500,1000,4000):
        ref=gcm_effects(g,df,F,m=m)
        for kind,h in H:
            a=gcm_effects(h,df,F,m=m); R.append(dict(motif=motif,scm=i,m=m,kind=kind,prop=np.abs(a-ref).sum()/ref.sum(),tv=metrics(a,tot)["tv"],dtv=metrics(a,tot)["tv"]-metrics(ref,tot)["tv"]))
    return R
def nt(motif,i,k=0):
    s,df,F,tot=setup(motif,i,k); N=s.nodes; g=s.obs_graph(); B=nx.to_numpy_array(g,nodelist=N).astype(int); X=df[N].to_numpy(); X=(X-X.mean(0))/X.std(0); c={}; R=[]
    def rec(name,lam,thr,A,tv=True):
        G=nx.DiGraph(); G.add_nodes_from(N); G.add_edges_from((N[a],N[b]) for a,b in zip(*np.nonzero(A))); an=nx.ancestors(G,"Y")
        a=gcm_effects(G,df,F,cache=c) if tv else None
        R.append(dict(motif=motif,scm=i,data=name,lam=lam,thr=thr,shd=shd(A,B),f1=edge_f1(A,B),empty=not an,tv=metrics(a,tot)["tv"] if tv else np.nan))
    for lam in (.01,.05,.1):
        for thr in (.1,.2,.3): rec("standardized",lam,thr,notears(X,lam=lam,thr=thr))
    if i%2==0:                                              # linear SCMs: same weights and noise without standardization
        s.st={}; r=np.random.default_rng([1000*i+k,777,1000]); eps={v:s._eps(1000,r) for v in s.order}; V={}
        for v in s.order: V[v]=sum((s.w[(p,v)]*V[p] for p in s.g.predecessors(v)),0)+eps[v]
        rec("raw",.05,.2,notears(np.column_stack([V[v] for v in N])),tv=False)
        Z=np.column_stack([V[v] for v in N]); rec("raw, then standardized",.05,.2,notears((Z-Z.mean(0))/Z.std(0)),tv=False)
    return R
if __name__=="__main__":
    p=sys.argv[1]; n=int(sys.argv[2]) if len(sys.argv)>2 else N_SCM; full=[(m,i,k) for k in range(3) for m in MOTIFS for i in range(n)]
    J={"sign":(sign,full),"multi":(multi,full),"coll":(coll,[(c,i,k) for k in range(3) for c in ColSCM.C for i in range(n)]),"mc":(mc,[(m,i) for m in MOTIFS for i in range(min(n,20))]),"notears":(nt,[(m,i) for m in MOTIFS for i in range(n)])}[p]
    t=time.time(); X=Parallel(JOBS,batch_size=2)(delayed(J[0])(*j) for j in J[1]); pd.DataFrame([r for x in X for r in x]).to_csv(RES+p+".csv",index=False); print(p,len(J[1]),"jobs",round(time.time()-t),"s",flush=True)
