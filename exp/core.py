"""Core library: motif SCMs, SHAP estimators, causal discovery and graph-based causal attribution."""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ.setdefault(v,"1")
import sys, itertools, math, warnings, logging
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; RES=str(ROOT/"res")+"/"; os.makedirs(RES,exist_ok=True)
N_SCM=int(os.environ.get("N_SCM",50)); JOBS=int(os.environ.get("JOBS",2))      # N_SCM=2 gives a quick trial run
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
import numpy as np, pandas as pd, networkx as nx
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler
import shap
from dowhy import gcm
gcm.config.disable_progress_bars()
from causallearn.search.ConstraintBased.PC import pc
from causallearn.search.ScoreBased.GES import ges
from causallearn.search.FCMBased import lingam
import scipy.optimize as sopt
from scipy.linalg import expm
from scipy.stats import spearmanr

MOTIFS = ["direct","confounding","latent","mediation","collider","mixed"]
GRID = 15          # intervention grid (marginal quantiles)

# ---------- 1. structural causal models -------------------------------------------------
FUN = {"lin": lambda x: x, "tanh": lambda x: np.tanh(1.5*x),
       "sq": lambda x: 0.6*x + 0.4*(x**2 - 1), "sin": lambda x: x + 0.6*np.sin(2*x)}

def motif_edges(m, rng):
    """returns (features, hidden, edges); the target is always 'Y'."""
    if m=="direct":      return ["X1","X2","X3","X4","N"], [], [("X1","Y"),("X2","Y"),("X3","Y"),("X4","Y")]
    if m=="confounding": return ["C","X1","X2","X3","N"], [], [("C","X1"),("C","X2"),("C","Y"),("X1","Y"),("X3","Y")]
    if m=="latent":      return ["X1","X2","X3","X4","N"], ["U"], [("U","X1"),("U","X2"),("U","Y"),("X1","Y"),("X3","Y"),("X4","Y")]
    if m=="mediation":   return ["X1","M1","X2","M2","N"], [], [("X1","M1"),("M1","Y"),("X1","Y"),("X2","M2"),("M2","Y")]
    if m=="collider":    return ["X1","X2","K","L","N"], [], [("X1","Y"),("X2","Y"),("X1","K"),("Y","K"),("X1","L"),("X2","L")]
    while True:                                   # mixed: random DAG with >=2 ancestors and >=1 non-ancestor
        F=["X1","X2","X3","X4","X5"]; o=list(rng.permutation(F+["Y"]))
        e=[(o[i],o[j]) for i in range(6) for j in range(i+1,6) if rng.random()<0.45]
        g=nx.DiGraph(e); g.add_nodes_from(F+["Y"]); k=len(nx.ancestors(g,"Y"))
        if 2<=k<=4: return F, [], [(str(a),str(b)) for a,b in e]

class SCM:
    """Additive-noise SCM, every node standardised while it is generated (internally standardised SCM)."""
    def __init__(s, motif, seed, nonlinear, sigma=1.0):
        r=np.random.default_rng([seed, MOTIFS.index(motif), int(nonlinear)])
        s.F,s.H,s.E=motif_edges(motif,r); s.nodes=s.F+["Y"]; s.sigma=sigma
        s.g=nx.DiGraph(s.E); s.g.add_nodes_from(s.nodes+s.H); s.order=list(nx.lexicographical_topological_sort(s.g))
        s.w={e: r.choice([-1,1])*r.uniform(.5,1.5) for e in s.E}
        kinds=["tanh","sq","sin"] if nonlinear else ["lin"]
        s.f={e: str(r.choice(kinds)) for e in s.E}
        s.noise=str(r.choice(["gauss","uniform","laplace"]))
        s.st={}; s._pop(r)
    def _eps(s,n,r):
        if s.noise=="gauss": return r.normal(size=n)
        if s.noise=="uniform": return r.uniform(-3**.5,3**.5,n)
        return r.laplace(0,2**-.5,n)
    def run(s, eps, do=None, fit=False):
        V={}
        for v in s.order:
            if do and v in do: V[v]=do[v]; continue
            pa=list(s.g.predecessors(v))
            x=sum((s.w[(p,v)]*FUN[s.f[(p,v)]](V[p]) for p in pa), 0) + (s.sigma if pa else 1.)*eps[v]
            if fit: s.st[v]=(x.mean(),x.std())
            V[v]=(x-s.st[v][0])/s.st[v][1]
        return V
    def _pop(s,r):
        n=60000; eps=s._popeps(n,r); V=s.run(eps,fit=True)
        q=(np.arange(GRID)+.5)/GRID; m=4000; s.total={}; s.direct={}
        for j in s.F:                             # T_j and D_j use the same 15 values gr of X_j
            gr=np.quantile(V[j],q)
            if j not in nx.ancestors(s.g,"Y"): s.total[j]=0.
            else:
                e2={v:np.tile(eps[v][:m],GRID) for v in s.order}
                y=s.run(e2,do={j:np.repeat(gr,m)})["Y"].reshape(GRID,m).mean(1); s.total[j]=float(np.abs(y-y.mean()).mean())
            if (j,"Y") in s.w:
                g=s.w[(j,"Y")]*FUN[s.f[(j,"Y")]](gr)/s.st["Y"][1]; s.direct[j]=float(np.abs(g-g.mean()).mean())
            else: s.direct[j]=0.
    def _popeps(s,n,r): return {v:s._eps(n,r) for v in s.order}
    def sample(s,n,seed):
        r=np.random.default_rng([seed,777,n]); V=s.run({v:s._eps(n,r) for v in s.order})
        return pd.DataFrame({k:V[k] for k in s.nodes})
    def obs_graph(s):
        g=nx.DiGraph([e for e in s.E if e[0] not in s.H]); g.add_nodes_from(s.nodes); return g

# ---------- 2. predictive models and SHAP -------------------------------------------------
def fit_model(kind,X,y,seed):
    if kind=="gbm": m=GradientBoostingRegressor(n_estimators=200,max_depth=3,learning_rate=.08,subsample=.8,random_state=seed)
    else: m=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(32,32),alpha=1e-2,early_stopping=len(X)>=500,max_iter=400,random_state=seed))
    return m.fit(X,y)

def subsets(d): return [tuple(i for i in range(d) if b>>i&1) for b in range(2**d)]
def shapley_from_v(v,d):
    """v: array [2^d, n]; exact Shapley values"""
    phi=np.zeros((v.shape[1],d)); W=[math.factorial(k)*math.factorial(d-k-1)/math.factorial(d) for k in range(d)]
    for b in range(2**d):
        k=bin(b).count("1")
        for j in range(d):
            if not b>>j&1: phi[:,j]+=W[k]*(v[b|1<<j]-v[b])
    return phi
def shap_interventional(f,kind,Xtr,Xe,seed,nbg=100):
    bg=Xtr[np.random.default_rng(seed).choice(len(Xtr),min(nbg,len(Xtr)),replace=False)]
    if kind=="gbm": return np.asarray(shap.TreeExplainer(f,data=bg,feature_perturbation="interventional").shap_values(Xe,check_additivity=False))
    d=Xe.shape[1]; v=np.empty((2**d,len(Xe)))
    for b,S in enumerate(subsets(d)):
        Z=np.tile(bg,(len(Xe),1)); 
        for j in S: Z[:,j]=np.repeat(Xe[:,j],len(bg))
        v[b]=f.predict(Z).reshape(len(Xe),-1).mean(1)
    return shapley_from_v(v,d)
def shap_conditional(f,Xtr,Xe):
    """v(S)=E[f(X)|X_S] by one regression per coalition (separate-regression estimator)"""
    d=Xe.shape[1]; ft=f.predict(Xtr); v=np.empty((2**d,len(Xe))); v[0]=ft.mean(); v[-1]=f.predict(Xe)
    for b,S in enumerate(subsets(d)):
        if 0<len(S)<d:
            S=list(S); lo,hi=np.quantile(Xtr[:,S],[.005,.995],axis=0)
            m=make_pipeline(StandardScaler(),PolynomialFeatures(3,include_bias=False),StandardScaler(),Ridge(1.)).fit(np.clip(Xtr[:,S],lo,hi),ft)
            v[b]=m.predict(np.clip(Xe[:,S],lo,hi))
    return shapley_from_v(v,d)

# ---------- 3. graph-based causal attribution (DoWhy-GCM) -----------------------------------
def spline(): 
    return gcm.ml.SklearnRegressionModel(make_pipeline(StandardScaler(),SplineTransformer(n_knots=5,degree=3,extrapolation="linear"),Ridge(1.)))
def fit_gcm(g,df):
    M=gcm.StructuralCausalModel(g)
    for v in g.nodes:
        M.set_causal_mechanism(v, gcm.AdditiveNoiseModel(spline()) if g.in_degree(v) else gcm.EmpiricalDistribution())
    gcm.fit(M,df); return M
def subgraph(g,keep):
    """induced subgraph in the node order of g. g.subgraph(set) can follow the order of the set, which changes between
    Python processes for text labels and with it the order of the random draws"""
    h=nx.DiGraph(); h.add_nodes_from(v for v in g if v in keep); h.add_edges_from((a,b) for a in h for b in g[a] if b in keep); return h
def gcm_effects(g,df,F,m=200,y="Y",cache=None):
    """T_j = E_x |E[Y|do(X_j=x)] - E_x' E[Y|do(X_j=x')]| under graph g"""
    out=np.zeros(len(F)); anc=nx.ancestors(g,y)
    if not anc: return out
    key=tuple(sorted(e for e in g.edges if e[1] in anc|{y}))
    if cache is not None and key in cache: return cache[key]
    sub=subgraph(g,anc|{y}); M=fit_gcm(sub,df[list(sub.nodes)]); q=(np.arange(GRID)+.5)/GRID
    for i,j in enumerate(F):
        if j in anc:
            z=np.repeat(np.quantile(df[j],q),m)
            it=iter(z)                                    # DoWhy maps the intervention row by row
            Y=gcm.interventional_samples(M,{j:lambda _,it=it:next(it)},num_samples_to_draw=GRID*m)[y].to_numpy().reshape(GRID,m).mean(1)
            out[i]=np.abs(Y-Y.mean()).mean()
    if cache is not None: cache[key]=out
    return out
def causal_shapley(f,g,df,F,Xe,seed,M=50):
    """Heskes et al. (2020): v(S)=E[f(X)|do(X_S=x_S)], sampled from the fitted GCM; symmetric weights.
    First version with independent draws for every coalition (method CausalSV in main.csv). The article reports graph_shapley in extra4.py,
    which uses the same draws for all coalitions and is therefore less noisy."""
    r=np.random.default_rng(seed); S0=fit_gcm(g,df); order=list(nx.topological_sort(g)); n=len(Xe)*M; d=len(F); v=np.empty((2**d,len(Xe)))
    res={}
    for x in order:
        pa=list(g.predecessors(x)); me=S0.causal_mechanism(x)
        srt=sorted(pa)
        res[x]=(srt,me,(df[x].to_numpy()-me.prediction_model.predict(df[srt].to_numpy()).ravel()) if pa else df[x].to_numpy())
    for b,S in enumerate(subsets(d)):
        V={}
        for x in order:
            if x in F and F.index(x) in S: V[x]=np.repeat(Xe[:,F.index(x)],M); continue
            srt,me,e=res[x]; ep=r.choice(e,n)
            V[x]=ep if not srt else me.prediction_model.predict(np.column_stack([V[p] for p in srt])).ravel()+ep
        v[b]=f.predict(np.column_stack([V[x] for x in F])).reshape(len(Xe),M).mean(1)
    return shapley_from_v(v,d)

# ---------- 4. causal discovery --------------------------------------------------------------
def adj_cl(G):
    g=G.graph; d=len(g); A=np.zeros((d,d),int)
    for i in range(d):
        for j in range(d):
            if i==j: continue
            if g[j,i]==1 and g[i,j]==-1: A[i,j]=1
            elif g[i,j]!=0 and g[i,j]==g[j,i]: A[i,j]=A[j,i]=1     # undirected (or conflicting) edge
    return A
def notears(X,lam=.05,thr=.2,max_iter=60,htol=1e-8):
    X=X-X.mean(0); n,d=X.shape; C=X.T@X/n; I=np.eye(d)
    adj=lambda w:(w[:d*d]-w[d*d:]).reshape(d,d)
    def func(w):
        W=adj(w); D=I-W; loss=.5*np.trace(D.T@C@D); GL=-C@D
        E=expm(W*W); h=np.trace(E)-d; Gh=E.T*W*2; G=GL+(rho*h+al)*Gh
        return loss+.5*rho*h*h+al*h+lam*w.sum(), np.concatenate([(G+lam).ravel(),(-G+lam).ravel()])
    w=np.zeros(2*d*d); rho,al,h=1.,0.,np.inf; bn=[(0,0) if i==j else (0,None) for _ in range(2) for i in range(d) for j in range(d)]
    for _ in range(max_iter):
        while rho<1e16:
            nw=sopt.minimize(func,w,jac=True,method="L-BFGS-B",bounds=bn).x; W=adj(nw); hn=np.trace(expm(W*W))-d
            if hn>.25*h: rho*=10
            else: break
        w,h=nw,hn; al+=rho*h
        if h<=htol or rho>=1e16: break
    W=adj(w); A=np.abs(W); t=thr
    while True:
        B=(A>t).astype(int)
        if nx.is_directed_acyclic_graph(nx.DiGraph(B)): return B
        t=A[A>t].min()
def discover(alg,X,alpha=.05):
    X=(X-X.mean(0))/X.std(0)
    if alg=="PC":  return adj_cl(pc(X,alpha=alpha,show_progress=False).G)
    if alg=="GES": return adj_cl(ges(X)["G"])
    if alg=="LiNGAM":
        m=lingam.DirectLiNGAM(random_state=0); m.fit(X); return (np.abs(m.adjacency_matrix_.T)>.1).astype(int)
    return notears(X)
def shd(A,B):
    d=len(A); return sum((A[i,j],A[j,i])!=(B[i,j],B[j,i]) for i in range(d) for j in range(i+1,d))
def edge_f1(A,B):
    """directed edges; an undirected edge counts as half in each direction"""
    P=np.where((A==1)&(A.T==1),.5,A.astype(float)); tp=(P*B).sum(); p=P.sum(); t=B.sum()
    return 0. if tp==0 else 2*tp/(p+t)
def break_cycles(A):
    """remove one directed edge of every directed cycle that is found; undirected edges are kept"""
    A=A.copy()
    while True:
        try: c=nx.find_cycle(nx.DiGraph(A*(1-A.T)))
        except nx.NetworkXNoCycle: return A
        A[c[-1][0],c[-1][1]]=0
def extensions(A,limit=15,draws=20000,seed=0):
    """All distinct acyclic orientations of the undirected edges of A. Returns (list, status, searched completely).
    status: valid = no v-structure beyond those of A; new v-structure = acyclic, but only with additional v-structures; cycle = none exists."""
    d=len(A); U=[(i,j) for i in range(d) for j in range(i+1,d) if A[i,j] and A[j,i]]; D=A*(1-A.T); adj=(A+A.T)>0
    if not nx.is_directed_acyclic_graph(nx.DiGraph(D)): return [],"cycle",True
    vs=lambda B:{(i,j,k) for j in range(d) for i in range(d) for k in range(i+1,d) if B[i,j] and B[k,j] and not adj[i,k]}
    full=len(U)<=limit; ok=[]; ac=[]; base=vs(D)
    C=itertools.product([0,1],repeat=len(U)) if full else map(tuple,np.unique(np.random.default_rng(seed).integers(0,2,(draws,len(U))),axis=0))
    for c in C:
        B=D.copy()
        for (i,j),o in zip(U,c): B[(i,j) if o==0 else (j,i)]=1
        if nx.is_directed_acyclic_graph(nx.DiGraph(B)): (ok if vs(B)==base else ac).append(B)
    return (ok,"valid",full) if ok else (ac,"new v-structure",full)
def members(A,names,cap=12,seed=0,info=False):
    """at most cap distinct DAGs compatible with a (possibly partial) graph"""
    L,st,full=extensions(A,seed=seed); status=st
    if st=="cycle": A2=break_cycles(A); L,_,full=extensions(A2,seed=seed)
    n=len(L)
    if n>cap: L=[L[i] for i in np.random.default_rng(seed).choice(n,cap,replace=False)]
    out=[]
    for B in L:
        g=nx.DiGraph(); g.add_nodes_from(names); g.add_edges_from((names[i],names[j]) for i,j in zip(*np.nonzero(B))); out.append(g)
    assert out and len({frozenset(g.edges) for g in out})==len(out)
    if info:
        und=int(((A==1)&(A.T==1)).sum()//2); return out,dict(undirected=und,status=status,complete=full,candidates=n,used=len(out),edges=int(((A+A.T)>0).sum()//2),edges_kept=out[0].number_of_edges(),members=";".join("|".join(sorted(f"{a}>{b}" for a,b in g.edges)) for g in out))
    return out

# ---------- 5. metrics -------------------------------------------------------------------------
def empty(a): return bool(np.abs(np.asarray(a,float)).sum()<1e-12)      # no effect at all; TV=1 can also occur for a nonzero vector
def metrics(a,t):
    a=np.abs(np.asarray(a,float)); t=np.asarray(t,float); o={}
    if empty(a): return dict(rho=0.,tv=1.,false=np.nan,top1=0.)
    p,q=a/a.sum(),t/t.sum(); r=spearmanr(a,t).statistic if np.ptp(a)>0 else 0.
    return dict(rho=float(r),tv=float(.5*np.abs(p-q).sum()),false=float(p[t==0].sum()) if (t==0).any() else np.nan,top1=float(a.argmax()==t.argmax()))
