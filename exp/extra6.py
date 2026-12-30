"""Checks of the eleventh revision. Usage: python extra6.py refgcm | fci | truthcheck <light-tunnel folder>
refgcm:  three refutation tests applied to the GCM itself (true graph, strongest direct cause of Y, all 300 SCMs, first seed)
fci:     what FCI, which allows for hidden common causes, reports about the pairs (feature, Y) in the latent motif and with a hidden confounder
truthcheck: light tunnel, reference effects from quantile bins instead of splines, and linearity of the relations"""
import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from extra4 import *
def refgcm(m,i,k=0):
    s=SCM(m,i,i%2==1); df,X,Xe,_=data(s,i,k); F=s.F; g=s.obs_graph(); P=[p for p in g.predecessors("Y")]; j=max(P,key=lambda p:s.direct[p]); q=F.index(j); r=np.random.default_rng([i,MOTIFS.index(m),61])
    T=gcm_effects(g,df,F)[q]; a=df.copy(); a[j]=r.permutation(a[j].to_numpy()); pl=gcm_effects(g,a,F)[q]
    b=df.assign(W=r.normal(size=len(df))); h=g.copy(); h.add_edges_from([("W",j),("W","Y")]); rc=gcm_effects(h,b,F)[q]; su=gcm_effects(g,df.sample(frac=.8,random_state=i).reset_index(drop=True),F)[q]; rep=gcm_effects(g,df,F)[q]
    return [dict(motif=m,scm=i,feature=j,true=s.total[j],est=T,placebo=pl,rcc=rc,subset=su,repeat=rep)]
def mark(G,a,b):
    """causal-learn: G[b,a] is the mark at b, G[a,b] the mark at a (1 arrow, -1 tail, 2 circle). Edge a-b seen from a to b"""
    x,y=G[a,b],G[b,a]
    if x==0 and y==0: return "none"
    return {-1:"-",1:"<",2:"o"}[x]+"-"+{-1:"-",1:">",2:"o"}[y]
def fci_job(c,i,k):
    from causallearn.search.ConstraintBased.FCI import fci
    m="latent" if c=="latent" else "confounding"; s=SCM(m,i,i%2==1); df=s.sample(1000,1000*i+k); N=[v for v in s.nodes if not(c=="hidden" and v=="C")]; Z=df[N].to_numpy(); Z=(Z-Z.mean(0))/Z.std(0)
    G=fci(Z,"fisherz",.05,verbose=False,show_progress=False)[0].graph; y=N.index("Y"); D={a:discover(a,df[N].to_numpy()) for a in("PC","GES")}; R=[]
    for f in N[:-1]:
        z=N.index(f); e=mark(G,z,y); R.append(dict(cond=c,scm=i,seed=k,nonlinear=i%2,feature=f,cause=s.total[f]>0,fci=e,**{a:("none" if not(A[z,y] or A[y,z]) else "o-o" if A[z,y] and A[y,z] else "-->" if A[z,y] else "<--") for a,A in D.items()}))
    return R
def truthcheck():
    d0=sys.argv[2:]; sys.argv=[sys.argv[0]]+d0; import chamber as ch; H=ch.load().iloc[4000:].reset_index(drop=True); R=[]
    for y in ch.SE:
        for x in ch.C+[f"l_{y[-1]}1"]:
            sd=H[y].std(); sp=ch.truth(H,x,y)[0]/sd; q=pd.qcut(H[x],15,labels=False,duplicates="drop"); w=H[y].groupby(q).mean(); n=H[y].groupby(q).size(); bi=np.average(np.abs(w-np.average(w,weights=n)),weights=n)/sd; R.append(dict(y=y,x=x,spline=sp,bins=bi))
    d=pd.DataFrame(R); L=[]
    from sklearn.linear_model import LinearRegression
    from scipy.stats import kurtosis
    A=ch.load(); tr,te=A.iloc[:1000],A.iloc[3000:4000]; P=ch.C+["l_11","l_21","l_31"]
    for y in ch.SE+["current"]:
        li=make_pipeline(StandardScaler(),LinearRegression()).fit(tr[P],tr[y]); ad=add_model(tr[P].to_numpy(),tr[y].to_numpy()); r=te[y]-ad.predict(te[P].to_numpy()); L.append(dict(y=y,r2_linear=r2_score(te[y],li.predict(te[P])),r2_additive=r2_score(te[y],ad.predict(te[P].to_numpy())),kurt=kurtosis(r),cor_abs_res_level=np.corrcoef(np.abs(r),ad.predict(te[P].to_numpy()))[0,1]))
    d.to_csv(RES+"truthcheck.csv",index=False); pd.DataFrame(L).to_csv(RES+"tunnel_linear.csv",index=False)
if __name__=="__main__":
    p=sys.argv[1]; t=time.time()
    if p=="truthcheck": truthcheck()
    else:
        J=[(m,i) for m in MOTIFS for i in range(50)] if p=="refgcm" else [(c,i,k) for c in("latent","hidden") for k in range(3) for i in range(50)]
        X=Parallel(JOBS,batch_size=1)(delayed({"refgcm":refgcm,"fci":fci_job}[p])(*j) for j in J); pd.DataFrame([r for x in X for r in x]).to_csv(RES+p+".csv",index=False)
    print(p,round(time.time()-t),"s")
