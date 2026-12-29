"""Classify the errors of every discovered graph (n=1000): missing, extra, reversed, undirected."""
import sys; import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from core import *
from joblib import Parallel, delayed
def job(m,i,k):
    s=SCM(m,i,i%2==1); df=s.sample(1000,1000*i+k); N=s.nodes; B=nx.to_numpy_array(s.obs_graph(),nodelist=N).astype(int); y=N.index("Y"); R=[]
    for alg in ("PC","GES","LiNGAM","NOTEARS"):
        A=discover(alg,df[N].to_numpy(),.05); c=dict(missing=0,extra=0,reversed=0,undirected=0,at_y=0,dir_err_y=0)
        for a in range(6):
            for b in range(a+1,6):
                p,t=(A[a,b],A[b,a]),(B[a,b],B[b,a])
                if p==t: continue
                kind="extra" if sum(t)==0 else "missing" if sum(p)==0 else "undirected" if sum(p)==2 else "reversed"
                c[kind]+=1
                if y in(a,b): c["at_y"]+=1
        R.append(dict(motif=m,scm=i,seed=k,method="GCM-"+alg,shd2=shd(A,B),**c))
    return R
R=Parallel(JOBS,batch_size=4)(delayed(job)(m,i,k) for m in MOTIFS for i in range(N_SCM) for k in range(3))
pd.DataFrame([r for x in R for r in x]).to_csv(RES+"errtypes.csv",index=False); print("ok")
