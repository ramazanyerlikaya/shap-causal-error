"""Check of the thirteenth revision: regret in the mediation motif when the mediators cannot be changed. Usage: python extra8.py"""
import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from extra7 import *
def job(i,k):
    s,df,F,tot=setup("mediation",i,k); T2=true_curves(s); te=s.sample(1000,1000*i+k+500); X=df[F].to_numpy(); Xe=te[F].to_numpy()[:200]; N=s.nodes; f=fit_model("gbm",X,df["Y"].to_numpy(),k); up=[q for q,x in enumerate(F) if not x.startswith("M")]; R=[]
    L=[("SHAP-int",shap_ends(shap_interventional(f,"gbm",X,Xe,k),Xe,X)),("SHAP-cond",shap_ends(shap_conditional(f,X,Xe),Xe,X))]
    for n,H in [("GCM-true",[s.obs_graph()])]+[("GCM-"+a,members(discover(a,df[N].to_numpy()),N)) for a in("PC","GES")]: C=np.mean([crn_curves(h,df,F,{},i*10+k) for h in H],0); L.append((n,C[:,[LO,HI]]))
    for n,P in L: R.append(dict(scm=i,seed=k,method=n,regret_all=decide(P[:,0],P[:,1],T2),regret_upstream=decide(P[up,0],P[up,1],T2[up]),chance_upstream=float(T2[up].max()-T2[up].mean()),features="|".join(F[q] for q in up)))
    return R
if __name__=="__main__":
    X=Parallel(JOBS,batch_size=1)(delayed(job)(i,k) for k in range(3) for i in range(N_SCM)); pd.DataFrame([r for x in X for r in x]).to_csv(RES+"upstream.csv",index=False)
