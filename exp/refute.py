import sys; import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from core import *
from joblib import Parallel, delayed
from dowhy import CausalModel
def job(m,sid):
    s=SCM(m,sid,False); df=s.sample(1000,1000*sid); g=s.obs_graph(); np.random.seed(sid)
    t=max((j for j in s.F if s.total[j]>0 and (j,"Y") in g.edges),key=lambda j:s.total[j],default=None)
    if t is None: return None
    gml=nx.DiGraph(g)
    cm=CausalModel(df,t,"Y",graph=gml); q=cm.identify_effect(proceed_when_unidentifiable=True); e=cm.estimate_effect(q,method_name="backdoor.linear_regression")
    k=dict(num_simulations=20,show_progress_bar=False)
    a=cm.refute_estimate(q,e,method_name="placebo_treatment_refuter",placebo_type="permute",**k)
    b=cm.refute_estimate(q,e,method_name="random_common_cause",**k); c=cm.refute_estimate(q,e,method_name="data_subset_refuter",subset_fraction=.8,**k)
    # signed true total effect (linear SCM): slope of E[Y|do(t)]
    r=np.random.default_rng(sid); ep={v:s._eps(40000,r) for v in s.order}; y1=s.run(ep,do={t:np.full(40000,1.)})["Y"].mean(); y0=s.run(ep,do={t:np.zeros(40000)})["Y"].mean()
    return dict(motif=m,scm=sid,t=t,true=y1-y0,est=e.value,placebo=a.new_effect,rcc=b.new_effect,subset=c.new_effect)
if __name__=="__main__":
    R=[x for x in Parallel(JOBS)(delayed(job)(m,i) for m in MOTIFS for i in range(0,N_SCM,2)) if x]; d=pd.DataFrame(R); d.to_csv(RES+"refute.csv",index=False)
    for c in ("placebo","rcc","subset"): d["r_"+c]=(d[c]-(0 if c=="placebo" else d.est)).abs()
    d["err"]=(d.est-d.true).abs(); print(d.groupby("motif")[["err","r_placebo","r_rcc","r_subset"]].agg(["mean"]).round(3), len(d))
