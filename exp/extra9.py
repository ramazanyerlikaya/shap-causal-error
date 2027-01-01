"""Checks of the sixteenth revision. Usage: python extra9.py edges | refx1 | tunnel <light-tunnel folder> | splines <light-tunnel folder>
edges:  all graphs with one wrong edge as in extra7.py (common random numbers), but every mechanism of the GCM is gradient boosting
        with the settings of the predictive model instead of a ridge regression on splines; TV distance, MAE, regret
refx1:  the refutation tests of refute.py and extra6.py in the latent motif, applied to X1, the feature that shares a hidden cause with Y
tunnel: edges that the discovery algorithms report for the light tunnel with a hidden color
splines: interventional SHAP for an additive spline model in the three conditions of the light tunnel, with regret"""
import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import extra7; from extra7 import *
def boosted(X,y): return fit_model("gbm",X,y,0)
def edges_gbm(m,i,k):
    extra7.add_model=boosted                       # crn_curves looks the regression model up under this name
    return extra7.edges(m,i,k)
def refx1(i,lin):
    s=SCM("latent",i,i%2==1); g=s.obs_graph(); j="X1"; F=s.F; q=F.index(j); R=dict(scm=i,nonlinear=i%2,estimator="linear regression" if lin else "GCM",strongest=max(g.predecessors("Y"),key=lambda p:s.direct[p])==j)
    if lin:
        from dowhy import CausalModel
        df=s.sample(1000,1000*i); np.random.seed(i); cm=CausalModel(df,j,"Y",graph=nx.DiGraph(g)); e0=cm.identify_effect(proceed_when_unidentifiable=True); e=cm.estimate_effect(e0,method_name="backdoor.linear_regression"); k=dict(num_simulations=20,show_progress_bar=False)
        pl=cm.refute_estimate(e0,e,method_name="placebo_treatment_refuter",placebo_type="permute",**k).new_effect; rc=cm.refute_estimate(e0,e,method_name="random_common_cause",**k).new_effect; su=cm.refute_estimate(e0,e,method_name="data_subset_refuter",subset_fraction=.8,**k).new_effect
        r=np.random.default_rng(i); ep={v:s._eps(40000,r) for v in s.order}; t=s.run(ep,do={j:np.full(40000,1.)})["Y"].mean()-s.run(ep,do={j:np.zeros(40000)})["Y"].mean(); est=e.value
    else:
        gcm.util.general.set_random_seed(i); df,X,Xe,_=data(s,i,0); r=np.random.default_rng([i,MOTIFS.index("latent"),61]); est=gcm_effects(g,df,F)[q]; a=df.copy(); a[j]=r.permutation(a[j].to_numpy()); pl=gcm_effects(g,a,F)[q]
        h=g.copy(); h.add_edges_from([("W",j),("W","Y")]); rc=gcm_effects(h,df.assign(W=r.normal(size=len(df))),F)[q]; su=gcm_effects(g,df.sample(frac=.8,random_state=i).reset_index(drop=True),F)[q]; t=s.total[j]
    return dict(R,true=t,est=est,placebo=pl,rcc=rc,subset=su)
def tunnel_job(ch,y,s,k):
    """data as in chamber.py with a hidden color
splines: interventional SHAP for an additive spline model in the three conditions of the light tunnel, with regret"""
    A=ch.load(); tr,H=A.iloc[1000*k:1000*(k+1)],A.iloc[4000:]; F=ch.C+["current",s]; mu,sd=tr[F+[y]].mean(),tr[F+[y]].std(); tr,H=[((z[F+[y]]-mu)/sd).rename(columns={y:"Y"}).reset_index(drop=True) for z in(tr,H)]
    hid=max(ch.C,key=lambda c:ch.truth(H,c,"Y")[0]); r=np.random.default_rng([k,ch.SE.index(y),ch.SE.index(s)]); tr[hid]=r.normal(size=len(tr)); N=F+["Y"]; seen=[c for c in ch.C if c!=hid]; out=[]
    for a in("PC","GES","LiNGAM"):
        G=discover(a,tr[N].to_numpy()); e=lambda p,q:int(G[N.index(p),N.index(q)]); o=dict(target=y,sensor=s,seed=k,hidden=hid,method=a)
        for n,v in(("current","current"),("sensor",s)): o[n+"_to_Y"]=e(v,"Y")*(1-e("Y",v)); o["Y_to_"+n]=e("Y",v)*(1-e(v,"Y")); o[n+"_Y_undirected"]=e(v,"Y")*e("Y",v)
        o["colors_to_Y"]=sum(e(c,"Y")*(1-e("Y",c)) for c in seen); out.append(o)
    return out
def spline_job(ch,y,s,k,cond):
    """data, reference effects and regret as in chamber.py"""
    A=ch.load(); tr,te,H=A.iloc[1000*k:1000*(k+1)],A.iloc[3000:4000],A.iloc[4000:]; i,j=y[-1],s[-1]; F=ch.C+([f"l_{i}1",f"l_{j}1"] if cond=="causes" else ["current",s]); cause=ch.C+[f"l_{i}1"]
    mu,sd=tr[F+[y]].mean(),tr[F+[y]].std(); tr,te,H=[((z[F+[y]]-mu)/sd).rename(columns={y:"Y"}).reset_index(drop=True) for z in(tr,te,H)]; tt={f:ch.truth(H,f,"Y") if f in cause else (0.,np.zeros(2)) for f in F}
    if cond=="hidden": hid=max(ch.C,key=lambda c:tt[c][0]); r=np.random.default_rng([k,ch.SE.index(y),ch.SE.index(s)]); tr[hid]=r.normal(size=len(tr)); te[hid]=r.normal(size=len(te)); tt[hid]=(0.,np.zeros(2))
    T=np.array([tt[f][0] for f in F]); T2=np.array([tt[f][1] for f in F]); X,Xe,Y=tr[F].to_numpy(),te[F].to_numpy()[:200],tr["Y"].to_numpy(); R=[]
    for n,kind,f in(("boosting","gbm",fit_model("gbm",X,Y,k)),("additive splines","add",add_model(X,Y))): p=shap_interventional(f,kind,X,Xe,k); P=shap_ends(p,Xe,X); R.append(dict(cond=cond,target=y,sensor=s,seed=k,model=n,tv=metrics(np.abs(p).mean(0),T)["tv"],regret=decide(P[:,0],P[:,1],T2)))
    return R
if __name__=="__main__":
    p=sys.argv[1]; t=time.time()
    if p=="edges":
        J=[(m,i,k) for k in range(int(os.environ.get("N_SEEDS",3))) for m in MOTIFS for i in range(N_SCM)]; X=Parallel(JOBS,batch_size=1)(delayed(edges_gbm)(*j) for j in J); pd.DataFrame([r for x in X for r in x]).to_csv(RES+"edges_gbm.csv",index=False)
    if p=="refx1": pd.DataFrame(Parallel(JOBS)([delayed(refx1)(i,True) for i in range(0,N_SCM,2)]+[delayed(refx1)(i,False) for i in range(N_SCM)])).to_csv(RES+"refute_x1.csv",index=False)
    if p=="tunnel":
        sys.argv=[sys.argv[0]]+sys.argv[2:]; import chamber as ch; J=[(y,s,k) for k in range(3) for y in ch.SE for s in ch.SE if s[-1]!=y[-1]]; X=[tunnel_job(ch,*j) for j in J]; pd.DataFrame([r for x in X for r in x]).to_csv(RES+"tunnel_graphs.csv",index=False)
    if p=="splines":
        sys.argv=[sys.argv[0]]+sys.argv[2:]; import chamber as ch; J=[(y,s,k,c) for k in range(3) for c in("causes","sensors","hidden") for y in ch.SE for s in ch.SE if s[-1]!=y[-1]]; X=[spline_job(ch,*j) for j in J]; pd.DataFrame([r for x in X for r in x]).to_csv(RES+"tunnel_splines.csv",index=False)
    print(p,round(time.time()-t),"s")
