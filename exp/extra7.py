"""Checks of the twelfth revision. Usage: python extra7.py edges | cond | resitreg | tunnel <light-tunnel folder>
edges:    all graphs with one wrong edge again, but with the same noise draws for all interventions (common random numbers); TV distance, MAE, regret
cond:     conditional SHAP with a more flexible estimate of E[f(X)|X_S]: gradient boosting instead of a cubic polynomial (first seed)
resitreg: sign and regret for RESIT
tunnel:   SHAP in the light tunnel for three model families"""
import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from extra5 import *
from extra3 import shap_ends
def crn_curves(g,df,F,c,seed,m=200):
    """centred response curves under g. c: cache of fitted mechanisms. The m noise draws of a variable are the same for all features, quantiles and graphs."""
    out=np.zeros((len(F),GRID)); anc=nx.ancestors(g,"Y")
    if not anc: return out
    key=("g",)+tuple(sorted(e for e in g.edges if e[1] in anc|{"Y"}))
    if key in c: return c[key]
    order=[v for v in nx.topological_sort(g) if v in anc or v=="Y"]; M={}
    for v in order:
        pa=tuple(sorted(g.predecessors(v))); k=(v,pa)
        if k not in c:
            ix=c.setdefault(("ix",v),np.random.default_rng([seed,sorted(df.columns).index(v)]).choice(len(df),m)); y=df[v].to_numpy()
            if pa: f=add_model(df[list(pa)].to_numpy(),y); c[k]=(f,(y-f.predict(df[list(pa)].to_numpy()))[ix])
            else: c[k]=(None,y[ix])
        M[v]=(pa,)+c[k]
    for i,j in enumerate(F):
        if j not in anc: continue
        V={}
        for v in order:
            pa,f,e=M[v]
            if v==j: V[v]=np.repeat(np.quantile(df[j],Q),m); continue
            V[v]=np.tile(e,GRID)+(f.predict(np.column_stack([V[p] for p in pa])) if pa else 0)
        z=V["Y"].reshape(GRID,m).mean(1); out[i]=z-z.mean()
    c[key]=out; return out
def edges(m,i,k):
    s,df,F,tot=setup(m,i,k); T2=true_curves(s); g=s.obs_graph(); c={}; R=[]; ref=crn_curves(g,df,F,c,i*10+k); e0=eff(ref)
    for t,e,h in [("None","",g)]+singles(g):
        C=crn_curves(h,df,F,c,i*10+k); a=eff(C); R.append(dict(motif=m,scm=i,seed=k,kind=t,edge="->".join(e) if e else "",at_y="Y" in e,tv=metrics(a,tot)["tv"],mae=np.abs(a-tot).mean(),regret=decide(C[:,LO],C[:,HI],T2),delta=np.abs(a-e0).sum()/e0.sum(),empty=empty(a)))
    return R
def cond_gbm(f,Xtr,Xe):
    d=Xe.shape[1]; ft=f.predict(Xtr); v=np.empty((2**d,len(Xe))); v[0]=ft.mean(); v[-1]=f.predict(Xe)
    for b,S in enumerate(subsets(d)):
        if 0<len(S)<d: v[b]=GradientBoostingRegressor(n_estimators=100,max_depth=3,learning_rate=.08,subsample=.8,random_state=0).fit(Xtr[:,list(S)],ft).predict(Xe[:,list(S)])
    return shapley_from_v(v,d)
def cond(m,i,k=0):
    s=SCM(m,i,i%2==1); df,X,Xe,_=data(s,i,k); tot=np.array([s.total[j] for j in s.F]); f=fit_model("gbm",X,df["Y"].to_numpy(),k); b=dict(motif=m,scm=i,seed=k,nonlinear=i%2)
    return [row(b,n,np.abs(p).mean(0),tot) for n,p in(("polynomial",shap_conditional(f,X,Xe[:200])),("boosting",cond_gbm(f,X,Xe[:200])),("interventional",shap_interventional(f,"gbm",X,Xe[:200],k)))]
def resitreg(m,i,k):
    s,df,F,tot=setup(m,i,k); T2=true_curves(s); ts=T2[:,1]-T2[:,0]; big=np.abs(ts)>.1; N=s.nodes; X=df[N].to_numpy(); X=(X-X.mean(0))/X.std(0); L=members(resit_graph(X,.01),N); Z=[curves(h,df,F) for h in L]; C=np.mean(Z,0); a=np.mean([eff(z) for z in Z],0); d=C[:,HI]-C[:,LO]
    return [dict(motif=m,scm=i,seed=k,nonlinear=i%2,tv=metrics(a,tot)["tv"],mae=np.abs(a-tot).mean(),regret=decide(C[:,LO],C[:,HI],T2),sign_wrong=float((d[big]*ts[big]<0).mean()))]
def tunnel():
    d0=sys.argv[2:]; sys.argv=[sys.argv[0]]+d0; import chamber as ch; A=ch.load(); R=[]
    for k in range(3):
        for y in ch.SE:
            for S in ch.SE:
                if S[-1]==y[-1]: continue
                F=ch.C+["current",S]; H=A.iloc[4000:]; tr,te=A.iloc[1000*k:1000*(k+1)],A.iloc[3000:4000]; mu,sd=tr[F+[y]].mean(),tr[F+[y]].std(); tr,te=(tr[F+[y]]-mu)/sd,(te[F+[y]]-mu)/sd; T0=np.array([ch.truth((H[F+[y]]-mu)/sd,f,y)[0] if f in ch.C else 0. for f in F])
                for cond in("sensors","hidden"):
                    T=T0.copy(); X,Xe=tr[F].to_numpy(),te[F].to_numpy(); Y=tr[y].to_numpy()
                    if cond=="hidden": q=int(T0.argmax()); r=np.random.default_rng([k,ch.SE.index(y),ch.SE.index(S)]); X[:,q]=r.normal(size=len(X)); Xe[:,q]=r.normal(size=len(Xe)); T[q]=0.      # as in chamber.py
                    for n,kind,f in(("boosting","gbm",fit_model("gbm",X,Y,k)),("additive splines","add",add_model(X,Y)),("MLP","mlp",fit_model("mlp",X,Y,k))):
                        a=np.abs(shap_interventional(f,kind,X,Xe[:200],k)).mean(0); R.append(dict(cond=cond,seed=k,target=y,sensor=S,model=n,tv=metrics(a,T)["tv"],false=a[T==0].sum()/a.sum(),share_S=a[4]/a.sum(),r2=r2_score(te[y],f.predict(Xe))))
    pd.DataFrame(R).to_csv(RES+"tunnel_models.csv",index=False)
if __name__=="__main__":
    p=sys.argv[1]; t=time.time()
    if p=="tunnel": tunnel()
    else:
        f={"edges":edges,"cond":cond,"resitreg":resitreg}[p]; J=[(m,i,k) for k in range(1 if p=="cond" else 3) for m in MOTIFS for i in range(N_SCM)]
        X=Parallel(JOBS,batch_size=1)(delayed(f)(*j) for j in J); pd.DataFrame([r for x in X for r in x]).to_csv(RES+{"edges":"edges_crn","cond":"cond_check","resitreg":"resit_regret"}[p]+".csv",index=False)
    print(p,round(time.time()-t),"s")
