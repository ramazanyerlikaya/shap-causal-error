"""Real data with measured interventions: light tunnel of the Causal Chambers (Gamella et al., 2025), data set lt_interventions_standard_v1 (CC BY 4.0).
Usage: python chamber.py <folder with the csv files>   (default: data/lt_interventions_standard_v1)
The design was fixed before any result was seen:
- uniform_reference: 10,000 measurements in which all light settings are set at random and independently. The effect of a setting on a sensor is
  therefore E[Y|x]; it is estimated on 6,000 held-out rows. Sensors have no effect on each other (published ground-truth graph, checked in `checks`).
- target Y: each of the six light sensors (ir_1 ... vis_3). S: each of the four light sensors at another position. 24 pairs, three disjoint training sets of 1,000 rows.
- causes:  red, green, blue, one lamp next to Y (cause) and one lamp next to S (no effect).
- sensors: red, green, blue, current, S. The last two share the causes of Y and have no effect on it.
- hidden:  as sensors, but the color with the largest effect on Y is replaced by independent noise.
All variables are standardized with the training data. Methods and settings as in the simulation (core.py, extra5.py)."""
import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from extra5 import *
from extra3 import shap_ends
D=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"data"/"lt_interventions_standard_v1"; C=["red","green","blue"]; SE=["ir_1","ir_2","ir_3","vis_1","vis_2","vis_3"]
rd=lambda e:pd.read_csv(D/f"{e}.csv")
def load(): return rd("uniform_reference").iloc[np.random.default_rng(0).permutation(10000)].reset_index(drop=True)
def truth(H,x,y):
    """curve E[Y|do(x)] on the marginal quantiles and at the 10% and 90% quantile, from randomized rows"""
    m=add_model(H[[x]].to_numpy(),H[y].to_numpy()); c=m.predict(np.quantile(H[x],Q)[:,None]); z=m.predict(np.quantile(H[x],[.1,.9])[:,None]); return np.abs(c-c.mean()).mean(),z-c.mean()
def job(y,s,k,cond):
    A=load(); tr,te,H=A.iloc[1000*k:1000*(k+1)],A.iloc[3000:4000],A.iloc[4000:]; i,j=y[-1],s[-1]; F0=C+([f"l_{i}1",f"l_{j}1"] if cond=="causes" else ["current",s]); cause=C+[f"l_{i}1"]
    mu,sd=tr[F0+[y]].mean(),tr[F0+[y]].std(); tr,te,H=[((z[F0+[y]]-mu)/sd).rename(columns={y:"Y"}).reset_index(drop=True) for z in(tr,te,H)]
    tt={f:truth(H,f,"Y") if f in cause else (0.,np.zeros(2)) for f in F0}; tt0={c:tt[c][0] for c in C}; g=nx.DiGraph(); g.add_nodes_from(F0+["Y"]); g.add_edges_from([(f,"Y") for f in F0 if f in cause]); hid=""
    if cond!="causes": g.add_edges_from([(c,v) for c in C for v in("current",s)])
    F=list(F0)
    if cond=="hidden":
        hid=max(C,key=lambda c:tt[c][0]); r=np.random.default_rng([k,SE.index(y),SE.index(s)]); tr[hid]=r.normal(size=len(tr)); te[hid]=r.normal(size=len(te)); g.remove_node(hid); g.add_node(hid); tt[hid]=(0.,np.zeros(2))      # the column keeps its place and now holds noise
    gcm.util.general.set_random_seed(k); tot=np.array([tt[f][0] for f in F]); T2=np.array([tt[f][1] for f in F]); df=tr[F+["Y"]]; X=df[F].to_numpy(); Xe=te[F].to_numpy(); yy=df["Y"].to_numpy(); b=dict(cond=cond,target=y,sensor=s,seed=k,hidden=hid); R=[]
    top=max(C,key=lambda c:tt0[c]) if cond!="causes" else ""; keep=[q for q,f in enumerate(F) if f!=top]      # tv4: the four features shared by `sensors` and `hidden`, without the strongest color in both
    def add(me,a,P=None,**z): R.append(row(b,me,a,tot,tv4=metrics(np.asarray(a)[keep],tot[keep])["tv"],regret=decide(P[:,0],P[:,1],T2) if P is not None else np.nan,truth=json.dumps(tot.round(5).tolist()),**z))
    f=fit_model("gbm",X,yy,k); r2=float(r2_score(te["Y"],f.predict(Xe))); p1=shap_interventional(f,"gbm",X,Xe[:200],k); p2=shap_conditional(f,X,Xe[:200]); add("SHAP-int",np.abs(p1).mean(0),shap_ends(p1,Xe[:200],X),r2=r2); add("SHAP-cond",np.abs(p2).mean(0),shap_ends(p2,Xe[:200],X))
    c,o=graph_shapley(f,g,df,F,Xe[:200],k); add("Causal Shapley",c); add("do-Shapley",o); ca={}; z=curves(g,df,F,cache=ca); add("GCM-true",eff(z),z[:,[LO,HI]])
    N=F+["Y"]; B=nx.to_numpy_array(g,nodelist=N).astype(int); Z=df[N].to_numpy(); Z=(Z-Z.mean(0))/Z.std(0)
    for alg in("PC","GES","LiNGAM","NOTEARS","RESIT"):
        G=resit_graph(Z,.01) if alg=="RESIT" else discover(alg,df[N].to_numpy()); L=[curves(h,df,F,cache=ca) for h in members(G,N)]; z=np.mean(L,0); add("GCM-"+alg,np.mean([eff(l) for l in L],0),z[:,[LO,HI]],shd=shd(G,B),f1=edge_f1(G,B))
    if cond=="sensors":
        for t,e,h in singles(g): add("error",eff(curves(h,df,F,cache=ca)),kind=t,edge="->".join(e),at_y="Y" in e)
    return R
def checks():
    A=rd("uniform_reference"); R=[]; T=[]
    for s in SE+["current"]:
        for e in(["uniform_osr_c_strong","uniform_v_c_strong"] if s=="current" else [f"uniform_t_{s}_strong"]+[f"uniform_diode_{s}_{'mid' if s[:3]=='vis' else 'strong'}"]):
            I=rd(e)
            for y in SE+["current"]: R.append(dict(changed=s,exp=e,y=y,own=y==s,shift=(I[y].mean()-A[y].mean())/A[y].std(),se=np.sqrt(1/len(I)*(I[y].var()/A[y].var())+1/len(A)),sd_ratio=I[y].std()/A[y].std()))
    H=load().iloc[4000:]
    for y in SE:
        for c in C: I=rd(f"uniform_{c}_mid"); T.append(dict(y=y,color=c,shift=(I[y].mean()-A[y].mean())/A[y].std(),effect=truth(H,c,y)[0]/A[y].std(),dx=(I[c].mean()-A[c].mean())/A[c].std()))
    # a light setting predicted from the sensors: accurate, although no sensor has an effect on it
    B=load(); z=[]
    for c in C:
        F=[x for x in C if x!=c]+["current","ir_1","vis_2"]; f=fit_model("gbm",B.iloc[:1000][F].to_numpy(),B.iloc[:1000][c].to_numpy(),0); z.append(dict(target=c,r2=r2_score(B.iloc[3000:4000][c],f.predict(B.iloc[3000:4000][F].to_numpy()))))
    pd.DataFrame(R).to_csv(RES+"chamber_checks.csv",index=False); pd.DataFrame(T).to_csv(RES+"chamber_colors.csv",index=False); pd.DataFrame(z).to_csv(RES+"chamber_reverse.csv",index=False)
if __name__=="__main__":
    t=time.time(); checks(); J=[(y,s,k,c) for k in range(3) for c in("causes","sensors","hidden") for y in SE for s in SE if s[-1]!=y[-1]]; X=Parallel(JOBS,batch_size=1)(delayed(job)(*j) for j in J); pd.DataFrame([r for x in X for r in x]).to_csv(RES+"chamber.csv",index=False); print("chamber",len(J),"jobs",round(time.time()-t),"s")
