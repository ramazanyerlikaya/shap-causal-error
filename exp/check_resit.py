"""Agreement of resit_graph() in extra5.py with the RESIT class of the lingam package 1.13.0 on 36 data sets (three linear and three nonlinear SCMs
of every motif, first seed, n=1000). Only two files of the wheel are used: python check_resit.py <folder of the unpacked wheel>"""
import sys, os, types, importlib.util; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from extra5 import *
W=sys.argv[1]; pk=types.ModuleType("lg"); pk.__path__=[W+"/lingam"]; sys.modules["lg"]=pk; b=types.ModuleType("lg.base"); b._BaseLiNGAM=object; sys.modules["lg.base"]=b
for n in("hsic","resit"): sp=importlib.util.spec_from_file_location("lg."+n,f"{W}/lingam/{n}.py"); m=importlib.util.module_from_spec(sp); sys.modules["lg."+n]=m; sp.loader.exec_module(m)
class Reg:
    def fit(s,X,y): s.m=add_model(X,np.ravel(y)); return s
    def predict(s,X): return s.m.predict(X)
R=[]
for mo in MOTIFS:
    for i in range(6):
        s=SCM(mo,i,i%2==1); X=s.sample(1000,1000*i)[s.nodes].to_numpy(); X=(X-X.mean(0))/X.std(0)
        for al in(.01,.05):
            c=object.__new__(m.RESIT); c._reg=Reg(); c._alpha=al; c._Aknw=None; c.fit(X); B=(c._adjacency_matrix.T>0).astype(int); A=resit_graph(X,al); R.append(dict(motif=mo,scm=i,alpha=al,diff=shd(A,B)))
d=pd.DataFrame(R); d.to_csv(RES+"check_resit.csv",index=False); print(len(d),"comparisons, identical",(d["diff"]==0).sum(),"mean",d["diff"].mean(),"max",d["diff"].max())
