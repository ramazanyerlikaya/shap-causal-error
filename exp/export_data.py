"""Writes the synthetic data as CSV files. Without arguments: one linear and one nonlinear SCM per motif (the sample in data/synthetic_sample).
    python exp/export_data.py all      all 300 SCMs with three seeds, n=1000 (900 files, into data/synthetic_all)"""
import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from core import *
full="all" in sys.argv; O=ROOT/"data"/("synthetic_all" if full else "synthetic_sample"); O.mkdir(parents=True,exist_ok=True); R=[]
for m in MOTIFS:
    for i in range(50 if full else 2):
        s=SCM(m,i,i%2==1)
        for k in range(3 if full else 1):
            f=f"{m}_scm{i:02d}_seed{k}.csv"; s.sample(1000,1000*i+k)[s.F+["Y"]].to_csv(O/f,index=False,float_format="%.6f")
            R+=[dict(file=f,motif=m,scm=i,seed=k,linear=i%2==0,feature=j,total_effect=round(s.total[j],6),direct_effect=round(s.direct[j],6),true_edges=" ".join(f"{a}->{b}" for a,b in s.obs_graph().edges)) for j in s.F]
pd.DataFrame(R).to_csv(O/"true_effects.csv",index=False); print(O,len({r["file"] for r in R}),"files")
