"""Protein data, seventh revision: only the 853 cells without a specific perturbation (anti-CD3/CD28 stimulation alone) against equally many pooled cells.
The file has no column for the condition. Its rows are ordered by condition; the borders were checked against the labelled version of the same data
(github.com/cmu-phil/example-causal-datasets, sachs.2005.with.jittered.experimental.continuous.txt), whose eleven measured columns are identical: rows 0-852 are the first condition."""
import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from sachs import *
if __name__=="__main__":
    J=[(s,653,m) for m in (853,None) for s in range(3)]; R=Parallel(JOBS)(delayed(job)(*j) for j in J)
    d=pd.DataFrame([dict(cells="unperturbed" if j[2] else "pooled",**x) for j,r in zip(J,R) for x in r]); d.to_csv(RES+"sachs2.csv",index=False); print("sachs2",len(J),"jobs")
