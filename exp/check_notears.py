"""Agreement of notears() in core.py with the NOTEARS class of gCastle 1.0.4 (full learn interface).
Protocol, fixed before the run: the first six linear SCMs of every motif (SCM 0, 2, 4, 6, 8, 10) and the first seed of the
main experiment, n=1000, data standardized, L2 loss, lambda=0.05, threshold 0.2, all other settings of gCastle at their defaults.
This tests only whether two implementations agree, not whether the graphs are correct. gCastle needs PyTorch, see README."""
import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from core import *
import castle, torch
from castle.algorithms import Notears
R=[]
for m in MOTIFS:
    for sid in range(0,12,2):
        s=SCM(m,sid,False); X=s.sample(1000,1000*sid)[s.nodes].to_numpy(); X=(X-X.mean(0))/X.std(0); assert np.allclose(X.mean(0),0) and np.allclose(X.std(0),1)
        B=nx.to_numpy_array(s.obs_graph(),nodelist=s.nodes).astype(int); a=notears(X); c=Notears(lambda1=.05,loss_type="l2",w_threshold=.2); c.learn(X); c=np.asarray(c.causal_matrix).astype(int)      # both: entry [i,j]=1 means i -> j
        ed=lambda A:"|".join(f"{s.nodes[i]}>{s.nodes[j]}" for i,j in zip(*np.nonzero(A))); R.append(dict(motif=m,scm=sid,seed=0,sample_seed=1000*sid,n=len(X),edges_true=ed(B),edges_own=ed(a),edges_gcastle=ed(c),shd_own=shd(a,B),shd_gcastle=shd(c,B),shd_between=shd(a,c),shd_between_transposed=shd(a,c.T),same=bool((a==c).all())))
d=pd.DataFrame(R); assert len(d)==36 and not d.duplicated(["motif","scm"]).any() and (d.groupby("motif").size()==6).all()
d.to_csv(RES+"check_notears.csv",index=False); print("gcastle 1.0.4, torch",torch.__version__); print(d.to_string()); print("mean",d.shd_between.mean(),"identical",d.same.sum(),"max",d.shd_between.max(),"SHD to truth",d.shd_own.mean(),d.shd_gcastle.mean(),"transposed",d.shd_between_transposed.mean())
