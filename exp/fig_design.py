"""Figure 1 (motifs)."""
import os; H=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.makedirs(H+"/figs",exist_ok=True)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
plt.rcParams.update({"font.family":"serif","font.size":7.5,"pdf.fonttype":42})
G={"Direct":(dict(X1=(0,1),X2=(1,1),X3=(2,1),X4=(3,1),Y=(1.5,0),N=(3,0)),[("X1","Y"),("X2","Y"),("X3","Y"),("X4","Y")]),
"Confounding":(dict(C=(1.5,1.35),X1=(.4,.7),X2=(3,.7),Y=(1.5,0),X3=(0,0),N=(3,0)),[("C","X1"),("C","X2"),("C","Y"),("X1","Y"),("X3","Y")]),
"Latent confounding":(dict(U=(1.5,1.35),X1=(.4,.7),X2=(3,.7),Y=(1.5,0),X3=(0,0),X4=(2.45,-.25),N=(3.4,0)),[("U","X1"),("U","X2"),("U","Y"),("X1","Y"),("X3","Y"),("X4","Y")]),
"Mediation":(dict(X1=(.2,1),M1=(.2,0),X2=(2.8,1),M2=(2.8,0),Y=(1.5,0),N=(1.5,1.35)),[("X1","M1"),("M1","Y"),("X1","Y"),("X2","M2"),("M2","Y")]),
"Collider":(dict(X1=(.6,1.2),X2=(2.4,1.2),Y=(1.5,.6),K=(.6,0),L=(1.5,1.65),N=(3,0)),[("X1","Y"),("X2","Y"),("X1","K"),("Y","K"),("X1","L"),("X2","L")])}
fig,ax=plt.subplots(1,5,figsize=(7.16,1.3)); fig.subplots_adjust(wspace=.08,left=0,right=1,top=.86,bottom=0)
cause={"Direct":["X1","X2","X3","X4"],"Confounding":["C","X1","X3"],"Latent confounding":["X1","X3","X4"],"Mediation":["X1","M1","X2","M2"],"Collider":["X1","X2"]}
for a,(t,(p,E)) in zip(ax,G.items()):
    for u,v in E: a.annotate("",p[v],p[u],arrowprops=dict(arrowstyle="-|>",lw=.8,color="#444",shrinkA=7.2,shrinkB=7.2,mutation_scale=7,ls="--" if u=="U" else "-"))
    for k,(x,y) in p.items():
        c="#FFFFFF" if k=="U" else "#222222" if k=="Y" else "#BFD9EA" if k in cause[t] else "#F6CFB2"
        a.plot(x,y,"o",ms=13,mfc=c,mec="#444",mew=.7,ls=""); a.text(x,y-.015,f"${k[0]}_{k[1]}$" if len(k)>1 else f"${k}$",ha="center",va="center",fontsize=6.8,color="w" if k=="Y" else "k")
    a.set(xlim=(-.5,3.8),ylim=(-.55,1.95)); a.axis("off"); a.set_title(t,fontsize=8,pad=2)
fig.savefig(H+"/figs/motifs.pdf")
