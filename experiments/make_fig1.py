"""Fig. 1: the dense-Prim formulation on a small synthetic example."""
import os, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Serif","font.size":8,"savefig.bbox":"tight","pdf.fonttype":42})
rng=np.random.default_rng(3)
def blob(c,r,n):
    P=[]
    while len(P)<n:
        q=rng.uniform(-1,1,2)
        if q@q<=1 and all(np.hypot(*(q-p))>.24 for p in P): P.append(q)
    return np.array(c)+r*np.array(P)
X=np.vstack([blob((0,0),1,22),blob((3.1,.5),1,22),blob((1.4,3.1),1,22)]); n=len(X); STEP=33
key=np.full(n,np.inf); par=np.zeros(n,int); seen=np.zeros(n,bool); seen[0]=True; order=[0]; rho=[0.]; E=[]
for k in range(1,n):
    u=order[-1]; dd=np.hypot(*(X-X[u]).T); m=~seen&(dd<key); key[m]=dd[m]; par[m]=u
    v=np.where(seen,np.inf,key).argmin(); E.append((par[v],v)); order.append(v); rho.append(key[v]); seen[v]=True
    if k==STEP-1:
        u=v; dd=np.hypot(*(X-X[u]).T); m=~seen&(dd<key); k2,p2=key.copy(),par.copy(); k2[m]=dd[m]; p2[m]=u; seenS=seen.copy()
rho=np.array(rho); s=np.sort(rho); z=np.diff(s).argmax(); lo,hi=s[z],s[z+1]
lab=np.empty(n,int); lab[order]=np.cumsum(rho>lo); K=lab.max()+1; print(n,K,lo,hi)
INK,GR='#191919','#9a9a9a'; C=['#257de0','#f47230','#00b894']; MK=['o','s','^']
f,ax=plt.subplots(1,4,figsize=(7.4,2.05),gridspec_kw=dict(wspace=.14))
def seg(a,i,j,**kw): a.plot(X[[i,j],0],X[[i,j],1],**kw)
for v in np.where(~seenS)[0]: seg(ax[0],p2[v],v,color='#b5b5b5',lw=.5)
for i,j in E[:STEP-1]: seg(ax[0],i,j,color=INK,lw=1.1)
ax[0].scatter(*X[seenS].T,s=9,color=INK,zorder=3); ax[0].scatter(*X[~seenS].T,s=10,facecolor='white',edgecolor=INK,lw=.7,zorder=3)
for (i,j),r in zip(E,rho[1:]):
    seg(ax[1],i,j,color=INK,lw=1.6 if r>lo else 1,ls=(0,(3,1.5)) if r>lo else '-')
    if r<=lo: seg(ax[3],i,j,color=GR,lw=.8)
ax[1].scatter(*X.T,s=9,color=INK,zorder=3)
for c in range(K): ax[3].scatter(*X[lab==c].T,s=14,color=C[c],marker=MK[c],zorder=3,edgecolor='white',lw=.4)
for a in (ax[0],ax[1],ax[3]): a.set_aspect('equal',adjustable='datalim');a.set_box_aspect(1);a.set_xticks([]);a.set_yticks([])
b=ax[2]; k=np.arange(1,n+1); b.axhspan(lo,hi,color='#ececec',lw=0); b.vlines(k,0,rho,color='#cfcfcf',lw=.5)
for c in range(K):
    m=lab[order]==c; b.scatter(k[m],rho[m],s=8,color=C[c],marker=MK[c],zorder=3)
b.text(3,(lo+hi)/2,'maximal gap',va='center',fontsize=7,color=INK)
b.set_xlabel('visiting order $k$',fontsize=7.5,labelpad=2); b.set_ylabel(r'$\rho_k$',fontsize=8,labelpad=1); b.set_yticks([]); b.tick_params(labelsize=6.5,length=2); b.set_ylim(-.05,rho.max()*1.1)
b.set_box_aspect(1); [b.spines[q].set_visible(False) for q in('top','right')]
for a,t in zip(ax,['(a) a dense-Prim step','(b) completed tree','(c) joining distances','(d) FJP partition']): a.set_title(t,fontsize=8.5)
os.makedirs('figs',exist_ok=True); f.savefig('figs/Fig1.png',dpi=600); f.savefig('figs/Fig1.pdf')
