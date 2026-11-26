import warnings; warnings.filterwarnings('ignore')
from common import *
from tune import *
from spaces import *
import time
Z=np.load('/home/claude/data/Z1024tr.npy'); Ztr=Z[[pos[i] for i in tr.id]]
def agg(S,lab):
    ul,inv=np.unique(lab,return_inverse=True); M=np.full((S.shape[0],len(ul)),-9.0)
    for j in range(len(ul)): M[:,j]=S[:,inv==j].max(1)
    return M,ul
def ev(name,fn):
    res=[];t0=time.time()
    for s in range(3):
        q=np.load(f'/home/claude/data/split3_{s}.npy'); g=np.setdiff1d(np.arange(len(tr)),q)
        C=[];T=[];truth=[]
        for sp in ['hyena','leopard']:
            gs=g[tr.species.values[g]==sp]; qs=q[tr.species.values[q]==sp]; lab=tr.identity.values[gs]
            M,ul=agg(fn(gs,qs,lab),lab); o=np.argsort(-M,1)[:,:5]
            C+=[list(ul[r]) for r in o]; T+=list(M[np.arange(len(M)),o[:,0]])
            known=set(ul); truth+=[x if x in known else NEW for x in tr.identity.values[qs]]
        res.append(tune_new(C,np.array(T),truth)[0])
    print(f'{name:30s} {np.mean(res):.4f} {np.round(res,4)} ({time.time()-t0:.0f}s)',flush=True)
ev('kNN PCA-whitened (baseline)',lambda g,q,l: Ztr[q]@Ztr[g].T)
def w(g,q,l): a,b=wccn(Xtr[g],Xtr[q],l); return b@a.T
ev('within-class whitening',w)
def cf(g,q,l): (Q,G),_=copula(Xtr[g],Xtr[q],l); return Q@G.T
def cr(g,q,l): _,(Q,G)=copula(Xtr[g],Xtr[q],l); return Q@G.T
ev('copula full',cf)
ev('copula residual-filtered',cr)
def mix(g,q,l):
    a,b=wccn(Xtr[g],Xtr[q],l); (Q1,G1),(Q2,G2)=copula(Xtr[g],Xtr[q],l)
    return .5*(b@a.T)+.25*(Q1@G1.T)+.25*(Q2@G2.T)
ev('mix wccn+copula',mix)
