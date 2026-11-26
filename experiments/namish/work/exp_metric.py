import warnings; warnings.filterwarnings('ignore')
import pickle, time, numpy as np
from common import *
from tune import *
from metric import *
from hardeval import hardness
Z=np.load('/home/claude/data/Z1024tr.npy'); Ztr=Z[[pos[i] for i in tr.id]]
enc=pickle.load(open('/home/claude/data/enc70.pkl','rb')); H=hardness()
def run(name,fn):
    out={'all':[],'hard':[],'vhard':[]};t0=time.time()
    for s in range(3):
        q=np.load(f'/home/claude/data/split3_{s}.npy'); g=np.setdiff1d(np.arange(len(tr)),q)
        C=[];T=[];truth=[];hh=[]
        for sp in ['hyena','leopard']:
            gs=g[tr.species.values[g]==sp]; qs=q[tr.species.values[q]==sp]; lab=tr.identity.values[gs]
            G,Q=fn(gs,qs); S=Q@G.T; ul,inv=np.unique(lab,return_inverse=True)
            M=np.full((len(qs),len(ul)),-9.0)
            for j in range(len(ul)): M[:,j]=S[:,inv==j].max(1)
            o=np.argsort(-M,1)[:,:5]; C+=[list(ul[r]) for r in o]; T+=list(M[np.arange(len(M)),o[:,0]])
            known=set(ul); truth+=[x if x in known else NEW for x in tr.identity.values[qs]]
            hh+=[H[(s,tr.id.values[i])] for i in qs]
        T=np.array(T); truth=np.array(truth); hh=np.array(hh)
        for k,thr in [('all',9),('hard',.45),('vhard',.35)]:
            m=(truth==NEW)|(hh<thr); out[k].append(tune_new([c for c,x in zip(C,m) if x],T[m],list(truth[m]))[0])
    print(f"{name:36s} all {np.mean(out['all']):.4f}  hard {np.mean(out['hard']):.4f}  very hard {np.mean(out['vhard']):.4f}  ({time.time()-t0:.0f}s)",flush=True)
