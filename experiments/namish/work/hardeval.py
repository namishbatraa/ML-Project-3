import numpy as np, pickle
from common import *
from tune import *
_h=None
def hardness():
    global _h
    if _h is None:
        Z=np.load('/home/claude/data/Z1024tr.npy'); Ztr=Z[[pos[i] for i in tr.id]]; lab=tr.identity.values; _h={}
        import os
        for s in range(50):
            if not os.path.exists(f'/home/claude/data/split3_{s}.npy'): continue
            q=np.load(f'/home/claude/data/split3_{s}.npy'); g=np.setdiff1d(np.arange(len(tr)),q)
            for qi in q:
                same=g[lab[g]==lab[qi]]; _h[(s,tr.id.values[qi])]=(Ztr[same]@Ztr[qi]).max() if len(same) else -1
    return _h
def report(name,d,p):
    h=hardness(); dd=d.assign(p=p).sort_values(['qi','p'],ascending=[True,False])
    C=[];T=[];truth=[];H=[]
    for _,g in dd.groupby('qi',sort=False):
        C.append(list(g.cand.values[:5])); T.append(g.p.values[0]); truth.append(g.truth.values[0]); H.append(h[(g.seed.values[0],g.qid.values[0])])
    T=np.array(T); truth=np.array(truth); H=np.array(H); out=[]
    for thr in [9,0.45,0.35]:
        m=(truth=='new_individual')|(H<thr)
        out.append(tune_new([c for c,x in zip(C,m) if x],T[m],list(truth[m]))[0])
    print(f'{name:34s} all {out[0]:.4f}  hard {out[1]:.4f}  very hard {out[2]:.4f}',flush=True); return out
