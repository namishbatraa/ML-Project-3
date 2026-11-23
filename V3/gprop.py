"""propagation of stage-1 beliefs from globally similar query images (no SIFT link required)"""
from config import *
import numpy as np, pandas as pd
from common import pos
Z=np.load(WORK+'Z1024tr.npy')
def global_prop(d, p1, poolcols, k=5):
    d=d[['qid','cand']+poolcols].copy(); d['p1']=p1
    out=np.zeros((len(d),4),np.float32)
    for _,g in d.groupby(poolcols):
        qids=g.qid.unique(); Q=Z[[pos[i] for i in qids]]; S=Q@Q.T; np.fill_diagonal(S,-9)
        nb=np.argsort(-S,1)[:,:k]; qix={q:i for i,q in enumerate(qids)}
        P={q:dict(zip(gg.cand,gg.p1)) for q,gg in g.groupby('qid')}
        top={q:max(v.values()) for q,v in P.items()}
        for r,(q,c) in zip(g.index,zip(g.qid,g.cand)):
            i=qix[q]; js=nb[i]; w=np.clip(S[i,js],0,None)
            ps=np.array([P[qids[j]].get(c,0.) for j in js])
            out[d.index.get_loc(r)]=[(w*ps).sum()/(w.sum()+1e-6), ps.max(), (w*ps).max(), np.mean([top[qids[j]] for j in js])]
    return pd.DataFrame(out,index=d.index,columns=['gp_w','gp_max','gp_wmax','gp_topmean'])
