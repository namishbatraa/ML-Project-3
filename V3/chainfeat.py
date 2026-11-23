"""verified chains: evidence that reaches a query through SIFT-linked other queries"""
from config import *
import numpy as np, pandas as pd
def add_chain(V,L,poolcol='split',thr=8):
    """L: links a,b,inl with column poolcol matching V[poolcol]. Adds per-row lk_inl (best inliers of a linked
    query to the same candidate) and per-query lk_n, lk_qmax."""
    L=L[L.inl>=thr]
    inl=V.set_index([poolcol,'qid','cand']).inl_max
    qmax=V.groupby([poolcol,'qid']).inl_max.max()
    nb={}
    for p,a,b,i in zip(L[poolcol],L.a,L.b,L.inl): nb.setdefault((p,a),[]).append((b,i))
    lk=np.zeros(len(V),np.float32); lkw=np.zeros(len(V),np.float32)
    inl_d=inl.groupby(level=[0,1,2]).max().to_dict()
    for r,(p,q,c) in enumerate(zip(V[poolcol],V.qid,V.cand)):
        best=0.;bw=0.
        for b,i in nb.get((p,q),[]):
            x=inl_d.get((p,b,c),np.nan)
            if x==x and x>best: best=x; bw=min(x,i)
        lk[r]=best; lkw[r]=bw
    V['lk_inl']=lk; V['lk_min']=lkw
    qn={k:len(v) for k,v in nb.items()}; qm={k:max([qmax.get((k[0],b),0) for b,_ in v]) for k,v in nb.items()}
    keys=list(zip(V[poolcol],V.qid)); V['lk_n']=[qn.get(k,0) for k in keys]; V['lk_qmax']=[qm.get(k,0) for k in keys]
    return V
CHF=['lk_inl','lk_min','lk_n','lk_qmax']
