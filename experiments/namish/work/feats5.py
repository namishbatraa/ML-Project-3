import numpy as np, pandas as pd
from common import *
from sift import match, match2
from multiprocessing import Pool
import os
Z=np.load(os.environ.get('ZFILE','/home/claude/data/Z1024tr.npy'))
NEW='new_individual'
C=15; K=5; TOPC=5; KDEEP=20
meta=pd.concat([tr.assign(split='tr'),te.assign(split='te',identity=None)],ignore_index=True)
VP=dict(zip(meta.id,meta.viewpoint.fillna('na')))
def side(v):
    return 'L' if 'left' in v else ('R' if 'right' in v else 'O')
def _m(p): return match2(*p)
def build(q_ids, g_ids, g_lab, pool):
    """q_ids,g_ids: image id arrays; returns DataFrame of candidate rows"""
    Q=Z[[pos[i] for i in q_ids]]; G=Z[[pos[i] for i in g_ids]]
    S=Q@G.T
    ul,inv=np.unique(g_lab,return_inverse=True)
    cnt=np.bincount(inv)
    M=np.full((len(Q),len(ul)),-9,np.float32)
    for j in range(len(ul)): M[:,j]=S[:,inv==j].max(1)
    order=np.argsort(-M,1)[:,:C]
    pairs=[];meta_rows=[]
    for i in range(len(Q)):
        for r,j in enumerate(order[i]):
            gi=np.where(inv==j)[0]
            if r<TOPC:   # deep check: same-side photos first, then by global similarity, up to KDEEP
                vq=side(VP[q_ids[i]]); ss=np.array([side(VP[g_ids[b]])==vq and vq!='O' for b in gi])
                best=gi[np.lexsort((-S[i,gi],~ss))][:KDEEP]
            else: best=gi[np.argsort(-S[i,gi])[:K]]
            for b in best: pairs.append((q_ids[i],g_ids[b]))
            meta_rows.append((i,r,j,best))
    res=dict(zip(pairs,pool.map(_m,pairs,chunksize=64)))
    rows=[]
    for i,r,j,best in meta_rows:
        qid=q_ids[i]; best=best[np.argsort(-S[i,best])]; sims=S[i,best]
        mm=[res[(qid,g_ids[b])] for b in best]
        inl=[x[1] for x in mm]; good=[x[0] for x in mm]; scl=[x[2] for x in mm]
        vq=side(VP[qid]); vg=[side(VP[g_ids[b]]) for b in best]
        rows.append(dict(qi=i, qid=qid, cand=ul[j], rank=r, sim=sims[0], sim2=sims[1] if len(sims)>1 else -1,
            gap=M[i,order[i,0]]-sims[0], top1=M[i,order[i,0]], top2=M[i,order[i,1]],
            inl_max=max(inl), inl_sum=sum(inl), inl_first=inl[0], good_max=max(good),
            n_kp_q=len(RS_len(qid)), vp_same=int(vq==vg[0] and vq!='O'), vp_opp=int({vq,vg[0]}=={'L','R'}),
            ngal=cnt[j], scale_best=scl[int(np.argmax(inl))], inl_n8=sum(i>=8 for i in inl), n_checked=len(best), inl_top5img=max(inl[:5]) if inl else 0))
    df=pd.DataFrame(rows)
    # query-level context
    g=df.groupby('qi')
    df['inl_q_max']=g.inl_max.transform('max')
    df['inl_rank']=g.inl_max.rank(ascending=False,method='first')
    df['inl_frac']=df.inl_max/(df.inl_q_max+1)
    df['inl_second']=g.inl_max.transform(lambda s: np.sort(s.values)[-2] if len(s)>1 else 0)
    # centroid similarity
    cent=np.zeros((len(ul),G.shape[1]),np.float32)
    np.add.at(cent,inv,G); cent=l2n(cent)
    df['cent']=np.einsum('ij,ij->i',Q[df.qi.values],cent[np.searchsorted(ul,df.cand.values)])
    # query-query context (other queries of same species, unlabelled)
    SQ=Q@Q.T; np.fill_diagonal(SQ,-9)
    df['qq_max']=SQ.max(1)[df.qi.values]
    nb=np.argsort(-SQ,1)[:,:5]; top_id=ul[M.argmax(1)]; top_s=M.max(1)
    agree=np.zeros(len(df))
    qi=df.qi.values; cand=df.cand.values
    for r in range(len(df)):
        n=nb[qi[r]]; w=np.clip(SQ[qi[r],n],0,None)
        agree[r]=(w*(top_id[n]==cand[r])).sum()
    df['qq_agree']=agree
    df['qq_nb_top']=top_s[nb[:,0]][qi]          # how well my nearest query matches the gallery
    df['qq_gap']=df.qq_max-df.top1             # closer to another query than to any gallery identity?
    return df
from sift import SIFT
def RS_len(i): return SIFT[i][0]
