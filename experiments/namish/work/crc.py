"""collaborative representation (ridge reconstruction over the whole gallery) per-identity scores"""
import numpy as np, pandas as pd
from common import pos, l2n
Z=np.load('/home/claude/data/Z1024tr.npy')
def crc_scores(q_ids,g_ids,g_lab,lam=0.1):
    G=Z[[pos[i] for i in g_ids]].astype(np.float64); Q=Z[[pos[i] for i in q_ids]].astype(np.float64)
    K=G@G.T; K[np.diag_indices_from(K)]+=lam
    A=np.linalg.solve(K,G@Q.T).T                      # (nq, ng) coefficients
    ul,inv=np.unique(g_lab,return_inverse=True)
    proj=np.zeros((len(Q),len(ul))); asum=np.zeros((len(Q),len(ul)))
    for j in range(len(ul)):
        m=inv==j; R=A[:,m]@G[m]                      # class reconstruction
        proj[:,j]=(R*Q).sum(1); asum[:,j]=A[:,m].sum(1)
    return ul,proj,asum
def add_crc(V,pools):
    """pools: iterable of (mask_rows_in_V, q_ids, g_ids, g_lab)"""
    cp=np.zeros(len(V),np.float32); ca=np.zeros(len(V),np.float32)
    for rows,q_ids,g_ids,g_lab in pools:
        ul,proj,asum=crc_scores(q_ids,g_ids,g_lab); qi={q:i for i,q in enumerate(q_ids)}; ci={c:i for i,c in enumerate(ul)}
        d=V.loc[rows]; a=d.qid.map(qi).values; b=d.cand.map(ci).values
        cp[rows]=proj[a,b]; ca[rows]=asum[a,b]
    out=pd.DataFrame({'crc_proj':cp,'crc_asum':ca},index=V.index); g=out.groupby(V.qi.values)
    out['crc_rk']=g.crc_proj.rank(ascending=False).astype('float32'); out['crc_gap']=(g.crc_proj.transform('max')-out.crc_proj).astype('float32')
    return out
CRCF=['crc_proj','crc_asum','crc_rk','crc_gap']
