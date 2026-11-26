"""viewpoint-coverage features: query side, and how many catalogue photos of the candidate show each side"""
import numpy as np, pandas as pd
from common import tr, te
def vside(v):
    v=str(v); return 'L' if 'left' in v else ('R' if 'right' in v else ('F' if 'front' in v else ('B' if 'back' in v else 'O')))
TRS=np.array([vside(v) for v in tr.viewpoint]); VPQ={**dict(zip(tr.id,map(vside,tr.viewpoint))),**dict(zip(te.id,map(vside,te.viewpoint)))}
def add_vp(V, gallery_of):
    """gallery_of(seed)-> boolean mask over tr rows forming that pool's gallery"""
    out=[]
    for s,d in V.groupby('seed' if 'seed' in V else (lambda _:0)):
        gm=gallery_of(s); G=tr[gm].assign(side=TRS[gm])
        tab=pd.crosstab(G.identity,G.side)
        for c in 'LRFBO':
            if c not in tab: tab[c]=0
        tab['tot']=tab[list('LRFBO')].sum(1)
        qs=d.qid.map(VPQ).values; T=tab.reindex(d.cand.values)
        same=np.array([T[c].values[i] for i,c in enumerate(qs)])
        out.append(pd.DataFrame({'q_L':(qs=='L'),'q_R':(qs=='R'),'q_F':(qs=='F'),'q_B':(qs=='B'),'q_O':(qs=='O'),
            'c_same':same,'c_same_frac':same/np.maximum(T.tot.values,1),'c_has_same':same>0,
            'c_LR':(T.L+T.R).values,'c_FB':(T.F+T.B).values},index=d.index).astype('float32'))
    return pd.concat(out).loc[V.index]
VPF=['q_L','q_R','q_F','q_B','q_O','c_same','c_same_frac','c_has_same','c_LR','c_FB']
