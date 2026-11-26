import numpy as np, pandas as pd, pickle
from common import tr
_ids,_H=pickle.load(open('/home/claude/data/bow.pkl','rb')); _ix={k:i for i,k in enumerate(_ids)}
def add_bow(V,pools):
    """pools: (rows mask, q_ids, g_ids, g_lab)"""
    bm=np.zeros(len(V),np.float32); bi=np.zeros(len(V),np.float32); b2=np.zeros(len(V),np.float32)
    for rows,q_ids,g_ids,g_lab in pools:
        Q=_H[[_ix[i] for i in q_ids]]; G=_H[[_ix[i] for i in g_ids]]
        S=(Q@G.T).toarray()
        ul,inv=np.unique(g_lab,return_inverse=True)
        M=np.zeros((len(q_ids),len(ul)),np.float32); M2=np.zeros_like(M)
        for j in range(len(ul)):
            s=np.sort(S[:,inv==j],1); M[:,j]=s[:,-1]; M2[:,j]=s[:,-min(3,s.shape[1]):].mean(1)
        agg=np.zeros((len(ul),G.shape[1]),np.float32)
        Gd=G.toarray(); np.add.at(agg,inv,Gd); agg/=np.linalg.norm(agg,axis=1,keepdims=True)+1e-9
        MI=Q.toarray()@agg.T
        qi={q:i for i,q in enumerate(q_ids)}; ci={c:i for i,c in enumerate(ul)}
        d=V.loc[rows]; a=d.qid.map(qi).values; b=d.cand.map(ci).values
        bm[rows]=M[a,b]; b2[rows]=M2[a,b]; bi[rows]=MI[a,b]
    out=pd.DataFrame({'bow_max':bm,'bow_top3':b2,'bow_id':bi},index=V.index); g=out.groupby(V.qi.values)
    for c in ['bow_max','bow_id']:
        out[c+'_rk']=g[c].rank(ascending=False).astype('float32'); out[c+'_gap']=(g[c].transform('max')-out[c]).astype('float32')
    return out
BOWF=['bow_max','bow_top3','bow_id','bow_max_rk','bow_max_gap','bow_id_rk','bow_id_gap']
