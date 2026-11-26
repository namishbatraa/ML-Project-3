"""SIFT-verified links between query images (no labels used)"""
import warnings; warnings.filterwarnings('ignore')
import pickle, sys, numpy as np, pandas as pd
from multiprocessing import Pool
from common import *
from sift import match2
Z=np.load('/home/claude/data/Z1024tr.npy')
NB=6
def _m(p): return match2(*p)[1]
def links(ids, pool):
    Q=Z[[pos[i] for i in ids]]; S=Q@Q.T; np.fill_diagonal(S,-9)
    nb=np.argsort(-S,1)[:,:NB]
    pairs=list({tuple(sorted((ids[i],ids[j]))) for i in range(len(ids)) for j in nb[i]})
    inl=dict(zip(pairs,pool.map(_m,pairs,chunksize=64)))
    out=[]
    for i in range(len(ids)):
        for j in nb[i]:
            out.append((ids[i],ids[j],S[i,j],inl[tuple(sorted((ids[i],ids[j])))]))
    return pd.DataFrame(out,columns=['a','b','gsim','inl'])
if __name__=='__main__':
    pool=Pool(2); res=[]
    if sys.argv[1]=='val':
        for s in range(3):
            q=np.load(f'/home/claude/data/split3_{s}.npy')
            for sp in ['hyena','leopard']:
                qs=q[tr.species.values[q]==sp]; L=links(tr.id.values[qs],pool); L['seed']=s; res.append(L)
            print('split',s,flush=True)
        pickle.dump(pd.concat(res),open('/home/claude/data/qq_val.pkl','wb'))
    else:
        for sp in ['hyena','leopard']:
            L=links(te.id.values[te.species.values==sp],pool); res.append(L)
        pickle.dump(pd.concat(res),open('/home/claude/data/qq_test.pkl','wb'))
    print('done')
