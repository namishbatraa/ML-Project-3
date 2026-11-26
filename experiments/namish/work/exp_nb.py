import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, pickle, qq
from multiprocessing import Pool
from common import *
if __name__=='__main__':
    qq.NB=20; pool=Pool(2)
    q=np.load('/home/claude/data/split3_0.npy'); res=[]
    for sp in ['hyena','leopard']:
        qs=q[tr.species.values[q]==sp]; L=qq.links(tr.id.values[qs],pool); res.append(L)
    L=pd.concat(res); lab=dict(zip(tr.id,tr.identity)); L['same']=[lab[a]==lab[b] for a,b in zip(L.a,L.b)]
    L['nbrank']=L.groupby('a').gsim.rank(ascending=False)
    for k in [6,10,20]:
        m=(L.nbrank<=k)&(L.inl>=8); qa=L[m].a.nunique()
        print(f'NB={k:2d}: links>=8 {m.sum():5d}  precision {L.same[m].mean():.3f}  queries with a link {qa}/{L.a.nunique()}')
    pickle.dump(L,open('/home/claude/data/qq_nb20_s0.pkl','wb'))
