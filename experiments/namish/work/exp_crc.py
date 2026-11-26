import warnings; warnings.filterwarnings('ignore')
import pickle, numpy as np, pandas as pd, time
from common import *
from oof import P
from hardeval import report
from pipeline7 import F1, load_val
from leakfree import oof_id
from crc import add_crc, CRCF
PP=dict(P,num_leaves=63,min_data_in_leaf=80,num_threads=2); R=800
V=load_val(range(12)); fc=V.select_dtypes('float64').columns; V[fc]=V[fc].astype('float32')
t0=time.time(); pools=[]
for s in range(12):
    q=np.load(f'/home/claude/data/split3_{s}.npy'); g=np.setdiff1d(np.arange(len(tr)),q)
    for sp in ['hyena','leopard']:
        gs=g[tr.species.values[g]==sp]; qs=q[tr.species.values[q]==sp]
        pools.append((((V.seed==s)&(V.sp==sp)).values,tr.id.values[qs],tr.id.values[gs],tr.identity.values[gs]))
C=add_crc(V,pools); print('crc computed',round(time.time()-t0),'s',flush=True)
V=pd.concat([V,C],axis=1); pickle.dump(C,open('/home/claude/data/crc12.pkl','wb'))
k=V[V.truth!='new_individual']; print('true-animal top1 by crc_proj:',k.groupby('qi').apply(lambda d:d.y.values[d.crc_proj.values.argmax()]).mean().round(4),
      ' by sim:',k.groupby('qi').apply(lambda d:d.y.values[d['sim'].values.argmax()]).mean().round(4),flush=True)
report('stage1 baseline (leak-free)',V,oof_id(V,F1,PP,R))
report('stage1 + collaborative representation',V,oof_id(V,F1+CRCF,PP,R))
