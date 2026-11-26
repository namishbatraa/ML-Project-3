"""Leak-free evaluation: folds grouped by the QUERY animal's identity, so evaluated animals never appear as
training queries (in any split). Compares training-set size and model capacity honestly."""
import warnings; warnings.filterwarnings('ignore')
import pickle, sys, numpy as np, pandas as pd, lightgbm as lgb, zlib
from common import *
from oof import P
from hardeval import report
from pipeline7 import F1, LF, GF, stage2_feats, load_val
def idfold(V,nf=4):
    ident=tr.identity.values[V.qidx.values]
    return np.array([zlib.crc32(s.encode())%nf for s in ident])
def oof_id(V,F,params,rounds,train_mask=None,nf=4):
    fold=idfold(V,nf); p=np.full(len(V),np.nan)
    tm=np.ones(len(V),bool) if train_mask is None else train_mask
    for k in range(nf):
        t=(fold!=k)&tm; e=fold==k
        p[e]=lgb.train(params,lgb.Dataset(V.loc[t,F],V.y[t]),rounds).predict(V.loc[e,F])
    return p
if __name__=='__main__':
    V=load_val(range(24)); fc=V.select_dtypes('float64').columns; V[fc]=V[fc].astype('float32')
    ev=(V.seed<3).values; Ve=V[ev].reset_index(drop=True)
    P63=dict(P,num_leaves=63,min_data_in_leaf=80,num_threads=2); P255=dict(P,num_leaves=255,min_data_in_leaf=100,num_threads=2)
    for name,nsplit,pp in [('3 splits, 63 leaves',3,P63),('12 splits, 63 leaves',12,P63),('12 splits, 255 leaves',12,P255),('24 splits, 255 leaves',24,P255),('24 splits, 63 leaves',24,P63)]:
        tm=(V.seed<nsplit).values
        p=oof_id(V,F1,pp,800,tm)
        report(f'STAGE1 leak-free | {name}',Ve,p[ev])
