from config import *
import warnings; warnings.filterwarnings('ignore')
import pickle, numpy as np, pandas as pd, lightgbm as lgb
from common import map5
from tune import *
P=dict(objective='binary',learning_rate=0.03,num_leaves=31,min_data_in_leaf=40,feature_fraction=0.8,bagging_fraction=0.8,bagging_freq=1,lambda_l2=1.0,verbose=-1)
def oof(df,F,rounds=400,params=P):
    """out-of-fold candidate probabilities across the 3 split seeds"""
    p=np.zeros(len(df))
    for s in sorted(df.seed.unique()):
        tr_=df.seed!=s
        p[~tr_]=lgb.train(params,lgb.Dataset(df.loc[tr_,F],df.y[tr_]),rounds).predict(df.loc[~tr_,F])
    return p
def lists(df,p):
    d=df.assign(p=p).sort_values(['qi','p'],ascending=[True,False])
    C=[];T=[];truth=[];sp=[]
    for qi,g in d.groupby('qi',sort=False):
        C.append(list(g.cand.values[:5])); T.append(g.p.values[0]); truth.append(g.truth.values[0]); sp.append(g.sp.values[0])
    return C,np.array(T),truth,np.array(sp)
