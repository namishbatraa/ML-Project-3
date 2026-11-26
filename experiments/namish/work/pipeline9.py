"""v8 = v7 trained on 12 validation splits; grouped folds (4 folds of 3 splits) to keep training time sane."""
import warnings; warnings.filterwarnings('ignore')
import pickle, sys, os, numpy as np, pandas as pd, lightgbm as lgb
from common import *
from tune import *
from oof import P
from hardeval import report
from pipeline7 import F1, LF, GF, stage2_feats, load_val
PP=dict(P,num_leaves=255,min_data_in_leaf=100,num_threads=2); R=800
def oofg(df,F,rounds=R,params=PP,nf=4):
    fold=df.seed.values%nf; p=np.zeros(len(df))
    for k in range(nf):
        t=fold!=k
        p[~t]=lgb.train(params,lgb.Dataset(df.loc[t,F],df.y[t]),rounds).predict(df.loc[~t,F])
    return p
if __name__=='__main__':
    seeds=[s for s in range(20) if os.path.exists(f'/home/claude/data/valfeats6_{s}.pkl')]
    V=load_val(seeds); print('splits',seeds,'queries',V.qi.nunique(),flush=True)
    p1=oofg(V,F1); pickle.dump(p1,open("/home/claude/data/v9_p1.pkl","wb")); report('v9 stage1',V,p1)
    V=stage2_feats(V,p1,pickle.load(open('/home/claude/data/qq_val.pkl','rb')),['seed'],['seed','sp'])
    p2=oofg(V,F1+LF+GF); report('v9 stage2',V,p2)
    m=(V.seed<3).values; report('v9 stage2, splits 0-2 only (v8: 0.9424)',V[m].reset_index(drop=True),p2[m])
    pickle.dump((V,p2),open('/home/claude/data/valfeats9.pkl','wb'))
