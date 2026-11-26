"""v11: leak-free (identity-grouped) out-of-fold training/evaluation; thresholds tuned on honest predictions."""
import warnings; warnings.filterwarnings('ignore')
import pickle, sys, numpy as np, pandas as pd
from common import *
from tune import *
from oof import P, lists
from hardeval import report
from pipeline7 import F1, LF, GF, stage2_feats, load_val
from leakfree import oof_id
PP=dict(P,num_leaves=63,min_data_in_leaf=80,num_threads=2); R=800
if __name__=='__main__':
    NS=int(sys.argv[1]) if len(sys.argv)>1 else 12
    V=load_val(range(NS)); fc=V.select_dtypes('float64').columns; V[fc]=V[fc].astype('float32')
    p1=oof_id(V,F1,PP,R); report('v11 stage1 (leak-free)',V,p1)
    V=stage2_feats(V,p1,pickle.load(open('/home/claude/data/qq_val.pkl','rb')),['seed'],['seed','sp'])
    p2a=oof_id(V,F1+LF,PP,R); report('v11 stage2, SIFT links only (leak-free)',V,p2a)
    p2=oof_id(V,F1+LF+GF,PP,R); report('v11 stage2, + global propagation (leak-free)',V,p2)
    C,T,truth,_=lists(V,p2); s,(a,b)=tune_new(C,T,truth); print(f'honest thresholds a={a:.3f} b={b:.3f}  MAP {s:.4f}')
    pickle.dump((V,p2),open(f'/home/claude/data/valfeats11_{NS}.pkl','wb'))
