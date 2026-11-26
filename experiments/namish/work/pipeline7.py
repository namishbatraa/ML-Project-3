"""v7 = v6 features + global-neighbour propagation, trained on all available validation splits."""
import warnings; warnings.filterwarnings('ignore')
import pickle, sys, os, numpy as np, pandas as pd, lightgbm as lgb
from common import *
from tune import *
from oof import oof, lists, P
from stage2 import link_feats
from gprop import global_prop
from hardeval import report
from pipeline6 import F1, LF
GF=['gp_w','gp_max','gp_wmax','gp_topmean','gp_rel']
PP=dict(P,num_leaves=63,min_data_in_leaf=80); R=800
def stage2_feats(d,p1,L,key,poolcols):
    d=d.reset_index(drop=True)
    d=pd.concat([d,link_feats(d,p1,L,key)],axis=1); grp='qi'
    d['ln_pmax_rel']=d.ln_pmax-d.groupby(grp).ln_pmax.transform('max')
    d=pd.concat([d,global_prop(d,p1,poolcols)],axis=1); d['gp_rel']=d.gp_w-d.groupby(grp).gp_w.transform('max')
    return d
def load_val(seeds):
    V=pd.concat([pickle.load(open(f'/home/claude/data/valfeats6_{s}.pkl','rb')) for s in seeds],ignore_index=True)
    V['is_hy']=(V.sp=='hyena').astype(int); return V
if __name__=='__main__':
    seeds=[s for s in range(10) if os.path.exists(f'/home/claude/data/valfeats6_{s}.pkl')]
    V=load_val(seeds); print('splits',seeds,'queries',V.qi.nunique(),flush=True)
    p1=oof(V,F1,R,PP); report('v7 stage1',V,p1)
    V=stage2_feats(V,p1,pickle.load(open('/home/claude/data/qq_val.pkl','rb')),['seed'],['seed','sp'])
    p2=oof(V,F1+LF+GF,R,PP); report('v7 stage2',V,p2)
    pickle.dump((V,p2),open('/home/claude/data/valfeats7.pkl','wb'))
    m=(V.seed<3).values
    report('v7 stage2, splits 0-2 only (compare v6+gprop 0.9286)',V[m].reset_index(drop=True),p2[m])
