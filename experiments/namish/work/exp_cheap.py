import warnings; warnings.filterwarnings('ignore')
import pickle, numpy as np, pandas as pd, lightgbm as lgb
from common import *
from oof import P
from hardeval import report
from pipeline7 import F1, load_val
from leakfree import oof_id, idfold
PP=dict(P,num_leaves=63,min_data_in_leaf=80,num_threads=2); R=800
V=load_val(range(12)); fc=V.select_dtypes('float64').columns; V[fc]=V[fc].astype('float32')
g=V.groupby('qi')
SPC=['sim','s_wccn','s_cop','s_copfull','mlp_p','cent','inl_max']
for c in SPC:
    V[c+'_z']=((V[c]-g[c].transform('mean'))/(g[c].transform('std')+1e-6)).astype('float32')
RK=['rank','s_wccn_rk','s_cop_rk','s_copfull_rk','mlp_rank']
V['rrf']=sum(1/(60+V[c]) for c in RK); V['rrf_rk']=V.groupby('qi').rrf.rank(ascending=False)
V['n_top3']=sum((V[c]<3).astype(int) for c in RK)
V['inl_per_kp']=V.inl_max/(V.n_kp_q+1); V['inl_x_sim']=V.inl_max*V.sim
NEWF=[c+'_z' for c in SPC]+['rrf','rrf_rk','n_top3','inl_per_kp','inl_x_sim']
report('stage1 baseline (leak-free)',V,oof_id(V,F1,PP,R))
report('stage1 + normalised/fusion features',V,oof_id(V,F1+NEWF,PP,R))
# per-species models
p=np.zeros(len(V))
for sp in ['hyena','leopard']:
    m=(V.sp==sp).values; Vs=V[m].reset_index(drop=True); p[m]=oof_id(Vs,F1+NEWF,PP,R)
report('stage1 + new feats, per-species models',V,p)
pickle.dump(NEWF,open('/home/claude/data/newf.pkl','wb'))
