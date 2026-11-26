import warnings; warnings.filterwarnings('ignore')
import pickle, numpy as np, pandas as pd
from common import *
from oof import P
from hardeval import report
from pipeline7 import F1, load_val
from leakfree import oof_id
from vpfeats import add_vp, VPF
PP=dict(P,num_leaves=63,min_data_in_leaf=80,num_threads=2); R=800
V=load_val(range(12)); fc=V.select_dtypes('float64').columns; V[fc]=V[fc].astype('float32')
def gal(s):
    m=np.ones(len(tr),bool); m[np.load(f'/home/claude/data/split3_{s}.npy')]=False; return m
V=pd.concat([V,add_vp(V,gal)],axis=1)
# per-query feature: does the model's best-sim candidate have a same-side photo
V['top_has_same']=V.groupby('qi').apply(lambda d: d.c_has_same.values[d['sim'].values.argmax()]).reindex(V.qi).values.astype('float32')
report('stage1 baseline (leak-free)        ',V,oof_id(V,F1,PP,R))
report('stage1 + viewpoint coverage        ',V,oof_id(V,F1+VPF+['top_has_same'],PP,R))
pickle.dump(V[VPF+['top_has_same']],open('/home/claude/data/vp12.pkl','wb'))
