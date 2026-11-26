import warnings; warnings.filterwarnings('ignore')
import pickle, numpy as np, pandas as pd
from oof import P
from hardeval import report
from pipeline7 import F1, LF, GF, stage2_feats
from leakfree import oof_id
PP=dict(P,num_leaves=63,min_data_in_leaf=80,num_threads=2); R=800
V,p2=pickle.load(open('/home/claude/data/valfeats11_12.pkl','rb'))
report('v11 stage2 (leak-free)',V,p2)
base=V.drop(columns=LF+GF)
V3=stage2_feats(base,p2,pickle.load(open('/home/claude/data/qq_val.pkl','rb')),['seed'],['seed','sp'])
ren={c:c+'_3' for c in LF+GF}; V3=V3.rename(columns=ren)
V=pd.concat([V.reset_index(drop=True),V3[list(ren.values())].reset_index(drop=True)],axis=1)
p3=oof_id(V,F1+LF+GF+list(ren.values()),PP,R); report('stage3 (+ links/propagation from stage-2 beliefs)',V,p3)
pickle.dump((V,p3),open('/home/claude/data/valfeats11_s3.pkl','wb'))
