import warnings; warnings.filterwarnings('ignore')
import pickle, numpy as np, pandas as pd
from oof import oof
from pipeline6 import F1, LF, PP, R
from gprop import global_prop
from hardeval import report
V=pickle.load(open('/home/claude/data/valfeats6L.pkl','rb')); V=V[V.seed<3].reset_index(drop=True)
p1=oof(V,F1,R,PP)
G=global_prop(V,p1,['seed','sp']); V=pd.concat([V,G],axis=1)
V['gp_rel']=V.gp_w-V.groupby('qi').gp_w.transform('max')
pickle.dump(V,open('/home/claude/data/valfeats6G.pkl','wb')); pickle.dump(p1,open('/home/claude/data/v6_p1.pkl','wb'))
report('v6 stage2 (SIFT links)',V,oof(V,F1+LF,R,PP))
report('+ global-neighbour propagation',V,oof(V,F1+LF+list(G.columns)+['gp_rel'],R,PP))
