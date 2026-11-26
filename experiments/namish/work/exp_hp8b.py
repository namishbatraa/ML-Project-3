import warnings; warnings.filterwarnings('ignore')
import pickle, numpy as np
from oof import P
from pipeline7 import F1, LF, GF
from pipeline8 import oofg
from hardeval import report
V,p2=pickle.load(open('/home/claude/data/valfeats8.pkl','rb')); F=F1+LF+GF
m=(V.seed<3).values; V3=V[m].reset_index(drop=True)
def rep(nm,p): report(nm+' [0-2]',V3,p[m])
for nm,pp,r in [('511 leaves, min_data 100, 800',dict(P,num_leaves=511,min_data_in_leaf=100,num_threads=2),800),
                ('255 leaves, lr .02, 1500, ff .7',dict(P,num_leaves=255,min_data_in_leaf=100,learning_rate=.02,feature_fraction=.7,num_threads=2),1500)]:
    p=oofg(V,F,r,pp); rep(nm,p); pickle.dump(p,open(f'/home/claude/data/hpb_{nm[:3]}.pkl','wb'))
