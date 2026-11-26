import warnings; warnings.filterwarnings('ignore')
import pickle, numpy as np
from oof import P
from pipeline7 import F1, LF, GF
from pipeline8 import oofg
from hardeval import report
V,p2=pickle.load(open('/home/claude/data/valfeats8.pkl','rb')); F=F1+LF+GF
m=(V.seed<3).values; V3=V[m].reset_index(drop=True)
def rep(nm,p): report(nm+' [0-2]',V3,p[m])
rep('v8 (63 leaves, lr .03, 800)',p2)
for nm,pp,r in [('255 leaves, min_data 100, 800',dict(P,num_leaves=255,min_data_in_leaf=100,num_threads=2),800),
                ('127 leaves, lr .02, 1500',dict(P,num_leaves=127,min_data_in_leaf=80,learning_rate=.02,num_threads=2),1500),
                ('63 leaves, ff .5, 1200',dict(P,num_leaves=63,min_data_in_leaf=80,feature_fraction=.5,num_threads=2),1200)]:
    p=oofg(V,F,r,pp); rep(nm,p); pickle.dump(p,open(f'/home/claude/data/hp_{nm[:12].replace(" ","_").replace(",","")}.pkl','wb'))
