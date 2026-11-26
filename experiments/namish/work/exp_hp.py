import warnings; warnings.filterwarnings('ignore')
import pickle, numpy as np
from oof import oof, P
from pipeline7 import F1, LF, GF
from hardeval import report
V,p2=pickle.load(open('/home/claude/data/valfeats7.pkl','rb'))
F=F1+LF+GF
report('v7 (63 leaves, lr .03, 800)',V,p2)
for nm,pp,r in [('lr .02, 1500 rounds',dict(P,num_leaves=63,min_data_in_leaf=80,learning_rate=.02),1500),
                ('127 leaves, min_data 100, 1000',dict(P,num_leaves=127,min_data_in_leaf=100),1000),
                ('63 leaves, feature_fraction .5, 1000',dict(P,num_leaves=63,min_data_in_leaf=80,feature_fraction=.5),1000)]:
    report(nm,V,oof(V,F,r,pp))
