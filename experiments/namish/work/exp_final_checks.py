import warnings; warnings.filterwarnings('ignore')
import pickle, numpy as np, pandas as pd, lightgbm as lgb
from common import *
from tune import *
from oof import P, lists
from hardeval import report
from pipeline7 import F1, LF, GF
from leakfree import idfold
V,p2=pickle.load(open('/home/claude/data/valfeats11_12.pkl','rb'))
C,T,truth,sp=lists(V,p2)
s,(a,b)=tune_new(C,T,truth); print(f'shared thresholds: {s:.4f} ({a:.3f},{b:.3f})')
tot=0
for x in ['hyena','leopard']:
    m=sp==x; r=tune_new([c for c,k in zip(C,m) if k],T[m],[t for t,k in zip(truth,m) if k]); tot+=r[0]*m.sum(); print(' ',x,round(r[0],4),np.round(r[1],3))
print(f'per-species thresholds: {tot/len(sp):.4f}   (in-sample tuning; gain must exceed ~0.001 to matter)',flush=True)
# lambdarank on stage-2 features, leak-free folds
F=F1+LF+GF; d=V.sort_values('qi').reset_index(drop=True); fold=idfold(d); p=np.zeros(len(d))
for k in range(4):
    t=fold!=k; grp=d[t].groupby('qi',sort=False).size().values
    m=lgb.train(dict(objective='lambdarank',learning_rate=.03,num_leaves=63,min_data_in_leaf=80,feature_fraction=.8,bagging_fraction=.8,bagging_freq=1,lambdarank_truncation_level=6,num_threads=2,verbose=-1),
                lgb.Dataset(d.loc[t,F],d.y[t],group=grp),800)
    p[~t]=m.predict(d.loc[~t,F])
# blend: rank by average of binary prob and lambdarank-rank-normalised score; keep binary prob for new decision
pb=V.set_index(V.index).p2 if 'p2' in V else None
d['pl']=p; d['pb']=pd.Series(p2,index=V.index).reindex(V.sort_values('qi').index).values
d['plr']=d.groupby('qi').pl.rank(pct=True); d['pbr']=d.groupby('qi').pb.rank(pct=True)
Cl,_,truth_l,_=lists(d.assign(),d.pl.values); _,Tb,_,_=lists(d,d.pb.values)
print('lambdarank order + binary new decision:',round(tune_new(Cl,Tb,truth_l)[0],4))
Cm,_,_,_=lists(d,(d.plr+d.pbr).values); print('rank-average blend order + binary new decision:',round(tune_new(Cm,Tb,truth_l)[0],4))
