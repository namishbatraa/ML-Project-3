import warnings; warnings.filterwarnings('ignore')
import pickle, numpy as np, pandas as pd, lightgbm as lgb
from common import map5
from tune import tune_new, build_preds
from newclf import *
from hardeval import hardness
V=pickle.load(open('/home/claude/data/valfeats6L.pkl','rb')); o=pickle.load(open('/home/claude/data/v6_oof.pkl','rb'))
V['p2']=o.p2.values
qt=query_table(V)
meta=V.groupby('qi').agg(seed=('seed','first'),qid=('qid','first'),truth=('truth','first'),sp=('sp','first')).reindex(qt.index)
y=(meta.truth==NEW).astype(int).values
d=V.sort_values(['qi','p2'],ascending=[True,False]); gg=d.groupby('qi',sort=False)
C=gg.cand.apply(lambda s:list(s.values[:5])).reindex(qt.index).tolist(); PC=gg.p2.apply(lambda s:list(s.values[:5])).reindex(qt.index).tolist()
truth=meta.truth.tolist()
NP=dict(objective='binary',learning_rate=0.03,num_leaves=31,min_data_in_leaf=30,feature_fraction=0.8,bagging_fraction=0.8,bagging_freq=1,lambda_l2=1.0,verbose=-1)
def oofq(X,rounds=500):
    p=np.zeros(len(X))
    for s in range(3):
        t=(meta.seed!=s).values
        p[~t]=lgb.train(NP,lgb.Dataset(X[t],y[t]),rounds).predict(X[~t])
    return p
from sklearn.metrics import roc_auc_score
F=list(qt.columns)
q1=oofq(qt[F].values); print('new-clf stage1 AUC',round(roc_auc_score(y,q1),4),'  (baseline 1-p0 AUC',round(roc_auc_score(y,-qt.p0),4),')')
key_of={qi:(s,q) for qi,s,q in zip(qt.index,meta.seed,meta.qid)}
L=pickle.load(open('/home/claude/data/qq_val.pkl','rb'))
ln=link_new(qt,L,key_of,dict(zip(qt.index,q1)))
X2=pd.concat([qt,ln],axis=1); q2=oofq(X2.values); print('new-clf stage2 AUC',round(roc_auc_score(y,q2),4))
H=hardness(); hh=np.array([H[(s,q)] for s,q in zip(meta.seed,meta.qid)]); tr_=np.array(truth)
def rep(name,P):
    out=[]
    for thr in [9,.45,.35]:
        m=(tr_==NEW)|(hh<thr); out.append(map5([p for p,x in zip(P,m) if x],list(tr_[m])))
    print(f'{name:44s} all {out[0]:.4f}  hard {out[1]:.4f}  very hard {out[2]:.4f}',flush=True)
s,(a,b)=tune_new(C,qt.p0.values,truth); rep('v6 (threshold on p0)',build_preds(C,qt.p0.values,a,b))
for nm,q in [('stage1',q1),('stage2',q2)]:
    s,(a,b)=tune_new(C,1-q,truth); rep(f'threshold on new-clf {nm} (tuned)',build_preds(C,1-q,a,b))
    rep(f'expected-AP placement, new-clf {nm}',expected_ap_lists(C,PC,q))
pickle.dump((qt,meta,q1,q2),open('/home/claude/data/newclf_val.pkl','wb'))
