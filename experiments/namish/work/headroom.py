import warnings; warnings.filterwarnings('ignore')
import pickle, numpy as np, pandas as pd
from common import *
from tune import *
from oof import oof, lists
from pipeline6 import F1, LF, PP, R
from hardeval import hardness
V=pickle.load(open('/home/claude/data/valfeats6L.pkl','rb'))
V['p2']=oof(V,F1+LF,R,PP); pickle.dump(V[['qi','p2']],open('/home/claude/data/v6_oof.pkl','wb'))
H=hardness()
d=V.sort_values(['qi','p2'],ascending=[True,False])
rows=[]
for qi,g in d.groupby('qi',sort=False):
    rows.append(dict(qi=qi,sp=g.sp.values[0],truth=g.truth.values[0],cands=list(g.cand.values[:5]),p0=g.p2.values[0],
                     p1=g.p2.values[1] if len(g)>1 else 0,inl0=g.inl_max.values[0],
                     h=H[(g.seed.values[0],g.qid.values[0])],rank_true=(list(g.cand.values).index(g.truth.values[0]) if g.truth.values[0] in set(g.cand.values) else -1)))
Q=pd.DataFrame(rows); C=list(Q.cands); T=Q.p0.values; truth=list(Q.truth)
s,(a,b)=tune_new(C,T,truth); P_=build_preds(C,T,a,b)
def ap(p,t): return next((1/(k+1) for k,x in enumerate(p[:5]) if x==t),0)
Q['ap']=[ap(p,t) for p,t in zip(P_,truth)]; Q['new']=Q.truth==NEW
print(f'v6 OOF MAP@5 {s:.4f}  thresholds {a:.3f}/{b:.3f}')
print(Q.groupby(['sp','new']).ap.agg(['mean','size']).round(4))
# oracle new placement: new at #1 exactly when truly new
orc=[(['new_individual']+c)[:5] if t==NEW else (c+[NEW])[:5] for c,t in zip(C,truth)]
print('oracle new/known decision MAP',round(map5(orc,truth),4))
k=Q[~Q.new]
print('known: true animal rank in model list: ', k.rank_true.value_counts().sort_index().head(8).to_dict())
print('known queries: share predicted NEW at #1 (false new):',(k.p0<a).mean().round(3),'  new queries: share given known at #1 (missed new):',(Q[Q.new].p0>=a).mean().round(3))
# loss decomposition
lost=1-Q.ap
print('MAP lost by: known-false-new',round(lost[(~Q.new)&(Q.p0<a)].sum()/len(Q),4),
      ' known-wrong-rank',round(lost[(~Q.new)&(Q.p0>=a)].sum()/len(Q),4),' new-missed',round(lost[Q.new].sum()/len(Q),4))
pickle.dump(Q,open('/home/claude/data/v6_queries.pkl','wb'))
