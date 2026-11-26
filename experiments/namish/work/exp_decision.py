import warnings; warnings.filterwarnings('ignore')
from decision import *
V=pickle.load(open('/home/claude/data/dec_val.pkl','rb'))
ident=tr.identity.values[V.qidx.values]; V['fold']=folds(ident)
q=qtable(V); q['fold']=folds(tr.identity.values[q.qidx.values.astype(int)])
bef={}
import glob
from fusion import his_table
from common import te
FID=pd.concat([tr,te],ignore_index=True).id.values
for sp in ['hyena','leopard']:
    for seed in V[V.sp==sp].split.unique():
        H,Q=his_table(sp,seed,FID)
        for qid,b in zip(Q.qid,Q.sh_before): bef[(seed,qid)]=list(b)
q['before']=[bef[(s,i)] for s,i in zip(q.split,q.qid)]
yq=(q.truth==NEW).astype(int).values; pn=np.zeros(len(q)); pc=np.zeros(len(V))
kn=(V.truth!=NEW).values
for k in range(5):
    t=q.fold.values!=k; m=lgb.train(P,lgb.Dataset(q.loc[t,QF],yq[t]),R); pn[~t]=m.predict(q.loc[~t,QF])
    tr_=(V.fold.values!=k)&kn; m2=lgb.train(P,lgb.Dataset(V.loc[tr_,CF],V.y[tr_]),R); e=V.fold.values==k; pc[e]=m2.predict(V.loc[e,CF])
from sklearn.metrics import roc_auc_score
print('P(new) AUC',round(roc_auc_score(yq,pn),4),' vs his own new prob',round(roc_auc_score(yq,q.sh_pnew),4))
pnd=dict(zip(q.index,pn)); pickle.dump((q,pnd,pc),open('/home/claude/data/dec_oof.pkl','wb'))
q['base']=[ap(b,t) for b,t in zip(q.before,q.truth)]
for margin in [0.02,0.05,0.1]:
    res=decide(q,V,pnd,pc,margin); q['new']=[ap(res[i],t) for i,t in zip(q.index,q.truth)]; q['chg']=[res[i]!=b for i,b in zip(q.index,q.before)]
    print(f'\nmargin {margin}: changed {q.chg.sum()} of {len(q)}')
    for sp in ['hyena','leopard']:
        d=q[q.sp==sp]; per=d.groupby('split').apply(lambda x:x.new.mean()-x.base.mean())
        print(f'  {sp:8s} his {d.base.mean():.4f} -> {d.new.mean():.4f} ({d.new.mean()-d.base.mean():+.4f})  splits improved {(per>0).sum()}/5  worst {per.min():+.4f}  changed {d.chg.sum()}')
