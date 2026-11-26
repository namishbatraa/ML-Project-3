import warnings; warnings.filterwarnings('ignore')
import glob
from decision import *
from chainfeat import add_chain, CHF
import decision as D
V=pickle.load(open('/home/claude/data/dec_val.pkl','rb'))
L=pd.concat([pickle.load(open(f,'rb')) for f in glob.glob('/home/claude/data/qqS_*.pkl')]); L['split']=L.seed.str[1:]
V=add_chain(V,L)
q,pnd0,pc0=pickle.load(open('/home/claude/data/dec_oof.pkl','rb'))
lq=V.groupby('qi')[['lk_n','lk_qmax']].first(); q=q.join(lq)
q['his1_lk']=V[V.sh_brank<5].sort_values('sh_brank').groupby('qi').head(1).set_index('qi').lk_inl.reindex(q.index)
q['lk_max']=V.groupby('qi').lk_inl.max().reindex(q.index)
QF2=QF+['lk_n','lk_qmax','his1_lk','lk_max']; CF2=CF+CHF
V['fold']=folds(tr.identity.values[V.qidx.values])
yq=(q.truth==NEW).astype(int).values; pn=np.zeros(len(q)); pc=np.zeros(len(V)); kn=(V.truth!=NEW).values
for k in range(5):
    t=q.fold.values!=k; pn[~t]=lgb.train(P,lgb.Dataset(q.loc[t,QF2],yq[t]),R).predict(q.loc[~t,QF2])
    tr_=(V.fold.values!=k)&kn; e=V.fold.values==k; pc[e]=lgb.train(P,lgb.Dataset(V.loc[tr_,CF2],V.y[tr_]),R).predict(V.loc[e,CF2])
from sklearn.metrics import roc_auc_score
print('P(new) AUC with chains',round(roc_auc_score(yq,pn),4),'(before 0.9341, his 0.9328)')
pnd=dict(zip(q.index,pn)); pickle.dump((q,pnd,pc,V),open('/home/claude/data/dec_oof2.pkl','wb'))
q['base']=[ap(b,t) for b,t in zip(q.before,q.truth)]
for margin in [0.05]:
    res=decide(q,V,pnd,pc,margin); q['new']=[ap(res[i],t) for i,t in zip(q.index,q.truth)]; q['chg']=[res[i]!=b for i,b in zip(q.index,q.before)]
    for sp in ['hyena','leopard']:
        d=q[q.sp==sp]; per=d.groupby('split').apply(lambda x:x.new.mean()-x.base.mean())
        print(f'  margin {margin} {sp:8s} his {d.base.mean():.4f} -> {d.new.mean():.4f} ({d.new.mean()-d.base.mean():+.4f})  splits improved {(per>0).sum()}/5  worst {per.min():+.4f}  changed {d.chg.sum()}')
