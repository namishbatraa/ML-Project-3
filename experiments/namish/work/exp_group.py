"""G1: transductive evidence pooling, evaluated leak-free against v13 on Shashank's 10 splits."""
import warnings; warnings.filterwarnings('ignore')
import os
from exp_w import *
from group_pool import *
ident=dict(zip(tr.id,tr.identity))
V,q,_,_=tables('A',L6,False); pn,pc=pickle.load(open('/home/claude/data/dec4_pred_A_std.pkl','rb'))
r13=decide(q,V,dict(zip(q.index,pn)),pc,0.05); a13=pd.Series([ap(r13[i],t) for i,t in zip(q.index,q.truth)],index=q.index)
P=distributions(q,V,dict(zip(q.index,pn)),pc)
f='/home/claude/data/g1_pairs.pkl'
if os.path.exists(f): Lp=pickle.load(open(f,'rb'))
else:
    Lp=pair_table(L20.copy()); Lp['p'],Lp['y']=oof_same(Lp,ident); pickle.dump(Lp,open(f,'wb'))
from sklearn.metrics import roc_auc_score
print(f'same-animal model: pairs {len(Lp)}  AUC {roc_auc_score(Lp.y,Lp.p):.4f}  positives {Lp.y.mean():.3f}',flush=True)
idx={(s,x):i for i,s,x in zip(q.index,q.split,q.qid)}
Wt={}
for s,a,b,p in zip(Lp.split,Lp.a,Lp.b,Lp.p):
    i,j=idx.get((s,a)),idx.get((s,b))
    if i is not None and j is not None: Wt.setdefault(i,[]).append((j,p))
def evaluate(name,R):
    a=pd.Series([ap(R[i],t) for i,t in zip(q.index,q.truth)],index=q.index)
    for sp in ['hyena','leopard']:
        m=q.sp==sp; d=a[m]-a13[m]; w=W[q.index[m]]
        per=pd.Series({s:np.average(d[q.split[m]==s],weights=w[q.split[m]==s]) for s in sorted(q.split[m].unique())})
        print(f'{name:10s} {sp:8s} MAP {np.average(a[m],weights=w):.4f} | vs v13 weighted {np.average(d,weights=w):+.4f} unweighted {d.mean():+.4f} splits {(per>0).sum()}/5 worst {per.min():+.4f}',flush=True)
    return a
evaluate('single',{i:rank5(P[i]) for i in q.index})
for r in [1,2]:
    Q=pool(P,Wt,1.0,r); evaluate(f'pool r{r}',{i:rank5(Q[i]) for i in q.index})
