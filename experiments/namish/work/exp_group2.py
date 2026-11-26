"""G2: better same-animal model (pair features v2) + pooling. Settings chosen on DEV splits only,
then confirmed on the held-out splits fixed in pairfeat2.HOLD."""
import warnings; warnings.filterwarnings('ignore')
import os, itertools
from exp_w import *
from group_pool import *
from pairfeat2 import add_pair2, PF2, HOLD
from sklearn.metrics import roc_auc_score
ident=dict(zip(tr.id,tr.identity))
V,q,_,_=tables('A',L6,False); pn,pc=pickle.load(open('/home/claude/data/dec4_pred_A_std.pkl','rb'))
r13=decide(q,V,dict(zip(q.index,pn)),pc,0.05); a13=pd.Series([ap(r13[i],t) for i,t in zip(q.index,q.truth)],index=q.index)
P=distributions(q,V,dict(zip(q.index,pn)),pc)
idx={(s,x):i for i,s,x in zip(q.index,q.split,q.qid)}
f='/home/claude/data/g2_pairs.pkl'
if os.path.exists(f): Lp=pickle.load(open(f,'rb'))
else:
    Lp=pickle.load(open('/home/claude/data/g1_pairs.pkl','rb')); Lp=add_pair2(Lp,P,idx)
    import group_pool as gp; gp.PF=PF+PF2
    Lp['p2'],_=oof_same(Lp,ident); pickle.dump(Lp,open(f,'wb'))
print(f'same-animal AUC: G1 features {roc_auc_score(Lp.y,Lp.p):.4f} -> G2 features {roc_auc_score(Lp.y,Lp.p2):.4f}',flush=True)
for t in [.5,.8,.9]:
    m=Lp.p2>t; print(f'   P(same)>{t}: precision {Lp.y[m].mean():.3f}  recall {Lp.y[m].sum()/Lp.y.sum():.3f}   (G1: {Lp.y[Lp.p>t].mean():.3f} / {Lp.y[Lp.p>t].sum()/Lp.y.sum():.3f})')
def Wmk(tf):
    Wx={}
    for s,a,b,p in zip(Lp.split,Lp.a,Lp.b,Lp.p2):
        i,j=idx.get((s,a)),idx.get((s,b))
        if i is not None and j is not None: Wx.setdefault(i,[]).append((j,tf(p)))
    return Wx
def score(R,sp,splits):
    a=pd.Series([ap(R[i],t) for i,t in zip(q.index,q.truth)],index=q.index)
    m=(q.sp==sp)&q.split.isin(splits); d=a[m]-a13[m]; w=W[q.index[m]]
    per=pd.Series({s:np.average(d[q.split[m]==s],weights=w[q.split[m]==s]) for s in splits})
    return np.average(d,weights=w), d.mean(), per
grid=list(itertools.product([0.25,0.5,1.0],['p','p2']))
Ws={'p':Wmk(lambda p:p),'p2':Wmk(lambda p:p*p)}
res={}
for lam,tf in grid:
    Q=pool(P,Ws[tf],lam,1); res[(lam,tf)]={i:rank5(Q[i]) for i in q.index}
pickle.dump(res,open('/home/claude/data/g2_rankings.pkl','wb'))
for sp in ['hyena','leopard']:
    dev=[s for s in sorted(q[q.sp==sp].split.unique()) if s not in HOLD[sp]]
    print(f'\n{sp} DEV splits {dev}:')
    sc={k:score(R,sp,dev) for k,R in res.items()}
    for k,(wg,ug,per) in sc.items(): print(f'   lam {k[0]:<4} w={k[1]:3s} weighted {wg:+.4f} unweighted {ug:+.4f} per-split {per.round(4).tolist()}')
    best=max(sc,key=lambda k:sc[k][0]); wg,ug,per=score(res[best],sp,HOLD[sp])
    print(f'   chosen on DEV: lam {best[0]} w={best[1]}  ->  HOLD-OUT {HOLD[sp]}: weighted {wg:+.4f} unweighted {ug:+.4f} per-split {per.round(4).tolist()}')
    wg,ug,per=score(res[best],sp,sorted(q[q.sp==sp].split.unique())); print(f'   all 5 splits: weighted {wg:+.4f} unweighted {ug:+.4f} better {(per>0).sum()}/5')
