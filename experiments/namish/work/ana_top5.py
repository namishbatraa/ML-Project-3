import warnings; warnings.filterwarnings('ignore')
import pickle, numpy as np, pandas as pd
from exp_decision4 import tables
from decision import decide, ap, NEW
V,q,QF2,CF2=tables('A',None,False)
pn,pc=pickle.load(open('/home/claude/data/dec4_pred_A_std.pkl','rb'))
res=decide(q,V,dict(zip(q.index,pn)),pc,0.05)
q['v13']=[res[i] if s=='leopard' else b for i,s,b in zip(q.index,q.sp,q.before)]
def pos(l,t):
    l=list(l)[:5]; return l.index(t)+1 if t in l else 0
q['pos']=[pos(l,t) for l,t in zip(q.v13,q.truth)]
q['isnew']=q.truth==NEW
for sp in ['hyena','leopard']:
    d=q[q.sp==sp]
    m=d.groupby('split').apply(lambda x: pd.Series({
        'map5':np.mean([1/p if p else 0 for p in x.pos]),
        'top1':(x.pos==1).mean(),'top5':(x.pos>0).mean()})).mean()
    lost=1-m.map5
    miss=(d.pos==0).mean()
    lowpos=1-m.map5-miss
    # within 'right answer in list but not first': split known/new
    kn=d[~d.isnew]; nw=d[d.isnew]
    k_behind_new=sum((1-1/p) for p,l,t in zip(kn.pos,kn.v13,kn.truth) if p>1 and NEW in list(l)[:p-1])/len(d)
    print(f"{sp:8s} MAP@5 {m.map5:.3f}  top-1 {m.top1:.3f}  top-5 {m.top5:.3f} | points lost {lost:.3f}: "
          f"answer not in 5 guesses {miss:.3f}, in list but not 1st {lowpos:.3f} "
          f"(of which known animal placed behind new_individual {k_behind_new:.3f}) | "
          f"truly-new photos {d.isnew.mean():.2f}, missed-new {((d.pos==0)&d.isnew).mean():.3f}, missed-known {((d.pos==0)&~d.isnew).mean():.3f}")
