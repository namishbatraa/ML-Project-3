import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import exp_ablate as A, exp_improve2 as E
from exp_decision4 import oof, R
from decision import NEW
V,q,QF2,CF2=A.V,A.q,A.QF2,A.CF2; P30=dict(E.P,num_leaves=15,min_data_in_leaf=80)
r=[oof(V,q,QF2,CF2,s,P30,R) for s in (0,1,2)]; pn=np.mean([x[0] for x in r],0); pc=np.mean([x[1] for x in r],0)
before={i:list(b)[:5] for i,b in zip(q.index,q.before)}
lay=E.reorder_known(A.decide_opts(pn,pc,allow_new=False),pc); hy=E.reorder_known(before,pc)
res={i:(lay[i] if s=='leopard' else hy[i]) for i,s in zip(q.index,q.sp)}
for sp in ['hyena','leopard']:
    d=q[q.sp==sp]; rows=[]
    for i,t in zip(d.index,d.truth):
        l=res[i]; p=l.index(t)+1 if t in l else 0
        rows.append((d.at[i,'split'],p,t==NEW, p>1 and t!=NEW and NEW in l[:p-1]))
    D=pd.DataFrame(rows,columns=['split','pos','isnew','behind'])
    D['ap']=np.where(D.pos>0,1/D.pos.replace(0,1),0.)
    m=D.groupby('split').ap.mean().mean()
    print(f"{sp}: MAP@5 {m:.3f} top-1 {(D.pos==1).mean():.3f} top-5 {(D.pos>0).mean():.3f} | lost {1-m:.3f}: not in 5 guesses {(D.pos==0).mean():.3f}, "
          f"in list not 1st {1-m-(D.pos==0).mean():.3f}, of which known behind new {((1-D.ap)*D.behind).mean():.3f} | new photos missed {((D.pos==0)&D.isnew).mean():.3f}")
