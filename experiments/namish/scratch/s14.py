import warnings; warnings.filterwarnings('ignore')
import sys, pickle, numpy as np, pandas as pd, lightgbm as lgb
sys.path.append('/home/claude/work')
from evalver import rank5, PC, NR, SEEDS
from s8 import F2, todist
from train_eval import ap
from sbase import D, NEW
Q,QA,Dd,DA,WW=pickle.load(open(f'{D}/pipe_s10_s1.pkl','rb')); Lc,R2,D2,D2A=pickle.load(open(f'{D}/pipe_s10_s2.pkl','rb'))
p=np.zeros(len(R2)); F=[f for f in F2 if f!='leo']
for leo in [0.,1.]:
    S=(R2.leo==leo).values
    for k in range(5):
        t=S&(R2.fold.values!=k); e=S&(R2.fold.values==k)
        p[e]=np.mean([lgb.train(dict(PC,seed=s),lgb.Dataset(R2.loc[t,F],R2.y[t]),NR).predict(R2.loc[e,F]) for s in SEEDS],0)
Dx=todist(R2,p)
orig=Q.split.map(lambda s:(not s.startswith('c88')) or int(s.split('|')[2])<20).values
for name,DD in [('S10 joint stage-2',D2),('S14 per-species stage-2',Dx)]:
    a=np.array([ap(rank5(DD[(s,x)]),t) for s,x,t in zip(Q.split,Q.qid,Q.truth)]); res=[]
    for lab,m in [('70%',Q.split.str.startswith('cal').values),('88%',Q.split.str.startswith('c88').values&orig)]:
        o={sp:a[m&(Q.sp==sp).values].mean() for sp in ['hyena','leopard']}; res.append(f'{lab} hy {o["hyena"]:.4f} leo {o["leopard"]:.4f} comb {(o["hyena"]*1217+o["leopard"]*1574)/2791:.4f}')
    w=np.array([WW.get((s,x),np.nan) for s,x in zip(Q.split,Q.qid)]); ok=~np.isnan(w)
    o={sp:np.average(a[ok&(Q.sp==sp).values],weights=w[ok&(Q.sp==sp).values]) for sp in ['hyena','leopard']}
    res.append(f'test-like comb {(o["hyena"]*1217+o["leopard"]*1574)/2791:.4f}')
    print(f'{name:26s} '+' | '.join(res),flush=True)
