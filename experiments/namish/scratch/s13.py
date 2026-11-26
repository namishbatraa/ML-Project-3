"""S13: stage-2 (learned pooling) + the photo's own evidence strength as context features."""
import warnings; warnings.filterwarnings('ignore')
import sys, pickle, numpy as np, pandas as pd, lightgbm as lgb
sys.path.append('/home/claude/work')
from evalver import rank5, PC, NR, SEEDS
from s8 import F2, todist
from train_eval import ap
from sbase import D, NEW
Q,QA,Dd,DA,WW=pickle.load(open(f'{D}/pipe_s10_s1.pkl','rb')); Lc,R2,D2,D2A=pickle.load(open(f'{D}/pipe_s10_s2.pkl','rb'))
CTX=['w1','l1','p1','k1','s1','w_gap12','p_gap12','nkp','gfrac','agree_top']
R=R2.merge(Q[['split','qid']+CTX].rename(columns={c:'ctx_'+c for c in CTX}),on=['split','qid'],how='left')
F=F2+['ctx_'+c for c in CTX]; p=np.zeros(len(R))
for k in range(5):
    t=R.fold.values!=k; ms=[lgb.train(dict(PC,seed=s),lgb.Dataset(R.loc[t,F],R.y[t]),NR) for s in SEEDS]
    e=~t; p[e]=np.mean([m.predict(R.loc[e,F]) for m in ms],0)
Dx=todist(R,p); pickle.dump(Dx,open(f'{D}/s13_dists.pkl','wb'))
orig=Q.split.map(lambda s:(not s.startswith('c88')) or int(s.split('|')[2])<20).values
for name,DD in [('S10 (current best)',D2),('S13 (+own-evidence context)',Dx)]:
    a=np.array([ap(rank5(DD[(s,x)]),t) for s,x,t in zip(Q.split,Q.qid,Q.truth)]); res=[]
    for lab,m in [('70%',Q.split.str.startswith('cal').values),('88%',Q.split.str.startswith('c88').values&orig),('88% extra',Q.split.str.startswith('c88').values&~orig)]:
        o={sp:a[m&(Q.sp==sp).values].mean() for sp in ['hyena','leopard']}; res.append(f'{lab} {(o["hyena"]*1217+o["leopard"]*1574)/2791:.4f}')
    w=np.array([WW.get((s,x),np.nan) for s,x in zip(Q.split,Q.qid)]); ok=~np.isnan(w)
    o={sp:np.average(a[ok&(Q.sp==sp).values],weights=w[ok&(Q.sp==sp).values]) for sp in ['hyena','leopard']}
    res.append(f'test-like {(o["hyena"]*1217+o["leopard"]*1574)/2791:.4f}')
    print(f'{name:30s} '+' | '.join(res),flush=True)
