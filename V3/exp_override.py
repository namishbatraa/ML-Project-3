from config import *
import warnings; warnings.filterwarnings('ignore')
import pickle, glob, os, numpy as np, pandas as pd
from common import tr, te
from fusion import his_table
NEW='new_individual'; FID=pd.concat([tr,te],ignore_index=True).id.values
def ap(p,t): return next((1/(k+1) for k,x in enumerate(p[:5]) if x==t),0)
def run(spf):
    rows=[]
    for f in sorted(glob.glob(f'{WORK}valS_{spf}*.pkl')):
        sp,seed=f.split('_')[1],f.split('_')[2][:-4]
        V=pickle.load(open(f,'rb')); H,Q=his_table(sp,seed,FID)
        g=V.sort_values(['qid','inl_max'],ascending=[True,False]).groupby('qid')
        top=g.head(1).set_index('qid'); sec=g.inl_max.apply(lambda s: s.values[1] if len(s)>1 else 0)
        truth=V.drop_duplicates('qid').set_index('qid').truth
        for qid,b in zip(Q.qid,Q.sh_before):
            rows.append(dict(sp=sp,seed=seed,qid=qid,before=list(b),truth=truth[qid],cand=top.cand[qid],inl=top.inl_max[qid],second=sec[qid]))
    return pd.DataFrame(rows)
for spf in ['hyena','leopard']:
    D=run(spf)
    if not len(D): continue
    base=np.mean([ap(b,t) for b,t in zip(D.before,D.truth)])
    print(f'{spf}: queries {len(D)}  Shashank alone {base:.4f}')
    for T in [10,15,20,30]:
        for ratio in [2,3]:
            out=[];n=0
            for b,c,i,s,t in zip(D.before,D.cand,D.inl,D.second,D.truth):
                L=list(b)
                if i>=T and s*ratio<=i and L[0]!=c: L=[c]+[x for x in L if x!=c]; n+=1
                out.append(ap(L[:5],t))
            print(f'   override inl>={T:2d} ratio {ratio}: changed {n:4d}  MAP {np.mean(out):.4f}  ({np.mean(out)-base:+.4f})')
