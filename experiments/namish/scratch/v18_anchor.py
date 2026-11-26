"""Validation 2: real v13 (leopards: v13 decision layer; hyenas: Shashank's ranking) + override from pooled
scratch-model evidence, on Shashank's 10 splits with test-like weights. Leak-free pair model by identity fold."""
import warnings; warnings.filterwarnings('ignore')
import glob, pickle, numpy as np, pandas as pd, lightgbm as lgb
from v18_lib import *
from train_eval import ap, ident, fold_of
from group_pool import PP
from sbase import D
CA,QA,pcA,pnA=pickle.load(open(f'{D}/scratch_anchor_scores.pkl','rb')); Dk=dists(CA,QA,pcA,pnA)
qv=pickle.load(open(f'{D}/v13val.pkl','rb')); W=pickle.load(open(f'{D}/shiftw_A.pkl','rb'))
Ls=[]
for f in glob.glob(f'{D}/qq20S_*.pkl'):
    sp,seed=f.split('_')[-2],f.split('_')[-1][:-4]; L=pickle.load(open(f,'rb')); L['split']=f'A{sp}{seed}'; Ls.append(L)
L=pd.concat(Ls,ignore_index=True); L=L[[(s,a) in Dk and (s,b) in Dk for s,a,b in zip(L.split,L.a,L.b)]]
L,Pq,qi=pairs_features(L,Dk)
Lc=pickle.load(open(f'{D}/v18_calpairs.pkl','rb'))
fa=np.array([fold_of(ident[x]) for x in Lc.a]); fb=np.array([fold_of(ident[x]) for x in Lc.b]); fl=np.array([fold_of(ident[x]) for x in L.a])
p2=np.zeros(len(L))
for k in range(5):
    t=(fa!=k)&(fb!=k); e=fl==k
    p2[e]=np.mean([lgb.train(dict(PP,seed=s),lgb.Dataset(Lc.loc[t,PFALL],Lc.y[t]),300).predict(L.loc[e,PFALL]) for s in (1,2,3)],0)
L['p2']=p2; Qp=pool(Pq,weights(L,qi),0.5,1)
rows=[]
for i,r in qv.iterrows():
    k=(f'A{r.sp}{r.split}',r.qid); base=list(r.v13) if r.sp=='leopard' else list(r.before)
    o,alt=override(base,Qp[qi[k]]) if k in qi else (base,base)
    rows.append((r.sp,r.split,ap(base,r.truth),ap(o,r.truth),o!=base,W[i]))
R=pd.DataFrame(rows,columns=['sp','split','a0','a1','chg','w'])
pickle.dump((L,R),open(f'{D}/v18_anchor.pkl','wb'))
for sp,d in R.groupby('sp'):
    per=d.groupby('split').apply(lambda x:np.average(x.a1-x.a0,weights=x.w))
    print(f'{sp}: real-v13 base {np.average(d.a0,weights=d.w):.4f} -> override {np.average(d.a1,weights=d.w):.4f} | weighted {np.average(d.a1-d.a0,weights=d.w):+.4f} unweighted {(d.a1-d.a0).mean():+.4f} | {(per>0).sum()}/5 worst {per.min():+.4f} | rows changed {d.chg.mean():.1%}')
