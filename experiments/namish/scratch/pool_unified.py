"""Pooling on top of S7 (unified model) distributions: calibrated OOF pair model + anchor fold pair models."""
import warnings; warnings.filterwarnings('ignore')
import sys, glob, pickle, numpy as np, pandas as pd, lightgbm as lgb
sys.path.append('/home/claude/work')
from sklearn.metrics import roc_auc_score
from evalver import load, rank5, report_anchor, SEEDS
from v18_lib import pairs_features, weights, PFALL
from group_pool import pool as gpool, oof_same, PP
import group_pool as gp
from train_eval import fold_of, ident, ap
from sbase import D, NEW
gp.PF=PFALL
Dd,DA=pickle.load(open(f'{D}/unified_dists.pkl','rb')); W=pickle.load(open(f'{D}/s4_testlike_w.pkl','rb'))
C7,Q7=load('s4','cal'); C8,Q8=load('s4','c88'); CA,QA=load('s4','anc'); Q=pd.concat([Q7,Q8],ignore_index=True)
Lc=pd.concat([pickle.load(open(f,'rb')) for f in glob.glob(f'{D}/scratch_qq_*.pkl')],ignore_index=True); Lc['split']=[f'cal|{s[:-1]}|{s[-1]}' for s in Lc.split]
L8=pd.concat([pickle.load(open(f,'rb')) for f in glob.glob(f'{D}/s2_c88qq_*.pkl')],ignore_index=True)
Lc=pd.concat([Lc[['a','b','inl','split']],L8[['a','b','inl','split']]],ignore_index=True); Lc=Lc[[(s,a) in Dd and (s,b) in Dd for s,a,b in zip(Lc.split,Lc.a,Lc.b)]]
Lc,Pqc,qic=pairs_features(Lc,Dd); Lc['p2'],Lc['y']=oof_same(Lc,ident)
print(f'pair AUC {roc_auc_score(Lc.y,Lc.p2):.4f}',flush=True)
Qp=gpool(Pqc,weights(Lc,qic),0.5,1); Dp={k:Qp[qic[k]] if k in qic else Dd[k] for k in Dd}
a=np.array([ap(rank5(Dp[(s,x)]),t) for s,x,t in zip(Q.split,Q.qid,Q.truth)])
for lab,m in [('70%',Q.split.str.startswith('cal').values),('88%',Q.split.str.startswith('c88').values)]:
    o={sp:a[m&(Q.sp==sp).values].mean() for sp in ['hyena','leopard']}
    print(f'S7 pooled {lab}: hyena {o["hyena"]:.4f} leopard {o["leopard"]:.4f} combined {(o["hyena"]*1217+o["leopard"]*1574)/2791:.4f}',flush=True)
o={sp:np.average(a[(Q.sp==sp).values],weights=W.values[(Q.sp==sp).values]) for sp in ['hyena','leopard']}
print(f'S7 pooled test-like weighted: hyena {o["hyena"]:.4f} leopard {o["leopard"]:.4f} combined {(o["hyena"]*1217+o["leopard"]*1574)/2791:.4f}  (S4 pooled 0.8770)',flush=True)
La=[]
for f in glob.glob(f'{D}/qq20S_*.pkl'):
    sp,s=f.split('_')[-2],f.split('_')[-1][:-4]; x=pickle.load(open(f,'rb')); x['split']=f'anc|{sp}|{s}'; La.append(x)
La=pd.concat(La,ignore_index=True); La=La[[(s,a) in DA and (s,b) in DA for s,a,b in zip(La.split,La.a,La.b)]]
La,Pqa,qia=pairs_features(La,DA)
fa=np.array([fold_of(ident[x]) for x in Lc.a]); fb=np.array([fold_of(ident[x]) for x in Lc.b]); fl=np.array([fold_of(ident[x]) for x in La.a]); p2=np.zeros(len(La))
for k in range(5):
    t=(fa!=k)&(fb!=k); e=fl==k
    p2[e]=np.mean([lgb.train(dict(PP,seed=s),lgb.Dataset(Lc.loc[t,PFALL],Lc.y[t]),300).predict(La.loc[e,PFALL]) for s in SEEDS],0)
La['p2']=p2; Qa=gpool(Pqa,weights(La,qia),0.5,1)
qv=pickle.load(open(f'{D}/v13val.pkl','rb')); WA=pickle.load(open(f'{D}/shiftw_A.pkl','rb'))
report_anchor('S7 pooled',QA,{k:rank5(Qa[qia[k]]) if k in qia else rank5(DA[k]) for k in DA},qv,WA)
pickle.dump((Lc,Dp),open(f'{D}/s7_pool_state.pkl','wb'))
