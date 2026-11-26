"""Stage-2 (pair model + learned pooling) from a saved stage-1 pickle, memory-lean."""
import warnings; warnings.filterwarnings('ignore')
import sys, pickle, gc, numpy as np, pandas as pd, lightgbm as lgb
sys.path.append('/home/claude/work')
import pipeline_s8 as P8
from pipeline_s8 import cal_pairs, anc_pairs, report
from s8 import stage2_rows, fit_eval, todist
from v18_lib import pairs_features, weights, PFALL
from group_pool import oof_same, PP
from train_eval import fold_of, ident
from evalver import SEEDS
from sbase import D
tag=sys.argv[1]; Q,QA,Dd,DA,WW=pickle.load(open(f'{D}/pipe_{tag}_s1.pkl','rb')); P8.WW=WW
W0=pickle.load(open(f'{D}/s4_testlike_w.pkl','rb')); qv=pickle.load(open(f'{D}/v13val.pkl','rb')); WA=pickle.load(open(f'{D}/shiftw_A.pkl','rb'))
Lc,_,_=pairs_features(cal_pairs(Dd),Dd); Lc['p2'],Lc['y']=oof_same(Lc,ident); gc.collect()
La,_,_=pairs_features(anc_pairs(DA),DA)
fa=np.array([fold_of(ident[x]) for x in Lc.a]); fb=np.array([fold_of(ident[x]) for x in Lc.b]); fl=np.array([fold_of(ident[x]) for x in La.a]); p2=np.zeros(len(La))
for k in range(5):
    t=(fa!=k)&(fb!=k); e=fl==k
    p2[e]=np.mean([lgb.train(dict(PP,seed=s),lgb.Dataset(Lc.loc[t,PFALL],Lc.y[t]),300).predict(La.loc[e,PFALL]) for s in SEEDS],0)
La['p2']=p2
tru=dict(zip(zip(Q.split,Q.qid),Q.truth)); keys=list(Dd); qi={k:i for i,k in enumerate(keys)}; keysA=list(DA); qiA={k:i for i,k in enumerate(keysA)}
R2=stage2_rows(keys,Dd,weights(Lc,qi),qi,{k:float(k[0].split('|')[1]=='leopard') for k in keys})
R2['y']=[int(c==tru[(s,x)]) for s,x,c in zip(R2.split,R2.qid,R2.cand)]; R2['fold']=[fold_of(ident[x]) for x in R2.qid]
R2A=stage2_rows(keysA,DA,weights(La,qiA),qiA,{k:float(k[0].split('|')[1]=='leopard') for k in keysA}); R2A['fold']=[fold_of(ident[x]) for x in R2A.qid]
q2,q2A=fit_eval(R2,R2A); D2=todist(R2,q2); D2A=todist(R2A,q2A)
report(f'{tag} stage-2',Q,D2,W0,qv,WA,QA,D2A)
pickle.dump((Lc[['a','b','inl','split']+PFALL+['y','p2']],R2,D2,D2A),open(f'{D}/pipe_{tag}_s2.pkl','wb')); print('saved',flush=True)
