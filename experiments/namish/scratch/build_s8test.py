"""v21s = S8: S7 unified model + learned (stage-2) pooling across test photos of the same animal."""
import warnings; warnings.filterwarnings('ignore')
import sys, pickle, numpy as np, pandas as pd, lightgbm as lgb
sys.path.append('/home/claude/work')
from evalver import load, rank5, PC, NR, SEEDS
from s8 import stage2_rows, todist, F2
from v18_lib import weights
from train_eval import ident
from sbase import D, NEW, tr, te
Dd,DA=pickle.load(open(f'{D}/unified_dists.pkl','rb')); Lc,_=pickle.load(open(f'{D}/s7_pool_state.pkl','rb'))
C7,Q7=load('s4','cal'); C8,Q8=load('s4','c88'); Q=pd.concat([Q7,Q8],ignore_index=True)
keys=list(Dd); qi={k:i for i,k in enumerate(keys)}
R=stage2_rows(keys,Dd,weights(Lc,qi),qi,{k:float(k[0].split('|')[1]=='leopard') for k in keys})
tru=dict(zip(zip(Q.split,Q.qid),Q.truth)); R['y']=[int(c==tru[(s,x)]) for s,x,c in zip(R.split,R.qid,R.cand)]
ms=[lgb.train(dict(PC,seed=s),lgb.Dataset(R[F2],R.y),NR) for s in SEEDS]
DT,Lt,_,qiT=pickle.load(open(f'{D}/v20s_state.pkl','rb'))
keysT=list(DT); qT={k:i for i,k in enumerate(keysT)}
RT=stage2_rows(keysT,DT,weights(Lt,qT),qT,{k:float(k[0].split('|')[1]=='leopard') for k in keysT})
pT=np.mean([m.predict(RT[F2]) for m in ms],0); D2=todist(RT,pT)
spc=dict(zip(tr.identity,tr.species)); spq=dict(zip(te.id,te.species)); out={}
for k in DT:
    r=rank5(D2[k]); extra=[x for x in rank5(DT[k]) if x not in r]; out[k[1]]=(r+extra)[:5]
sub=pd.DataFrame({'id':te.id.values,'predictions':[' '.join(out[i]) for i in te.id]})
for i,pr in zip(sub.id,sub.predictions):
    Ls=pr.split(); assert 1<=len(Ls)<=5 and len(set(Ls))==len(Ls) and all(x==NEW or spc[x]==spq[i] for x in Ls),(i,pr)
assert len(sub)==2791 and list(sub.id)==list(te.id)
v13=pd.read_csv('/mnt/user-data/outputs/submission_v13.csv'); v20=pd.read_csv('/mnt/user-data/outputs/submission_v20s.csv')
for sp in ['hyena','leopard']:
    m=(te.species==sp).values; a=sub.predictions[m].str.split().str[0]
    print(f'{sp}: new-first {np.mean(a==NEW):.3f} | top-1 agrees v13 {np.mean(a==v13.predictions[m].str.split().str[0]):.3f}, v20s {np.mean(a==v20.predictions[m].str.split().str[0]):.3f}',flush=True)
sub.to_csv('/mnt/user-data/outputs/submission_v21s.csv',index=False); pickle.dump((D2,),open(f'{D}/v21s_state.pkl','wb')); print('saved')
