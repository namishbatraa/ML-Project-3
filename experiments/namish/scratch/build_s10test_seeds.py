"""v22s = S10: S8 pipeline (unified stage-1 + learned pooling) trained on all 34 calibrated splits."""
import warnings; warnings.filterwarnings('ignore')
import sys, pickle, numpy as np, pandas as pd, lightgbm as lgb
sys.path.append('/home/claude/work')
from evalver import load, rank5, PC, NR
SEEDS=(4,5,6)
from exp_unified import rows, todists
from pipeline_s8 import load_all
from s8 import stage2_rows, todist, F2
from v18_lib import pairs_features, weights, PFALL
from group_pool import pool as gpool, PP
from sbase import D, NEW, tr, te
C,Q=load_all(True); R,F=rows(C,Q); m1=[lgb.train(dict(PC,seed=s),lgb.Dataset(R[F],R.y),NR) for s in SEEDS]; del R
Ct,Qt,_,_,Lt0,_,_=pickle.load(open(f'{D}/v19s_state.pkl','rb')); Ct=Ct.copy(); Qt=Qt.copy(); Ct['fold']=Qt['fold']=-1; Ct['y']=0; Qt['truth']='?'
RT,_=rows(Ct,Qt); DT=todists(RT,np.mean([m.predict(RT[F]) for m in m1],0))
Lc,R2,_,_=pickle.load(open(f'{D}/pipe_s10_s2.pkl','rb')); Lc=Lc.loc[:,~Lc.columns.duplicated()]
mp=[lgb.train(dict(PP,seed=s),lgb.Dataset(Lc[PFALL],Lc.y),300) for s in SEEDS]
Lt=Lt0[['a','b','inl','split']].copy(); Lt,_,_=pairs_features(Lt,DT); Lt['p2']=np.mean([m.predict(Lt[PFALL]) for m in mp],0)
m2=[lgb.train(dict(PC,seed=s),lgb.Dataset(R2[F2],R2.y),NR) for s in SEEDS]
keysT=list(DT); qT={k:i for i,k in enumerate(keysT)}
RT2=stage2_rows(keysT,DT,weights(Lt,qT),qT,{k:float(k[0].split('|')[1]=='leopard') for k in keysT})
D2=todist(RT2,np.mean([m.predict(RT2[F2]) for m in m2],0))
spc=dict(zip(tr.identity,tr.species)); spq=dict(zip(te.id,te.species)); out={}
for k in DT:
    r=rank5(D2[k]); extra=[x for x in rank5(DT[k]) if x not in r]; out[k[1]]=(r+extra)[:5]
sub=pd.DataFrame({'id':te.id.values,'predictions':[' '.join(out[i]) for i in te.id]})
for i,pr in zip(sub.id,sub.predictions):
    Ls=pr.split(); assert 1<=len(Ls)<=5 and len(set(Ls))==len(Ls) and all(x==NEW or spc[x]==spq[i] for x in Ls),(i,pr)
assert len(sub)==2791 and list(sub.id)==list(te.id)
v13=pd.read_csv('/mnt/user-data/outputs/submission_v13.csv'); v21=pd.read_csv('/mnt/user-data/outputs/submission_v21s.csv')
for sp in ['hyena','leopard']:
    m=(te.species==sp).values; a=sub.predictions[m].str.split().str[0]
    print(f'{sp}: new-first {np.mean(a==NEW):.3f} | top-1 agrees v13 {np.mean(a==v13.predictions[m].str.split().str[0]):.3f}, v21s {np.mean(a==v21.predictions[m].str.split().str[0]):.3f}',flush=True)
sub.to_csv('/mnt/user-data/outputs/submission_v22s_seeds456.csv',index=False); pickle.dump((DT,D2,Lt),open(f'{D}/v22s_seeds456_state.pkl','wb')); print('saved')
