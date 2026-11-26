"""v20s = S7 (unified LightGBM over candidates + new_individual) + pooling across test photos.
Features = S4 (whitened cosine, LDA, per-photo PLDA, k-reciprocal, MLP identity spaces; SIFT/RANSAC verification)."""
import warnings; warnings.filterwarnings('ignore')
import sys, pickle, numpy as np, pandas as pd, lightgbm as lgb
sys.path.append('/home/claude/work')
from evalver import load, rank5, PC, NR, SEEDS
from exp_unified import rows, todists
from v18_lib import pairs_features, weights, PFALL
from group_pool import pool as gpool, PP
from sbase import D, NEW, tr, te
C7,Q7=load('s4','cal'); C8,Q8=load('s4','c88'); C=pd.concat([C7,C8],ignore_index=True); Q=pd.concat([Q7,Q8],ignore_index=True)
R,F=rows(C,Q); ms=[lgb.train(dict(PC,seed=s),lgb.Dataset(R[F],R.y),NR) for s in SEEDS]
Ct,Qt,_,_,Lt0,_,_=pickle.load(open(f'{D}/v19s_state.pkl','rb'))
Ct=Ct.copy(); Qt=Qt.copy(); Ct['fold']=Qt['fold']=-1
if 'y' not in Ct: Ct['y']=0
Qt['truth']='?'
RT,_=rows(Ct,Qt); pT=np.mean([m.predict(RT[F]) for m in ms],0); DT=todists(RT,pT)
Lc,_=pickle.load(open(f'{D}/s7_pool_state.pkl','rb'))
mp=[lgb.train(dict(PP,seed=s),lgb.Dataset(Lc[PFALL],Lc.y),300) for s in SEEDS]
Lt=Lt0[['a','b','inl','split']].copy(); Lt,Pq,qi=pairs_features(Lt,DT); Lt['p2']=np.mean([m.predict(Lt[PFALL]) for m in mp],0)
Qp=gpool(Pq,weights(Lt,qi),0.5,1)
spc=dict(zip(tr.identity,tr.species)); spq=dict(zip(te.id,te.species)); out={}
for k in DT:
    r=rank5(Qp[qi[k]]) if k in qi else rank5(DT[k]); extra=[x for x in rank5(DT[k]) if x not in r]; out[k[1]]=(r+extra)[:5]
sub=pd.DataFrame({'id':te.id.values,'predictions':[' '.join(out[i]) for i in te.id]})
for i,pr in zip(sub.id,sub.predictions):
    Ls=pr.split(); assert 1<=len(Ls)<=5 and len(set(Ls))==len(Ls) and all(x==NEW or spc[x]==spq[i] for x in Ls),(i,pr)
assert len(sub)==2791 and list(sub.id)==list(te.id)
v13=pd.read_csv('/mnt/user-data/outputs/submission_v13.csv'); v19=pd.read_csv('/mnt/user-data/outputs/submission_v19s.csv')
for sp in ['hyena','leopard']:
    m=(te.species==sp).values; a=sub.predictions[m].str.split().str[0]
    print(f'{sp}: new-first {np.mean(a==NEW):.3f} (no pooling {np.mean([rank5(DT[(f"test|{sp}",x)])[0]==NEW for x in te.id[m]]):.3f}) | top-1 agrees v13 {np.mean(a==v13.predictions[m].str.split().str[0]):.3f}, v19s {np.mean(a==v19.predictions[m].str.split().str[0]):.3f}',flush=True)
sub.to_csv('/mnt/user-data/outputs/submission_v20s.csv',index=False); pickle.dump((DT,Lt,Qp,qi),open(f'{D}/v20s_state.pkl','wb')); print('saved')
