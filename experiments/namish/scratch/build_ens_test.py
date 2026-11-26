"""v23s = average of S10 (v22s) and S12 (MLP with within-identity interpolation) stage-2 distributions."""
import warnings; warnings.filterwarnings('ignore')
import sys, pickle, numpy as np, pandas as pd, lightgbm as lgb
sys.path.append('/home/claude/work')
from evalver import load, rank5, PC, NR, SEEDS
from exp_unified import rows, todists
from s8 import stage2_rows, todist, F2
from augment12 import refresh
from v18_lib import pairs_features, weights, PFALL
from group_pool import PP
from sbase import D, NEW, tr, te
C7,Q7=load('s12','cal'); C8,Q8=load('s12','c88'); C=pd.concat([C7,C8],ignore_index=True); Q=pd.concat([Q7,Q8],ignore_index=True)
R,F=rows(C,Q); m1=[lgb.train(dict(PC,seed=s),lgb.Dataset(R[F],R.y),NR) for s in SEEDS]; del R
Ct,Qt,_,_,Lt0,_,_=pickle.load(open(f'{D}/v19s_state.pkl','rb'))
parts=[]
for sp in ['hyena','leopard']:
    c=Ct[Ct.sp==sp].copy(); qd=Qt[Qt.sp==sp].copy().reset_index(drop=True); g=tr[tr.species==sp]
    c2,qd2=refresh(c,qd,qd.qid.values,g.id.values,g.identity.values); parts.append((c2,qd2))
Ct2=pd.concat([p[0] for p in parts],ignore_index=True); Qt2=pd.concat([p[1] for p in parts],ignore_index=True)
Ct2['fold']=Qt2['fold']=-1; Ct2['y']=0; Qt2['truth']='?'
RT,_=rows(Ct2,Qt2); DT=todists(RT,np.mean([m.predict(RT[F]) for m in m1],0))
Lc,R2,_,_=pickle.load(open(f'{D}/pipe_s12_s2.pkl','rb')); Lc=Lc.loc[:,~Lc.columns.duplicated()]
mp=[lgb.train(dict(PP,seed=s),lgb.Dataset(Lc[PFALL],Lc.y),300) for s in SEEDS]
Lt=Lt0[['a','b','inl','split']].copy(); Lt,_,_=pairs_features(Lt,DT); Lt['p2']=np.mean([m.predict(Lt[PFALL]) for m in mp],0)
m2=[lgb.train(dict(PC,seed=s),lgb.Dataset(R2[F2],R2.y),NR) for s in SEEDS]
keysT=list(DT); qT={k:i for i,k in enumerate(keysT)}
RT2=stage2_rows(keysT,DT,weights(Lt,qT),qT,{k:float(k[0].split('|')[1]=='leopard') for k in keysT})
D12=todist(RT2,np.mean([m.predict(RT2[F2]) for m in m2],0))
DT10,D10,_=pickle.load(open(f'{D}/v22s_state.pkl','rb'))
spc=dict(zip(tr.identity,tr.species)); spq=dict(zip(te.id,te.species)); out={}
for k in D10:
    e={x:0.5*D10[k].get(x,0)+0.5*D12.get(k,{}).get(x,0) for x in set(D10[k])|set(D12.get(k,{}))}
    r=rank5(e); extra=[x for x in rank5(DT10[k]) if x not in r]; out[k[1]]=(r+extra)[:5]
sub=pd.DataFrame({'id':te.id.values,'predictions':[' '.join(out[i]) for i in te.id]})
for i,pr in zip(sub.id,sub.predictions):
    Ls=pr.split(); assert 1<=len(Ls)<=5 and len(set(Ls))==len(Ls) and all(x==NEW or spc[x]==spq[i] for x in Ls),(i,pr)
assert len(sub)==2791 and list(sub.id)==list(te.id)
v22=pd.read_csv('/mnt/user-data/outputs/submission_v22s.csv'); v13=pd.read_csv('/mnt/user-data/outputs/submission_v13.csv')
for sp in ['hyena','leopard']:
    m=(te.species==sp).values; a=sub.predictions[m].str.split().str[0]
    print(f'{sp}: new-first {np.mean(a==NEW):.3f} | top-1 agrees v22s {np.mean(a==v22.predictions[m].str.split().str[0]):.3f}, v13 {np.mean(a==v13.predictions[m].str.split().str[0]):.3f}',flush=True)
sub.to_csv('/mnt/user-data/outputs/submission_v23s.csv',index=False); print('saved')
