"""v27 = v26 + Chinese Whispers cluster vote for hyenas (tau_cw 0.7, top-10 neighbours, confident = best known prob
>= 0.95, margin >= 0.2, P(new) < 0.5; settings chosen on dev splits). Leopards = v13 (unchanged)."""
import warnings; warnings.filterwarnings('ignore')
import sys, pickle, numpy as np, pandas as pd, lightgbm as lgb
sys.path.append('/home/claude/work')
exec(open('cw_attach.py').read().split("if __name__ == '__main__':")[0])
from exp_unified import rows, todists
from v18_lib import pairs_features, PFALL
from evalver import SEEDS
from sbase import tr, te
F=pickle.load(open(f'{D}/v25_F.pkl','rb')); m1=[lgb.Booster(model_file=f'{D}/v25_m1_{s}.txt') for s in SEEDS]; mp=[lgb.Booster(model_file=f'{D}/v25_mp_{s}.txt') for s in SEEDS]
Ct,Qt,_,_,Lt0,_,_=pickle.load(open(f'{D}/v19s_state.pkl','rb')); Ct=Ct.copy(); Qt=Qt.copy(); Ct['fold']=Qt['fold']=-1; Ct['y']=0; Qt['truth']='?'
RT,_=rows(Ct,Qt); DT=todists(RT,np.mean([m.predict(RT[F].astype(np.float32).values) for m in m1],0))
Lt=Lt0[['a','b','inl','split']].copy(); Lt,_,_=pairs_features(Lt,DT); Lt['p2']=np.mean([m.predict(Lt[PFALL].astype(np.float32).values) for m in mp],0)
D2=pickle.load(open(f'{D}/v26_D2.pkl','rb'))
v26=pd.read_csv('/mnt/user-data/outputs/submission_v26.csv').set_index('id'); spq=dict(zip(te.id,te.species)); spc=dict(zip(tr.identity,tr.species))
hy=[i for i in te.id if spq[i]=='hyena']; E=Lt[(Lt.split=='test|hyena')&(Lt.p2>=0.7)].sort_values('p2',ascending=False).groupby('a').head(10)
lab=chinese_whispers(hy,list(zip(E.a,E.b,E.p2))); cl={}
for i in hy: cl.setdefault(lab[i],[]).append(i)
out={i:v26.predictions[i].split() for i in te.id}; nchg=0
for mem in cl.values():
    votes={}
    for i in mem:
        d=D2[('test|hyena',i)]; kn=sorted(((x,p) for x,p in d.items() if x!=NEW),key=lambda t:-t[1]); z=sum(p for _,p in kn) or 1
        if kn and kn[0][1]>=0.95 and (kn[0][1]/z-(kn[1][1]/z if len(kn)>1 else 0))>=0.2 and d.get(NEW,0)<0.5: votes[kn[0][0]]=votes.get(kn[0][0],0)+kn[0][1]
    if votes:
        c=max(votes,key=votes.get)
        for i in mem:
            b=out[i]; nb=([c]+[x for x in b if x!=c])[:5]; nchg+=nb[0]!=b[0]; out[i]=nb
sub=pd.DataFrame({'id':te.id.values,'predictions':[' '.join(out[i]) for i in te.id]})
for i,pr in zip(sub.id,sub.predictions):
    Ls=pr.split(); assert len(Ls)==5 and len(set(Ls))==5 and all(x==NEW or spc[x]==spq[i] for x in Ls),(i,pr)
assert len(sub)==2791 and list(sub.id)==list(te.id)
v13=pd.read_csv('/mnt/user-data/outputs/submission_v13.csv').set_index('id'); lp=[i for i in te.id if spq[i]=='leopard']
assert (sub.set_index('id').predictions[lp]==v13.predictions[lp]).all()
h=sub.set_index('id').predictions[hy].str.split().str[0]; b13=v13.predictions[hy].str.split().str[0]
print(f'hyena: clusters {len(cl)} (multi-photo {sum(len(m)>1 for m in cl.values())}) | top-1 changed by vote {nchg} ({nchg/len(hy):.3f}; validation 0.03) | top-1 vs v13 {np.mean(h.values!=b13.values):.3f} | new-first v13 {np.mean(b13==NEW):.3f} -> v27 {np.mean(h==NEW):.3f}')
sub.to_csv('/mnt/user-data/outputs/submission_v27.csv',index=False); print('saved')
