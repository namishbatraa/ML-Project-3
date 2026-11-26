import warnings; warnings.filterwarnings('ignore')
import sys, pickle, gc, numpy as np, pandas as pd, lightgbm as lgb
sys.path.append('/home/claude/work')
from evalver import rank5, PC, NR, SEEDS
from s8 import stage2_rows, todist, F2
from v18_lib import pairs_features, weights, PFALL
from group_pool import PP
from sbase import D, NEW, tr, te
step=sys.argv[1]
if step=='pair':
    Qs,Dd=pickle.load(open(f'{D}/pa_s15_s1.pkl','rb')); Lb,_,_=pickle.load(open(f'{D}/pa_s15_s2.pkl','rb'))
    L,_,_=pairs_features(Lb[['a','b','inl','split']].copy(),Dd); y=Lb.y.values; X=L[PFALL].astype(np.float32).values; del L,Lb,Dd,Qs; gc.collect()
    for s in SEEDS: lgb.train(dict(PP,seed=s),lgb.Dataset(X,y),300).save_model(f'{D}/v25_mp_{s}.txt')
    print('pair models saved',flush=True)
elif step=='stage2':
    _,R2,_=pickle.load(open(f'{D}/pa_s15_s2.pkl','rb')); X=R2[F2].astype(np.float32).values; y=R2.y.values; del R2; gc.collect()
    for s in SEEDS: lgb.train(dict(PC,seed=s),lgb.Dataset(X,y),NR).save_model(f'{D}/v25_m2_{s}.txt')
    print('stage-2 models saved',flush=True)
else:
    from exp_unified import rows, todists
    F=pickle.load(open(f'{D}/v25_F.pkl','rb')); m1=[lgb.Booster(model_file=f'{D}/v25_m1_{s}.txt') for s in SEEDS]
    mp=[lgb.Booster(model_file=f'{D}/v25_mp_{s}.txt') for s in SEEDS]; m2=[lgb.Booster(model_file=f'{D}/v25_m2_{s}.txt') for s in SEEDS]
    Ct,Qt,_,_,Lt0,_,_=pickle.load(open(f'{D}/v19s_state.pkl','rb')); Ct=Ct.copy(); Qt=Qt.copy(); Ct['fold']=Qt['fold']=-1; Ct['y']=0; Qt['truth']='?'
    RT,_=rows(Ct,Qt); DT=todists(RT,np.mean([m.predict(RT[F].astype(np.float32).values) for m in m1],0))
    Lt=Lt0[['a','b','inl','split']].copy(); Lt,_,_=pairs_features(Lt,DT); Lt['p2']=np.mean([m.predict(Lt[PFALL].astype(np.float32).values) for m in mp],0)
    keysT=list(DT); qT={k:i for i,k in enumerate(keysT)}
    RT2=stage2_rows(keysT,DT,weights(Lt,qT),qT,{k:float(k[0].split('|')[1]=='leopard') for k in keysT})
    D2=todist(RT2,np.mean([m.predict(RT2[F2].astype(np.float32).values) for m in m2],0))
    v13=pd.read_csv('/mnt/user-data/outputs/submission_v13.csv').set_index('id'); spq=dict(zip(te.id,te.species)); spc=dict(zip(tr.identity,tr.species)); out={}
    for i in te.id:
        base=v13.predictions[i].split()
        if spq[i]=='leopard': out[i]=base; continue
        rr={x:1/(j+1) for j,x in enumerate(base)}; z=sum(rr.values()); rr={x:v/z for x,v in rr.items()}
        ps=D2[('test|hyena',i)]
        kn=[x for x,_ in sorted(((x,0.5*rr.get(x,0)+0.5*ps.get(x,0)) for x in (set(rr)|set(ps)) if x!=NEW),key=lambda t:-t[1])]
        pos=base.index(NEW) if NEW in base else None
        out[i]=(kn[:5] if pos is None else (kn[:pos]+[NEW]+kn[pos:]))[:5]
    sub=pd.DataFrame({'id':te.id.values,'predictions':[' '.join(out[i]) for i in te.id]})
    for i,pr in zip(sub.id,sub.predictions):
        Ls=pr.split(); assert len(Ls)==5 and len(set(Ls))==5 and all(x==NEW or spc[x]==spq[i] for x in Ls),(i,pr)
    assert len(sub)==2791 and list(sub.id)==list(te.id)
    lp=te.id[te.species=='leopard']; assert (sub.set_index('id').predictions[lp]==v13.predictions[lp]).all()
    hm=(te.species=='hyena').values; a=sub.predictions[hm].str.split().str[0].values; b=v13.loc[te.id[hm]].predictions.str.split().str[0].values
    print(f'hyena rows changed {np.mean(sub.predictions[hm].values!=v13.loc[te.id[hm]].predictions.values):.3f} | top-1 changed {np.mean(a!=b):.3f} | new-first v13 {np.mean(b==NEW):.3f} -> v26 {np.mean(a==NEW):.3f}',flush=True)
    pickle.dump(D2,open(f'{D}/v26_D2.pkl','wb')); sub.to_csv('/mnt/user-data/outputs/submission_v26.csv',index=False); print('saved',flush=True)
