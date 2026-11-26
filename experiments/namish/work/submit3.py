import warnings; warnings.filterwarnings('ignore')
import pickle, numpy as np, pandas as pd, lightgbm as lgb, sys
from common import *
from tune import *
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
df=pickle.load(open('/home/claude/data/valfeats3m.pkl','rb'))
F=['rank','sim','sim2','gap','top1','top2','is_hy','cent','qq_max','qq_agree','qq_nb_top','qq_gap','ngal','vp_same','vp_opp',
   'inl_max','inl_sum','inl_first','good_max','n_kp_q','inl_q_max','inl_rank','inl_frac','inl_second','mlp_p','mlp_rank']
P=dict(objective='binary',learning_rate=0.03,num_leaves=31,min_data_in_leaf=40,feature_fraction=0.8,bagging_fraction=0.8,bagging_freq=1,lambda_l2=1.0,verbose=-1)
# 1) out-of-fold predictions -> tune thresholds once on all 3 splits pooled
C=[];T=[];truth=[]
for s in range(3):
    trn=df[df.seed!=s]; val=df[df.seed==s].copy()
    val['p']=lgb.train(P,lgb.Dataset(trn[F],trn.y),400).predict(val[F])
    for qi,g in val.sort_values(['qi','p'],ascending=[True,False]).groupby('qi',sort=False):
        C.append(list(g.cand.values[:5])); T.append(g.p.values[0]); truth.append(g.truth.values[0])
score,(A,B)=tune_new(C,np.array(T),truth)
print(f'OOF MAP@5 {score:.4f}  thresholds a={A:.3f} b={B:.3f}  new@1 rate {np.mean(np.array(T)<A):.3f}')
# 2) test features: reuse v2 candidates (train-only PCA) + MLP trained on full train
Tt=pickle.load(open('/home/claude/data/testfeats2.pkl','rb')); Tt['is_hy']=(Tt.sp=='hyena').astype(int)
Xr=l2n(Xtr); Xq=l2n(Xte); tpos={k:i for i,k in enumerate(te.id)}; mp=np.zeros(len(Tt))
for sp in ['hyena','leopard']:
    gs=np.where(tr.species.values==sp)[0]; qs=np.where(te.species.values==sp)[0]
    sc=StandardScaler().fit(Xr[gs]); m=MLPClassifier((512,),alpha=1e-3,max_iter=200,random_state=0,batch_size=128).fit(sc.transform(Xr[gs]),tr.identity.values[gs])
    pr=m.predict_proba(sc.transform(Xq[qs])); ci={c:i for i,c in enumerate(m.classes_)}; qp={v:i for i,v in enumerate(qs)}
    rows=np.where(Tt.sp==sp)[0]
    mp[rows]=[pr[qp[tpos[a]],ci[b]] for a,b in zip(Tt.qid.values[rows],Tt.cand.values[rows])]
Tt['mlp_p']=mp; Tt['mlp_rank']=Tt.groupby('qid').mlp_p.rank(ascending=False)
# 3) final model on all splits, 3 seeds
Tt['p']=np.mean([lgb.train(dict(P,seed=k,bagging_seed=k,feature_fraction_seed=k),lgb.Dataset(df[F],df.y),400).predict(Tt[F]) for k in range(3)],0)
rows=[]
for qid,g in Tt.sort_values(['qid','p'],ascending=[True,False]).groupby('qid'):
    c=list(g.cand.values[:5]); p0=g.p.values[0]; pos_=0 if p0<A else (1 if p0<B else 5)
    c.insert(pos_,NEW); rows.append((qid,' '.join(c[:5]),p0))
sub=pd.DataFrame(rows,columns=['id','predictions','p0']).set_index('id').loc[te.id].reset_index()
spc=dict(zip(tr.identity,tr.species)); spq=dict(zip(te.id,te.species))
assert len(sub)==2791 and sub.id.is_unique
for i,pr in zip(sub.id,sub.predictions):
    L=pr.split(); assert 1<=len(L)<=5 and len(set(L))==len(L) and all(x==NEW or spc[x]==spq[i] for x in L)
print('test new@1 rate',(sub.p0<A).mean().round(3),' new@2',((sub.p0>=A)&(sub.p0<B)).mean().round(3))
v2=pd.read_csv('/mnt/user-data/outputs/submission_v2.csv').set_index('id').loc[te.id]
print('top1 agreement with v2:',(v2.predictions.str.split().str[0].values==sub.predictions.str.split().str[0].values).mean().round(3))
sub[['id','predictions']].to_csv(sys.argv[1],index=False)
