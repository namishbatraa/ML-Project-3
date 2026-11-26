import warnings; warnings.filterwarnings('ignore')
import pickle, numpy as np, pandas as pd, lightgbm as lgb, time
from common import *
from tune import *
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
df=pickle.load(open('/home/claude/data/valfeats3.pkl','rb'))
df['is_hy']=(df.sp=='hyena').astype(int)
BASE=['rank','sim','sim2','gap','top1','top2','is_hy','cent','qq_max','qq_agree','qq_nb_top','qq_gap','ngal','vp_same','vp_opp']
SIFTF=['inl_max','inl_sum','inl_first','good_max','n_kp_q','inl_q_max','inl_rank','inl_frac','inl_second']
P=dict(objective='binary',learning_rate=0.03,num_leaves=31,min_data_in_leaf=40,feature_fraction=0.8,bagging_fraction=0.8,bagging_freq=1,lambda_l2=1.0,verbose=-1)
# MLP probabilities per split, attached to candidate rows
Xr=l2n(Xtr); mp=np.zeros(len(df))
for s in range(3):
    q=np.load(f'/home/claude/data/split3_{s}.npy'); g=np.setdiff1d(np.arange(len(tr)),q)
    for sp in ['hyena','leopard']:
        gs=g[tr.species.values[g]==sp]; qs=q[tr.species.values[q]==sp]
        sc=StandardScaler().fit(Xr[gs]); m=MLPClassifier((512,),alpha=1e-3,max_iter=200,random_state=0,batch_size=128).fit(sc.transform(Xr[gs]),tr.identity.values[gs])
        pr=m.predict_proba(sc.transform(Xr[qs])); ci={c:i for i,c in enumerate(m.classes_)}; qpos={v:i for i,v in enumerate(qs)}
        rows=np.where((df.seed==s)&(df.sp==sp))[0]
        mp[rows]=[pr[qpos[a],ci[b]] for a,b in zip(df.qidx.values[rows],df.cand.values[rows])]
    print('mlp split',s,flush=True)
df['mlp_p']=mp; df['mlp_rank']=df.groupby('qi').mlp_p.rank(ascending=False)
pickle.dump(df,open('/home/claude/data/valfeats3m.pkl','wb'))
def run(name,F):
    res=[]
    for s in range(3):
        trn=df[df.seed!=s]; val=df[df.seed==s].copy()
        m=lgb.train(P,lgb.Dataset(trn[F],trn.y),num_boost_round=400)
        val['p']=m.predict(val[F]); val=val.sort_values(['qi','p'],ascending=[True,False])
        C=[];T=[];truth=[]
        for qi,gq in val.groupby('qi',sort=False):
            C.append(list(gq.cand.values[:5])); T.append(gq.p.values[0]); truth.append(gq.truth.values[0])
        res.append(tune_new(C,np.array(T),truth)[0])
    print(f'{name:34s} MAP@5 {np.mean(res):.4f}  per-split {np.round(res,4)}',flush=True)
run('LGBM re-ranker, global only',BASE)
run('LGBM re-ranker + SIFT  (=v2)',BASE+SIFTF)
run('LGBM re-ranker + SIFT + MLP',BASE+SIFTF+['mlp_p','mlp_rank'])
run('LGBM re-ranker + MLP (no SIFT)',BASE+['mlp_p','mlp_rank'])
