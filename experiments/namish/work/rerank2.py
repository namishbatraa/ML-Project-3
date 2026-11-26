import pickle, numpy as np, pandas as pd, lightgbm as lgb, sys
from common import map5
NEW='new_individual'
df=pickle.load(open('/home/claude/data/valfeats2.pkl','rb'))
df['is_hy']=(df.sp=='hyena').astype(int)
F=['rank','sim','sim2','gap','top1','top2','inl_max','inl_sum','inl_first','good_max','n_kp_q','vp_same','vp_opp','ngal','inl_q_max','inl_rank','inl_frac','inl_second','is_hy','cent','qq_max','qq_agree','qq_nb_top','qq_gap']
P=dict(objective='binary',learning_rate=0.03,num_leaves=31,min_data_in_leaf=40,feature_fraction=0.8,bagging_fraction=0.8,bagging_freq=1,lambda_l2=1.0,verbose=-1)
def predict_rows(d,p):
    out={};truth={}
    d=d.assign(p=p).sort_values(['qi','p'],ascending=[True,False])
    for qi,g in d.groupby('qi',sort=False):
        out[qi]=(list(g.cand.values[:5]), g.p.values[:5], g.sp.values[0]); truth[qi]=g.truth.values[0]
    return out,truth
def place(out,th):
    P=[]
    for qi,(c,p,sp) in out.items():
        t=th[sp]; pos=5
        for k in range(5):
            if p[0]<t[k] if k==0 else p[0]<t[k]: pos=k; break
        l=list(c); l.insert(pos,NEW); P.append(l[:5])
    return P
def tune(out,truth):
    T=[truth[k] for k in out]; best=(0,None)
    grid=[0.02,0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
    # threshold per species: new at position 0 if p<a, pos1 if p<b, else pos2 if p<c else drop
    import itertools
    for a in grid:
      for b in [x for x in grid if x>=a]:
        for c in [x for x in grid if x>=b]:
          th={'hyena':[a,b,c,-1,-1],'leopard':[a,b,c,-1,-1]}
          s=map5(place(out,th),T)
          if s>best[0]: best=(s,th)
    return best
if __name__=='__main__':
    seeds=sorted(df.seed.unique()); scores=[];ths=[]
    for s in seeds:
        trn=df[df.seed!=s]; val=df[df.seed==s]
        m=lgb.train(P,lgb.Dataset(trn[F],trn.y),num_boost_round=400)
        out,truth=predict_rows(val,m.predict(val[F]))
        b=tune(out,truth); scores.append(b[0]); ths.append(b[1]['hyena'][:3])
        # global-only reference: rank by sim
        o2,_=predict_rows(val,val.sim.values)
        print(s, 'rerank',round(b[0],4), b[1]['hyena'][:3], flush=True)
    print('MEAN',np.mean(scores))
    imp=pd.Series(m.feature_importance('gain'),F).sort_values(ascending=False); print(imp.round(0).head(10))
