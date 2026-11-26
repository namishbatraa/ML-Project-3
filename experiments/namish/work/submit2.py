import pickle, numpy as np, pandas as pd, lightgbm as lgb, sys
from rerank2 import df, F, P, NEW
te=pd.read_csv('/home/claude/data/test.csv'); trn=pd.read_csv('/home/claude/data/train.csv')
T=pickle.load(open('/home/claude/data/testfeats2.pkl','rb')); T['is_hy']=(T.sp=='hyena').astype(int)
ps=[]
for seed in range(3):
    Q=dict(P,seed=seed,bagging_seed=seed,feature_fraction_seed=seed)
    m=lgb.train(Q,lgb.Dataset(df[F],df.y),num_boost_round=400); ps.append(m.predict(T[F]))
T['p']=np.mean(ps,0)
A,B=0.4,0.9
spc=dict(zip(trn.identity,trn.species))
rows=[]
for qid,g in T.sort_values(['qid','p'],ascending=[True,False]).groupby('qid'):
    c=list(g.cand.values[:5]); p0=g.p.values[0]
    pos=0 if p0<A else (1 if p0<B else 5)
    c.insert(pos,NEW); rows.append((qid,' '.join(c[:5]),p0))
sub=pd.DataFrame(rows,columns=['id','predictions','p0'])
# checks
assert set(sub.id)==set(te.id) and len(sub)==len(te)==2791
sp=dict(zip(te.id,te.species))
for i,pr in zip(sub.id,sub.predictions):
    L=pr.split(); assert 1<=len(L)<=5 and len(set(L))==len(L)
    assert all(x==NEW or spc[x]==sp[i] for x in L)
print('new@1 frac',(sub.p0<A).mean().round(3),' new@2',((sub.p0>=A)&(sub.p0<B)).mean().round(3))
print(sub.groupby(sub.id.map(sp)).p0.apply(lambda s:(s<A).mean()).round(3))
sub[['id','predictions']].to_csv(sys.argv[1],index=False)
print(sub.head())
