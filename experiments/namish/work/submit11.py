import warnings; warnings.filterwarnings('ignore')
import pickle, sys, numpy as np, pandas as pd, lightgbm as lgb
from common import *
from tune import *
from oof import lists
from pipeline7 import F1, LF, GF, stage2_feats
from pipeline11 import PP, R
V,p2=pickle.load(open(sys.argv[2] if len(sys.argv)>2 else '/home/claude/data/valfeats7.pkl','rb'))
C,T,truth,_=lists(V,p2); score,(A,B)=tune_new(C,T,truth); print(f'OOF {score:.4f} thresholds a={A:.3f} b={B:.3f}',flush=True)
Tt=pickle.load(open('/home/claude/data/testfeats6.pkl','rb')); Tt['is_hy']=(Tt.sp=='hyena').astype(int); Tt=Tt.reset_index(drop=True)
fp=lambda F,X: np.mean([lgb.train(dict(PP,seed=k,bagging_seed=k,feature_fraction_seed=k),lgb.Dataset(V[F],V.y),R).predict(X[F]) for k in range(3)],0)
p1=fp(F1,Tt)
Tt=stage2_feats(Tt,p1,pickle.load(open('/home/claude/data/qq_test.pkl','rb')),[],['sp'])
Tt['p']=fp(F1+LF+GF,Tt)
rows=[]
for qid,g in Tt.sort_values(['qid','p'],ascending=[True,False]).groupby('qid'):
    c=list(g.cand.values[:5]); p0=g.p.values[0]; k=0 if p0<A else (1 if p0<B else 5); c.insert(k,NEW); rows.append((qid,' '.join(c[:5]),p0))
sub=pd.DataFrame(rows,columns=['id','predictions','p0']).set_index('id').loc[te.id].reset_index()
spc=dict(zip(tr.identity,tr.species)); spq=dict(zip(te.id,te.species))
assert len(sub)==2791 and list(sub.id)==list(te.id)
for i,pr in zip(sub.id,sub.predictions):
    Ls=pr.split(); assert len(Ls)==5 and len(set(Ls))==5 and all(x==NEW or spc[x]==spq[i] for x in Ls)
for f in ['submission_v5.csv','submission_v9.csv']:
    o=pd.read_csv('/mnt/user-data/outputs/'+f).set_index('id').loc[te.id]
    print('top1 agreement with',f,(o.predictions.str.split().str[0].values==sub.predictions.str.split().str[0].values).mean().round(3))
print('test new@1',(sub.p0<A).mean().round(3))
sub[['id','predictions']].to_csv(sys.argv[1],index=False); pickle.dump(Tt,open(sys.argv[1]+'.tt.pkl','wb'))
