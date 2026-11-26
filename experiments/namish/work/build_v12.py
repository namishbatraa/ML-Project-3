"""v12 = Shashank's 0.858 predictions (his pipeline, latest_portfolio_forecasts) + one validated correction:
for LEOPARDS where his top guess is new_individual but our SIFT verification finds a strong match
(>=8 RANSAC inliers and >=3x the runner-up candidate), put that animal first (new_individual moves to #2).
Validated on Shashank's 5 test-like leopard splits: +0.0042 MAP@5, positive on 5/5 splits."""
import pickle, numpy as np, pandas as pd
from common import tr, te
NEW='new_individual'; T=8; RATIO=3
base=pd.read_csv('/mnt/user-data/uploads/Downloads/projectwild3/submission_joint_specialists_leopard.csv').set_index('id').loc[te.id]
Tt=pickle.load(open('/home/claude/data/testfeats6.pkl','rb'))
g=Tt.sort_values(['qid','inl_max'],ascending=[True,False]).groupby('qid')
top=g.head(1).set_index('qid'); sec=g.inl_max.apply(lambda s: s.values[1] if len(s)>1 else 0)
sp=dict(zip(te.id,te.species)); spc=dict(zip(tr.identity,tr.species))
out=[];changed=[]
for qid,pred in zip(base.index,base.predictions):
    L=pred.split()
    if sp[qid]=='leopard' and L[0]==NEW and qid in top.index:
        c,i,s=top.cand[qid],top.inl_max[qid],sec[qid]
        if i>=T and s*RATIO<=i:
            L=[c]+[x for x in L if x!=c]; L=L[:5]; changed.append((qid,c,int(i),int(s)))
    assert len(L)==5 and len(set(L))==5 and all(x==NEW or spc[x]==sp[qid] for x in L)
    out.append(' '.join(L))
sub=pd.DataFrame({'id':base.index,'predictions':out})
assert len(sub)==2791 and list(sub.id)==list(te.id)
print('changed rows:',len(changed),' (all leopards; his #1 was new_individual)')
print(pd.DataFrame(changed,columns=['id','animal','inliers','runner_up']).head(8).to_string(index=False))
sub.to_csv('/mnt/user-data/outputs/submission_v12.csv',index=False)
