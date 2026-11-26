import warnings; warnings.filterwarnings('ignore')
import os
from exp_w import *
from group_pool import distributions, rank5, crcfold
from g4 import build, rank_from, CF4, QF4
from pairfeat2 import HOLD
ident=dict(zip(tr.id,tr.identity))
V,q,_,_=tables('A',L6,False); pn,pc=pickle.load(open('/home/claude/data/dec4_pred_A_std.pkl','rb'))
r13=decide(q,V,dict(zip(q.index,pn)),pc,0.05); a13=pd.Series([ap(r13[i],t) for i,t in zip(q.index,q.truth)],index=q.index)
P=distributions(q,V,dict(zip(q.index,pn)),pc); idx={(s,x):i for i,s,x in zip(q.index,q.split,q.qid)}
Lv=pickle.load(open('/home/claude/data/g2_pairs.pkl','rb')); Wx={}
for s,a,b,p in zip(Lv.split,Lv.a,Lv.b,Lv.p2):
    i,j=idx.get((s,a)),idx.get((s,b))
    if i is not None and j is not None: Wx.setdefault(i,[]).append((j,p))
f='/home/claude/data/g4_tab.pkl'
if os.path.exists(f): C,Qd=pickle.load(open(f,'rb'))
else:
    C,Qd=build(list(q.index),P,Wx,V,q.inl_q_max.to_dict()); pickle.dump((C,Qd),open(f,'wb'))
C['y']=(C.cand.values==q.truth.reindex(C.qi).values).astype(int); qfold=pd.Series([crcfold(ident[x]) for x in q.qid],index=q.index)
C['fold']=qfold.reindex(C.qi).values; Qd=Qd.reindex(q.index); Qd['fold']=qfold; yq=(q.truth==NEW).astype(int)
known=(q.truth!=NEW).reindex(C.qi).values
print(f'stage-2 rows {len(C)}; recall of true animal in expanded candidate set (known photos): '
      f'{C[known].groupby("qi").y.max().mean():.4f} vs own list {C[known&(C.in_own==1)].groupby("qi").y.max().reindex(C[known].qi.unique()).fillna(0).mean():.4f}',flush=True)
pn2=np.zeros(len(Qd)); pc2=np.zeros(len(C))
for k in range(5):
    t=Qd.fold.values!=k; e=~t
    pn2[e]=np.mean([lgb.train(dict(PREG,seed=s),lgb.Dataset(Qd.loc[t,QF4],yq[t]),300).predict(Qd.loc[e,QF4]) for s in SEEDS],0)
    tc=(C.fold.values!=k)&known; ec=C.fold.values==k
    pc2[ec]=np.mean([lgb.train(dict(PREG,seed=s),lgb.Dataset(C.loc[tc,CF4],C.y[tc]),300).predict(C.loc[ec,CF4]) for s in SEEDS],0)
pickle.dump((pn2,pc2),open('/home/claude/data/g4_pred.pkl','wb'))
D=rank_from(dict(zip(Qd.index,pn2)),C,pc2)
eap=lambda r,d:sum(d.get(x,0)/(k+1) for k,x in enumerate(r[:5]))
_,R3=pickle.load(open('/home/claude/data/g3.pkl','rb'))
R={'g4':{i:rank5(D[i]) for i in q.index},'g4hyb':{i:(rank5(D[i]) if eap(rank5(D[i]),D[i])-eap(list(r13[i]),D[i])>0.05 else list(r13[i])) for i in q.index}}
v17={i:(R3['pooled'][i] if q.at[i,'sp']=='leopard' else R3['hybrid'][i]) for i in q.index}
a17=pd.Series([ap(v17[i],t) for i,t in zip(q.index,q.truth)],index=q.index)
for name,Rx in R.items():
    a=pd.Series([ap(Rx[i],t) for i,t in zip(q.index,q.truth)],index=q.index)
    for sp in ['hyena','leopard']:
        out=[]
        for ref,lab in [(a13,'vs v13'),(a17,'vs v17')]:
            for part,spl in [('hold',HOLD[sp]),('all',sorted(q[q.sp==sp].split.unique()))]:
                m=(q.sp==sp)&q.split.isin(spl); d=a[m]-ref[m]; w=W[q.index[m]]
                per=[np.average(d[q.split[m]==s],weights=w[q.split[m]==s]) for s in spl]
                out.append(f'{lab} {part} {np.average(d,weights=w):+.4f} ({sum(x>0 for x in per)}/{len(spl)})')
        print(f'{name:6s} {sp:8s} '+' | '.join(out),flush=True)
