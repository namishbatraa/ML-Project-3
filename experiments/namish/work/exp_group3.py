"""G3: expected-AP choice between v13's ranking and the pooled ranking, under the pooled posterior
(margin 0.05, as in v13). Pooling fixed from G2 dev selection: lam 0.5, w = P(same)."""
import warnings; warnings.filterwarnings('ignore')
from exp_w import *
from group_pool import *
from pairfeat2 import HOLD
V,q,_,_=tables('A',L6,False); pn,pc=pickle.load(open('/home/claude/data/dec4_pred_A_std.pkl','rb'))
r13=decide(q,V,dict(zip(q.index,pn)),pc,0.05); a13=pd.Series([ap(r13[i],t) for i,t in zip(q.index,q.truth)],index=q.index)
P=distributions(q,V,dict(zip(q.index,pn)),pc); idx={(s,x):i for i,s,x in zip(q.index,q.split,q.qid)}
Lp=pickle.load(open('/home/claude/data/g2_pairs.pkl','rb'))
Wx={}
for s,a,b,p in zip(Lp.split,Lp.a,Lp.b,Lp.p2):
    i,j=idx.get((s,a)),idx.get((s,b))
    if i is not None and j is not None: Wx.setdefault(i,[]).append((j,p))
Q=pool(P,Wx,0.5,1)
eap=lambda r,d:sum(d.get(x,0)/(k+1) for k,x in enumerate(r[:5]))
def hybrid(i,margin=0.05):
    base=list(r13[i]); alt=rank5(Q[i])
    return alt if eap(alt,Q[i])-eap(base,Q[i])>margin else base
R={'pooled':{i:rank5(Q[i]) for i in q.index},'hybrid':{i:hybrid(i) for i in q.index}}
pickle.dump((Q,R),open('/home/claude/data/g3.pkl','wb'))
for name,Rx in R.items():
    a=pd.Series([ap(Rx[i],t) for i,t in zip(q.index,q.truth)],index=q.index)
    for sp in ['hyena','leopard']:
        out=[]
        for lab,spl in [('dev',[s for s in sorted(q[q.sp==sp].split.unique()) if s not in HOLD[sp]]),('hold',HOLD[sp]),('all',sorted(q[q.sp==sp].split.unique()))]:
            m=(q.sp==sp)&q.split.isin(spl); d=a[m]-a13[m]; w=W[q.index[m]]
            per=[np.average(d[q.split[m]==s],weights=w[q.split[m]==s]) for s in spl]
            out.append(f'{lab} {np.average(d,weights=w):+.4f} ({sum(x>0 for x in per)}/{len(spl)})')
        ch=np.mean([R[name][i]!=list(r13[i]) for i in q.index[q.sp==sp]])
        print(f'{name:7s} {sp:8s} '+' | '.join(out)+f' | rows changed {ch:.1%} | MAP {np.average(a[q.sp==sp],weights=W[q.index[q.sp==sp]]):.4f}',flush=True)
