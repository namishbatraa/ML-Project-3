import warnings; warnings.filterwarnings('ignore')
from exp_w import *
from group_pool import *
V,q,_,_=tables('A',L6,False); pn,pc=pickle.load(open('/home/claude/data/dec4_pred_A_std.pkl','rb'))
r13=decide(q,V,dict(zip(q.index,pn)),pc,0.05)
Q,R=pickle.load(open('/home/claude/data/g3.pkl','rb'))
Lv=pickle.load(open('/home/claude/data/g2_pairs.pkl','rb')); idx={(s,x):i for i,s,x in zip(q.index,q.split,q.qid)}
sw=pd.Series(0.,index=q.index)
for s,a,p in zip(Lv.split,Lv.a,Lv.p2):
    i=idx.get((s,a))
    if i is not None: sw[i]+=p
Pt,Qt,Lt,r13t=pickle.load(open('/home/claude/data/v17_test_state.pkl','rb'))
from common import te
qt=pd.read_pickle('/home/claude/data/qt_A.pkl') if False else None
swt=Lt.groupby('a').p2.sum()
spq=dict(zip(te.id,te.species))
bins=[-1,0.5,1,2,4,8,100]
for sp,method in [('hyena','hybrid'),('leopard','pooled')]:
    m=q.sp==sp; a=pd.Series([ap(R[method][i],t) for i,t in zip(q.index,q.truth)],index=q.index)
    a0=pd.Series([ap(r13[i],t) for i,t in zip(q.index,q.truth)],index=q.index)
    d=(a-a0)[m]; w=W[q.index[m]]; b=pd.cut(sw[m],bins)
    g=pd.DataFrame({'d':d,'w':w,'b':b}).groupby('b').apply(lambda x:pd.Series({'gain':np.average(x.d,weights=x.w),'share':x.w.sum()}))
    g['share']/=g.share.sum()
    st=pd.cut(swt[[i for i in swt.index if spq[i]==sp]],bins).value_counts(normalize=True).reindex(g.index).fillna(0)
    g['test_share']=st.values
    print(f'\n{sp} ({method}): gain by total sibling evidence (sum of P(same))'); print(g.round(4))
    print(f'   validation-weighted gain {np.sum(g.gain*g.share):+.4f}  ->  re-weighted to TEST sibling distribution {np.sum(g.gain*g.test_share):+.4f}')
    nf0=np.average([r13[i][0]==NEW for i in q.index[m]],weights=w); nf1=np.average([R[method][i][0]==NEW for i in q.index[m]],weights=w)
    print(f'   new-first rate on validation: v13 {nf0:.3f} -> {nf1:.3f}  (test: see build log)')
