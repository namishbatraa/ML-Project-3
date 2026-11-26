"""v13 decision layer + diffusion features, leak-free OOF on Shashank's splits, vs real v13 (test-like weights)."""
import warnings; warnings.filterwarnings('ignore')
import sys; sys.path.insert(0,'/home/claude/work')
from exp_w import *
HOLD={'hyena':['73991','90131'],'leopard':['73991','8881']}
V,q,QF2,CF2=tables('A',L6,False)
Df=pd.read_pickle('/home/claude/data/diff_feats.pkl'); Df=Df[Df.split!='test']
V=V.merge(Df[['split','qid','cand','d_max','d_top2','d_rank']],on=['split','qid','cand'],how='left')
qd=Df.groupby(['split','qid'])[['d1','d_gap12']].first().reset_index()
q=q.reset_index().merge(qd,on=['split','qid'],how='left').set_index('qi') if 'qi' not in q.columns else q
CF3=CF2+['d_max','d_top2','d_rank']; QF3=QF2+['d1','d_gap12']
pick=lambda P_: [oof(V,q,QF3,CF3,s,P,R) for s in SEEDS]
res=pick(P); pn=np.mean([r[0] for r in res],0); pc=np.mean([r[1] for r in res],0)
pickle.dump((pn,pc),open('/home/claude/data/diff_preds.pkl','wb'))
rd=decide(q,V,dict(zip(q.index,pn)),pc,0.05)
qv=pickle.load(open('/home/claude/data/v13val.pkl','rb'))
for sp in ['hyena','leopard']:
    m=(q.sp==sp).values; ids=q.index[m]
    base=[list(qv.at[i,'v13']) if sp=='leopard' else list(qv.at[i,'before']) for i in ids]
    a0=np.array([ap(b,t) for b,t in zip(base,q.truth[m])]); a1=np.array([ap(rd[i],t) for i,t in zip(ids,q.truth[m])])
    w=W.reindex(ids).values; s=q.split.values[m]; hold=np.isin(s,HOLD[sp])
    per=[np.average((a1-a0)[s==x],weights=w[s==x]) for x in sorted(set(s))]
    print(f'{sp}: v13 decision layer + diffusion vs real v13: all {np.average(a1-a0,weights=w):+.4f} | hold-out {np.average((a1-a0)[hold],weights=w[hold]):+.4f} | splits better {sum(p>0 for p in per)}/5 {[round(p,4) for p in per]}',flush=True)
