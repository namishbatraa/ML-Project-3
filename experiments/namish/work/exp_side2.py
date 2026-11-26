"""CS-reg without q_side_cov (gallery-composition statistic that shifts between validation and test)."""
import warnings; warnings.filterwarnings('ignore')
from exp_side import *
VA,qA,_,_=tables('A',L6,False); pa,pca=pickle.load(open('/home/claude/data/dec4_pred_A_std.pkl','rb'))
r13=decide(qA,VA,dict(zip(qA.index,pa)),pca,0.05); a13=pd.Series([ap(r13[i],t) for i,t in zip(qA.index,qA.truth)],index=qA.index)
VC,qC,_,_=tables('C',L20,True); pcr,pccr=pickle.load(open('/home/claude/data/dec4_pred_C_reg.pkl','rb'))
r14=decide(qC,VC,dict(zip(qC.index,pcr)),pccr,0.05); a14=pd.Series([ap(r14[i],t) for i,t in zip(qC.index,qC.truth)],index=qC.index)
V,q,QF2,CF2=side_tables('C',L20,True)
QF3=[c for c in QF2 if c!='q_side_cov']; CF3=[c for c in CF2 if c!='q_side_cov']
pns,pcs=zip(*[oof(V,q,QF3,CF3,s,PREG,300) for s in SEEDS]); pn,pc=np.mean(pns,0),np.mean(pcs,0)
pickle.dump((pn,pc),open('/home/claude/data/side_pred_CS2.pkl','wb'))
res=decide(q,V,dict(zip(q.index,pn)),pc,0.05); a=pd.Series([ap(res[i],t) for i,t in zip(q.index,q.truth)],index=q.index)
for sp in ['hyena','leopard']:
    wg,ug,k,worst=per_split(q,a,a13.reindex(q.index),sp); print(f'CS2 {sp:8s} vs v13: weighted {wg:+.4f} unweighted {ug:+.4f} splits {k}/5 worst {worst:+.4f}')
wg,ug,k,worst=per_split(q,a,a14.reindex(q.index),'hyena'); print(f'CS2 hyena    vs v14 layer: weighted {wg:+.4f} unweighted {ug:+.4f} splits {k}/5 worst {worst:+.4f}')
