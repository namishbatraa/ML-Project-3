"""CS3: replace q_side_cov by a scale-free relative coverage: coverage of the query's side divided by the
mean coverage over L/R/F/B in the same gallery. Checks val/test ranges, then the fixed ship rule."""
import warnings; warnings.filterwarnings('ignore')
from exp_side import *
from sidefeat import gallery_tables, QSIDE
def add_rel(V,q,test=False):
    tabs=gallery_tables(V,test); rel=np.zeros(len(V),np.float32); qs=V.qid.map(QSIDE).values
    for (sp,s),t in tabs.items():
        m=((V.sp==sp)&(V.split==s)).values; cov={c:(t[c]>0).mean() for c in 'LRFBO'}; mu=np.mean([cov[c] for c in 'LRFB'])
        rel[m]=[cov[c]/mu for c in qs[m]]
    V['q_side_rel']=rel; q['q_side_rel']=V.groupby('qi').q_side_rel.first().reindex(q.index); return V,q
if __name__=='__main__':
    VA,qA,_,_=tables('A',L6,False); pa,pca=pickle.load(open('/home/claude/data/dec4_pred_A_std.pkl','rb'))
    r13=decide(qA,VA,dict(zip(qA.index,pa)),pca,0.05); a13=pd.Series([ap(r13[i],t) for i,t in zip(qA.index,qA.truth)],index=qA.index)
    VC,qC,_,_=tables('C',L20,True); pcr,pccr=pickle.load(open('/home/claude/data/dec4_pred_C_reg.pkl','rb'))
    r14=decide(qC,VC,dict(zip(qC.index,pcr)),pccr,0.05); a14=pd.Series([ap(r14[i],t) for i,t in zip(qC.index,qC.truth)],index=qC.index)
    V,q,QF2,CF2=side_tables('C',L20,True); V,q=add_rel(V,q)
    T=pickle.load(open('/home/claude/data/dec_test.pkl','rb')); T['split']='test'
    Tt=T[['sp','split','qid','qi']].copy(); qt=pd.DataFrame(index=Tt.qi.unique()); Tt,qt=add_rel(Tt,qt,test=True)
    for sp in ['hyena','leopard']:
        a=q[q.sp==sp].q_side_rel; b=qt.loc[Tt[Tt.sp==sp].qi.unique()].q_side_rel
        print(f'{sp}: q_side_rel val mean {a.mean():.3f} [{a.min():.2f},{a.max():.2f}]  test mean {b.mean():.3f} [{b.min():.2f},{b.max():.2f}]')
    QF3=[c if c!='q_side_cov' else 'q_side_rel' for c in QF2]; CF3=[c if c!='q_side_cov' else 'q_side_rel' for c in CF2]
    pns,pcs=zip(*[oof(V,q,QF3,CF3,s,PREG,300) for s in SEEDS]); pn,pc=np.mean(pns,0),np.mean(pcs,0)
    pickle.dump((pn,pc),open('/home/claude/data/side_pred_CS3.pkl','wb'))
    res=decide(q,V,dict(zip(q.index,pn)),pc,0.05); a=pd.Series([ap(res[i],t) for i,t in zip(q.index,q.truth)],index=q.index)
    for sp in ['hyena','leopard']:
        wg,ug,k,worst=per_split(q,a,a13.reindex(q.index),sp); print(f'CS3 {sp:8s} vs v13: weighted {wg:+.4f} unweighted {ug:+.4f} splits {k}/5 worst {worst:+.4f}')
    wg,ug,k,worst=per_split(q,a,a14.reindex(q.index),'hyena'); print(f'CS3 hyena    vs v14 layer: weighted {wg:+.4f} unweighted {ug:+.4f} splits {k}/5 worst {worst:+.4f}')
