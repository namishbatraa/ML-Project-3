import warnings; warnings.filterwarnings('ignore')
from exp_decision4 import *
from common import te
V,q,QF2,CF2=tables('A',L6,False)
T=pickle.load(open('/home/claude/data/dec_test.pkl','rb')); Lt=pickle.load(open('/home/claude/data/qq_test.pkl','rb')); Lt['split']='test'; T['split']='test'
T=add_chain(T,Lt); qt=qtable(T); qt,_=qfeats(qt,T,False)
yq=(q.truth==NEW).astype(int).values
m=lgb.train(dict(P,seed=1),lgb.Dataset(q[QF2],yq),R)
pn_oof,_=pickle.load(open('/home/claude/data/dec4_pred_A_std.pkl','rb'))
qt['pn']=m.predict(qt[QF2]); q['pn']=pn_oof
vp=dict(zip(tr.id,tr.viewpoint)); vp.update(dict(zip(te.id,te.viewpoint)))
for sp in ['hyena','leopard']:
    a=q[q.sp==sp]; b=qt[qt.sp==sp]
    print(f'\n== {sp}: val queries {len(a)} test {len(b)}')
    print(f'  true new frac (val) {(a.truth==NEW).mean():.3f} | mean P(new) val {a.pn.mean():.3f} test {b.pn.mean():.3f}')
    for c in ['sh_pnew','top1','inl_q_max','qq_max','mx_mlp','his1_inl_max','lk_n']:
        print(f'  {c:14s} val med {a[c].median():8.3f} mean {a[c].mean():8.3f} | test med {b[c].median():8.3f} mean {b[c].mean():8.3f}')
    va=pd.Series([vp[i] for i in a.qid]).value_counts(normalize=True).round(3); vb=pd.Series([vp[i] for i in b.qid]).value_counts(normalize=True).round(3)
    print('  viewpoint val:',va.to_dict()); print('  viewpoint test:',vb.to_dict())
    print('  viewpoint train:',tr[tr.species==sp].viewpoint.value_counts(normalize=True).round(3).to_dict())
pickle.dump((q[['sp','truth','pn','split']],qt[['sp','qid','pn']]),open('/home/claude/data/diag_pn.pkl','wb'))
