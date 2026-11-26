import warnings; warnings.filterwarnings('ignore')
from exp_decision4 import *
from shiftw import weights
V,q,QF2,CF2=tables('A',L6,False)
T=pickle.load(open('/home/claude/data/dec_test.pkl','rb')); Lt=pickle.load(open('/home/claude/data/qq_test.pkl','rb')); Lt['split']='test'; T['split']='test'
T=add_chain(T,Lt); qt=qtable(T); qt,_=qfeats(qt,T,False)
pickle.dump(qt,open('/home/claude/data/qt_A.pkl','wb'))
w=weights(q,qt); pickle.dump(w,open('/home/claude/data/shiftw_A.pkl','wb'))
pn,pc=pickle.load(open('/home/claude/data/dec4_pred_A_std.pkl','rb'))
res=decide(q,V,dict(zip(q.index,pn)),pc,0.05)
q['his']=[ap(b,t) for b,t in zip(q.before,q.truth)]; q['v13']=[ap(res[i],t) for i,t in zip(q.index,q.truth)]
n={'hyena':1217,'leopard':1574}
for col in ['his','v13']:
    u={sp:q[q.sp==sp][col].mean() for sp in n}; ww={sp:np.average(q[q.sp==sp][col],weights=w[q.sp==sp]) for sp in n}
    comb=lambda d:(d['hyena']*n['hyena']+d['leopard']*n['leopard'])/sum(n.values())
    print(f'{col}: unweighted {comb(u):.4f} (hy {u["hyena"]:.4f} leo {u["leopard"]:.4f}) | weighted {comb(ww):.4f} (hy {ww["hyena"]:.4f} leo {ww["leopard"]:.4f})')
print('public: his 0.8582, v13 0.8628')
