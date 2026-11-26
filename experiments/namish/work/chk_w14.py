import warnings; warnings.filterwarnings('ignore')
from exp_decision4 import *
w=pickle.load(open('/home/claude/data/shiftw_A.pkl','rb'))
V,q,_,_=tables('C',L20,True); VA,qA,_,_=tables('A',L6,False)
pn,pc=pickle.load(open('/home/claude/data/dec4_pred_C_reg.pkl','rb')); r14=decide(q,V,dict(zip(q.index,pn)),pc,0.05)
pa,pca=pickle.load(open('/home/claude/data/dec4_pred_A_std.pkl','rb')); r13=decide(qA,VA,dict(zip(qA.index,pa)),pca,0.05)
q['v13']=[ap(r13[i],t) for i,t in zip(q.index,q.truth)]
q['v14']=[ap(r14[i],t) if s=='hyena' else ap(r13[i],t) for i,t,s in zip(q.index,q.truth,q.sp)]
n={'hyena':1217,'leopard':1574}
for col in ['v13','v14']:
    ww={sp:np.average(q[q.sp==sp][col],weights=w[q.sp==sp]) for sp in n}
    print(col,f"weighted {(ww['hyena']*1217+ww['leopard']*1574)/2791:.4f}  hy {ww['hyena']:.4f}")
h=q[q.sp=='hyena']; d=(h.v14-h.v13); print('hyena v14-v13 unweighted',round(d.mean(),4),' weighted',round(np.average(d,weights=w[h.index]),4))
