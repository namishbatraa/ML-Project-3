import warnings; warnings.filterwarnings('ignore')
from exp_side import *
VA,qA,_,_=tables('A',L6,False); pa,pca=pickle.load(open('/home/claude/data/dec4_pred_A_std.pkl','rb'))
r13=decide(qA,VA,dict(zip(qA.index,pa)),pca,0.05); a13=pd.Series([ap(r13[i],t) for i,t in zip(qA.index,qA.truth)],index=qA.index)
V,q,QF2,CF2=side_tables('C',L20,True)
for s in [4,5,6]:
    pn,pc=oof(V,q,QF2,CF2,s,PREG,300); res=decide(q,V,dict(zip(q.index,pn)),pc,0.05)
    a=pd.Series([ap(res[i],t) for i,t in zip(q.index,q.truth)],index=q.index)
    print(f'seed {s}: '+'  '.join(f'{sp} {per_split(q,a,a13.reindex(q.index),sp)[0]:+.4f} ({per_split(q,a,a13.reindex(q.index),sp)[2]}/5)' for sp in ['hyena','leopard']),flush=True)
