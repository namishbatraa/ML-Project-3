import warnings; warnings.filterwarnings('ignore')
from exp_side3 import *
VA,qA,_,_=tables('A',L6,False); pa,pca=pickle.load(open('/home/claude/data/dec4_pred_A_std.pkl','rb'))
r13=decide(qA,VA,dict(zip(qA.index,pa)),pca,0.05)
V,q,_,_=side_tables('C',L20,True); pn,pc=pickle.load(open('/home/claude/data/side_pred_CS3.pkl','rb'))
r=decide(q,V,dict(zip(q.index,pn)),pc,0.05); L=q[q.sp=='leopard']
ch=[i for i in L.index if r[i]!=r13[i]]; print(f'val leopard rows changed vs v13: {len(ch)/len(L):.1%}  (test 3.8%)')
