import warnings; warnings.filterwarnings('ignore')
import pickle, numpy as np, pandas as pd
from exp_decision4 import tables
from decision import decide, ap, NEW
V,q,QF2,CF2=tables('A',None,False)
pn,pc=pickle.load(open('/home/claude/data/dec4_pred_A_std.pkl','rb'))
res=decide(q,V,dict(zip(q.index,pn)),pc,0.05)
rows=[]
for qi in q.index:
    b=q.at[qi,'before']; r=res[qi]
    if r==b: continue
    kind='known->new' if r[0]==NEW and b[0]!=NEW else ('new->known' if b[0]==NEW and r[0]!=NEW else 'other')
    t=q.at[qi,'truth']; rows.append((q.at[qi,'sp'],kind,t==NEW,ap(r,t)-ap(b,t)))
D=pd.DataFrame(rows,columns=['sp','kind','truly_new','gain'])
D=D[D.sp=='leopard']
nq=(q.sp=='leopard').sum()
print(D.groupby('kind').agg(n=('gain','size'),truly_new=('truly_new','mean'),helped=('gain',lambda g:(g>0).sum()),hurt=('gain',lambda g:(g<0).sum()),total_gain=('gain','sum')))
print('leopard val queries',nq)
