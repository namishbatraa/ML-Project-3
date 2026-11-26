import warnings; warnings.filterwarnings('ignore')
import numpy as np
import exp_ablate as A, exp_improve2 as E
from exp_decision4 import oof, R
from decision import NEW
V,q,QF2,CF2=A.V,A.q,A.QF2,A.CF2; P30=dict(E.P,num_leaves=15,min_data_in_leaf=80)
B=set(); L=q.index[q.sp=='leopard']
def lay(qf,cf):
    r=[oof(V,q,qf,cf,s,P30,R) for s in (3,4,5)]; pn=np.mean([x[0] for x in r],0); pc=np.mean([x[1] for x in r],0)
    return E.reorder_known(A.decide_opts(pn,pc,allow_new=False),pc)
a=lay(QF2,CF2); P30b=P30; P30=dict(P30b,num_leaves=7,min_data_in_leaf=160); b=lay(QF2,CF2)
print(f"validation leopards v34 vs v30: rows changed {np.mean([a[i]!=b[i] for i in L]):.3f}, top-1 changed {np.mean([a[i][0]!=b[i][0] for i in L]):.4f}, new-first {np.mean([a[i][0]==NEW for i in L]):.4f} -> {np.mean([b[i][0]==NEW for i in L]):.4f}")
