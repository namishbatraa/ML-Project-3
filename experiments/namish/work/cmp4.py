import warnings; warnings.filterwarnings('ignore')
from exp_decision4 import *
VA,qA,_,_=tables('A',L6,False); VC,qC,_,_=tables('C',L20,True)
r={}
for n,(V,q) in {'A':(VA,qA),'C':(VC,qC)}.items():
    for t in ['std','reg']:
        pn,pc=pickle.load(open(f'/home/claude/data/dec4_pred_{n}_{t}.pkl','rb')); r[(n,t)]=score(q,V,pn,pc)
for k in [('A','reg'),('C','std'),('C','reg')]:
    for sp in ['hyena','leopard']:
        d=r[k][sp][0]-r[('A','std')][sp][0]
        print(k,sp,f'vs v13-config mean {d.mean():+.4f} better {(d>0).sum()}/5',d.round(4).to_dict())
