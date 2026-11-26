import warnings; warnings.filterwarnings('ignore')
import sys, pickle, numpy as np, pandas as pd
sys.path.append('/home/claude/work')
from evalver import rank5
from train_eval import ap
from sbase import D, NEW
C,QS,Dk,Dp,CA,QAS,Da,Lc=pickle.load(open(f'{D}/s4_state.pkl','rb'))
def shift(d,odds):
    p=d[NEW]; p2=odds*p/(odds*p+(1-p)); k={x:v*(1-p2)/max(1-p,1e-9) for x,v in d.items() if x!=NEW}; k[NEW]=p2; return k
keys=list(zip(QS.split,QS.qid)); tru=QS.truth.values; isnew=tru==NEW; sp=QS.sp.values
for name,Dd in [('no pool',Dk),('pooled',Dp)]:
    for X in [0.15,0.20,0.25,0.29]:
        line=f'{name:8s} true new rate {X:.2f}:'
        for s in ['hyena','leopard']:
            m=sp==s; pi=isnew[m].mean(); w=np.where(isnew[m],X/pi,(1-X)/(1-pi)); odds=(X/(1-X))/(pi/(1-pi))
            a0=np.array([ap(rank5(Dd[k]),t) for k,t in zip([keys[i] for i in np.where(m)[0]],tru[m])])
            a1=np.array([ap(rank5(shift(Dd[k],odds)),t) for k,t in zip([keys[i] for i in np.where(m)[0]],tru[m])])
            line+=f'  {s} as-is {np.average(a0,weights=w):.4f} prior-corrected {np.average(a1,weights=w):.4f} ({np.average(a1-a0,weights=w):+.4f})'
        print(line,flush=True)
