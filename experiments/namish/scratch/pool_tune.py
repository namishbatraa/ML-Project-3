import warnings; warnings.filterwarnings('ignore')
import sys, pickle, numpy as np, pandas as pd
sys.path.append('/home/claude/work')
from evalver import rank5
from v18_lib import weights
from group_pool import pool as gpool
from train_eval import ap
from sbase import D, NEW
C,QS,Dk,Dp,CA,QAS,Da,Lc=pickle.load(open(f'{D}/s4_state.pkl','rb'))
W=pickle.load(open(f'{D}/s4_testlike_w.pkl','rb'))
keys=list(Dk); qi={k:i for i,k in enumerate(keys)}; Pq={i:Dk[k] for k,i in qi.items()}
Wx=weights(Lc,qi)
tr_=dict(zip(zip(QS.split,QS.qid),QS.truth)); spl=QS.set_index(['split','qid'])
m70=np.array([k[0].startswith('cal') for k in keys]); spc=np.array([k[0].split('|')[1] for k in keys])
w=W.values if False else np.array([W[spl.index.get_loc(k)] if False else 1 for k in keys])
Wt=pd.Series(W.values,index=pd.MultiIndex.from_arrays([QS.split,QS.qid])); wt=np.array([Wt[k] for k in keys])
def score(Qp,mask):
    a=np.array([ap(rank5(Qp[qi[k]]),tr_[k]) for k in np.array(keys,dtype=object)[mask]]) if False else np.array([ap(rank5(Qp[qi[keys[i]]]),tr_[keys[i]]) for i in np.where(mask)[0]])
    o={}
    for s in ['hyena','leopard']:
        mm=spc[mask]==s; o[s]=(a[mm].mean(),np.average(a[mm],weights=wt[mask][mm]))
    return (o['hyena'][0]*1217+o['leopard'][0]*1574)/2791,(o['hyena'][1]*1217+o['leopard'][1]*1574)/2791
base70=score({i:Pq[i] for i in Pq},m70); base88=score({i:Pq[i] for i in Pq},~m70)
print(f'no pooling: 70% {base70[0]:.4f} (test-like {base70[1]:.4f}) | 88% {base88[0]:.4f} (test-like {base88[1]:.4f})',flush=True)
res={}
for lam in [0.25,0.5,1.0,2.0]:
    for r in [1,2]:
        Qp=gpool(Pq,Wx,lam,r); res[(lam,r)]=(score(Qp,m70),score(Qp,~m70))
        print(f'lam {lam:<4} rounds {r}: DEV 70% {res[(lam,r)][0][0]:.4f} (test-like {res[(lam,r)][0][1]:.4f}) | CHECK 88% {res[(lam,r)][1][0]:.4f} (test-like {res[(lam,r)][1][1]:.4f})',flush=True)
best=max(res,key=lambda k:res[k][0][1]); print('chosen on DEV (test-like weighted):',best,'-> CHECK 88%:',res[best][1],' vs current (0.5,1):',res[(0.5,1)][1])
