"""Test-like importance weights for the scratch model's validation queries (adversary on novelty-model inputs),
then weighted MAP of S4 (no pool / pooled)."""
import warnings; warnings.filterwarnings('ignore')
import sys, pickle, numpy as np, pandas as pd, lightgbm as lgb
sys.path.append('/home/claude/work')
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
from model3 import QFS4
from evalver import rank5
from train_eval import ap
from sbase import D, NEW
Ct,Qt,pct,pnt,Lt,Qp,qi=pickle.load(open(f'{D}/v19s_state.pkl','rb'))
C,QS,Dk,Dp,CA,QAS,Da,Lc=pickle.load(open(f'{D}/s4_state.pkl','rb'))
F=QFS4+['pc1','pc2','pc_sum','pc_gap']; W=pd.Series(1.,index=QS.index)
for sp in ['hyena','leopard']:
    a=QS[QS.sp==sp]; b=Qt[Qt.sp==sp]; X=pd.concat([a[F],b[F]]).astype(float); y=np.r_[np.zeros(len(a)),np.ones(len(b))]
    p=cross_val_predict(lgb.LGBMClassifier(n_estimators=200,learning_rate=0.05,num_leaves=15,min_child_samples=50,verbose=-1),X,y,cv=5,method='predict_proba')[:,1]
    pa=p[:len(a)]; r=np.clip(pa/(1-pa)*len(a)/len(b),0,20); r/=r.mean(); W[a.index]=r
    print(f'{sp}: adversary AUC {roc_auc_score(y,p):.3f} | effective sample size {r.sum()**2/(r**2).sum():.0f} of {len(a)}',flush=True)
pickle.dump(W,open(f'{D}/s4_testlike_w.pkl','wb'))
keys=list(zip(QS.split,QS.qid))
for name,Dd in [('S4 no pool',Dk),('S4 pooled',Dp)]:
    a=np.array([ap(rank5(Dd[k]),t) for k,t in zip(keys,QS.truth)]); out={}
    for sp in ['hyena','leopard']:
        m=(QS.sp==sp).values; out[sp]=(a[m].mean(),np.average(a[m],weights=W[m]))
    nf=np.average([rank5(Dd[k])[0]==NEW for k in keys],weights=W)
    print(f'{name:11s} unweighted hy {out["hyena"][0]:.4f} leo {out["leopard"][0]:.4f} | TEST-LIKE WEIGHTED hy {out["hyena"][1]:.4f} leo {out["leopard"][1]:.4f} '
          f'combined {(out["hyena"][1]*1217+out["leopard"][1]*1574)/2791:.4f} | weighted new-first {nf:.3f} | weighted true new {np.average(QS.truth==NEW,weights=W):.3f}',flush=True)
