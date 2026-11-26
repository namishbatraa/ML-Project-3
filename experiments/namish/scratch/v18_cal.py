"""Validation 1 (calibrated, test-like splits, scratch base): pair model OOF, pooling, override of the scratch ranking."""
import warnings; warnings.filterwarnings('ignore')
import glob, pickle, numpy as np, pandas as pd
from v18_lib import *
from train_eval import load, ap, ident, rankings
from group_pool import oof_same
import group_pool as gp
from sbase import D
from sklearn.metrics import roc_auc_score
gp.PF=PFALL
C,Q=load(); pc,pn=pickle.load(open(f'{D}/scratch_oof.pkl','rb')); Dk=dists(C,Q,pc,pn)
L=pd.concat([pickle.load(open(f,'rb')) for f in glob.glob(f'{D}/scratch_qq_*.pkl')],ignore_index=True)
L,Pq,qi=pairs_features(L,Dk); L['p2'],L['y']=oof_same(L,ident)
pickle.dump(L,open(f'{D}/v18_calpairs.pkl','wb'))
print(f'pair model (calibrated, OOF) AUC {roc_auc_score(L.y,L.p2):.4f}',flush=True)
Qp=pool(Pq,weights(L,qi),0.5,1); base=rankings(C,Q,pc,pn)
res=[]
for k,i in qi.items():
    r,alt=override(base[k],Qp[i]); t=dict(zip(zip(Q.split,Q.qid),Q.truth))[k] if False else None
    res.append((k[0],k[1],r,alt,base[k]))
tru=dict(zip(zip(Q.split,Q.qid),Q.truth))
R=pd.DataFrame(res,columns=['split','qid','ovr','pooled','base']); R['t']=[tru[(s,x)] for s,x in zip(R.split,R.qid)]
for c in ['ovr','pooled','base']: R['ap_'+c]=[ap(p,t) for p,t in zip(R[c],R.t)]
R['sp']=R.split.str[:-1]; R['chg']=[o!=b for o,b in zip(R.ovr,R.base)]
for sp,d in R.groupby('sp'):
    per=d.groupby('split').apply(lambda x:x.ap_ovr.mean()-x.ap_base.mean())
    print(f'{sp}: base {d.ap_base.mean():.4f} | override {d.ap_ovr.mean():.4f} ({d.ap_ovr.mean()-d.ap_base.mean():+.4f}, {(per>0).sum()}/5, worst {per.min():+.4f}, rows changed {d.chg.mean():.1%}) | full pooled {d.ap_pooled.mean():.4f}')
