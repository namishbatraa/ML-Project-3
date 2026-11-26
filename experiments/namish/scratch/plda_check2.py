import warnings; warnings.filterwarnings('ignore')
import pickle, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from plda import PLDA
from model import zw, QSIDE
from splits import sightings
from sbase import POS, D, NEW
Z=zw(); SID={'hyena':sightings(60,9),'leopard':sightings(30,9)}
def per_id(L,gl_proto,uid):
    idx={u:i for i,u in enumerate(uid)}; out=np.full((L.shape[0],len(uid)),-1e9)
    for j,g in enumerate(gl_proto): out[:,idx[g]]=np.maximum(out[:,idx[g]],L[:,j])
    return out
for sp in ['hyena','leopard']:
    C,Qd,gi,gl=pickle.load(open(f'{D}/scratch_split_{sp}_1.pkl','rb')); q=Qd.qid.values; t=Qd.truth.values; kn=t!=NEW
    Xg=Z[[POS[i] for i in gi]]; Xq=Z[[POS[i] for i in q]]; uid=np.unique(gl)
    for d in [200,300,400]:
        m=PLDA(d=d).fit(Xg,gl)
        for name,groups in [('photo',np.array([f'{g}|{i}' for g,i in zip(gl,gi)])),
                            ('sighting',np.array([f'{g}|{SID[sp][i]}' for g,i in zip(gl,gi)])),
                            ('side',np.array([f'{g}|{QSIDE[i]}' for g,i in zip(gl,gi)]))]:
            u,mu,v=m.prototypes(Xg,groups); L=m.llr(Xq,(u,mu,v)); P=per_id(L,[x.split('|')[0] for x in u],uid)
            o=np.argsort(-P,1); top1=np.mean(uid[o[kn,0]]==t[kn]); r15=np.mean([a in uid[b[:15]] for a,b in zip(t[kn],o[kn])])
            print(f'{sp} d={d} {name:8s}: top-1 {top1:.3f} recall@15 {r15:.3f} novelty AUC {roc_auc_score(~kn,-P.max(1)):.3f}',flush=True)
