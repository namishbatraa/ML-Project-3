"""Quick sanity check of PLDA on one calibrated split per species: identity-level retrieval top-1 / recall@15
for known queries and novelty AUC of max-LLR, vs whitened-cosine retrieval."""
import warnings; warnings.filterwarnings('ignore')
import pickle, numpy as np
from sklearn.metrics import roc_auc_score
from plda import PLDA
from model import zw
from sbase import POS, D, NEW
Z=zw()
for sp in ['hyena','leopard']:
    C,Qd,gi,gl=pickle.load(open(f'{D}/scratch_split_{sp}_1.pkl','rb')); q=Qd.qid.values; t=Qd.truth.values; kn=t!=NEW
    Xg=Z[[POS[i] for i in gi]]; Xq=Z[[POS[i] for i in q]]
    for d in [64,128,200]:
        m=PLDA(d=d).fit(Xg,gl); u,mu,v=m.prototypes(Xg,gl); L=m.llr(Xq,(u,mu,v))
        o=np.argsort(-L,1); top1=np.mean(u[o[kn,0]]==t[kn]); r15=np.mean([t_ in u[o_[:15]] for t_,o_ in zip(t[kn],o[kn])])
        auc=roc_auc_score(~kn,-L.max(1))
        print(f'{sp} PLDA d={d}: known top-1 {top1:.3f} recall@15 {r15:.3f} | novelty AUC (max LLR) {auc:.3f}',flush=True)
    S=Xq@Xg.T; uid,inv=np.unique(gl,return_inverse=True); mx=np.full((len(q),len(uid)),-9.)
    for j in range(len(gi)): mx[:,inv[j]]=np.maximum(mx[:,inv[j]],S[:,j])
    o=np.argsort(-mx,1); print(f'{sp} cosine max: known top-1 {np.mean(uid[o[kn,0]]==t[kn]):.3f} recall@15 {np.mean([t_ in uid[o_[:15]] for t_,o_ in zip(t[kn],o[kn])]):.3f} | novelty AUC {roc_auc_score(~kn,-mx.max(1)):.3f}')
