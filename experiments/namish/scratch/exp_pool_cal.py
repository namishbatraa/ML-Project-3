"""Does pooling across photos of the same animal help under TEST-LIKE conditions (sighting-held-out queries)?"""
import warnings; warnings.filterwarnings('ignore')
import sys, glob, pickle, numpy as np, pandas as pd
sys.path.append('/home/claude/work')
from train_eval import load, ap, ident
from sbase import NEW, D
import group_pool as gp
from group_pool import pair_table, oof_same, pool, rank5
from pairfeat2 import add_pair2, PF2
from sklearn.metrics import roc_auc_score
C,Q=load(); pc,pn=pickle.load(open(f'{D}/scratch_oof.pkl','rb')); C=C.assign(pc=pc)
P={}
for (s,qid),g in C.groupby(['split','qid']):
    P[(s,qid)]=g
pnd=dict(zip(zip(Q.split,Q.qid),pn)); D2={}
for k,g in P.items():
    w=g.pc.values/max(g.pc.values.sum(),1e-9); d=dict(zip(g.cand,(1-pnd[k])*w)); d[NEW]=pnd[k]; D2[k]=d
qi_of={k:i for i,k in enumerate(D2)}; Pq={qi_of[k]:v for k,v in D2.items()}; idx={k:qi_of[k] for k in D2}
L=pd.concat([pickle.load(open(f,'rb')) for f in glob.glob(f'{D}/scratch_qq_*.pkl')],ignore_index=True)
L=pair_table(L); L=add_pair2(L,Pq,idx); gp.PF=gp.PF+PF2
L['p2'],L['y']=oof_same(L,ident)
print(f'pairs {len(L)}: same-animal {L.y.mean():.3f} | inliers mean {L.inl.mean():.1f} (real test 3.7, Shashank splits 7.7) | P(same)>0.5 share {np.mean(L.p2>.5):.3f} (test 0.180) | AUC {roc_auc_score(L.y,L.p2):.4f}',flush=True)
# correlated errors: true sibling pairs where both photos' top guess is the same WRONG answer
tr_=dict(zip(zip(Q.split,Q.qid),Q.truth)); top={k:max(v,key=v.get) for k,v in D2.items()}
s=L[L.y==1]; both=[(top[(sp,a)]==top[(sp,b)]) and top[(sp,a)]!=tr_[(sp,a)] for sp,a,b in zip(s.split,s.a,s.b)]
wa=[top[(sp,a)]!=tr_[(sp,a)] for sp,a in zip(s.split,s.a)]
print(f'true sibling pairs: P(photo wrong) {np.mean(wa):.3f} | P(both wrong with SAME answer) {np.mean(both):.3f} | if independent ~{np.mean(wa)**2:.3f}',flush=True)
Wx={}
for sp,a,b,p in zip(L.split,L.a,L.b,L.p2):
    Wx.setdefault(idx[(sp,a)],[]).append((idx[(sp,b)],p))
keys=list(D2); truth=[tr_[k] for k in keys]; spc=[Q.set_index(['split','qid']).sp.get(k) for k in keys] if False else [k[0][:-1] for k in keys]
def report(name,Rk):
    a=pd.Series([ap(Rk[qi_of[k]],t) for k,t in zip(keys,truth)]); sp=pd.Series(spc); spl=pd.Series([k[0] for k in keys])
    out=[]
    for s_ in ['hyena','leopard']:
        m=sp==s_; out.append(f'{s_} {a[m].mean():.4f} per-split {a[m].groupby(spl[m]).mean().round(4).tolist()}')
    print(f'{name:14s} '+' | '.join(out),flush=True); return a
a0=report('no pooling',{qi:rank5(Pq[qi]) for qi in Pq})
for lam in [0.5]:
    Qp=pool(Pq,Wx,lam,1); a1=report(f'pool lam {lam}',{qi:rank5(Qp[qi]) for qi in Pq})
Wy={k:[(j,p) for j,p in v if p>0.9] for k,v in Wx.items()}
Qs=pool(Pq,Wy,0.5,1); a2=report('pool P>0.9 only',{qi:rank5(Qs[qi]) for qi in Pq})
