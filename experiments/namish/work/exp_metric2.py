from exp_metric import *
from sklearn.decomposition import PCA
Xn=l2n(Xtr)
for pd_ in [128,256]:
    for nd,sh in [(None,0.5),(pd_//2,0.3),(pd_-1,0.3)]:
        def f(g,q,pd_=pd_,nd=nd,sh=sh):
            p=PCA(pd_,random_state=0).fit(Xn[g]); A=p.transform(Xn[g]); B=p.transform(Xn[q])
            if nd is None: W=cross_encounter_metric(A,tr.identity.values[g],enc[g],shrink=sh)
            else: W=cross_encounter_metric(A,tr.identity.values[g],enc[g],shrink=sh,mode='lda',ndim=nd,lam_b=1e-3)
            return l2n(A@W),l2n(B@W)
        run(f'PCA{pd_} + {"whiten" if nd is None else f"LDA{nd}"} sh{sh}',f)
