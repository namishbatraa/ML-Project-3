"""Encounter-aware linear metric learning (fit on gallery only)."""
import numpy as np
from scipy.linalg import eigh
def l2n(a): return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
def cross_encounter_metric(Zg, lab, enc, shrink=0.5, mode='wccn', ndim=None, lam_b=0.0):
    """Zg: gallery features (n,d). Returns projection W (d,k).
    Within-class scatter is built ONLY from differences between different encounters of the same animal,
    so near-duplicate frames contribute nothing."""
    d=Zg.shape[1]; Sw=np.zeros((d,d)); n=0
    for l in np.unique(lab):
        m=lab==l; E=enc[m]; ue=np.unique(E)
        if len(ue)<2: continue
        X=Zg[m]; means=np.stack([X[E==e].mean(0) for e in ue]); cnt=np.array([(E==e).sum() for e in ue])
        tot=(means*cnt[:,None]).sum(0)
        for k,e in enumerate(ue):
            other=(tot-means[k]*cnt[k])/(cnt.sum()-cnt[k])      # mean of the animal's OTHER encounters
            D=X[E==e]-other; Sw+=D.T@D; n+=len(D)
    Sw/=max(n,1); Sw=(1-shrink)*Sw+shrink*np.trace(Sw)/d*np.eye(d)
    if mode=='wccn':
        ev,R=eigh(Sw); return R/np.sqrt(ev)                       # whiten cross-encounter variation
    # 'lda': maximise between-animal spread relative to cross-encounter spread
    ul,inv=np.unique(lab,return_inverse=True); mu=Zg.mean(0)
    M=np.stack([Zg[inv==j].mean(0) for j in range(len(ul))])-mu
    Sb=M.T@M/len(ul)+lam_b*np.eye(d)
    ev,V=eigh(Sb,Sw); V=V[:,::-1]
    return V[:,:ndim]
