"""Global-descriptor similarity spaces (fit on gallery only). Ideas adapted from teammate's best.py."""
from config import *
import numpy as np
from scipy.linalg import eigh
from scipy.special import ndtri
from sklearn.utils.extmath import randomized_svd
def l2n(a): return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
def wccn(Xg,Xq,labels,ncomp=448,shrink=.9,power=.17):
    a,b=l2n(Xg),l2n(Xq); c=a.mean(0); a,b=a-c,b-c
    _,s,V=randomized_svd(a,ncomp,n_iter=4,random_state=0)
    P=V.T/np.maximum(s,np.median(s)*.5)**power; a,b=a@P,b@P
    r=a.copy()
    for l in np.unique(labels): m=labels==l; r[m]-=r[m].mean(0)
    ev,R=eigh(r.T@r/len(a)); W=R/np.sqrt(np.maximum(ev,0)+shrink*ev.mean())
    return l2n(a@W),l2n(b@W)
def ranks(Xg,Xq):
    ref=np.sort(Xg,0); n=len(Xg); G=np.empty_like(Xg); Q=np.empty_like(Xq)
    for j in range(Xg.shape[1]):
        r=ref[:,j]
        for v,o in ((Xg,G),(Xq,Q)):
            lo=np.searchsorted(r,v[:,j],'left'); hi=np.searchsorted(r,v[:,j],'right'); o[:,j]=(.5+(lo+hi)/2)/(n+1)
    return ndtri(G).astype(np.float32),ndtri(Q).astype(np.float32)
def residual_metric(g,q,labels,ncomp=288):
    ul,lab=np.unique(labels,return_inverse=True)
    cnt=np.bincount(lab); tot=np.zeros((len(cnt),g.shape[1]),np.float32); np.add.at(tot,lab,g)
    res=g-(tot/cnt[:,None])[lab]
    _,s,B=randomized_svd(res,ncomp,n_iter=4,random_state=0)
    att=1-(s/np.maximum(s+np.median(s)*1.4,1e-6))**.8; A=B.T*(1-att)
    return l2n(g-(g@A)@B), l2n(q-(q@A)@B)
def copula(Xg,Xq,labels):
    u,v=ranks(Xg,Xq); full=(l2n(v),l2n(u)); filt=residual_metric(u.copy(),v.copy(),labels)
    return full, (filt[1],filt[0])   # (query, gallery) pairs
