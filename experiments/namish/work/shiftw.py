"""Covariate-shift weights: how test-like is each validation query (label-free features only)."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, pickle
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
WF=['inl_q_max','his1_inl_max','inl_second','n_kp_q','qq_max','lk_n','lk_qmax']
def tf(d): 
    X=d[WF].astype(float).fillna(0).copy()
    for c in ['inl_q_max','his1_inl_max','inl_second','n_kp_q','lk_qmax','lk_n']: X[c]=np.log1p(X[c].clip(lower=0))
    return X.values
def weights(q,qt,clip=10.):
    w=pd.Series(1.0,index=q.index)
    for sp in ['hyena','leopard']:
        a=q[q.sp==sp]; b=qt[qt.sp==sp]
        X=np.vstack([tf(a),tf(b)]); y=np.r_[np.zeros(len(a)),np.ones(len(b))]
        m=LogisticRegression(C=1.0,max_iter=2000)
        p=cross_val_predict(m,X,y,cv=5,method='predict_proba')[:,1]
        pa=p[:len(a)]; r=pa/(1-pa)*len(a)/len(b); r=np.clip(r,0,clip); r=r/r.mean()
        w[a.index]=r
        print(f'{sp}: domain AUC {roc_auc_score(y,p):.3f}  ESS {r.sum()**2/(r**2).sum():.0f}/{len(a)}  max w {r.max():.2f}')
    return w
