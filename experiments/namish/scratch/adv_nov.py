import warnings; warnings.filterwarnings('ignore')
import sys, pickle, numpy as np, pandas as pd, lightgbm as lgb
sys.path.append('/home/claude/work')
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
from model3 import QFS4
from evalver import conf_feats
from sbase import D, NEW
Ct,Qt,pct,pnt,Lt,Qp,qi=pickle.load(open(f'{D}/v19s_state.pkl','rb'))
C,QS,Dk,Dp,CA,QAS,Da,Lc=pickle.load(open(f'{D}/s4_state.pkl','rb'))
F=QFS4+['pc1','pc2','pc_sum','pc_gap']
for sp in ['hyena','leopard']:
    a=QS[(QS.sp==sp)&QS.split.str.startswith('c88')]; b=Qt[Qt.sp==sp]
    X=pd.concat([a[F],b[F]]).astype(float); y=np.r_[np.zeros(len(a)),np.ones(len(b))]
    m=lgb.LGBMClassifier(n_estimators=200,learning_rate=0.05,num_leaves=15,verbose=-1)
    p=cross_val_predict(m,X,y,cv=5,method='predict_proba')[:,1]; m.fit(X,y)
    imp=pd.Series(m.booster_.feature_importance('gain'),index=F).sort_values(ascending=False)
    print(f'\n{sp}: adversary AUC (novelty-model inputs, 88% val vs test) {roc_auc_score(y,p):.3f}')
    for f in imp.index[:6]:
        print(f'   {f:10s} gain {imp[f]/imp.sum():.2f} | val median {np.nanmedian(a[f]):.3f} test median {np.nanmedian(b[f]):.3f}')
