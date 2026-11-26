import warnings; warnings.filterwarnings('ignore')
import pickle, numpy as np, lightgbm as lgb
from pipeline6 import F1, LF, PP, R
from hardeval import report
V=pickle.load(open('/home/claude/data/valfeats6L.pkl','rb'))
F=F1+LF
for ntrain in [1,2]:
    p=np.zeros(len(V))
    for s in range(3):
        others=[x for x in range(3) if x!=s][:ntrain]
        t=V.seed.isin(others).values; e=(V.seed==s).values
        p[e]=lgb.train(PP,lgb.Dataset(V.loc[t,F],V.y[t]),R).predict(V.loc[e,F])
    report(f'train on {ntrain} split(s)',V,p)
