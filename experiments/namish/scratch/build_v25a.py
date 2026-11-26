import warnings; warnings.filterwarnings('ignore')
import sys, pickle, numpy as np, pandas as pd, lightgbm as lgb, gc
sys.path.append('/home/claude/work')
from evalver import load, PC, NR, SEEDS
from exp_unified import rows
from pipeline_s8 import load_all
from sbase import D
C,Q=load_all(True); CA,QA=load('s4','anc'); CA['gfrac']=QA['gfrac']=0.55
C=pd.concat([C,CA],ignore_index=True); Q=pd.concat([Q,QA],ignore_index=True); del CA,QA; gc.collect()
R,F=rows(C,Q); del C,Q; gc.collect()
X=R[F].astype(np.float32).values; y=R.y.values; del R; gc.collect()
for s in SEEDS:
    lgb.train(dict(PC,seed=s),lgb.Dataset(X,y,free_raw_data=True),NR).save_model(f'{D}/v25_m1_{s}.txt')
pickle.dump(F,open(f'{D}/v25_F.pkl','wb')); print('stage-1 models saved',flush=True)
