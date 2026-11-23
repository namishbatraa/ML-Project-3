"""SIFT-verified links between query photos (no labels): for the V2 validation splits and for the test set."""
from config import *
import warnings; warnings.filterwarnings('ignore')
import glob, pickle, numpy as np, pandas as pd
from multiprocessing import Pool
from common import tr, te
import qq
if __name__=='__main__':
    pool=Pool(2)
    for f in sorted(glob.glob(f'{SH}/portfolio_forecast_cache/*_[0-9]*.npz')):
        sp,seed=f.split('/')[-1][:-4].split('_')
        z=np.load(f,allow_pickle=True); ids=tr.id.values[z['query'].astype(int)]
        L=qq.links(pd.unique(ids),pool); L['seed']=f'S{seed}'; pickle.dump(L,open(f'{WORK}qqS_{sp}_{seed}.pkl','wb')); print('links',sp,seed,flush=True)
    res=[]
    for sp in ['hyena','leopard']: res.append(qq.links(te.id.values[te.species.values==sp],pool))
    pickle.dump(pd.concat(res),open(f'{WORK}qq_test.pkl','wb')); print('links test',flush=True)
