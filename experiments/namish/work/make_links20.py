import warnings; warnings.filterwarnings('ignore')
import glob, pickle, os, numpy as np, pandas as pd
from multiprocessing import Pool
from common import tr, te
import qq
qq.NB=20
SH='/home/claude/data/shashank/portfolio_forecast_cache'
if __name__=='__main__':
    pool=Pool(2)
    for f in sorted(glob.glob(f'{SH}/*_[0-9]*.npz')):
        sp,seed=f.split('/')[-1][:-4].split('_'); out=f'/home/claude/data/qq20S_{sp}_{seed}.pkl'
        if os.path.exists(out): continue
        z=np.load(f,allow_pickle=True); ids=tr.id.values[z['query'].astype(int)]
        L=qq.links(pd.unique(ids),pool); L['seed']=f'S{seed}'; pickle.dump(L,open(out,'wb')); print('links20',sp,seed,len(L),flush=True)
    out='/home/claude/data/qq20_test.pkl'
    if not os.path.exists(out):
        res=[qq.links(te.id.values[te.species.values==sp],pool) for sp in ['hyena','leopard']]
        pickle.dump(pd.concat(res),open(out,'wb')); print('links20 test',flush=True)
