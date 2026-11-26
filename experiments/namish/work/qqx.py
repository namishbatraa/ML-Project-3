import warnings; warnings.filterwarnings('ignore')
import pickle, sys, numpy as np, pandas as pd
from multiprocessing import Pool
from common import *
from qq import links
if __name__=='__main__':
    pool=Pool(2); res=[]
    for s in [int(x) for x in sys.argv[1:]]:
        q=np.load(f'/home/claude/data/split3_{s}.npy')
        for sp in ['hyena','leopard']:
            qs=q[tr.species.values[q]==sp]; L=links(tr.id.values[qs],pool); L['seed']=s; res.append(L)
        print('links',s,flush=True)
    old=pickle.load(open('/home/claude/data/qq_val.pkl','rb'))
    pickle.dump(pd.concat([old[~old.seed.isin([int(x) for x in sys.argv[1:]])]]+res),open('/home/claude/data/qq_val.pkl','wb'))
