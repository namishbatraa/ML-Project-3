"""12 more 88%-gallery calibrated splits (seeds 21-26 per species): S4 features + query-query pairs."""
import warnings; warnings.filterwarnings('ignore')
import sys, os, pickle, time, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.append('/home/claude/work')
from splits import sightings, make_split
from model3 import build3
from model2 import sift_many, save_cache
from model import zw
from sbase import D, NEW, tr, POS
CAL={'hyena':(60,0.25),'leopard':(30,0.5)}
if __name__=='__main__':
    pool=Pool(2); Z=zw()
    for sp in ['hyena','leopard']:
        sid=sightings(CAL[sp][0],9)
        for seed in range(21,27):
            out=f'{D}/s4_c88_{sp}_{seed}.pkl'
            if os.path.exists(out): continue
            t0=time.time(); qi,truth,gi,gl=make_split(sp,seed,sid,q_frac=0.12,pi=CAL[sp][1])
            C,Qd=build3(qi,gi,gl,pool); C['truth']=truth[C.q.values]; Qd['truth']=truth; C['y']=(C.cand==C.truth).astype(int)
            C['gfrac']=Qd['gfrac']=len(gi)/(tr.species==sp).sum(); pickle.dump((C,Qd),open(out,'wb'))
            Q=Z[[POS[i] for i in qi]]; S=Q@Q.T; np.fill_diagonal(S,-9); nn=np.argsort(-S,1)[:,:20]
            L=pd.DataFrame({'a':np.repeat(qi,20),'b':qi[nn.ravel()]}); L['inl']=sift_many(list(zip(L.a,L.b)),pool); L['split']=f'c88|{sp}|{seed}'
            pickle.dump(L,open(f'{D}/s2_c88qq_{sp}_{seed}.pkl','wb')); save_cache()
            print(f'{sp} {seed}: q {len(qi)} new {np.mean(truth==NEW):.2f} recall {C[C.truth!=NEW].groupby("q").y.max().mean():.4f} {time.time()-t0:.0f}s',flush=True)
