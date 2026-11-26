import warnings; warnings.filterwarnings('ignore')
import sys, pickle, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.append('/home/claude/work')
from splits import query_stats_sift
from calib2 import adv, F
from sbase import *
if __name__=='__main__':
    from mkval_s import pool_def
    Zw=whitened(); pool=Pool(2); qv=pickle.load(open(f'{D}/v13val.pkl','rb'))
    for sp in ['hyena','leopard']:
        rows=[]
        for s,g in qv[qv.sp==sp].groupby('split'):
            gi=pool_def(sp,s)[1]; gids=tr.id.values[gi]
            frac=len(gids)/(tr.species==sp).sum()
            st=query_stats_sift(g.qid.values,gids,Zw,pool); rows.append((s,frac,st))
            break  # one split per species is enough for the comparison
        s,frac,st=rows[0]
        g_all=tr[tr.species==sp].id.values; rng=np.random.default_rng(0); gsub=g_all[rng.random(len(g_all))<frac]
        T=query_stats_sift(te[te.species==sp].id.values,gsub,Zw,pool)
        print(f'{sp}: Shashank split {s} gallery {frac:.0%} of catalogue | c1 median {st.c1.median():.3f} vs test {T.c1.median():.3f} | '
              f'best-of-5 inliers median {np.expm1(st.inl1).median():.0f} vs test {np.expm1(T.inl1).median():.0f} | adversary AUC {adv(st,T):.3f}',flush=True)
