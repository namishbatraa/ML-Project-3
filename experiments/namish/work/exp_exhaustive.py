"""Can exhaustive SIFT (query vs EVERY catalogue photo) find known leopards that Shashank's model calls new?"""
import warnings; warnings.filterwarnings('ignore')
import pickle, time, numpy as np, pandas as pd
from multiprocessing import Pool
from common import *
from sift import match2
from mkval_s import pool_def
NEW='new_individual'
def _m(p): return match2(*p)[1]
if __name__=='__main__':
    q,_,_,V=pickle.load(open('/home/claude/data/dec_oof2.pkl','rb'))
    L=q[q.sp=='leopard'].copy(); L['his1']=[b[0] for b in L.before]
    rng=np.random.default_rng(0)
    fn=L[(L.truth!=NEW)&(L.his1==NEW)]; tn=L[(L.truth==NEW)&(L.his1==NEW)]
    S=pd.concat([fn.sample(100,random_state=0).assign(kind='known, called new'),tn.sample(60,random_state=0).assign(kind='truly new')])
    print('pool of known-called-new leopards:',len(fn),' sampled',100,'| truly-new sampled 60',flush=True)
    galleries={s:pool_def('leopard',s)[1] for s in S.split.unique()}
    pool=Pool(2); rows=[]; t0=time.time()
    for k,(qi,r) in enumerate(S.iterrows()):
        g=galleries[r.split]; gid=tr.id.values[g]; glab=tr.identity.values[g]
        inl=np.array(pool.map(_m,[(r.qid,x) for x in gid],chunksize=128))
        per=pd.Series(inl).groupby(glab).max().sort_values(ascending=False)
        top,second=per.index[0],per.values[1]
        rows.append(dict(kind=r.kind,truth=r.truth,top=top,top_inl=per.values[0],second=second,
                         true_inl=per.get(r.truth,np.nan),true_rank=(list(per.index).index(r.truth) if r.truth in per.index else -1)))
        if k%20==0: print(k,round(time.time()-t0),flush=True); pickle.dump(pd.DataFrame(rows),open('/home/claude/data/exhaustive_probe_partial.pkl','wb'))
    R=pd.DataFrame(rows); pickle.dump(R,open('/home/claude/data/exhaustive_probe.pkl','wb'))
    strong=(R.top_inl>=8)&(R.second*3<=R.top_inl)
    for kind,d in R.groupby('kind'):
        s=strong[d.index]
        print(f'\n{kind}: n={len(d)}')
        if kind.startswith('known'):
            print(f'  true animal is the top SIFT match:            {(d.top==d.truth).mean():.2f}')
            print(f'  ...and passes the strong rule (>=8, 3x):      {((d.top==d.truth)&s).mean():.2f}')
            print(f'  strong rule fires on a WRONG animal:          {((d.top!=d.truth)&s).mean():.2f}')
            print(f'  true animal inliers: median {d.true_inl.median():.0f}, >=8 in {(d.true_inl>=8).mean():.2f}')
        else:
            print(f'  strong rule fires (would wrongly un-new):     {s.mean():.2f}   top inliers median {d.top_inl.median():.0f}')
