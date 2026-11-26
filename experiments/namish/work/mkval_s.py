"""Our v6 candidate features on Shashank's 10 test-like validation splits (same queries, same gallery rule)."""
import warnings; warnings.filterwarnings('ignore')
from feats6 import *
import pickle,time,sys,glob,os
D='/home/claude/data/shashank/portfolio_forecast_cache'
def pool_def(sp,seed):
    z=np.load(f'{D}/{sp}_{seed}.npz',allow_pickle=True)
    q=z['query'].astype(int); grp=z['groups']; known=z['known']
    new_ids=set(grp[~known])
    rows=np.where(tr.species.values==sp)[0]
    g=np.array([r for r in rows if r not in set(q) and tr.identity.values[r] not in new_ids])
    return q,g,z
if __name__=='__main__':
    pool=Pool(2)
    jobs=[(f.split('/')[-1].split('_')[0],f.split('_')[-1][:-4]) for f in sorted(glob.glob(f'{D}/*.npz')) if 'test' not in f]
    for sp,seed in jobs:
        out=f'/home/claude/data/valS_{sp}_{seed}.pkl'
        if os.path.exists(out): continue
        t0=time.time(); q,g,z=pool_def(sp,seed)
        assert (tr.species.values[q]==sp).all()
        df=build(tr.id.values[q],tr.id.values[g],tr.identity.values[g],Xtr[q],Xtr[g],pool)
        truth=tr.identity.values[q]; known=set(tr.identity.values[g])
        assert all((t in known)==k for t,k in zip(truth,z['known']))
        df['y']=(df.cand.values==truth[df.qi.values]).astype(int)
        df['truth']=[t if t in known else NEW for t in truth[df.qi.values]]
        df['seed']=f'S{seed}'; df['sp']=sp; df['qidx']=q[df.qi.values]; df['qi']=df.qi.astype(str)+f'_{sp}_S{seed}'
        pickle.dump(df,open(out,'wb')); print(sp,seed,len(q),round(time.time()-t0),flush=True)
