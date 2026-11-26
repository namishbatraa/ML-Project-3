"""Build S2 feature tables: calibrated splits (same split definitions as S1) and anchor splits (Shashank's)."""
import warnings; warnings.filterwarnings('ignore')
import sys, os, pickle, glob, time, numpy as np
from multiprocessing import Pool
sys.path.append('/home/claude/work')
from model2 import build2, save_cache
from sbase import D, NEW, tr
if __name__=='__main__':
    pool=Pool(2); ver=sys.argv[1] if len(sys.argv)>1 else 's2'
    jobs=[]
    for f in sorted(glob.glob(f'{D}/scratch_split_*.pkl')):
        sp,seed=f.split('_')[-2],f.split('_')[-1][:-4]; _,Qd,gi,gl=pickle.load(open(f,'rb')); jobs.append((f'{D}/{ver}_cal_{sp}_{seed}.pkl',Qd.qid.values,Qd.truth.values,gi,gl))
    from mkval_s import pool_def
    qv=pickle.load(open(f'{D}/v13val.pkl','rb'))
    for (sp,s),g in qv.groupby(['sp','split']):
        gi=pool_def(sp,s)[1]; jobs.append((f'{D}/{ver}_anc_{sp}_{s}.pkl',g.qid.values,g.truth.values,tr.id.values[gi],tr.identity.values[gi]))
    for out,qids,truth,gids,glab in jobs:
        if os.path.exists(out): continue
        t0=time.time(); C,Qd=build2(qids,gids,glab,pool); C['truth']=truth[C.q.values]; Qd['truth']=truth; C['y']=(C.cand==C.truth).astype(int)
        pickle.dump((C,Qd),open(out,'wb')); save_cache()
        rec=C[C.truth!=NEW].groupby('q').y.max().mean()
        print(out.split('/')[-1],len(qids),f'recall {rec:.4f}',f'{time.time()-t0:.0f}s',flush=True)
