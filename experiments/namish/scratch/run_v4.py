"""Build S4 tables for calibrated 70% (cal), calibrated 88% (c88) and anchor (anc) splits."""
import warnings; warnings.filterwarnings('ignore')
import sys, os, pickle, glob, time, numpy as np
from multiprocessing import Pool
sys.path.append('/home/claude/work')
from model3 import build3
from model2 import save_cache
from splits import sightings, make_split
from sbase import D, NEW, tr
CAL={'hyena':(60,0.25),'leopard':(30,0.5)}
if __name__=='__main__':
    pool=Pool(2); jobs=[]
    for f in sorted(glob.glob(f'{D}/scratch_split_*.pkl')):
        sp,seed=f.split('_')[-2],f.split('_')[-1][:-4]; _,Qd,gi,gl=pickle.load(open(f,'rb')); jobs.append((f'{D}/s4_cal_{sp}_{seed}.pkl',Qd.qid.values,Qd.truth.values,gi,gl,len(gi)/(tr.species==sp).sum()))
    for sp in ['hyena','leopard']:
        sid=sightings(CAL[sp][0],9)
        for seed in range(11,17):
            qi,truth,gi,gl=make_split(sp,seed,sid,q_frac=0.12,pi=CAL[sp][1]); jobs.append((f'{D}/s4_c88_{sp}_{seed}.pkl',qi,truth,gi,gl,len(gi)/(tr.species==sp).sum()))
    from mkval_s import pool_def
    qv=pickle.load(open(f'{D}/v13val.pkl','rb'))
    for (sp,s),g in qv.groupby(['sp','split']):
        gi=pool_def(sp,s)[1]; jobs.append((f'{D}/s4_anc_{sp}_{s}.pkl',g.qid.values,g.truth.values,tr.id.values[gi],tr.identity.values[gi],0.55))
    for out,qids,truth,gids,glab,gf in jobs:
        if os.path.exists(out): continue
        t0=time.time(); C,Qd=build3(qids,gids,glab,pool); C['truth']=truth[C.q.values]; Qd['truth']=truth; C['y']=(C.cand==C.truth).astype(int)
        C['gfrac']=Qd['gfrac']=gf; pickle.dump((C,Qd),open(out,'wb')); save_cache()
        print(out.split('/')[-1],len(qids),f'recall {C[C.truth!=NEW].groupby("q").y.max().mean():.4f}',f'{time.time()-t0:.0f}s',flush=True)
