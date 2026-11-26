import warnings; warnings.filterwarnings("ignore")
"""Build feature tables for the calibrated sighting-held-out splits (5 per species)."""
import sys, os, pickle, time
from multiprocessing import Pool
from splits import sightings, make_split
from model import *
CAL={'hyena':(60,0.25),'leopard':(30,0.5)}   # frozen from calib2 (adversary AUC 0.515 / 0.529)
if __name__=='__main__':
    seeds=[int(x) for x in sys.argv[2:]] if len(sys.argv)>2 else [1,2,3,4,5]; sp=sys.argv[1]
    pool=Pool(2); sid=sightings(CAL[sp][0],9)
    for seed in seeds:
        f=f'{D}/scratch_split_{sp}_{seed}.pkl'
        if os.path.exists(f): continue
        t0=time.time(); qi,truth,gi,gl=make_split(sp,seed,sid,pi=CAL[sp][1])
        C,Qd=build(qi,gi,gl,pool); C['truth']=truth[C.q.values]; Qd['truth']=truth
        C['y']=(C.cand==C.truth).astype(int)
        pickle.dump((C,Qd,gi,gl),open(f,'wb'))
        rec=C[C.truth!=NEW].groupby('q').y.max().mean()
        print(f'{sp} seed {seed}: queries {len(qi)} new {np.mean(truth==NEW):.2f} rows {len(C)} recall(known in candidates) {rec:.4f}  {time.time()-t0:.0f}s',flush=True)
