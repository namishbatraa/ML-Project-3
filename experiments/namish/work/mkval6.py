import warnings; warnings.filterwarnings('ignore')
from feats6 import *
import pickle,time,sys
if __name__=='__main__':
    pool=Pool(2)
    seeds=[int(x) for x in sys.argv[1:]] or [0,1,2]
    for seed in seeds:
        t0=time.time(); out=[]
        q=np.load(f'/home/claude/data/split3_{seed}.npy'); g=np.setdiff1d(np.arange(len(tr)),q)
        for sp in ['hyena','leopard']:
            gs=g[tr.species.values[g]==sp]; qs=q[tr.species.values[q]==sp]
            df=build(tr.id.values[qs],tr.id.values[gs],tr.identity.values[gs],Xtr[qs],Xtr[gs],pool)
            truth=tr.identity.values[qs]; known=set(tr.identity.values[gs])
            df['y']=(df.cand.values==truth[df.qi.values]).astype(int)
            df['truth']=[t if t in known else NEW for t in truth[df.qi.values]]
            df['seed']=seed; df['sp']=sp; df['qidx']=qs[df.qi.values]; df['qi']=df.qi.astype(str)+f'_{sp}_{seed}'
            out.append(df)
        pickle.dump(pd.concat(out,ignore_index=True),open(f'/home/claude/data/valfeats6_{seed}.pkl','wb'))
        print(seed,round(time.time()-t0),flush=True)
