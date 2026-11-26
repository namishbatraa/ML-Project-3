from feats5 import *
import pickle,time
if __name__=='__main__':
    pool=Pool(2); out=[]
    for seed in range(3):
        t0=time.time()
        q=np.load(f'/home/claude/data/split3_{seed}.npy'); g=np.setdiff1d(np.arange(len(tr)),q)
        for sp in ['hyena','leopard']:
            gs=g[tr.species.values[g]==sp]; qs=q[tr.species.values[q]==sp]
            df=build(tr.id.values[qs], tr.id.values[gs], tr.identity.values[gs], pool)
            truth=tr.identity.values[qs]; known=set(tr.identity.values[gs])
            df['y']=(df.cand.values==truth[df.qi.values]).astype(int)
            df['truth']=[t if t in known else NEW for t in truth[df.qi.values]]
            df['seed']=seed; df['sp']=sp; df['qidx']=qs[df.qi.values]; df['qi']=df.qi.astype(str)+f'_{sp}_{seed}'
            out.append(df)
        print(seed, time.time()-t0, flush=True)
    pickle.dump(pd.concat(out,ignore_index=True),open('/home/claude/data/valfeats5.pkl','wb'))
