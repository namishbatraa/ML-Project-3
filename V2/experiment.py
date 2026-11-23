from wildlife import *
from scipy.linalg import eigh
import json

train,test,frame,x=load()
splits=[split(train,s) for s in [42,2026,123]]
records=[]
for species in ['hyena','leopard']:
    idx=np.flatnonzero(frame.species.to_numpy()==species)
    a=normalize(x[idx]); mean=a.mean(axis=0); a=a-mean
    eig,u=eigh(a.T@a/len(a)); eig=np.maximum(eig,1e-7)
    for power in [0,.15,.3,.5,.7,1.]:
        z=normalize((a@u)*eig[None,:]**(-power/2))
        sim=z@z.T
        inverse=np.full(len(frame),-1);inverse[idx]=np.arange(len(idx))
        seed_results=[]
        for seed,(g,q) in zip([42,2026,123],splits):
            gg=g[frame.iloc[g].species.to_numpy()==species];qq=q[frame.iloc[q].species.to_numpy()==species]
            identities,scores=identity_scores(sim[np.ix_(inverse[qq],inverse[gg])],gg,frame)
            result,stats=evaluate(scores,identities,frame.iloc[qq].identity.to_numpy(),np.arange(.05,.851,.02))
            seed_results.append(result[0]); records.append(dict(species=species,power=power,seed=seed,map=result[0],threshold=result[1],known=result[2],unknown=result[3],top1=stats[1]))
        print(species,power,np.mean(seed_results),[round(v,4) for v in seed_results],flush=True)
        if power in [0,.3,.5]:np.save(ROOT/f'sim_{species}_{power}.npy',sim)
pd.DataFrame(records).to_csv(ROOT/'transform_validation.csv',index=False)
