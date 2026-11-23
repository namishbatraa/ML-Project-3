from wildlife import *
from scipy.linalg import eigh

train,test,frame,x=load();x=normalize(x)
rows=[]
for seed in [42,2026,123]:
    g,q=split(train,seed)
    for species in ['hyena','leopard']:
        gg=g[frame.iloc[g].species.to_numpy()==species];qq=q[frame.iloc[q].species.to_numpy()==species]
        labels=frame.iloc[gg].identity.to_numpy();a=x[gg];b=x[qq];mean=a.mean(axis=0)
        residual=a.copy()
        for identity in np.unique(labels):
            mask=labels==identity;residual[mask]-=a[mask].mean(axis=0)
        cov=residual.T@residual/len(a)
        eig,u=eigh(cov);eig=np.maximum(eig,0); scale=eig.mean()
        aa=(a-mean)@u;bb=(b-mean)@u
        for reg in [.03,.1,.3,1,3,10,30]:
            w=(eig+reg*scale)**(-.5)
            sim=normalize(bb*w)@normalize(aa*w).T
            identities,scores=identity_scores(sim,gg,frame)
            result,stats=evaluate(scores,identities,frame.iloc[qq].identity.to_numpy(),np.arange(.1,.901,.02))
            rows.append(dict(seed=seed,species=species,reg=reg,map=result[0],threshold=result[1],top1=stats[1]))
        print(pd.DataFrame(rows).tail(7).to_string(index=False),flush=True)
pd.DataFrame(rows).to_csv(ROOT/'metric_validation.csv',index=False)
