from wildlife import *
from scipy.sparse import csr_matrix

def jaccard(sim,k1=20,k2=4):
    n=len(sim);dist=np.maximum(0,1-sim)
    rank=np.argsort(dist,axis=1)[:,:k1+1]
    rows=[];cols=[];values=[]
    for i in range(n):
        forward=rank[i]; reciprocal=forward[(rank[forward]==i).any(axis=1)]
        expanded=list(reciprocal)
        for candidate in reciprocal:
            f=rank[candidate,:k1//2+1]
            r=f[(rank[f,:k1//2+1]==candidate).any(axis=1)]
            if len(np.intersect1d(r,reciprocal))>2*len(r)/3:expanded.extend(r)
        expanded=np.unique(expanded);weights=np.exp(-dist[i,expanded]*4);weights/=weights.sum()
        rows.extend([i]*len(expanded));cols.extend(expanded);values.extend(weights)
    v=csr_matrix((values,(rows,cols)),shape=(n,n),dtype=np.float32)
    if k2>1:
        avg=csr_matrix((np.full(n*k2,1/k2),(np.repeat(np.arange(n),k2),rank[:,:k2].ravel())),shape=(n,n))
        v=(avg@v).tocsr()
    inv=v.tocsc();out=np.zeros((n,n),np.float32)
    for i in range(n):
        lo,hi=v.indptr[i:i+2]
        for j,w in zip(v.indices[lo:hi],v.data[lo:hi]):
            start,end=inv.indptr[j:j+2];rr=inv.indices[start:end]
            out[i,rr]+=np.minimum(w,inv.data[start:end])
    return out/(2-out+1e-8)

if __name__=='__main__':
    train,test,frame,x=load(); records=[]
    for species in ['hyena','leopard']:
        idx=np.flatnonzero(frame.species.to_numpy()==species);inverse=np.full(len(frame),-1);inverse[idx]=np.arange(len(idx))
        sim=np.load(ROOT/f'sim_{species}_0.5.npy')
        for k1,k2 in [(10,1),(20,3),(30,6)]:
            jac=jaccard(sim,k1,k2)
            np.save(ROOT/f'jac_{species}_{k1}_{k2}.npy',jac)
            for mix in [.2,.4,.6,.8]:
                combined=sim*(1-mix)+jac*mix
                vals=[]
                for seed in [42,2026,123]:
                    g,q=split(train,seed);gg=g[frame.iloc[g].species.to_numpy()==species];qq=q[frame.iloc[q].species.to_numpy()==species]
                    identities,scores=identity_scores(combined[np.ix_(inverse[qq],inverse[gg])],gg,frame)
                    result,stats=evaluate(scores,identities,frame.iloc[qq].identity.to_numpy(),np.arange(.05,.851,.02))
                    records.append(dict(species=species,k1=k1,k2=k2,mix=mix,seed=seed,map=result[0],threshold=result[1]));vals.append(result[0])
                print(species,k1,k2,mix,np.mean(vals),flush=True)
    pd.DataFrame(records).to_csv(ROOT/'graph_validation.csv',index=False)
