from base import *
def agg_scores(S,glab,mode='max'):
    ul,inv=np.unique(glab,return_inverse=True)
    M=np.full((S.shape[0],len(ul)),-9.0,dtype=np.float32)
    for j in range(len(ul)):
        c=S[:,inv==j]
        if mode=='max' or c.shape[1]==1: M[:,j]=c.max(1)
        elif mode=='top2': 
            s=np.sort(c,1)[:,::-1]; M[:,j]=0.7*s[:,0]+0.3*s[:,1]
    return M,ul
def best_th(Ms):
    best=(0,None)
    for t1 in np.arange(0.2,0.95,0.01):
      for d in [0,0.03,0.06,0.1,0.15,0.2]:
        th=[t1,t1-d,t1-2*d,t1-3*d,t1-4*d]
        P=[];T=[]
        for M,ul,t in Ms: P+=rank_preds(M,ul,th); T+=t
        s=map5(P,T)
        if s>best[0]: best=(s,th)
    return best
def evaluate(simfn, seeds=(0,1,2), mode='max', verbose=True):
    res=[]
    for seed in seeds:
        g,q=make_split2(seed)
        Ms=[]
        for sp in ['hyena','leopard']:
            gs=g[tr.species.values[g]==sp]; qs=q[tr.species.values[q]==sp]
            S=simfn(gs,qs)
            M,ul=agg_scores(S,tr.identity.values[gs],mode)
            known=set(ul); t=[x if x in known else NEW for x in tr.identity.values[qs]]
            Ms.append((M,ul,t))
        b=best_th(Ms); res.append(b[0])
        # also oracle-free: recall@1 among known
        if verbose: print(seed, round(b[0],4), np.round(b[1],2))
    print('MEAN',round(np.mean(res),4)); return np.mean(res)
