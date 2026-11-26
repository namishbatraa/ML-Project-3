from base import *
import itertools, sys
def run(transform, seeds=(0,1,2), p_new=0.4):
    res=[]
    for seed in seeds:
        g,q=make_split(seed,p_new=p_new)
        allp=[];allt=[];tops=[]
        Ms=[]
        for sp in ['hyena','leopard']:
            gs=g[tr.species.values[g]==sp]; qs=q[tr.species.values[q]==sp]
            Gf,Qf=transform(Xtr[gs],Xtr[qs],gs)
            M,ul=id_scores(Qf,Gf,tr.identity.values[gs])
            known=set(ul); t=[x if x in known else NEW for x in tr.identity.values[qs]]
            Ms.append((M,ul,t))
        # tune single threshold set jointly
        best=(0,None)
        for t1 in np.arange(0.3,0.9,0.02):
            for d in [0,0.05,0.1,0.15]:
                th=[t1,t1-d,t1-2*d,-9,-9]
                P=[];T=[]
                for M,ul,t in Ms: P+=rank_preds(M,ul,th); T+=t
                s=map5(P,T)
                if s>best[0]: best=(s,th)
        newfrac=np.mean([x==NEW for M,ul,t in Ms for x in t])
        res.append(best[0]); print(seed, round(best[0],4), np.round(best[1],2), 'newfrac',round(newfrac,3))
    print('mean',np.mean(res)); return np.mean(res)
def raw(G,Q,gi): return l2n(G),l2n(Q)
if __name__=='__main__':
    run(raw)
