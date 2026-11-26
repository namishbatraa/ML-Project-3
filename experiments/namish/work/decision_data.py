"""Decision dataset on Shashank's 10 splits (and test): candidate rows = our candidates ∪ his top-5,
with SIFT verification filled in for his candidates our pipeline never checked."""
import warnings; warnings.filterwarnings('ignore')
import pickle, glob, os, sys, numpy as np, pandas as pd
from multiprocessing import Pool
from common import *
from sift import match2
from fusion import his_table, attach, SHF
from mkval_s import pool_def
Z=np.load('/home/claude/data/Z1024tr.npy'); FID=pd.concat([tr,te],ignore_index=True).id.values
def _m(p): return match2(*p)
def fill(V,g_ids,g_lab,pool,K=12):
    """rows lacking SIFT (his-only candidates): verify against up to K most similar gallery photos of that animal"""
    need=V[V.inl_max.isna()]
    if not len(need): return V
    gl=pd.Series(g_ids).groupby(g_lab).apply(list).to_dict()
    pairs=[];plan=[]
    for r,(q,c) in zip(need.index,zip(need.qid,need.cand)):
        G=gl.get(c,[]); 
        if not G: plan.append((r,[],None)); continue
        s=Z[[pos[x] for x in G]]@Z[pos[q]]; o=np.argsort(-s)[:K]; best=[G[i] for i in o]
        plan.append((r,best,s[o])); pairs+=[(q,b) for b in best]
    res=dict(zip(pairs,pool.map(_m,pairs,chunksize=64)))
    for r,best,s in plan:
        if not best: continue
        q=V.at[r,'qid']; mm=[res[(q,b)] for b in best]; inl=[m[1] for m in mm]
        V.loc[r,['inl_max','inl_sum','inl_first','good_max','sim','scale_best','inl_n8','n_checked']]=[max(inl),sum(inl),inl[0],max(m[0] for m in mm),s[0],mm[int(np.argmax(inl))][2],sum(i>=8 for i in inl),len(best)]
    return V
def requery(V):
    g=V.groupby('qi')
    V['inl_q_max']=g.inl_max.transform('max'); V['inl_rank']=g.inl_max.rank(ascending=False,method='first')
    V['inl_frac']=V.inl_max/(V.inl_q_max+1); V['inl_second']=g.inl_max.transform(lambda s: np.sort(s.fillna(0).values)[-2] if len(s)>1 else 0)
    V['is_hy']=(V.sp=='hyena').astype(int); return V
if __name__=='__main__':
    pool=Pool(2); mode=sys.argv[1]
    if mode=='val':
        out=[]
        for f in sorted(glob.glob('/home/claude/data/valS_*.pkl')):
            sp,seed=f.split('_')[1],f.split('_')[2][:-4]
            V=pickle.load(open(f,'rb')); H,Q=his_table(sp,seed,FID); V,m=attach(V,H,Q)
            q,g,z=pool_def(sp,seed); V=fill(V,tr.id.values[g],tr.identity.values[g],pool)
            V=requery(V); Vq=Q.set_index('qid').sh_before; V['split']=seed
            out.append(V); print(sp,seed,'filled',m,flush=True)
        pickle.dump(pd.concat(out,ignore_index=True),open('/home/claude/data/dec_val.pkl','wb'))
    else:
        T=pickle.load(open('/home/claude/data/testfeats6.pkl','rb')); out=[]
        for sp in ['hyena','leopard']:
            V=T[T.sp==sp].copy(); V['qi']=V.qid; V['seed']='test'; V['qidx']=-1; V['truth']='?'; V['y']=0
            H,Q=his_table_test=his_table(sp,'test',FID); V,m=attach(V,H,Q)
            gs=np.where(tr.species.values==sp)[0]; V=fill(V,tr.id.values[gs],tr.identity.values[gs],pool)
            V=requery(V); V['split']='test'; out.append(V); print(sp,'test filled',m,flush=True)
        pickle.dump(pd.concat(out,ignore_index=True),open('/home/claude/data/dec_test.pkl','wb'))
