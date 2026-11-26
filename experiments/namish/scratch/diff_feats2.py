"""Diffusion features only for the (query, candidate) rows of v13's decision tables (Shashank's splits + test)."""
import warnings; warnings.filterwarnings('ignore')
import sys, pickle, gc, numpy as np, pandas as pd
sys.path.append('/home/claude/work')
from retr_bench2 import diffusion
from model import zw
from sbase import POS, D, tr, te
def feats(qids, gids, glab, need):
    Z=zw(); glab=np.asarray(glab,dtype=object); uid,inv=np.unique(glab,return_inverse=True); cix={u:i for i,u in enumerate(uid)}
    Fm=diffusion(Z[[POS[i] for i in qids]],Z[[POS[i] for i in gids]])
    mx=np.zeros((len(qids),len(uid)),np.float32); s2=np.zeros_like(mx)
    for c in range(len(uid)):
        srt=-np.sort(-Fm[:,inv==c],1); mx[:,c]=srt[:,0]; s2[:,c]=srt[:,:2].mean(1)
    del Fm; rk=np.argsort(np.argsort(-mx,1),1); top=-np.sort(-mx,1); qix={x:i for i,x in enumerate(qids)}
    rows=[]
    for x,c in need:
        q=qix[x]; j=cix.get(c)
        rows.append((x,c,mx[q,j] if j is not None else np.nan,s2[q,j] if j is not None else np.nan,rk[q,j] if j is not None else 999,top[q,0],top[q,0]-top[q,1]))
    return pd.DataFrame(rows,columns=['qid','cand','d_max','d_top2','d_rank','d1','d_gap12'])
if __name__=='__main__':
    from exp_decision4 import tables, L6
    from mkval_s import pool_def
    V,q,_,_=tables('A',L6,False); out=[]
    for (sp,s),g in q.groupby(['sp','split']):
        vv=V[V.qi.isin(g.index)]; gi=pool_def(sp,s)[1]
        f=feats(g.qid.values,tr.id.values[gi],tr.identity.values[gi],list(zip(vv.qid,vv.cand))); f['split']=s; out.append(f); gc.collect(); print('diff',sp,s,flush=True)
    T=pickle.load(open(f'{D}/dec_test.pkl','rb'))
    for sp in ['hyena','leopard']:
        tt=T[T.qid.isin(te.id[te.species==sp])]; g=tr[tr.species==sp]
        f=feats(te[te.species==sp].id.values,g.id.values,g.identity.values,list(zip(tt.qid,tt.cand))); f['split']='test'; out.append(f); gc.collect(); print('diff',sp,'test',flush=True)
    pd.concat(out,ignore_index=True).to_pickle(f'{D}/diff_feats.pkl'); print('saved',flush=True)
