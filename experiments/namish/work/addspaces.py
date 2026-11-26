"""attach per-(query,candidate) max-similarity in teammate-style spaces to a candidate feature table"""
import warnings; warnings.filterwarnings('ignore')
import pickle, sys, numpy as np, pandas as pd
from common import *
from spaces import *
def space_feats(gs_idx, Xg, Xq, glab):
    a,b=wccn(Xg,Xq,glab); (Q1,G1),(Q2,G2)=copula(Xg,Xq,glab)
    out={}
    ul,inv=np.unique(glab,return_inverse=True)
    for name,S in [('s_wccn',b@a.T),('s_cop',Q2@G2.T),('s_copfull',Q1@G1.T)]:
        M=np.full((S.shape[0],len(ul)),-9,np.float32)
        for j in range(len(ul)): M[:,j]=S[:,inv==j].max(1)
        out[name]=M
    return out,ul
def attach(df, rows, qpos, out, ul):
    ci={c:i for i,c in enumerate(ul)}
    cidx=np.array([ci[c] for c in df.cand.values[rows]])
    for k,M in out.items():
        df.loc[df.index[rows],k]=M[qpos,cidx]
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='val':
        df=pickle.load(open('/home/claude/data/valfeats4m.pkl','rb'))
        for s in range(3):
            q=np.load(f'/home/claude/data/split3_{s}.npy'); g=np.setdiff1d(np.arange(len(tr)),q)
            for sp in ['hyena','leopard']:
                gs=g[tr.species.values[g]==sp]; qs=q[tr.species.values[q]==sp]
                out,ul=space_feats(gs,Xtr[gs],Xtr[qs],tr.identity.values[gs])
                rows=np.where((df.seed==s)&(df.sp==sp))[0]; qp={v:i for i,v in enumerate(qs)}
                attach(df,rows,np.array([qp[v] for v in df.qidx.values[rows]]),out,ul)
            print('split',s,flush=True)
        pickle.dump(df,open('/home/claude/data/valfeats4s.pkl','wb'))
    else:
        df=pickle.load(open('/home/claude/data/testfeats4.pkl','rb')); tpos={k:i for i,k in enumerate(te.id)}
        for sp in ['hyena','leopard']:
            gs=np.where(tr.species.values==sp)[0]; qs=np.where(te.species.values==sp)[0]
            out,ul=space_feats(gs,Xtr[gs],Xte[qs],tr.identity.values[gs])
            rows=np.where(df.sp==sp)[0]; qp={v:i for i,v in enumerate(qs)}
            attach(df,rows,np.array([qp[tpos[v]] for v in df.qid.values[rows]]),out,ul)
        pickle.dump(df,open('/home/claude/data/testfeats4s.pkl','wb'))
    print('done')
