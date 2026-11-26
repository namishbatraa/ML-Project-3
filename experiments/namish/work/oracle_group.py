"""Ceiling for transductive group inference: if we knew which test photos show the same animal, how much
would pooling their evidence raise MAP@5? Uses the leak-free OOF probabilities of the v13 decision layer."""
import warnings; warnings.filterwarnings('ignore')
from exp_w import *
V,q,_,_=tables('A',L6,False); pn,pc=pickle.load(open('/home/claude/data/dec4_pred_A_std.pkl','rb'))
V=V.assign(pc=pc); q=q.assign(pn=pn)
P={}
for qi,g in V.groupby('qi'):
    s=g.pc.values/max(g.pc.values.sum(),1e-9); p=dict(zip(g.cand,(1-q.at[qi,'pn'])*s)); p[NEW]=q.at[qi,'pn']; P[qi]=p
for qi in q.index:
    P.setdefault(qi,{NEW:q.at[qi,'pn']})
rank=lambda p:[k for k,_ in sorted(p.items(),key=lambda x:-x[1])][:5]
def pool(ms,how):
    keys=set().union(*[P[m] for m in ms])
    if how=='mean': d={k:np.mean([P[m].get(k,0) for m in ms]) for k in keys}
    elif how=='logsum': d={k:np.sum([np.log(P[m].get(k,0)+1e-3) for m in ms]) for k in keys}
    elif how=='maxconf':
        m=max(ms,key=lambda m:max(P[m].values())); d=P[m]
    return d
q['grp']=q.split+'|'+q.truth
q['gsize']=q.groupby('grp').grp.transform('size')
res={'single':[ap(rank(P[i]),t) for i,t in zip(q.index,q.truth)]}
G=q.groupby('grp').groups
for how in ['mean','logsum','maxconf']:
    pooled={g:rank(pool(list(ix),how)) for g,ix in G.items()}
    res[how]=[ap(pooled[g],t) for g,t in zip(q.grp,q.truth)]
R=pd.DataFrame(res,index=q.index); R['w']=W.reindex(q.index); R['sp']=q.sp; R['known']=q.truth!=NEW
for sp in ['hyena','leopard']:
    d=R[R.sp==sp]; f=lambda c:np.average(d[c],weights=d.w)
    gs=q[q.sp==sp].drop_duplicates('grp').gsize
    print(f'{sp}: photos per animal in a split: mean {gs.mean():.2f}, singletons {np.mean(gs==1):.2f} | known {np.mean(q[q.sp==sp].truth!=NEW):.2f}')
    print('   test-like MAP@5  single {:.4f} | oracle groups: mean {:.4f}  logsum {:.4f}  maxconf {:.4f}'.format(f('single'),f('mean'),f('logsum'),f('maxconf')))
