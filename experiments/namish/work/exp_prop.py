"""Propagate confident known identities across strong verified test-photo links (applied on top of v13 decisions).
Rule (fixed before evaluation): query ranked new-first; a linked query (SIFT inliers >= 15) has known top-1 c
and P(new) < 0.3  ->  c first, new second. Evaluated on the test-like yardstick and unweighted, per split."""
import warnings; warnings.filterwarnings('ignore')
from exp_w import *
VA,qA,_,_=tables('A',L6,False); pa,pca=pickle.load(open('/home/claude/data/dec4_pred_A_std.pkl','rb'))
r=decide(qA,VA,dict(zip(qA.index,pa)),pca,0.05); q=qA.copy(); q['pn']=pa; q['w']=W
def apply(q,L,r,T=15,PN=0.3):
    L=L[L.inl>=T]; idx={(s,x):i for i,s,x in zip(q.index,q.split,q.qid)}; nb={}
    for s,a,b,i in zip(L.split,L.a,L.b,L.inl):
        nb.setdefault((s,a),[]).append((b,i)); nb.setdefault((s,b),[]).append((a,i))
    out={}; fired=[]
    for i,s,x in zip(q.index,q.split,q.qid):
        p=list(r[i]); out[i]=p
        if p[0]!=NEW: continue
        best=None;bi=0
        for b,inl in nb.get((s,x),[]):
            j=idx.get((s,b))
            if j is None: continue
            c=r[j][0]
            if c!=NEW and q.at[j,'pn']<PN and inl>bi: best,bi=c,inl
        if best: out[i]=([best,NEW]+[y for y in p if y not in (best,NEW)])[:5]; fired.append(i)
    return out,fired
base=pd.Series([ap(r[i],t) for i,t in zip(q.index,q.truth)],index=q.index)
for name,L in [('links6',L6),('links20',L20)]:
    out,f=apply(q,L,r); new=pd.Series([ap(out[i],t) for i,t in zip(q.index,q.truth)],index=q.index)
    F=q.loc[f]; c=[out[i][0]==t for i,t in zip(F.index,F.truth)]
    print(f'{name}: fired {len(f)} | correct animal {sum(c)} | truly new {(F.truth==NEW).sum()} | other known {len(f)-sum(c)-(F.truth==NEW).sum()}')
    for sp in ['hyena','leopard']:
        m=q.sp==sp; d=new[m]-base[m]; w=q.w[m]
        per=pd.Series({s:np.average(d[q.split[m]==s],weights=w[q.split[m]==s]) for s in sorted(q.split[m].unique())})
        print(f'   {sp:8s} weighted {np.average(d,weights=w):+.4f} unweighted {d.mean():+.4f} splits better {(per>0).sum()}/5 worst {per.min():+.4f}')
