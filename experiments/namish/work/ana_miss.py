import warnings; warnings.filterwarnings('ignore')
import pickle, numpy as np, pandas as pd
from exp_decision4 import tables
from decision import decide, ap, NEW
V,q,QF2,CF2=tables('A',None,False)
pn,pc=pickle.load(open('/home/claude/data/dec4_pred_A_std.pkl','rb'))
res=decide(q,V,dict(zip(q.index,pn)),pc,0.05)
q['v13']=[res[i] if s=='leopard' else list(b) for i,s,b in zip(q.index,q.sp,q.before)]
V=V.assign(pc=pc)
V['pcrank']=V.groupby('qi').pc.rank(ascending=False,method='first')
ncand=V.groupby('qi').size()
tru=V[V.cand==V.truth].set_index('qi')
for sp in ['hyena','leopard']:
    d=q[(q.sp==sp)&(q.truth!=NEW)]
    miss=d[[t not in l[:5] for l,t in zip(d.v13,d.truth)]]
    inc=miss.index.isin(tru.index)
    r=tru.pcrank.reindex(miss.index[inc])
    nall=(q.sp==sp).sum()
    print(f"{sp}: known photos missed {len(miss)} ({len(miss)/nall:.3f} of all) | candidates per photo ~{ncand.reindex(d.index).median():.0f} | "
          f"true animal among candidates: {inc.mean():.2f} | its LightGBM rank when present: "
          f"<=5 {np.mean(r<=5):.2f}, 6-10 {np.mean((r>5)&(r<=10)):.2f}, >10 {np.mean(r>10):.2f}")
    # max gain if every miss whose true animal is a candidate were put at slot 5 / slot 4
    print(f"   ceiling if all of those were placed 5th: +{inc.sum()*0.2/nall:.4f}; if all were missing entirely: none recoverable")
# test: fill the known slots by LightGBM P(animal|known) order, keep new_individual's position
def reorder(qi,l):
    g=V[V.qi==qi].sort_values('pc',ascending=False).cand.tolist()
    k=[x for x in g if x!=NEW]; seen=[]
    out=[]
    ki=iter(k+[x for x in l if x!=NEW and x not in k])
    for x in l[:5]:
        if x==NEW: out.append(NEW)
        else:
            y=next(ki)
            while y in out: y=next(ki)
            out.append(y)
    return out
grp={qi:g for qi,g in V.groupby('qi')}
def reorder2(qi,l):
    g=grp[qi].sort_values('pc',ascending=False).cand.tolist()
    k=[x for x in g if x!=NEW]+[x for x in l if x!=NEW]
    k=list(dict.fromkeys(k)); it=iter(k); out=[]
    for x in l[:5]: out.append(NEW if x==NEW else next(it))
    return out
q['rr']=[reorder2(qi,l) for qi,l in zip(q.index,q.v13)]
for sp in ['hyena','leopard']:
    d=q[q.sp==sp]
    a=d.groupby('split').apply(lambda x: np.mean([ap(l,t) for l,t in zip(x.v13,x.truth)]))
    b=d.groupby('split').apply(lambda x: np.mean([ap(l,t) for l,t in zip(x.rr,x.truth)]))
    t5a=np.mean([t in l[:5] for l,t in zip(d.v13,d.truth)]); t5b=np.mean([t in l[:5] for l,t in zip(d.rr,d.truth)])
    print(f"{sp}: re-order known slots by LightGBM: MAP@5 {a.mean():.4f} -> {b.mean():.4f} ({(b-a).mean():+.4f}, better {((b-a)>0).sum()}/5) | top-5 {t5a:.3f} -> {t5b:.3f}")
