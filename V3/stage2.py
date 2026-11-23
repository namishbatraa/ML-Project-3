from config import *
import numpy as np, pandas as pd
def link_feats(df, p1, L, key, thr=8):
    """df rows: (key,qid,cand); p1 stage-1 prob per row; L: links a->b with inl. key: column(s) identifying the pool (e.g. seed)"""
    d=df[[*key,'qid','cand']].copy(); d['p1']=p1
    P={(k,q):dict(zip(g.cand,g.p1)) for (k,q),g in d.groupby([key[0],'qid'])} if key else {(0,q):dict(zip(g.cand,g.p1)) for q,g in d.groupby('qid')}
    top={kq:max(v.values()) for kq,v in P.items()}
    Lk=L[L.inl>=thr]
    nbr={}
    for r in Lk.itertuples():
        k=getattr(r,'seed',0) if key else 0
        nbr.setdefault((k,r.a),[]).append((r.b,r.inl))
    f=np.zeros((len(d),6),np.float32)
    keys=d[key[0]].values if key else np.zeros(len(d),int)
    for i,(k,q,c) in enumerate(zip(keys,d.qid.values,d.cand.values)):
        nb=nbr.get((k,q),[])
        if not nb: continue
        ps=[P.get((k,b),{}).get(c,0.) for b,_ in nb]; w=np.array([min(x,60) for _,x in nb],float)
        tops=[top.get((k,b),0.) for b,_ in nb]
        f[i]=[len(nb), max(ps), float(np.dot(ps,w)/w.sum()), max(tops), max(x for _,x in nb), float(np.mean(np.array(ps)>.5))]
    return pd.DataFrame(f,columns=['ln_n','ln_pmax','ln_pw','ln_topmax','ln_inl','ln_agree'],index=df.index)
