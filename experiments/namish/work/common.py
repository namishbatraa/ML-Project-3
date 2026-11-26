import numpy as np, pandas as pd
D='/home/claude/data/'
tr=pd.read_csv(D+'train.csv'); te=pd.read_csv(D+'test.csv')
ids=pd.read_csv(D+'miewid_ids.csv').id.values
X=np.load(D+'miewid_features.npy')
pos={k:i for i,k in enumerate(ids)}
Xtr=X[[pos[i] for i in tr.id]]; Xte=X[[pos[i] for i in te.id]]
def l2n(a): return a/np.linalg.norm(a,axis=1,keepdims=True)

def make_split(seed=0, p_new=0.25, p_q=0.3):
    rng=np.random.default_rng(seed)
    q=np.zeros(len(tr),bool)
    for sp,g in tr.groupby('species'):
        idsp=g.identity.unique()
        new=set(rng.choice(idsp, int(len(idsp)*p_new), replace=False))
        for ident,gg in g.groupby('identity'):
            idx=gg.index.values
            if ident in new: q[idx]=True
            elif len(idx)>=2:
                k=max(1,int(round(len(idx)*p_q))); k=min(k,len(idx)-1)
                q[rng.choice(idx,k,replace=False)]=True
    return np.where(~q)[0], np.where(q)[0]

def map5(preds, truth):
    s=0
    for p,t in zip(preds,truth):
        for k,x in enumerate(p[:5]):
            if x==t: s+=1/(k+1); break
    return s/len(truth)

def make_split2(seed=0, new_img_frac=0.4, p_q=0.3):
    """hold out whole identities until ~new_img_frac of query images are new"""
    rng=np.random.default_rng(seed)
    q=np.zeros(len(tr),bool); newid=set()
    for sp,g in tr.groupby('species'):
        cnt=g.identity.value_counts()
        n_known_q=sum(min(max(1,round(c*p_q)),c-1) for c in cnt if c>=2)
        target=n_known_q*new_img_frac/(1-new_img_frac)
        order=rng.permutation(cnt.index.values); tot=0
        for ident in order:
            c=cnt[ident]
            if c>40: continue
            if tot>=target: break
            newid.add(ident); tot+=c
        for ident,gg in g.groupby('identity'):
            idx=gg.index.values
            if ident in newid: q[idx]=True
            elif len(idx)>=2:
                k=min(max(1,int(round(len(idx)*p_q))),len(idx)-1)
                q[rng.choice(idx,k,replace=False)]=True
    return np.where(~q)[0], np.where(q)[0]

def encounters(t, Zfile='/home/claude/data/Z1024tr.npy'):
    """connected components of same-identity images with cosine sim > t"""
    from scipy.sparse.csgraph import connected_components
    Z=np.load(Zfile); Zt=Z[[pos[i] for i in tr.id]]
    enc=np.empty(len(tr),object)
    for ident,g in tr.groupby('identity'):
        idx=g.index.values; S=Zt[idx]@Zt[idx].T
        n,c=connected_components(S>t,directed=False)
        for k,i in enumerate(idx): enc[i]=f'{ident}#{c[k]}'
    return enc

def make_split3(seed=0, t=0.6, new_img_frac=0.4, p_q=0.35):
    """hold out whole pseudo-encounters; whole identities become 'new' (chosen first)"""
    rng=np.random.default_rng(seed); enc=encounters(t) if not isinstance(t,np.ndarray) else t
    q=np.zeros(len(tr),bool)
    for sp,g in tr.groupby('species'):
        idents=np.array(g.identity.unique(),dtype=object); rng.shuffle(idents)
        cnt=g.identity.value_counts()
        # expected known-query images if every multi-encounter identity contributes
        nenc={i:len(set(enc[g.index[g.identity==i]])) for i in idents}
        est_known=sum(cnt[i]*p_q for i in idents if nenc[i]>=2)
        target=est_known*new_img_frac/(1-new_img_frac); tot=0; new=set()
        for ident in idents:
            if tot>=target: break
            if cnt[ident]>40: continue
            new.add(ident); tot+=cnt[ident]
        for ident in idents:
            idx=g.index[g.identity==ident].values
            if ident in new: q[idx]=True; continue
            if nenc[ident]<2: continue
            E=np.unique(enc[idx]); rng.shuffle(E)
            k=min(max(1,int(round(len(E)*p_q))),len(E)-1)
            q[idx[np.isin(enc[idx],E[:k])]]=True
    return np.where(~q)[0], np.where(q)[0]
