"""A shared animal effect and an animal-specific flank effect for open-set retrieval."""
import json

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.utils.extmath import randomized_svd

from identity_likelihood import viewpoint_groups
from sift_query_links import catalog_split
from v4_paired_evaluation import evaluate
from v5_model_evaluation import official_differences, reference_archives, top1_counts
from wildlife import DATA, ROOT, load, normalize

NEW = 'new_individual'
DEV = {6300, 51901, 44291}
V7 = ROOT / 'submission_v7_catalog_consensus.csv'


def pooled_model(x, gallery, query, labels, views, *, separate_flanks=True, latent_state=False):
    names, animal = np.unique(labels[gallery], return_inverse=True)
    ng = len(names)
    gv, qv = views[gallery], views[query]
    sides = np.unique(np.r_[gv, qv])
    v = np.searchsorted(sides,gv)
    seen = np.searchsorted(sides,qv)
    nv = len(sides)
    g, q = normalize(x[gallery]), normalize(x[query])
    center = g.mean(axis=0)
    raw = g - center
    _, sc, axes = randomized_svd(raw, n_components=min(256, len(g)-1),
                                 n_iter=4, random_state=77941)
    g, q = raw @ axes.T, (q-center) @ axes.T
    size = np.bincount(animal, minlength=ng)
    counts = np.zeros((ng,nv))
    np.add.at(counts,(animal,v),1)
    def moments(z):
        sums=np.zeros((ng,nv,z.shape[1]), dtype='float64')
        np.add.at(sums,(animal,v),z)
        return sums/np.maximum(counts[:,:,None],1), sums.sum(1)/size[:,None]
    means, overall = moments(g)
    # Remove the global effect of each viewing direction using within-animal comparisons.
    residual = g-overall[animal]
    for side in range(nv):
        use = v == side
        offset = np.sum(residual[use],axis=0)/(20+use.sum())
        g[use] -= offset
        q[seen==side] -= offset
    means, overall = moments(g)
    centered = g-means[animal,v]
    within = centered.T@centered/max(1,len(g)-(counts>0).sum())
    vals, vec = eigh(within)
    white = vec/np.sqrt(np.maximum(vals,0)+.35*max(vals.mean(),1e-9))
    g, q = g@white, q@white
    means, overall = moments(g)
    population_center = overall.mean(axis=0)
    g, q = g-population_center,q-population_center
    means, overall = moments(g)
    sample_w = size/(size+3)
    cov = (overall*sample_w[:,None]).T@overall / sample_w.sum()
    _, rotation = eigh(cov)
    rotation=rotation[:,::-1][:,:min(128,len(rotation))]
    g, q = g@rotation,q@rotation
    means, overall = moments(g)
    e = ((g-means[animal,v])**2).sum(0)/max(1,len(g)-(counts>0).sum())
    # Different sides of the same individual identify variance not explained by
    # the shared animal effect or the estimated noise of their two sample means.
    side_sum = np.zeros_like(e)
    total_weight=0.
    for a in range(nv):
        for b in range(a):
            keep = (counts[:,a]>0)&(counts[:,b]>0)
            n1,n2=counts[keep,a],counts[keep,b]
            w=1/(1+1/n1+1/n2)
            d=means[keep,a]-means[keep,b]
            side_sum += (w[:,None]*(d**2 - (1/n1+1/n2)[:,None]*e)).sum(0)
            total_weight += w.sum()
    between_side = np.maximum(side_sum/(2*max(total_weight,1)),.01*e)
    if not separate_flanks:
        # Nested control keeps the same representation, conditional density and
        # effective counts, but treats within-animal side variation as noise.
        e = e + between_side
        between_side = np.zeros_like(e)
    # De-bias the variance of observed individual means for finite galleries.
    sampling_side = np.square(counts/size[:,None]).sum(1)
    total = np.average(overall**2,axis=0,weights=sample_w)
    a=np.maximum(total-between_side*np.average(sampling_side,weights=sample_w)
                 -e*np.average(1/size,weights=sample_w),.03*e)
    e=np.maximum(e,1e-5)
    b=np.maximum(between_side,1e-5)
    if latent_state:
        return q, a, b, e
    # Temper the effective number of correlated photographs of one flank.
    ne=np.sqrt(counts)
    side_precision=ne[:,:,None]/(b[None,None,:]*ne[:,:,None]+e)
    shared_var=1/(1/a+side_precision.sum(1))
    shared_mean=shared_var*(side_precision*means).sum(1)
    mats=[]
    for d in (min(48,q.shape[1]),q.shape[1]):
        gaussian=np.zeros((len(q),ng),np.float32)
        heavy=np.zeros_like(gaussian)
        for side in np.unique(seen):
            rows=seen==side
            n=ne[:,side,None]
            obs=e/(n*b+e)
            mu=obs*shared_mean+(1-obs)*means[:,side]
            conditional=e+obs*b+obs**2*shared_var
            null=(a+b+e)[:d]
            precision=1/conditional[:,:d]
            probe=q[rows,:d]
            loc=mu[:,:d]
            mahal=np.maximum(0,probe**2@precision.T-2*probe@(loc*precision).T
                             +(loc**2*precision).sum(1))
            reference=(probe**2/null).sum(1)[:,None]
            det=(np.log(null).sum()-np.log(conditional[:,:d]).sum(1))
            gaussian[rows]=.5*(reference-mahal+det)/np.sqrt(d)
            # A heavy-tailed predictive distribution reduces the contribution
            # from unusually noisy sightings to the classification evidence.
            df=12.
            heavy[rows]=.5*(det+(df+d)*(np.log1p(reference/df)-np.log1p(mahal/df)))/np.sqrt(d)
        mats.extend([gaussian,heavy])
    return names, mats, counts[:,seen].T, size


def evidence(names, matrices, counts, size, orders):
    idx=np.arange(len(orders))
    named=np.where(orders[:,0]==NEW,orders[:,1],orders[:,0])
    col=pd.Index(names).get_indexer(named)
    if np.any(col<0):
        raise ValueError('Ranked known animal outside gallery.')
    features=[]
    for m in matrices:
        selected=m[idx,col].copy()
        m[idx,col]=-np.inf
        rival=np.max(m,axis=1)
        rank=1+(m>selected[:,None]).sum(1)
        m[idx,col]=selected
        features.extend([selected,selected-rival,np.log1p(rank)])
    features.extend([np.log1p(counts[idx,col]),np.log1p(size[col])])
    return np.column_stack(features)


def get_heads(path):
    with np.load(path) as f:
        pn=pd.Series(f['pn'],index=f['qi'])
        pc=pd.Series(f['pc'],index=pd.MultiIndex.from_arrays([f['cand_qi'],f['cand']]))
        norm=pc.groupby(level=0,sort=False).sum().clip(lower=1.)
        return pn,pc,norm


def baseline_features(keys,orders,heads):
    pn,pc,denom=heads
    named=np.where(orders[:,0]==NEW,orders[:,1],orders[:,0])
    pnew=pn.reindex(keys).to_numpy()
    cand=pc.reindex(pd.MultiIndex.from_arrays([keys,named])).fillna(.0001).to_numpy()
    if not np.isfinite(pnew).all():
        raise ValueError('Missing query head')
    pknown=cand*(1-pnew)/denom.reindex(keys).to_numpy()
    gap=np.log((pknown+1e-6)/(pnew+1e-6))
    return np.column_stack([np.clip(gap,-9,9),logit(np.clip(pnew,.0001,.9999)),
                            logit(np.clip(cand,.0001,.9999)),orders[:,0]==NEW])


def features():
    ref=reference_archives()['tail']
    with np.load(ROOT/'submission_v7_catalog_consensus_oof.npz') as f:
        assert np.array_equal(ref['qi'],f['qi'])
        ref['predictions']=f['predictions']
    train,test,frame,x=load()
    views=viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    labels=frame.identity.to_numpy()
    official=pd.read_csv(V7)
    assert official.id.equals(test.id)
    all_orders=np.asarray(official.predictions.str.split().tolist())
    hval=get_heads(ROOT/'v7_hyena_head_oof.npz')
    hoff=get_heads(ROOT/'v7_hyena_head_official.npz')
    n=len(ref['sp'])
    base=np.zeros((n+len(test),4))
    extra=np.zeros((len(base),14))
    seed=np.r_[ref['split'],np.full(len(test),-1)]
    species=np.r_[ref['sp'], test.species.to_numpy()]
    query=np.r_[ref['qidx'],np.arange(len(test))+len(train)]
    keys=np.r_[ref['qi'],test.id.to_numpy()]
    orders=np.vstack([ref['predictions'],all_orders])
    for (sp,s), pos in pd.DataFrame(dict(sp=species,seed=seed)).groupby(['sp','seed']).indices.items():
        official_run=s<0
        if sp=='hyena' and s==90131:
            continue
        gallery, allowed=catalog_split(train,frame,sp,'test' if official_run else int(s))
        idx=query[pos]
        assert np.array_equal(np.sort(allowed),np.sort(idx)) and not len(np.intersect1d(gallery,idx))
        names,mats,count,size=pooled_model(x,gallery,idx,labels,views)
        extra[pos]=evidence(names,mats,count,size,orders[pos])
        base[pos]=baseline_features(keys[pos],orders[pos],hoff if official_run else hval)
        print(sp,s,len(pos),flush=True)
    np.savez_compressed(ROOT/'v8_latent_flank_features.npz',base=base,extra=extra)
    return ref,official


def run():
    fn=ROOT/'v8_latent_flank_features.npz'
    if not fn.exists():
        ref,official=features()
    else:
        ref=reference_archives()['tail']
        with np.load(ROOT/'submission_v7_catalog_consensus_oof.npz') as f:
            assert np.array_equal(ref['qi'],f['qi'])
            ref['predictions']=f['predictions']
        official=pd.read_csv(V7)
    with np.load(fn) as f:
        base=f['base']; extra=f['extra']
    test=pd.read_csv(DATA/'reid_student_data_main/test.csv')
    assert test.id.equals(official.id)
    n=len(ref['sp'])
    truth=np.r_[ref['truth'],np.full(len(test),'')]
    orders=np.vstack([ref['predictions'],official.predictions.str.split().tolist()])
    species=np.r_[ref['sp'],test.species]
    seeds=np.r_[ref['split'],np.full(len(test),-1)]
    animal=np.r_[ref['identity'],np.full(len(test),'')]
    qids=np.r_[ref['qid'],test.id]
    eligible=(orders[:,:2]==NEW).any(1)&~((species=='hyena')&(seeds==90131))
    known=np.where(orders[:,0]==NEW,orders[:,1],orders[:,0])
    target=(truth==known).astype(int)
    pair_valid=(truth==known)|(truth==NEW)
    animals=np.unique(ref['identity'])
    np.random.default_rng(62017).shuffle(animals)
    fold=pd.Series(np.arange(len(animals))%5,index=animals).reindex(animal).fillna(-1).to_numpy(int)
    frozen=(seeds>=0)&np.isin(seeds,list(DEV))
    probabilities=np.full((len(orders),2),np.nan)
    data=pd.DataFrame(dict(sp=species,s=seeds,f=fold))
    for (sp,s,f), allrows in data.groupby(['sp','s','f']).indices.items():
        rows=allrows[eligible[allrows]]
        if not len(rows):
            continue
        train=eligible&pair_valid&(species==sp)&frozen&(seeds!=s)&(fold!=f)
        weights=1/pd.Series(qids[train]).map(pd.Series(qids[train]).value_counts()).to_numpy()
        weights/=weights.mean()
        for k,design in enumerate((base,np.c_[base,extra])):
            scale=StandardScaler().fit(design[train],sample_weight=weights)
            model=LogisticRegression(C=.14,max_iter=200).fit(
                scale.transform(design[train]).clip(-7,7),target[train],sample_weight=weights)
            probabilities[rows,k]=model.predict_proba(scale.transform(design[rows]).clip(-7,7))[:,1]
    if not np.isfinite(probabilities[eligible]).all():
        raise ValueError('Missing eligible predictions')
    proposed_known=orders[:,0]==NEW
    challenger=np.where(proposed_known[:,None], probabilities,1-probabilities)
    reports={}
    for name,switch in {
        'control':challenger[:,0]>=.67,
        'flank':challenger[:,1]>=.67,
        'incremental':(challenger[:,1]>=.67)&(challenger[:,1]-challenger[:,0]>=.10)
        }.items():
        switch &= eligible
        out=orders.copy()
        out[switch,:2]=out[switch,1::-1]
        rep=evaluate(ref,out[:n],draws=4000)
        top1_counts(rep,ref,out[:n])
        rep['official_first_changes']=int(switch[n:].sum())
        np.savez_compressed(ROOT/f'v8_latent_flank_{name}_oof.npz',qi=ref['qi'],predictions=out[:n])
        np.savez_compressed(ROOT/f'v8_latent_flank_{name}_test.npz',id=official.id.to_numpy(str),predictions=out[n:])
        s=rep['pooled_test_weighted']
        if name=='incremental' and s['delta']>0 and all(h['delta']>=0 for h in rep['historical_checks'].values()) and switch[n:].any():
            sub=official.copy()
            sub['predictions']=[' '.join(row) for row in out[n:]]
            path=ROOT/'v8_latent_flank_test.csv'
            sub.to_csv(path,index=False)
            official_differences(path)
        reports[name]=rep
        print(name,s['delta'],s['top1_wins'],s['top1_losses'],rep['official_first_changes'],
              {k:h['delta'] for k,h in rep['historical_checks'].items()},flush=True)
    (ROOT/'v8_latent_flank_results.json').write_text(json.dumps(reports,indent=2)+'\n')


if __name__=='__main__':
    run()
