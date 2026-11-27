"""Calibrated reciprocal links between *opposite* flanks from a shared-animal Bayes factor."""
import json

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from identity_likelihood import viewpoint_groups
from sift_query_links import catalog_split
from v4_paired_evaluation import evaluate
from v5_model_evaluation import reference_archives, official_differences, top1_counts
from v7_mutual_consensus import common_winner
from v8_latent_flank import pooled_model, V7
from wildlife import ROOT, load, normalize

CUT=.975


def edges(embedding,raw,side,a,b,e):
    l=np.flatnonzero(side=='left')
    r=np.flatnonzero(side=='right')
    masks=np.zeros((len(l),len(r)),bool)
    feats=[]
    if len(l)<4 or len(r)<4:
        return np.empty((0,2),int),np.empty((0,12))
    for dim in (48,embedding.shape[1]):
        total=(a+b+e)[:dim]
        corr=(a[:dim]/total).clip(0,.96)
        z=(embedding[:,:dim]/np.sqrt(total)).clip(-5,5)
        half=.5*(z**2)@(corr**2/(1-corr**2))
        score=(z[l]*(corr/(1-corr**2)))@z[r].T-half[l,None]-half[None,r]
        score/=np.sqrt(dim)
        feats.append(score)
    feats.append(raw[l]@raw[r].T)
    extra=[]
    for val in feats:
        left=np.argsort(-val,axis=1,kind='stable')[:,:3]
        right=np.argsort(-val,axis=0,kind='stable')[:3,:]
        mut_l=np.zeros_like(masks); np.put_along_axis(mut_l,left,True,axis=1)
        mut_r=np.zeros_like(masks); np.put_along_axis(mut_r,right,True,axis=0)
        masks |= mut_l & mut_r
        l2=val[np.arange(len(l)),left[:,1]]
        r2=val[right[1,:],np.arange(len(r))]
        extra.extend([val-l2[:,None],val-r2[None,:],(mut_l&mut_r).astype(float)])
    u,v=np.where(masks)
    return np.column_stack([l[u],r[v]]), np.column_stack([f[u,v] for f in [*feats,*extra]])


def head(path):
    with np.load(path) as z:
        return pd.Series(z['pn'],index=z['qi']), pd.DataFrame(dict(qi=z['cand_qi'],cand=z['cand'],known=z['pc']))


def graph(x,g,q,labels,views):
    animals=np.unique(labels[g])
    n=len(animals)
    rng=np.random.default_rng(68112)
    rng.shuffle(animals)
    pieces=[]
    for f in range(2):
        train=g[np.isin(labels[g],animals[f::2])]
        hold=g[~np.isin(labels[g],animals[f::2])]
        ids=np.r_[hold,q]
        expanded,a,b,e=pooled_model(x,train,ids,labels,views,latent_state=True)
        raw=normalize(x[ids])
        pair,feat=edges(expanded[:len(hold)],raw[:len(hold)],views[hold],a,b,e)
        qp,qf=edges(expanded[len(hold):],raw[len(hold):],views[q],a,b,e)
        target=labels[hold][pair[:,0]]==labels[hold][pair[:,1]]
        pieces.append((feat,target,qp,qf))
    accepted=[]
    stats=[]
    for train,hold in ((pieces[0],pieces[1]),(pieces[1],pieces[0])):
        xt,y,_,_=train
        xh,yh,points,probes=hold
        scale=StandardScaler().fit(xt)
        lr=LogisticRegression(C=.15,max_iter=180).fit(scale.transform(xt).clip(-9,9),y)
        val=lr.predict_proba(scale.transform(xh).clip(-9,9))[:,1]>=CUT
        prob=lr.predict_proba(scale.transform(probes).clip(-9,9))[:,1]
        enable=val.sum()>=5 and yh[val].mean()>=.96
        take=(prob>=CUT)&enable
        accepted.append(set(map(tuple,points[take])))
        stats.append(dict(gallery_checked=int(val.sum()),gallery_correct=int(yh[val].sum()),
                          eligible=bool(enable),query_edges=len(accepted[-1])))
    use=sorted(accepted[0]&accepted[1])
    a,b=np.array(use).T if len(use) else (np.zeros(0,int),np.zeros(0,int))
    _, comp=connected_components(csr_matrix((np.ones(len(a)),(a,b)),shape=(len(q),len(q))),directed=False)
    return comp,a,b,stats


def run():
    ref=reference_archives()['tail']
    with np.load(ROOT/'submission_v7_catalog_consensus_oof.npz') as f:
        assert np.array_equal(ref['qi'],f['qi'])
        ref['predictions']=f['predictions']
    train,test,frame,x=load()
    labels=frame.identity.to_numpy(); views=viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    sub=pd.read_csv(V7); assert sub.id.equals(test.id)
    n=len(ref['qi'])
    keys=np.r_[ref['qi'],test.id]
    sp=np.r_[ref['sp'],test.species]
    s=np.r_[ref['split'],np.full(len(test),-1)]
    photo=np.r_[ref['qidx'],np.arange(len(test))+len(train)]
    old=np.vstack([ref['predictions'],sub.predictions.str.split().tolist()])
    out=old.copy()
    heads=[head(ROOT/f'v7_hyena_head_{mode}.npz') for mode in ('oof','official')]
    stats={}
    for (species,seed),rows in pd.DataFrame(dict(sp=sp,seed=s)).groupby(['sp','seed']).indices.items():
        if species=='hyena' and seed==90131:
            continue
        g,expected=catalog_split(train,frame,species,'test' if seed==-1 else int(seed))
        q=photo[rows]; assert np.array_equal(np.sort(expected),np.sort(q))
        comp,a,b,diagnostics=graph(x,g,q,labels,views)
        after,votes=common_winner(keys[rows],comp,old[rows],*heads[int(seed==-1)])
        out[rows]=after
        stat=dict(calibration=diagnostics,accepted=len(a),top_disagreements=int((old[rows[a],0]!=old[rows[b],0]).sum()),voting=votes)
        if seed!=-1:
            stat['actual_edge_hits']=int((labels[q[a]]==labels[q[b]]).sum())
        stats[f'{species}_{seed}']=stat
        print(species,seed,len(a),stat['top_disagreements'],votes['changed'],flush=True)
    rep=evaluate(ref,out[:n]);top1_counts(rep,ref,out[:n])
    rep['edges']=stats
    rep['official_first_changes']=int((old[n:,0]!=out[n:,0]).sum())
    np.savez_compressed(ROOT/'v8_latent_links_oof.npz',qi=ref['qi'],predictions=out[:n])
    if rep['official_first_changes']:
        np.savez_compressed(ROOT/'v8_latent_links_official.npz',id=test.id.to_numpy(str),predictions=out[n:])
    if rep['pooled_test_weighted']['delta']>0 and all(v['delta']>=0 for v in rep['historical_checks'].values()) and rep['official_first_changes']:
        sub['predictions']=[' '.join(t) for t in out[n:]]
        path=ROOT/'v8_latent_links_candidate.csv'
        sub.to_csv(path,index=False)
        official_differences(path)
    (ROOT/'v8_latent_links_results.json').write_text(json.dumps(rep,indent=2)+'\n')
    print(rep['pooled_test_weighted'],flush=True)


if __name__=='__main__':
    run()
