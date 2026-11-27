"""Reject named matches explained by identical point tracks across different catalog animals."""
import json

import cv2
import numpy as np
import pandas as pd

from background_sift import photos
from sift_query_links import catalog_split
from v4_paired_evaluation import evaluate
from v5_model_evaluation import reference_archives, top1_counts, official_differences
from v7_hyena_ensemble import read_heads
from v8_sift_cycles import aligned, cached_inliers, make_tracker
from wildlife import ROOT, load


def priors(scope):
    q,v = read_heads(ROOT/f'v7_hyena_head_{scope}.npz')
    total = v.groupby('cand_qi').pc.sum().clip(lower=1.)
    joint = v.pc * ((1.-q.pn)/total).reindex(v.cand_qi).to_numpy()
    candidates = pd.Series(joint.to_numpy(),index=pd.MultiIndex.from_frame(v[['cand_qi','cand']]))
    return q.pn,candidates


def episode(keys,gallery,query,order,labels,evidence,raw,track,head):
    named=order[:,0]
    pn, pc=head
    pq=pn.reindex(keys).to_numpy()
    pk=pc.reindex(pd.MultiIndex.from_arrays([keys,named])).to_numpy()
    assert np.isfinite(pq).all()
    eligible=np.flatnonzero((order[:,1]=='new_individual') & (pq>=.55*pk))
    after=order.copy()
    qedge=evidence[query][:,gallery].toarray()
    ranks=[]
    for r in eligible:
        q=query[r]
        first=np.flatnonzero((labels==named[r])&(qedge[r]>=8))
        first=first[np.argsort(-qedge[r,first].astype(float),kind='stable')[:2]]
        maximum, fraction, positive=0,0.,0
        for u in first:
            a=gallery[u]
            ae=evidence.getrow(a)[:,gallery].toarray().ravel()
            qb=qedge[r]
            # Competitors must have an initial verified link to query or gallery.
            # Include candidates beyond the current V7 ranking.
            bpos=np.flatnonzero((labels!=named[r])&((ae>=8)|(qb>=8)))
            if not len(bpos):
                continue
            merit=np.log1p(ae[bpos].astype(float))+np.log1p(qb[bpos].astype(float))+.6*raw[q,gallery[bpos]]
            bpos=bpos[np.argsort(-merit,kind='stable')[:5]]
            shared=set()
            for b in gallery[bpos]:
                ids,area=track(int(q),int(a),int(b),{})
                if area>=.08:
                    unique=set(ids)
                    shared.update(unique)
                    maximum=max(maximum,len(unique))
            fraction=max(fraction,len(shared)/max(float(qb[u]),1.))
            if maximum>=9:
                same=np.flatnonzero((labels==named[r])&(raw[a,gallery]<.85))
                score=np.log1p(ae[same].astype(float))+np.log1p(qb[same].astype(float))+.6*raw[q,gallery[same]]
                for b in gallery[same[np.argsort(-score,kind='stable')[:3]]]:
                    ids,area=track(int(q),int(a),int(b),{})
                    if area>=.08:
                        positive=max(positive,len(set(ids)-shared))
        if maximum:
            ranks.append((keys[r],maximum,fraction,positive))
        if maximum>=9 and fraction>=.45 and positive<5:
            after[r,:2]=order[r,1::-1]
    return after,ranks


def main():
    cv2.setNumThreads(1)
    train,test,frame,_=load()
    evidence=cached_inliers(len(frame))
    track=make_tracker(photos(frame,len(train)))
    raw=np.load(ROOT/'cosine.npy',mmap_mode='r')
    ref=reference_archives()['tail']
    base=aligned(ROOT/'submission_v7_catalog_consensus_oof.npz',ref['qi'])
    ref=dict(ref,predictions=base)
    out=base.copy()
    sub=pd.read_csv(ROOT/'submission_v7_catalog_consensus.csv')
    assert sub.id.equals(test.id)
    official=np.array(sub.predictions.str.split().tolist()); revised=official.copy()
    heads={k:priors(k) for k in ('oof','official')}
    counts={}; trials=[]
    for species in ('hyena','leopard'):
        for seed in ['test',*np.unique(ref['split'][ref['sp']==species]).tolist()]:
            if species=='hyena' and seed==90131:
                continue
            g,q=catalog_split(train,frame,species,seed)
            if seed=='test':
                loc=q-len(train); keys=sub.id.to_numpy()[loc]; order=official[loc]
            else:
                loc=np.flatnonzero((ref['sp']==species)&(ref['split']==seed))
                assert np.array_equal(np.sort(q),np.sort(ref['qidx'][loc]))
                q=ref['qidx'][loc]; keys=ref['qi'][loc]; order=base[loc]
            result, rows=episode(keys,g,q,order,frame.identity.to_numpy()[g],evidence,raw,
                                 track,heads['official' if seed=='test' else 'oof'])
            counts[f'{species}_{seed}'] = dict(scenery_tracks=len(rows), swaps=int((result[:,0]!=order[:,0]).sum()))
            print(species,seed,counts[f'{species}_{seed}'],flush=True)
            for data in rows:
                trials.append([species,seed,*data])
            (revised if seed=='test' else out)[loc]=result
    report=evaluate(ref,out); top1_counts(report,ref,out)
    report.update(episodes=counts,official_changes=int((revised[:,0]!=official[:,0]).sum()))
    np.savez_compressed(ROOT/'v8_sift_scenery_oof.npz',qi=ref['qi'],predictions=out)
    if report['official_changes']:
        sub.predictions=[' '.join(row) for row in revised]
        target=ROOT/'v8_sift_scenery_test.csv'
        sub.to_csv(target,index=False); official_differences(target)
    pd.DataFrame(trials,columns=['species','split','qi','max_track','fraction','clean_track']).to_csv(
        ROOT/'v8_sift_scenery_evidence.csv',index=False)
    (ROOT/'v8_sift_scenery_results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['pooled_test_weighted'],report['official_changes'])


if __name__=='__main__':
    main()
