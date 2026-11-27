"""Use keypoint cycles through two gallery photos to distinguish a named animal from its rivals."""
import argparse
import json
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix

from background_sift import CACHE as MASK_CACHE, photos
from sift_query_links import catalog_split
from v4_paired_evaluation import evaluate
from v5_model_evaluation import reference_archives, top1_counts, official_differences
from wildlife import ROOT, load


def aligned(archive, keys):
    with np.load(archive) as data:
        order = pd.Index(data['qi']).get_indexer(keys)
        assert (order >= 0).all()
        return data['predictions'][order]


def cached_inliers(size):
    a, b, val = [], [], []
    for path in sorted((ROOT/'sift_cache').glob('*.npz')) + list(ROOT.glob('query_sift_*.npz')):
        with np.load(path) as z:
            pair = z['pairs']
            counts = z['values'][:, 4:6].max(axis=1).clip(0, 255).astype(np.uint8)
        a.extend(pair[:, 0]); b.extend(pair[:, 1]); val.extend(counts)
    table = pd.DataFrame(dict(a=np.minimum(a,b), b=np.maximum(a,b), val=val))
    table = table.sort_values('val').drop_duplicates(['a','b'], keep='last')
    adj = coo_matrix((table.val,(table.a,table.b)),shape=(size,size)).tocsr()
    return adj.maximum(adj.T)


def shortlist(q, rank, gallery, classes, row, raw, evidence, groups):
    named = [x for x in rank[:4] if x != 'new_individual']
    subsets = {}
    for animal in named:
        members = groups[animal]
        if len(members)<2:
            continue
        all_scores = row[members]
        if all_scores.max() < 6:
            continue
        photos_here = gallery[members]
        # Seed with an independently plausible pair, complete it with another
        # gallery photo of this animal even when that photo wasn't globally retrieved.
        order = np.lexsort((-raw[q,photos_here], -all_scores.astype(float)))[:2]
        candidates = set()
        for u in order:
            if all_scores[u] < 6:
                continue
            first = photos_here[u]
            diversity = (raw[first,photos_here] < .85)
            pos = np.flatnonzero(diversity)
            if not len(pos):
                continue
            other = photos_here[pos]
            edge = evidence.getrow(first)[:,other].toarray().ravel()
            similarity = raw[first,other] + raw[q,other]
            merit = np.log1p(edge.astype(float)) + .8*np.log1p(all_scores[pos].astype(float)) + 1.5*similarity
            for second in other[np.argsort(-merit,kind='stable')[:2]]:
                candidates.add(tuple(sorted((int(first),int(second)))))
        if candidates:
            subsets[animal] = sorted(candidates)
    return subsets


def make_tracker(get):
    @lru_cache(maxsize=45000)
    def matches(i,j):
        a, _ = get(i); b, _ = get(j)
        out = np.full(len(a), -1, np.int16)
        if min(len(a),len(b)) < 6:
            return out
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        forward = matcher.knnMatch(a,b,k=2)
        good = [(m.distance,m.queryIdx,m.trainIdx) for m,n in forward if m.distance < .94*n.distance]
        used = set()
        for _, left, right in sorted(good):
            if right not in used:
                out[left] = right
                used.add(right)
        return out

    def cycle(q,a,b,marks):
        qa, qb, ab = matches(q,a), matches(q,b), matches(a,b)
        k = np.flatnonzero((qa >= 0) & (qb >= 0))
        k = k[ab[qa[k]] == qb[k]]
        if len(k) < 5:
            return np.empty(0,int),0.
        keep = np.ones(len(k),bool)
        for i, ix in ((q,k),(a,qa[k]),(b,qb[k])):
            mask = marks.get(i)
            if mask is not None:
                keep &= ~mask[ix]
        k = k[keep]
        if len(k)<5:
            return np.empty(0,int),0.
        all_points = [get(i)[1] for i in (q,a,b)]
        ix = [k,qa[k],qb[k]]
        points = [xy[t] for xy,t in zip(all_points,ix)]
        # SIFT may retain multiple orientations of the exact same location.
        distinct = np.ones(len(k),bool)
        for p in points:
            _, idx = np.unique(np.round(p,0),axis=0,return_index=True)
            unique = np.zeros(len(k), bool)
            unique[idx] = True
            distinct &= unique
        k = k[distinct]
        points = [p[distinct] for p in points]
        if len(k)<5:
            return np.empty(0,int),0.
        keep = np.ones(len(k),bool)
        for target, cloud in zip(points[1:],all_points[1:]):
            eps = np.clip(.018*np.linalg.norm(np.ptp(cloud,axis=0)),3.,9.)
            _, mask = cv2.estimateAffine2D(points[0],target,method=cv2.RANSAC,
                                            ransacReprojThreshold=eps,maxIters=200,confidence=.99)
            if mask is None:
                return np.empty(0,int),0.
            keep &= mask.ravel().astype(bool)
        if keep.sum()<5:
            return np.empty(0,int),0.
        normareas = [np.prod(np.ptp(p[keep],axis=0)/np.maximum(np.ptp(cloud,axis=0),1))
                     for p,cloud in zip(points,all_points)]
        return k[keep], np.sqrt(max(0.,min(normareas)))
    return cycle


def episode(seed, species, gallery, query, before, frame, raw, evidence, tracker):
    labels = frame.identity.to_numpy()[gallery]
    groups = {g:np.flatnonzero(labels==g) for g in np.unique(labels)}
    edges = evidence[query][:,gallery].toarray()
    path = MASK_CACHE/f'{species}_{seed}_marks.npz'
    marks={}
    if path.exists():
        with np.load(path) as z:
            flags=z['points']
            for i,l,r in zip(z['chosen'],z['offsets'][:-1],z['offsets'][1:]):
                marks[int(i)] = flags[l:r]
    rows, triplets = [], 0
    for r, q in enumerate(query):
        subset = shortlist(q,before[r],gallery,labels,edges[r],raw,evidence,groups)
        # Only test the costly track intervention when a challenger has two gallery photos.
        if not any(name != before[r,0] for name in subset):
            continue
        cycles={}
        for animal, pairs in subset.items():
            tracks=[]
            for a,b in pairs:
                ids,coverage=tracker(int(q),a,b,marks)
                triplets+=1
                if len(ids) and coverage>=.08:
                    tracks.append(set(ids))
            cycles[animal]=tracks
        for animal,tracks in cycles.items():
            rivals=set().union(*(t for other, all_tracks in cycles.items() if other!=animal for t in all_tracks))
            best=max((len(t-rivals) for t in tracks),default=0)
            total=len(set().union(*tracks)-rivals)
            rows.append((r,animal,best,total))
    tab=pd.DataFrame(rows,columns=['row','animal','strongest','union'])
    after = before.copy()
    for r, block in tab.groupby('row'):
        sorted_block=block.sort_values(['strongest','union'],ascending=False,kind='stable')
        chosen=sorted_block.iloc[0]
        if chosen.animal==before[r,0]:
            continue
        opp=int(sorted_block.strongest.iloc[1]) if len(sorted_block)>1 else 0
        # Distinct three-photo tracks must beat the next rival by a large margin.
        if chosen.strongest >= max(8,2*opp+3):
            slot=int(np.flatnonzero(before[r] == chosen.animal)[0])
            after[r,0],after[r,slot]=before[r,slot],before[r,0]
    return after,tab,triplets


def run():
    cv2.setNumThreads(1)
    train,test,frame,_=load()
    raw=np.load(ROOT/'cosine.npy',mmap_mode='r')
    evidence=cached_inliers(len(frame))
    tracker=make_tracker(photos(frame,len(train)))
    ref=reference_archives()['tail']
    base=aligned(ROOT/'submission_v7_catalog_consensus_oof.npz',ref['qi'])
    ref=dict(ref,predictions=base)
    out=base.copy()
    sub=pd.read_csv(ROOT/'submission_v7_catalog_consensus.csv')
    assert sub.id.equals(test.id)
    official=np.array(sub.predictions.str.split().tolist())
    revised=official.copy()
    stats={}; feature_rows=[]
    for species in ('hyena','leopard'):
        seeds=np.unique(ref['split'][ref['sp']==species]).tolist()
        for seed in ['test',*seeds]:
            if species=='hyena' and seed==90131:
                continue
            g,q=catalog_split(train,frame,species,seed)
            if seed=='test':
                loc=q-len(train); init=official[loc]
            else:
                loc=np.flatnonzero((ref['sp']==species)&(ref['split']==seed))
                assert np.array_equal(np.sort(q),np.sort(ref['qidx'][loc]))
                q=ref['qidx'][loc]; init=base[loc]
            after,tab,n=episode(seed,species,g,q,init,frame,raw,evidence,tracker)
            change=after[:,0]!=init[:,0]
            stats[f'{species}_{seed}']=dict(triangles=n,measured_rows=tab.row.nunique(),first_edits=int(change.sum()))
            print(species,seed,stats[f'{species}_{seed}'],flush=True)
            if seed=='test':
                revised[loc]=after
            else:
                out[loc]=after
            if len(tab):
                tab=tab.assign(key=frame.id.to_numpy()[q[tab.row.to_numpy(int)]] if seed=='test' else ref['qi'][loc[tab.row.to_numpy(int)]],
                               species=species,seed=seed)
                feature_rows.append(tab)
    report=evaluate(ref,out)
    top1_counts(report,ref,out)
    np.savez_compressed(ROOT/'v8_sift_cycles_oof.npz',qi=ref['qi'],predictions=out)
    pd.concat(feature_rows).to_csv(ROOT/'v8_sift_cycle_evidence.csv.gz',index=False)
    file=ROOT/'v8_sift_cycles_test.csv'
    sub.predictions=[' '.join(t) for t in revised]; sub.to_csv(file,index=False)
    report.update(episodes=stats,official_vs_v7=dict(changed_rows=int((revised!=official).any(1).sum()),
                                                     top1=int((revised[:,0]!=official[:,0]).sum())))
    official_differences(file)
    (ROOT/'v8_sift_cycles_results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['pooled_test_weighted'],report['official_vs_v7'])


if __name__=='__main__':
    run()
