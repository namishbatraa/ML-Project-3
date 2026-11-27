"""Compare local descriptors against the nearest competing catalog identity."""
import json
from functools import lru_cache
from hashlib import sha256

import numpy as np
import pandas as pd

from sift_inverted import read_descriptors
from sift_query_links import catalog_split
from sift_vlad import root_sift
from v8_evaluation import SUBMITTED, check_official, paired, v7_reference
from wildlife import ROOT, load, normalize

NEW = 'new_individual'


def retrieve(train, frame, x, baseline, ref):
    labels = frame.identity.to_numpy()
    species = frame.species.to_numpy()
    ids = frame.id.to_numpy()
    z = normalize(x)
    records = []

    @lru_cache(maxsize=len(frame))
    def descriptors(row):
        return root_sift(read_descriptors(ids[row], row < len(train))).astype(np.float32)

    episode = pd.DataFrame(dict(sp=ref['sp'], seed=ref['split']))
    cases = [(sp, int(seed), rows, ref['qidx'][rows], ref['predictions'][rows])
             for (sp, seed), rows in episode.groupby(['sp','seed']).indices.items()]
    for sp in np.unique(species):
        query = np.flatnonzero(species[len(train):] == sp)
        cases.append((sp, 'test', query, query+len(train), baseline[query]))
    for sp, seed, rows, query, before in cases:
        if sp == 'hyena' and seed == 90131:
            continue
        gallery, expected = catalog_split(train, frame, sp, seed)
        assert np.array_equal(np.sort(expected), np.sort(query))
        names, cat = np.unique(labels[gallery], return_inverse=True)
        members = [np.flatnonzero(cat == i) for i in range(len(names))]
        sims = z[query] @ z[gallery].T
        pool = np.column_stack([sims[:, part].max(axis=1) for part in members])
        nearest = np.argsort(-pool, axis=1, kind='stable')[:, :8]
        lookup = dict(zip(names, range(len(names))))
        for i, row in enumerate(rows):
            q = descriptors(query[i])
            if len(q) < 12:
                continue
            q = q[:180]
            order = before[i]
            catalog = list(dict.fromkeys([*(lookup[k] for k in order if k != NEW), *nearest[i]]))
            dist = []
            for a in catalog:
                part = members[a]
                examples = gallery[part[np.argsort(-sims[i, part], kind='stable')[:2]]]
                bank = [descriptors(j) for j in examples if len(descriptors(j))]
                if bank:
                    bank = np.concatenate(bank)
                    best = (q @ bank.T).max(axis=1)
                    dist.append(np.sqrt(np.maximum(0.,2.-2.*best)))
                else:
                    dist.append(np.full(len(q),np.inf))
            distances = np.asarray(dist).T
            top = distances.argmin(axis=1)
            first, second = np.partition(distances, 1, axis=1)[:,:2].T
            valid = np.isfinite(second) & (first < .80) & (first < .88*second)
            advantage = second[valid]-first[valid]
            strength = np.bincount(top[valid],weights=advantage,minlength=len(catalog))
            count = np.bincount(top[valid],minlength=len(catalog))
            winning = int(strength.argmax())
            name = names[catalog[winning]]
            if name == order[0]:
                continue
            slot = list(order).index(name) if name in order else 5
            distractor = np.partition(strength,-2)[-2]
            records.append((sp,str(seed),row,name,slot,int(count[winning]),
                            strength[winning],distractor))
        print(sp,seed,len(rows),flush=True)
    return pd.DataFrame(records,columns=['species','seed','row','candidate','slot','support','score','rival'])


def apply(ranks, proposals, policy):
    result = ranks.copy()
    margin = proposals.score - proposals.rival
    ratio = proposals.score / proposals.rival.clip(lower=.05)
    if policy == 'first':
        keep = (proposals.slot == 1) & (proposals.support >= 12) & (margin >= 1.0) & (ratio >= 2)
    elif policy == 'tail':
        keep = (proposals.slot >= 2) & (proposals.support >= 8) & (margin >= .55) & (ratio >= 1.7)
    else:
        keep = (proposals.slot >= 2) & (proposals.support >= 5) & (margin >= .30) & (ratio >= 1.4)
    for r in proposals[keep].itertuples():
        order = result[r.row]
        if policy == 'first':
            if order[0] == NEW:
                order[:2] = order[1::-1]
            continue
        if r.slot == 5:
            if order[-1] != NEW:
                order[-1] = r.candidate
        else:
            # Advance by one named slot and reserve the novelty position.
            before = [j for j in range(1,r.slot) if order[j] != NEW]
            if before:
                k = before[-1]
                order[k],order[r.slot] = order[r.slot],order[k]
    return result


def main():
    train,test,frame,x = load()
    sub = pd.read_csv(SUBMITTED,dtype=str)
    assert sub.id.equals(test.id)
    baseline = np.array(sub.predictions.str.split().tolist())
    ref = v7_reference()
    cache = ROOT/'v9_lnbnn_evidence.csv'
    if cache.exists():
        records = pd.read_csv(cache)
    else:
        records = retrieve(train,frame,x,baseline,ref)
        records.to_csv(cache,index=False)
    results = {}
    for policy in ('first','tail','tail_wide'):
        orders = apply(ref['predictions'],records[records.seed!='test'],policy)
        official = apply(baseline,records[records.seed=='test'],policy)
        report = paired(ref,orders)
        report['official_changes'] = int((official!=baseline).any(axis=1).sum())
        report['official_top1'] = int((official[:,0]!=baseline[:,0]).sum())
        results[policy] = report
        print(policy,report['pooled_test_weighted']['delta'],report['official_changes'],
              {k:v['delta'] for k,v in report['historical_checks'].items()},flush=True)
    eligible = [k for k,v in results.items() if v['official_changes']]
    if not eligible:
        raise ValueError('No LNBNN policy changed an official ranking.')
    choice = max(eligible,key=lambda k: results[k]['pooled_test_weighted']['delta'])
    official = apply(baseline,records[records.seed=='test'],choice)
    sub['predictions'] = [' '.join(r) for r in official]
    destination = ROOT/'submission_v9_lnbnn.csv'
    sub.to_csv(destination,index=False)
    results.update(choice=choice,official=check_official(destination),
                   sha256=sha256(destination.read_bytes()).hexdigest())
    (ROOT/'v9_lnbnn_results.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    main()
