"""Verify a proposed named runner-up under gallery-encounter and feature perturbations."""
import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from gallery_metric_modes import gallery_space
from sift_query_links import catalog_split
from v4_paired_evaluation import evaluate
from v5_model_evaluation import official_differences, reference_archives, top1_counts
from v7_release import aligned
from wildlife import ROOT, load, normalize

NOVEL = 'new_individual'
V7 = 'submission_v7_catalog_consensus'
STRESS = {73991, 69761, 8881}
INPUTS = ['sim', 's_wccn', 's_cop', 'vp_same', 'ngal', 'inl_max',
          'inl_second', 'qq_max', 'sh_pnew', 'sh_p']


def encounter_partition(raw, classes, rng):
    halves = np.empty(len(classes), int)
    counts = np.empty(classes.max() + 1, int)
    for identity in range(len(counts)):
        selected = np.flatnonzero(classes == identity)
        # Collapse near-identical gallery images so one burst cannot fill both halves.
        k, groups = connected_components(csr_matrix(raw[selected] @ raw[selected].T > .90), directed=False)
        assignment = np.empty(k, int)
        assignment[rng.permutation(k)] = (np.arange(k) + rng.integers(2)) % 2
        halves[selected] = assignment[groups]
        counts[identity] = k
    return halves, counts


def perturbation_features(features, gallery, query, named, labels):
    names, classes = np.unique(labels, return_inverse=True)
    targets = pd.Index(names).get_indexer(named)
    assert (targets >= 0).all()
    gallery_metric, probes = gallery_space(features, gallery, query, classes)
    raw = normalize(features[gallery])
    rng = np.random.default_rng(83219)
    halves, counts = encounter_partition(raw, classes, rng)
    # Each draw changes the metric dimensions. Its two gallery halves share no
    # near-duplicate encounter. All 448 axes have equal inclusion probability.
    statistics, availability = [], []
    for j in range(12):
        axes = rng.choice(probes.shape[1], size=128, replace=False)
        q, g = normalize(probes[:, axes]), normalize(gallery_metric[:, axes])
        similarity = q @ g.T
        channels = []
        for half in range(2):
            pool = np.flatnonzero(halves == half)
            ordered = pool[np.argsort(classes[pool], kind='stable')]
            unique, starts = np.unique(classes[ordered], return_index=True)
            scores = np.full((len(q),len(names)),-1.,dtype=np.float32)
            scores[:, unique] = np.maximum.reduceat(similarity[:, ordered], starts, axis=1)
            peak = scores[np.arange(len(q)),targets].copy()
            present = peak > -.999
            if j == 0:
                availability.append(present)
            scores[np.arange(len(q)),targets] = -1.
            high = np.partition(scores,[-8,-2,-1],axis=1)
            # Local scaling conditions on gallery density around THIS query.
            margin = np.clip((peak-high[:,-1]) / np.maximum(.025,high[:,-2]-high[:,-8]),-8,8)
            rank = 1+(scores >= peak[:,None]).sum(1)
            channels.append(np.column_stack([np.where(present,margin,np.nan),
                                              np.where(present,1/rank,np.nan),
                                              np.where(present,peak,np.nan)]))
        both=np.stack(channels,axis=1)
        worst=np.where(np.isnan(both),np.inf,both).min(1)
        best=np.where(np.isnan(both),-np.inf,both).max(1)
        statistics.append(np.column_stack([worst,best,np.nanmean(both,axis=1)]))
    measurements=np.stack(statistics,axis=1)
    return np.column_stack([np.mean(measurements,1),np.std(measurements,1),
                            np.quantile(measurements,.2,axis=1),np.quantile(measurements,.8,axis=1),
                            (measurements[:,:,0]>0).mean(1),(measurements[:,:,3]>0).mean(1),
                            np.log1p(counts[targets]),np.stack(availability).sum(0)])


def baseline_features(cache, official, keys, named):
    with np.load(ROOT/('v7_hyena_head_%s.npz'%('official' if official else 'oof'))) as h:
        k = pd.Index(h['qi']).get_indexer(keys)
        assert (k>=0).all()
        pn=h['pn'][k]
        pairs=pd.MultiIndex.from_arrays([h['cand_qi'],h['cand']])
        lookup=pd.MultiIndex.from_arrays([keys,named])
        pc=pd.Series(h['pc'],index=pairs).reindex(lookup)
        den=pd.Series(h['pc']).groupby(h['cand_qi']).sum().reindex(keys).to_numpy().clip(1)
        pk=np.asarray(pc.fillna(.0001))*(1-pn)/den
    f=pd.read_pickle(cache/('dec_test.pkl' if official else 'dec_val.pkl')).set_index(['qi','cand'])
    raw=f.reindex(lookup)[INPUTS].to_numpy(copy=True)
    raw[:,4:7]=np.log1p(np.maximum(raw[:,4:7],0))
    raw[:,8:10]=logit(raw[:,8:10].clip(.001,.999))
    return np.nan_to_num(np.column_stack([np.log((pk+.0001)/(pn+.0001)),
                                          logit(np.clip(pn,.001,.999)),raw]),nan=-5.,posinf=10.,neginf=-10.)


def collect(cache):
    ref=reference_archives()['tail']
    ref['predictions']=aligned(ROOT/(V7+'_oof.npz'),ref['qi'],'qi')
    train,test,frame,features=load()
    sub=pd.read_csv(ROOT/(V7+'.csv'))
    assert sub.id.equals(test.id)
    official=np.asarray(sub.predictions.str.split().tolist())
    records=[]; raw_blocks=[]; extra_blocks=[]
    for scope, orders in [('oof',ref['predictions']),('official',official)]:
        live=scope=='official'
        species=test.species.to_numpy() if live else ref['sp']
        seeds=np.full(len(orders),-1) if live else ref['split']
        sources=pd.DataFrame(dict(species=species,seed=seeds))
        batch=[]
        for (sp,seed),rows in sources.groupby(['species','seed']).indices.items():
            if sp=='hyena' and seed==90131:
                continue
            rows=rows[np.any(orders[rows,:2]==NOVEL,axis=1)]
            gallery,listed=catalog_split(train,frame,sp,'test' if live else int(seed))
            query=rows+len(train) if live else ref['qidx'][rows]
            assert np.isin(query,listed).all() and not np.isin(query,gallery).any()
            newfirst=(orders[rows,0]==NOVEL)
            named=orders[rows,newfirst.astype(int)]
            keys=test.id.to_numpy()[rows] if live else ref['qi'][rows]
            block=pd.DataFrame(dict(sp=sp,seed=seed,row=rows,qi=keys,named=named,newfirst=newfirst,
                                    animal='' if live else ref['identity'][rows],truth='' if live else ref['truth'][rows],
                                    qid=test.id.to_numpy()[rows] if live else ref['qid'][rows]))
            extras=perturbation_features(features,gallery,query,named,train.identity.to_numpy()[gallery])
            batch.append(block); extra_blocks.append(extras)
            print(scope,sp,seed,len(rows),flush=True)
        batch=pd.concat(batch,ignore_index=True);records.append(batch)
        raw=baseline_features(cache,live,batch.qi.to_numpy(),batch.named.to_numpy())
        raw_blocks.append(np.column_stack([raw,batch.newfirst,batch.sp.eq('hyena')]))
    return pd.concat(records,ignore_index=True),np.vstack(raw_blocks),np.vstack(extra_blocks),ref,sub


def forecast(pairs,raw,extra):
    seed=pairs.seed.to_numpy()
    fold=pairs.animal.map(lambda name: zlib.crc32(name.encode()) % 5 if name else -1).to_numpy()
    pred=np.empty((len(pairs),2,2))
    target=pairs.truth.eq(pairs.named).to_numpy()
    usable=(pairs.truth.eq(NOVEL) | target).to_numpy()
    for (split,f),probe in pairs.assign(f=fold).groupby(['seed','f']).indices.items():
        train=usable & ~np.isin(seed,[*STRESS,split,-1]) & (fold!=f)
        weights=1/pairs[train].groupby('qid').qid.transform('size').to_numpy(float)
        weights/=weights.mean()
        for j,X in enumerate((raw,np.column_stack([raw,extra]))):
            scale=StandardScaler().fit(X[train],sample_weight=weights)
            train_x=scale.transform(X[train]).clip(-6,6)
            probe_x=scale.transform(X[probe]).clip(-6,6)
            lr=LogisticRegression(C=.06,max_iter=250).fit(train_x,target[train],sample_weight=weights)
            gb=HistGradientBoostingClassifier(max_iter=65,max_leaf_nodes=7,min_samples_leaf=40,
                     learning_rate=.065,l2_regularization=4,early_stopping=False,random_state=218)
            gb.fit(train_x,target[train],sample_weight=weights)
            pred[probe,j,0]=lr.predict_proba(probe_x)[:,1]
            pred[probe,j,1]=gb.predict_proba(probe_x)[:,1]
    return pred


def run(cache):
    pairs,raw,extra,ref,sub=collect(cache)
    probs=forecast(pairs,raw,extra)
    np.savez_compressed(ROOT/'v8_critic_stability_evidence.npz',qi=pairs.qi.to_numpy(str),
                        pred=probs,raw=raw,perturbed=extra)
    raw_prob,aug_prob=probs.mean(2).T
    passed=(aug_prob>.64)&(aug_prob-raw_prob>.05)&(probs[:,1].min(1)>.5)&pairs.newfirst.to_numpy()
    oof=ref['predictions'].copy()
    official=np.asarray(sub.predictions.str.split().tolist())
    for mask,ranks in [(pairs.seed.ne(-1).to_numpy(),oof),(pairs.seed.eq(-1).to_numpy(),official)]:
        rows=pairs.row.to_numpy()[passed & mask]
        ranks[rows,:2]=ranks[rows,1::-1]
    report=evaluate(ref,oof)
    top1_counts(report,ref,oof)
    report['official_changed']=int((passed & pairs.seed.eq(-1)).sum())
    np.savez_compressed(ROOT/'v8_critic_stability_oof.npz',qi=ref['qi'],predictions=oof)
    report['official_file']=None
    if (report['pooled_test_weighted']['delta']>0 and min(r['delta'] for r in report['historical_checks'].values())>=0
        and report['official_changed']):
        sub['predictions']=[' '.join(r) for r in official]
        path=ROOT/'v8_critic_stability.csv'
        sub.to_csv(path,index=False)
        official_differences(path)
        report['official_file']=path.name
    (ROOT/'v8_critic_stability_results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['pooled_test_weighted'],report['historical_checks'],report['official_changed'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',required=True,type=Path)
    run(parser.parse_args().cache)
