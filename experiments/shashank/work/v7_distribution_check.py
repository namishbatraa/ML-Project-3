"""Reweight historical MAP by observed test match difficulty without using test labels."""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from v5_model_evaluation import reference_archives
from wildlife import ROOT

FIELDS = ['top1','top2','inl_q_max','inl_second','qq_max','n_kp_q']


def estimate_weights(cache, ref):
    q, _, _, _ = pd.read_pickle(cache / 'dec_oof2.pkl')
    test = pd.read_pickle(cache / 'dec_test.pkl')
    official = test.groupby('qi', sort=False)[['qid','sp',*FIELDS]].first()
    raw = pd.concat([q.loc[ref['qi'],['qid','sp',*FIELDS]],official],ignore_index=True)
    domain = np.r_[np.zeros(len(q),int),np.ones(len(official),int)]
    raw['margin'] = raw.top1 - raw.top2
    for col in ('inl_q_max','inl_second','n_kp_q'):
        raw[col] = np.log1p(raw[col].clip(lower=0))
    ratios = np.ones(len(raw))
    stats = {}
    for sp, rows in raw.groupby('sp').indices.items():
        z = raw.iloc[rows][[*FIELDS,'margin']].to_numpy()
        y, group = domain[rows], raw.qid.to_numpy()[rows]
        prob = np.full(len(z),np.nan)
        unique_weight = 1 / pd.Series(group).map(pd.Series(group).value_counts()).to_numpy()
        for fit, pred in StratifiedGroupKFold(5,shuffle=True,random_state=71981).split(z,y,group):
            raw_w = unique_weight[fit]
            w = raw_w / np.bincount(y[fit],weights=raw_w)[y[fit]]
            w *= len(w)/w.sum()
            impute = SimpleImputer(strategy='median').fit(z[fit])
            scale = StandardScaler().fit(impute.transform(z[fit]), sample_weight=w)
            xx = scale.transform(impute.transform(z))
            model = LogisticRegression(C=.20,max_iter=250).fit(xx[fit].clip(-6,6),y[fit],sample_weight=w)
            prob[pred] = model.predict_proba(xx[pred].clip(-6,6))[:,1]
        ratio = np.clip(prob/(1-prob), .25, 4.)
        ratios[rows] = ratio
        rw = ratio[y == 0]
        stats[sp] = dict(domain_auc=float(roc_auc_score(y,prob,sample_weight=unique_weight)),
                         percentile_weights=np.quantile(rw,[.1,.5,.9]).tolist(),
                         effective_fraction=float(rw.sum()**2/((rw@rw)*len(rw))))
    return ratios[:len(q)], stats


def audit(part, ref, weight):
    with np.load(part) as a:
        pos=pd.Index(a['qi']).get_indexer(ref['qi'])
        if np.any(pos < 0):
            raise ValueError('Expected full reference coverage.')
        rank = a['predictions'][pos]
    rr = 1/np.arange(1.,6.)
    old = (ref['predictions']==ref['truth'][:,None]) @ rr
    new = (rank==ref['truth'][:,None]) @ rr
    scores={}
    for role,ap in [('candidate',new),('baseline',old)]:
        total=0.
        for sp,n in zip(ref['test_species'],ref['test_counts']):
            slices = []
            for seed in np.unique(ref['split'][ref['sp']==sp]):
                take = (ref['split']==seed) & (ref['sp']==sp)
                slices.append(np.average(ap[take],weights=weight[take]))
            total += n/ref['test_counts'].sum()*np.mean(slices)
        scores[role]=float(total)
    scores['delta']=scores['candidate']-scores['baseline']
    return scores


if __name__=='__main__':
    from pathlib import Path
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('oof',type=Path)
    parser.add_argument('--cache',type=Path,required=True)
    args=parser.parse_args()
    ref=reference_archives()['tail']
    w, stats=estimate_weights(args.cache,ref)
    print(json.dumps(dict(weights=stats, scores=audit(args.oof,ref,w)),indent=2))
