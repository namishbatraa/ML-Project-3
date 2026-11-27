"""Check the flank-specific random effect on a separate open-set training catalog."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from fresh_retrieval_challenge import fresh_catalog
from identity_likelihood import viewpoint_groups
from v8_latent_flank import pooled_model
from wildlife import ROOT, load

SEED = 20261129


def measure():
    train, _, frame, x=load()
    views=viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    labels=frame.identity.to_numpy()
    report={}
    for species in ('leopard','hyena'):
        g,q=fresh_catalog(train,species,SEED)
        assert not np.intersect1d(g,q).size
        rr={}
        for title,side in (('shared',False),('flank',True)):
            names,mats,counts,_=pooled_model(x,g,q,labels,views,separate_flanks=side)
            # Fixed control and treatment use identical kernel dimensions and tails.
            score=mats[-1]
            truth=pd.Index(names).get_indexer(labels[q]); known=truth>=0
            inds=np.flatnonzero(known)
            own=score[inds,truth[known]]
            rank=1+(score[known]>own[:,None]).sum(1)
            result=np.where(rank<=5,1/rank,0)
            same=counts[inds,truth[known]]>0
            rr[title]=result
            report.setdefault(species,{})[title]=dict(
                known_n=int(known.sum()),unknown_n=int((~known).sum()),
                known_map=float(result.mean()),same_side=float(result[same].mean()),
                other_side=float(result[~same].mean()),other_side_n=int((~same).sum()),
                known_vs_unknown_auc=float(roc_auc_score(known,score.max(1))))
        animals, groups, n=np.unique(labels[q][known],return_inverse=True,return_counts=True)
        delta=rr['flank']-rr['shared']
        sums=np.bincount(groups,weights=delta)
        rng=np.random.default_rng(77401)
        samples=rng.multinomial(len(animals),np.ones(len(animals))/len(animals),4000)
        d=samples@sums/(samples@n)
        report[species]['paired']={'delta':float(delta.mean()),'delta_ci95':np.quantile(d,[.025,.975]).tolist()}
        print(species,report[species],flush=True)
    (ROOT/'v8_latent_fresh_results.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    measure()
