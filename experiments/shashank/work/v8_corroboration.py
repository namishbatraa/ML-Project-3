"""Test whether distinct new evidence sources corroborate the same first-choice correction."""
import json
from collections import Counter

import numpy as np
import pandas as pd

from v7_release import aligned
from v8_evaluation import SUBMITTED,v7_reference,paired
from wildlife import ROOT


def rankings(ref,test):
    q=ref['qi'];ids=test.id.to_numpy(str)
    scope=[('code','v8_codebook_incremental.npz','v8_codebook_incremental_test.npz'),
           ('flank','v8_latent_flank_incremental_oof.npz','v8_latent_flank_incremental_test.npz'),
           ('amplitude','v8_amplitude_oof.npz','v8_amplitude_test.npz'),
           ('tracks','v8_sift_cycles_oof.npz','v8_sift_cycles_test.csv'),
           ('cohort','v8_shadow_full_oof.npz','v8_shadow_full_test.csv')]
    blocks=[np.r_[aligned(ROOT/o,q,'qi')[:,0],aligned(ROOT/t,ids,'id')[:,0]] for _,o,t in scope]
    keys=pd.Index(np.r_[q,ids]);first=np.r_[ref['predictions'],np.array(test.predictions.str.split().tolist())]
    pred=first[:,0].copy()
    with np.load(ROOT/'v8_critic_stability_evidence.npz') as a:
        p=a['pred']; ix=keys.get_indexer(a['qi']); assert (ix>=0).all()
    raw,aug=p.mean(2).T
    up=(aug>.64)&(aug-raw>.05)&(p[:,1].min(1)>.5)&(first[ix,0]=='new_individual')
    down=(aug<.36)&(raw-aug>.05)&(p[:,1].max(1)<.5)&(first[ix,1]=='new_individual')
    pred[ix[up|down]]=first[ix[up|down],1]
    return np.column_stack([*blocks,pred]),first


def run():
    ref=v7_reference();test=pd.read_csv(SUBMITTED);votes,base=rankings(ref,test)
    candidate=base.copy()
    for row,(opinions,ranking) in enumerate(zip(votes,base)):
        alternatives=Counter(x for x in opinions if x!=ranking[0])
        if len(alternatives)!=1:
            continue
        other,n=alternatives.most_common(1)[0]
        if n>=2 and other in ranking:
            k=list(ranking).index(other);candidate[row,[0,k]]=ranking[[k,0]]
    val,official=np.split(candidate,[len(ref['qi'])])
    output=paired(ref,val)
    output['official_first']=int((official[:,0]!=base[len(val):,0]).sum())
    np.savez_compressed(ROOT/'v8_corroboration_oof.npz',qi=ref['qi'],predictions=val)
    np.savez_compressed(ROOT/'v8_corroboration_test.npz',id=test.id.to_numpy(str),predictions=official)
    (ROOT/'v8_corroboration_results.json').write_text(json.dumps(output,indent=2)+'\n')
    print(output['pooled_test_weighted'],output['official_first'])


if __name__=='__main__':
    run()
