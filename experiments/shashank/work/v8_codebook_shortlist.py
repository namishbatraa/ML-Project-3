"""Test the fresh-catalog hyena retrieval result at a fixed five-identity budget."""
import json
import numpy as np
import pandas as pd

from v8_evaluation import v7_reference,paired,SUBMITTED
from wildlife import ROOT


def propose(before,scores,names):
    out=before.copy()
    ranked=names[np.argsort(-scores,axis=1,kind='stable')[:,:6]]
    for i,order in enumerate(before):
        if order[-1]=='new_individual' or order[-1] in ranked[i,:5]:
            continue
        candidate=next(animal for animal in ranked[i] if animal not in order[:4])
        if candidate in ranked[i,:3]:
            out[i,-1]=candidate
    return out


def run():
    ref=v7_reference();test=pd.read_csv(SUBMITTED)
    initial=np.array(test.predictions.str.split().tolist())
    val=ref['predictions'].copy();live=initial.copy()
    for path in sorted((ROOT/'v8_codebook_cache').glob('hyena_*.npz')):
        is_test=path.stem.endswith('_test')
        with np.load(path) as a:
            rows=pd.Index(test.id if is_test else ref['qi']).get_indexer(a['qi'])
            if (rows<0).any():
                raise ValueError('Misaligned shortlist')
            rank=live if is_test else val
            rank[rows]=propose(rank[rows],a['features'][:,:,5],a['names'])
    r=paired(ref,val)
    r['official_edits']=int((initial!=live).any(1).sum())
    np.savez_compressed(ROOT/'v8_codebook_shortlist_oof.npz',qi=ref['qi'],predictions=val)
    np.savez_compressed(ROOT/'v8_codebook_shortlist_test.npz',id=test.id.to_numpy(str),predictions=live)
    (ROOT/'v8_codebook_shortlist_results.json').write_text(json.dumps(r,indent=2)+'\n')
    print(r['pooled_test_weighted'],r['official_edits'])


if __name__=='__main__':
    run()
