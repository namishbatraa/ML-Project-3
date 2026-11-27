"""Transfer the frozen 60:40 lower-rank blend to the three-seed V4 leopard ranks."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cohort_mass_transport import build
from sift_query_links import catalog_split
from v5_model_evaluation import ROOT, SUBMISSIONS, compare_predictions, official_differences, reference_archives
from v7_hyena_ensemble import NEW, head_joint, policies, read_heads
from wildlife import load


def rerank(seed, rows, before, train, frame, x, heads):
    data = build(train, frame, x, 'leopard', seed)
    _, names, queries, mass, *_ = data
    gallery, reference_queries = catalog_split(train,frame,'leopard',seed)
    assert set(queries) == set(reference_queries)
    assert np.array_equal(names,np.unique(frame.iloc[gallery].identity.to_numpy(str)))
    qids = pd.Index(frame.iloc[queries].id)
    assert set(qids) == set(rows.qid)
    pos = qids.get_indexer(rows.qid)
    matched = heads[0].loc[rows.qi]
    assert np.array_equal(matched.qid,rows.qid) and matched.sp.eq('leopard').all()
    independent, joint = head_joint(rows.qi.to_numpy(),names,heads,mass[pos])
    revised = policies(before,names,independent,joint)['tail']
    assert np.array_equal(before[:,0],revised[:,0]) and np.array_equal(before==NEW,revised==NEW)
    return revised


def main():
    train, test, frame, x = load()
    ref = reference_archives()['tail']
    heads = read_heads(ROOT/'v7_hyena_head_oof.npz')
    rows = pd.DataFrame({k:ref[k] for k in ('qi','qid','split','sp')})
    revised = ref['predictions'].copy()
    for split, qs in rows[rows.sp=='leopard'].groupby('split'):
        revised[qs.index] = rerank(int(split),qs,ref['predictions'][qs.index],train,frame,x,heads)
    out = ROOT/'v7_hyena_leopard_transfer_oof.npz'
    np.savez_compressed(out,qi=ref['qi'],predictions=revised)
    reports = compare_predictions(out,anchor='tail')['comparisons']
    result = {'policy':'joint head 60%, untransported V2 known 40%, preserve top1 and novelty slots, .05 tail gain',
              'comparisons':reports}
    measured = reports['tail']
    meaningful = measured['pooled_test_weighted']['delta']>0 and all(
        a['delta']>0 for a in measured['historical_checks'].values())
    result['both_stress_checks_and_pooled_positive'] = meaningful
    if meaningful:
        base = pd.read_csv(ROOT/SUBMISSIONS['tail'],dtype=str)
        assert base.id.equals(test.id)
        target = test[test.species.eq('leopard')].copy()
        target['qi'] = target.id
        target['qid'] = target.id
        before = np.array([s.split() for s in base.loc[target.index,'predictions']])
        new = rerank('test',target,before,train,frame,x,read_heads(ROOT/'v7_hyena_head_official.npz'))
        base.loc[target.index,'predictions'] = [' '.join(r) for r in new]
        file = ROOT/'v7_hyena_leopard_transfer.csv'
        base.to_csv(file,index=False)
        result['official'] = official_differences(file)
    (ROOT/'v7_hyena_leopard_transfer_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(measured['pooled_test_weighted'],measured['historical_checks'],result.get('official'))


if __name__=='__main__':
    main()
