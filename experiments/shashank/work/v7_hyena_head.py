"""Reproduce V3's published posterior heads on every held-out query of both species."""
import argparse
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from chainfeat import CHF, add_chain
from common import tr
from decision import CF, NEW, P, QF, R, folds, qtable

QCOLS = QF + ['lk_n', 'lk_qmax', 'his1_lk', 'lk_max']
CCOLS = CF + CHF


def official_matrices(cache):
    table = pd.read_pickle(cache / 'dec_test.pkl')
    links = pd.read_pickle(cache / 'qq_test.pkl').assign(split='test')
    table = add_chain(table, links)
    q = qtable(table).join(table.groupby('qi')[['lk_n','lk_qmax']].first())
    leading = table[table.sh_brank < 5].sort_values('sh_brank').groupby('qi').head(1).set_index('qi')
    q['his1_lk'] = leading.lk_inl.reindex(q.index)
    q['lk_max'] = table.groupby('qi').lk_inl.max().reindex(q.index)
    return q, table


def predict_head(cache, scope, output):
    q, _, _, v = pd.read_pickle(cache / 'dec_oof2.pkl')
    oq, ov = official_matrices(cache) if scope == 'official' else (q,v)
    pn = np.full(len(oq), np.nan)
    pc = np.full(len(ov), np.nan)
    assert q.index.is_unique and not v.duplicated(['qi','cand']).any()
    qf = folds(tr.identity.to_numpy()[q.qidx.to_numpy()])
    vf = folds(tr.identity.to_numpy()[v.qidx.to_numpy()])
    assert np.array_equal(q.fold, qf) and np.array_equal(v.fold, vf)
    for f in (range(5) if scope == 'oof' else [None]):
        qt = np.ones(len(q), bool) if f is None else qf != f
        ct = v.truth.ne(NEW).to_numpy() & (np.ones(len(v), bool) if f is None else vf != f)
        qe = np.ones(len(oq), bool) if f is None else qf == f
        ce = np.ones(len(ov), bool) if f is None else vf == f
        qx, cx = q.loc[qt,QCOLS], v.loc[ct,CCOLS]
        qtarget, ctarget = q.truth[qt].eq(NEW).astype(int), v.y[ct]
        qtest, ctest = oq.loc[qe,QCOLS], ov.loc[ce,CCOLS]
        probs, conditional = [], []
        for seed in (0,1,2):
            params = dict(P, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
            novel = lgb.train(params, lgb.Dataset(qx,qtarget), R)
            candidate = lgb.train(params, lgb.Dataset(cx,ctarget), R)
            probs.append(novel.predict(qtest, num_threads=P['num_threads']))
            conditional.append(candidate.predict(ctest,num_threads=P['num_threads']))
            print(f'{scope} fold {f} seed {seed}',flush=True)
        pn[qe], pc[ce] = np.mean(probs,axis=0),np.mean(conditional,axis=0)
    assert np.isfinite(pn).all() and np.isfinite(pc).all()
    tmp = output.with_suffix('.part.npz')
    np.savez_compressed(tmp, qi=oq.index.to_numpy(str), pn=pn, qid=oq.qid.to_numpy(str),
                        sp=oq.sp.to_numpy(str), cand_qi=ov.qi.to_numpy(str), cand=ov.cand.to_numpy(str), pc=pc)
    os.replace(tmp,output)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scope', choices=['oof','official'])
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    predict_head(args.cache,args.scope,args.output)
