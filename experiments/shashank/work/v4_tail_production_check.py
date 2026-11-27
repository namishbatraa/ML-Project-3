"""Check the frozen leopard tail with V3's three seeded models on historical OOF episodes.

The original V3 modules are required on PYTHONPATH with WILDLIFE_DATA,
WILDLIFE_WORK, and SHASHANK_DIR set as for V3/run_v3.sh. This evaluates seed
sensitivity; the photos and original identity folds have already been studied.
"""
import argparse
import json
import tempfile
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from chainfeat import CHF
from common import tr
from decision import CF, NEW, P, QF, R, decide, folds
from v4_decision_trials import conditional_tail, prepare
from v4_paired_evaluation import BASELINE, as_archive
from v4_score_trial import compare


def three_seed_leopard_probabilities(q, v, work_dir):
    qf = QF + ['lk_n', 'lk_qmax', 'his1_lk', 'lk_max']
    cf = CF + CHF
    target_novel = q.truth.eq(NEW).to_numpy()
    known_v = v.truth.ne(NEW).to_numpy()
    qfold = folds(tr.identity.to_numpy()[q.qidx.to_numpy()])
    vfold = folds(tr.identity.to_numpy()[v.qidx.to_numpy()])
    assert np.array_equal(qfold, q.fold.to_numpy()) and np.array_equal(vfold, v.fold.to_numpy())
    leopard_q, leopard_v = q.sp.eq('leopard').to_numpy(), v.sp.eq('leopard').to_numpy()
    pn = np.full(len(q), np.nan)
    pc = np.full(len(v), np.nan)
    for f in range(5):
        qtrain = qfold != f
        vtrain = (vfold != f) & known_v
        qcheck = (qfold == f) & leopard_q
        vcheck = (vfold == f) & leopard_v
        qx, vx = q.loc[qtrain, qf], v.loc[vtrain, cf]
        qtarget, vtarget = target_novel[qtrain].astype(int), v.loc[vtrain, 'y']
        qtest, vtest = q.loc[qcheck, qf], v.loc[vcheck, cf]
        pn_seeds, pc_seeds = [], []
        for seed in (0, 1, 2):
            params = dict(P, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
            novelty = lgb.train(params, lgb.Dataset(qx, qtarget), R)
            candidate = lgb.train(params, lgb.Dataset(vx, vtarget), R)
            pn_seeds.append(novelty.predict(qtest, num_threads=P['num_threads']))
            pc_seeds.append(candidate.predict(vtest, num_threads=P['num_threads']))
            print(f'Fold {f + 1}/5 seed {seed} complete', flush=True)
        pn[qcheck], pc[vcheck] = np.mean(pn_seeds, axis=0), np.mean(pc_seeds, axis=0)
        np.savez_compressed(work_dir / f'fold_{f}_probabilities.npz',
                            query_rows=np.flatnonzero(qcheck), candidate_rows=np.flatnonzero(vcheck),
                            pn=pn[qcheck], pc=pc[vcheck])
    assert np.isfinite(pn[leopard_q]).all() and np.isfinite(pc[leopard_v]).all()
    return q.loc[leopard_q], v.loc[leopard_v], dict(zip(q.index[leopard_q], pn[leopard_q])), pc[leopard_v]


def run(cache, baseline_path, output):
    ref = as_archive(baseline_path)
    q, _, _, v = pd.read_pickle(cache / 'dec_oof2.pkl')
    work_dir = Path(tempfile.mkdtemp(prefix='wildlife-v3-tail-check.'))
    print(f'Temporary QA files {work_dir}', flush=True)
    leopard_q, leopard_v, pn, pc = three_seed_leopard_probabilities(q, v, work_dir)
    base = decide(leopard_q, leopard_v, pn, pc, .05)
    assert set(base) == set(ref['qi'][ref['sp'] == 'leopard'])
    data = prepare(leopard_q, leopard_v, base, pn, pc)
    tail = conditional_tail(*data)
    previous = ref['predictions'].copy()
    order = np.array([base[k] if k in base else row for k, row in zip(ref['qi'], previous)], dtype=str)
    assert np.array_equal(order[ref['sp'] == 'hyena'], previous[ref['sp'] == 'hyena'])
    np.savez_compressed(work_dir / 'three_seed_baseline.npz', **dict(ref, predictions=order))
    keys = leopard_q.index.to_numpy(str)
    proposed = np.array([tail[k] for k in keys], dtype=str)
    old = np.array([base[k] for k in keys], dtype=str)
    assert np.array_equal(proposed[:, 0], old[:, 0]) and np.array_equal(proposed == NEW, old == NEW)
    np.savez_compressed(work_dir / 'three_seed_tail.npz', qi=keys, predictions=proposed)
    report = compare(work_dir / 'three_seed_tail.npz', work_dir / 'three_seed_baseline.npz')
    report['seed_sensitivity'] = {'seeds': [0, 1, 2], 'folds': 5, 'boosting_rounds': R,
                                  'lightgbm_version': lgb.__version__,
                                  'baseline_rankings_changed_vs_one_seed': int(np.any(order != previous, axis=1).sum()),
                                  'scope': 'same historical photos and identity folds, production seed ensemble'}
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ('pooled_test_weighted', 'historical_checks', 'promote')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--baseline', type=Path, default=BASELINE)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new path to preserve the prior measurement.')
    run(args.cache, args.baseline, args.output)
