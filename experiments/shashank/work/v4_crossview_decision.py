"""Test a gallery-learned cross-view signal for the first known/novel decision."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier

from identity_likelihood import viewpoint_groups
from v4_crossview_recovery import NOVEL, rank_crossview
from wildlife import ROOT, load

DEV = ('44291', '51901', '6300')
FEATURE_ARTIFACT = ROOT / 'v4_crossview_decision_features.npz'
RAW = ['sim', 'sim2', 'gap', 'top1', 'top2', 'inl_max', 'good_max', 'n_kp_q', 'vp_same', 'vp_opp',
       'ngal', 'cent', 'qq_max', 'qq_gap', 's_wccn', 's_wccn_rk', 's_cop', 's_cop_rk',
       'mlp_p', 'mlp_rank', 'inl_q_max', 'inl_second', 'inl_rank', 'sh_prank', 'lk_inl', 'lk_n']
EXTRA = ['cross_logit', 'cross_rank', 'cross_rival', 'cross_gap', 'matching_view', 'cross_count']


def cross_evidence(features, frame, gallery, query, named):
    labels = frame.identity.to_numpy()[gallery]
    pose = frame.viewpoint.fillna('missing').to_numpy()
    gv, qv = viewpoint_groups(pose[gallery]), viewpoint_groups(pose[query])
    names, ranks, seen, logits = rank_crossview(features[gallery], features[query], labels,
                                               gv, qv, full_negatives=True, return_scores=True)
    ix = np.searchsorted(names, named)
    assert np.array_equal(names[ix], named)
    r = np.arange(len(ix))
    best_rival = ranks[r, (ranks[:, 0] == ix).astype(int)]
    # The sentinel is below all finite boosted decision scores.
    score = np.nan_to_num(logits, neginf=-30., posinf=30.)
    own = score[r, ix]
    rival = score[r, best_rival]
    how_many = np.array([((labels == animal) & (gv != view)).sum() for animal, view in zip(named, qv)])
    own_rank = (ranks == ix[:, None]).argmax(axis=1) + 1
    return np.column_stack([own, own_rank, rival, own - rival, seen[r, ix], how_many]).astype(np.float32)


def generate_features(cache):
    from sift_query_links import catalog_split
    train, _, frame, x = load()
    q, _, _, table = pd.read_pickle(cache / 'dec_oof2.pkl')
    q = q[q.sp.eq('leopard')].copy()
    q['named'] = [next(n for n in b if n != NOVEL) for b in q.before]
    extras = np.empty((len(q), len(EXTRA)), np.float32)
    for split, positions in q.groupby('split').indices.items():
        gallery, expected = catalog_split(train, frame, 'leopard', int(split))
        query = q.qidx.to_numpy()[positions]
        assert np.array_equal(np.sort(query), np.sort(expected)) and not np.intersect1d(query, gallery).size
        assert np.array_equal(q.qid.to_numpy()[positions], frame.id.to_numpy()[query])
        extras[positions] = cross_evidence(x, frame, gallery, query, q.named.to_numpy()[positions])
        print('Built gallery-only cross-view evidence', split, len(query), flush=True)
    keys = pd.MultiIndex.from_arrays([q.index, q.named], names=['qi', 'cand'])
    pairs = table.set_index(['qi', 'cand'])[RAW].reindex(keys).to_numpy(np.float32)
    assert pairs.shape == (len(q), len(RAW)) and np.isfinite(extras).all()
    underlying = train.identity.to_numpy()[q.qidx.to_numpy()]
    assert pd.DataFrame({'animal': underlying, 'fold': q.fold.to_numpy()}).groupby('animal').fold.nunique().max() == 1
    truth = q.truth.to_numpy()
    y = np.where(truth == q.named, 1, np.where(truth == NOVEL, 2, 0))
    np.savez_compressed(FEATURE_ARTIFACT, qi=q.index.to_numpy(str), qid=q.qid.to_numpy(str),
                        named=q.named.to_numpy(str), episode=q.split.to_numpy(str), fold=q.fold.to_numpy(int),
                        y=y, raw=pairs, extra=extras)


def sample_weights(qids):
    _, inverse, counts = np.unique(qids, return_inverse=True, return_counts=True)
    weights = 1 / counts[inverse]
    return weights / weights.mean()


def forecast(training, test_raw, test_extra, episode, fold):
    supported = np.isfinite(training['raw']).any(axis=1)
    allowed = supported & np.isin(training['episode'], DEV) & (training['episode'] != episode) & (training['fold'] != fold)
    calibration = allowed & (training['fold'] == (fold + 1) % 5)
    fitting = allowed & ~calibration
    fit_weight = sample_weights(training['qid'][fitting])
    cal_weight = sample_weights(training['qid'][calibration])
    cal_y = training['y'][calibration]
    raw = training['raw']
    probabilities = []
    for design, probes in ((raw, test_raw), (np.column_stack([raw, training['extra']]),
                                             np.column_stack([test_raw, test_extra]))):
        model = HistGradientBoostingClassifier(max_iter=65, learning_rate=.07, max_leaf_nodes=7,
                                              min_samples_leaf=45, l2_regularization=6.,
                                              early_stopping=False, random_state=19071)
        model.fit(design[fitting], training['y'][fitting], sample_weight=fit_weight)
        assert np.array_equal(model.classes_, [0, 1, 2])
        calibration_logits = model.decision_function(design[calibration])
        def loss(temperature):
            p = softmax(calibration_logits / temperature, axis=1)
            return np.average(-np.log(p[np.arange(len(cal_y)), cal_y].clip(1e-12)), weights=cal_weight)
        temperature = minimize_scalar(loss, bounds=(.6, 2.5), method='bounded').x
        probabilities.append(softmax(model.decision_function(probes) / temperature, axis=1))
    return probabilities


def action(before, named, reference, augmented):
    result = before.copy()
    novel_first = (before[:, 0] == NOVEL) & (before[:, 1] == named)
    known_first = (before[:, 0] == named) & (before[:, 1] == NOVEL)
    current = np.where(novel_first, 2, 1)
    other = 3 - current
    r = np.arange(len(before))
    swap = ((novel_first | known_first) & (reference.argmax(axis=1) == current) &
            (augmented.argmax(axis=1) == other) & (augmented[r, other] - augmented[r, current] > .15))
    result[swap, :2] = result[swap, :2][:, ::-1]
    return result


def run_validation():
    from v4_score_trial import compare
    with np.load(FEATURE_ARTIFACT) as stream:
        data = dict(stream)
    with np.load(ROOT / 'v4_baseline_oof.npz') as stream:
        idx = pd.Index(stream['qi']).get_indexer(data['qi'])
        assert np.all(idx >= 0) and np.array_equal(stream['qid'][idx], data['qid'])
        before = stream['predictions'][idx]
    pred = before.copy()
    for split in np.unique(data['episode']):
        for f in range(5):
            mask = (data['episode'] == split) & (data['fold'] == f) & np.isfinite(data['raw']).any(axis=1)
            pr, pa = forecast(data, data['raw'][mask], data['extra'][mask], split, f)
            pred[mask] = action(before[mask], data['named'][mask], pr, pa)
        print('Scored frozen adjacent-rank intervention', split, flush=True)
    output = ROOT / 'v4_crossview_decision_predictions.npz'
    np.savez_compressed(output, qi=data['qi'], predictions=pred)
    stats = compare(output)
    output.with_suffix('.json').write_text(json.dumps(stats, indent=2) + '\n')
    print(json.dumps({k: stats[k] for k in ('pooled_test_weighted', 'historical_checks', 'promote')}))


def official_predictions(official_candidates, v2_submission, frozen_submission):
    """Use the V3 test decision table after its shipped chainfeat.add_chain stage."""
    train, test, frame, features = load()
    assert np.array_equal(test.id, v2_submission.id) and np.array_equal(test.id, frozen_submission.id)
    selected = test.species.eq('leopard').to_numpy()
    query = len(train) + np.flatnonzero(selected)
    gallery = np.flatnonzero(train.species.eq('leopard'))
    before = np.array(frozen_submission.loc[selected, 'predictions'].str.split().tolist(), dtype=str)
    named = np.array([next(n for n in order if n != NOVEL)
                      for order in v2_submission.loc[selected, 'predictions'].str.split()], dtype=str)
    keys = pd.MultiIndex.from_arrays([test.id.to_numpy()[selected], named], names=['qid', 'cand'])
    raw = official_candidates.set_index(['qid', 'cand'])[RAW].reindex(keys).to_numpy(np.float32)
    extra = cross_evidence(features, frame, gallery, query, named)
    use = np.isfinite(raw).any(axis=1)
    with np.load(FEATURE_ARTIFACT) as stream:
        reference, augmented = forecast(dict(stream), raw[use], extra[use], 'test', -1)
    predictions = frozen_submission.copy()
    after = before.copy()
    after[use] = action(before[use], named[use], reference, augmented)
    predictions.loc[selected, 'predictions'] = [' '.join(row) for row in after]
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=os.environ.get('WILDLIFE_WORK'))
    parser.add_argument('--features-only', action='store_true')
    args = parser.parse_args()
    if args.features_only:
        generate_features(args.cache)
        return
    run_validation()


if __name__ == '__main__':
    main()
