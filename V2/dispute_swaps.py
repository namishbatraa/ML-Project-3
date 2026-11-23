"""Estimate the absolute MAP@5 benefit of exchanging two incumbent labels."""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from anchor_portfolio_forecasts import REFERENCE, prepare
from catalog_counterfactual import SECONDARY
from dispute_ranknet import pair_features, table
from gallery_metric_modes import TEST_LIKE_SEED
from known_identity_head import UNKNOWN
from listwise_mlp import FeatureScale
from portfolio_ranker import evaluate, paired_interval
from pose_rank_pipeline import verify_submission
from retrieval_refinement import SPLITS
from wildlife import ROOT, load


def comparisons(case):
    count = len(case.query)
    rows = np.repeat(np.arange(count), 4)
    rank = np.tile(np.arange(1, 5), count)
    before = case.reference.before
    first, rival = before[rows, 0], before[rows, rank]
    location_a, location_b = case.candidates[rows] == first[:, None], case.candidates[rows] == rival[:, None]
    assert location_a.any(axis=1).all() and location_b.any(axis=1).all()
    a, b = location_a.argmax(axis=1), location_b.argmax(axis=1)
    left, _ = pair_features(case, rows, a, b)
    right, _ = pair_features(case, rows, b, a)
    p_a, p_b = case.proportions[rows, a], case.proportions[rows, b]
    old = np.maximum(np.stack([1. - p_a - p_b, p_a, p_b], axis=1), 1e-7)
    target = case.reference.target[rows]
    label = (first == target).astype(int) + 2 * (rival == target)
    features = np.column_stack([left, rank, old]).astype(np.float32)
    mirrored = np.column_stack([right, rank, old[:, [0, 2, 1]]]).astype(np.float32)
    side = (first == UNKNOWN) | (rival == UNKNOWN)
    return SimpleNamespace(case=case, x=features, flip=mirrored, label=label, old=old,
                           rows=rows, rank=rank, unknown=side)


def fit_mirror(data, exclude):
    x, log, y, w = [], [], [], []
    for case in data:
        group = case.case.reference.groups[case.rows]
        use = np.ones(len(group), bool) if exclude is None else ~np.isin(group, exclude)
        targets = case.label[use]
        old = np.log(case.old[use])
        x.extend([case.x[use], case.flip[use]])
        log.extend([old, old[:, [0, 2, 1]]])
        y.extend([targets, np.where(targets == 0, 0, 3 - targets)])
        conf = case.case.reference.weights[case.rows[use]] * (.60 + (case.rank[use] == 1) * .12)
        w.extend([conf, conf])
    x, log, y, w = (np.concatenate(part) for part in (x, log, y, w))
    scaler = FeatureScale().fit(x)
    features = scaler.transform(x)
    start = np.eye(3)[y]
    j = np.arange(len(y))

    def residual(value):
        a = value.reshape(features.shape[1], 3)
        pred = log + features @ a
        objective = w @ (logsumexp(pred, axis=1) - pred[j, y]) + 72. * np.sum(a**2)
        gradient = features.T @ ((softmax(pred, axis=1) - start) * w[:, None]) + 144. * a
        return objective, gradient.ravel()

    model = minimize(residual, np.zeros(features.shape[1] * 3), jac=True, method='L-BFGS-B',
                     options={'maxiter': 90, 'ftol': 2e-8})
    trees = HistGradientBoostingClassifier(max_iter=115, max_leaf_nodes=11, min_samples_leaf=75,
                                           l2_regularization=31., learning_rate=.055, random_state=35119)
    trees.fit(x, y, sample_weight=w)
    return scaler, model.x.reshape(features.shape[1], 3), trees


def predict(fit, c, rows):
    scale, model, trees = fit
    x, rev = c.x[rows], c.flip[rows]
    a = c.old[rows]
    left = softmax(np.log(a) + scale.transform(x) @ model, axis=1)
    right = softmax(np.log(a[:, [0, 2, 1]]) + scale.transform(rev) @ model, axis=1)
    linear = .5 * (left + right[:, [0, 2, 1]])
    boosted = .5 * (trees.predict_proba(x) + trees.predict_proba(rev)[:, [0, 2, 1]])
    return {'linear': linear, 'trees': boosted, 'ensemble': .54 * linear + .46 * boosted}


def revise(case, estimate, setting):
    family, ratio, minimum, mode = setting
    mass = ratio * estimate[family] + (1. - ratio) * case.old
    improvement = (mass[:, 2] - mass[:, 1]) * (1. - 1. / (case.rank + 1))
    if mode == 'known':
        improvement = np.where(case.unknown, -1., improvement)
    before = case.case.reference.before
    result = before.copy()
    rowwise = improvement.reshape(len(before), 4)
    better = rowwise.argmax(axis=1)
    q = np.arange(len(before))
    candidate = q[rowwise[q, better] > minimum]
    position = better[candidate] + 1
    result[candidate, 0] = before[candidate, position]
    result[candidate, position] = before[candidate, 0]
    return result


def run(train, test, frame, x, species, result):
    dev = SPLITS[species]
    hold = (TEST_LIKE_SEED, SECONDARY[species])
    splits = (*dev, *hold)
    cases = {s: comparisons(table(train, frame, x, species, s)) for s in splits}
    groups = train.loc[train.species == species, 'identity'].to_numpy()
    predictions = {s: {k: np.full(c.old.shape, np.nan, dtype=np.float32)
                       for k in ('linear', 'trees', 'ensemble')} for s, c in cases.items()}
    for _, fold in GroupKFold(4).split(groups, groups=groups):
        excluded = np.unique(groups[fold])
        model = fit_mirror([cases[s] for s in dev], excluded)
        for s, c in cases.items():
            match = np.flatnonzero(np.isin(c.case.reference.groups[c.rows], excluded))
            if len(match):
                for k, p in predict(model, c, match).items():
                    predictions[s][k][match] = p
    assert all(np.isfinite(p).all() for s in predictions.values() for p in s.values())
    options = [(m, blend, threshold, scope) for m in ('linear', 'trees', 'ensemble')
               for blend in (.33, .57, .81) for threshold in (.008, .018, .033, .053)
               for scope in ('known', 'joint')]

    def evaluate_on(s, setting):
        return evaluate(cases[s].case.reference, revise(cases[s], predictions[s], setting))

    def merit(setting):
        values = [evaluate_on(s, setting) for s in dev]
        change = [v['candidate'] - v['baseline'] for v in values]
        return .55 * np.mean([v['weighted_gain'] for v in values]) + .45 * np.mean(change) + .65 * min(change)

    settings = {mode: max([o for o in options if o[-1] == mode], key=merit) for mode in ('known', 'joint')}
    audits = {m: {s: evaluate_on(s, p) for s in splits} for m, p in settings.items()}
    available = [m for m, d in audits.items() if all(
        r['candidate'] >= r['baseline'] - .5 / r['queries'] for r in d.values()) and all(
        d[s]['candidate'] > d[s]['baseline'] and d[s]['weighted_gain'] > 0. for s in hold)]
    selected = max(available, key=lambda mode: merit(settings[mode])) if available else None
    report = {'selected': selected, 'settings': settings, 'validation': audits}
    if selected:
        current = comparisons(table(train, frame, x, species, 'test'))
        votes = predict(fit_mirror([cases[s] for s in dev], None), current, np.arange(len(current.x)))
        reranked = revise(current, votes, settings[selected])
        ids = frame.iloc[current.case.query].id
        assert np.array_equal(result.set_index('id').loc[ids, 'predictions'],
                              [' '.join(row) for row in current.case.reference.before])
        mask = test.species.eq(species)
        result.loc[mask, 'predictions'] = result.loc[mask, 'id'].map(pd.Series([' '.join(row) for row in reranked], index=ids))
        report['first_changes'] = int((reranked[:, 0] != current.case.reference.before[:, 0]).sum())
        report['paired_95_percent_intervals'] = {
            s: paired_interval(cases[s].case.reference, revise(cases[s], predictions[s], settings[selected])) for s in hold}
    print(species, selected, settings, flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPLITS)
    args = parser.parse_args()
    train, test, frame, x = load()
    prepare(train, frame, x)
    original = pd.read_csv(ROOT / REFERENCE)
    revised = original.copy()
    report = {'reference': REFERENCE, 'test_rows': len(test), 'species': {}}
    for s in ([args.species] if args.species else SPLITS):
        report['species'][s] = run(train, test, frame, x, s, revised)
    verify_submission(revised, test, train)
    assert set(revised.id).isdisjoint(train.id)
    suffix = f'_{args.species}' if args.species else ''
    if not revised.equals(original):
        report['candidate'] = f'submission_dispute_swaps{suffix}.csv'
        revised.to_csv(ROOT / report['candidate'], index=False)
    (ROOT / f'dispute_swaps_results{suffix}.json').write_text(json.dumps(report, indent=2) + '\n')
