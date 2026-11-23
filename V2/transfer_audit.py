"""Audit baseline predictions and test corrections learned from similar validation sightings."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler

from catalog_counterfactual import SECONDARY
from collaborative_ranker import evidence
from descriptor_reliability import retrieve
from episodic_ranker import anchor_novelty, placement
from gallery_match_probability import CACHE as PHOTO
from gallery_metric_modes import TEST_LIKE_SEED
from known_identity_head import UNKNOWN
from latest_portfolio_forecasts import CACHE as BASE, REFERENCE, prepare
from portfolio_ranker import evaluate, paired_interval
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import SPLITS
from wildlife import ROOT, load


def build(train, frame, x, species, seed):
    gallery = retrieve(train, frame, x, species, seed)
    photo = read(PHOTO / f'{species}_{seed}.npz')
    case, known, open_prior, z, viewed, names = evidence(species, seed, gallery, BASE)
    assert np.array_equal(gallery['query'], photo['query']) and np.array_equal(names, photo['names'])
    position = placement(case.before)
    novelty = anchor_novelty(known, open_prior, position)
    open_first, open_second = case.before[:, 0] == UNKNOWN, case.before[:, 1] == UNKNOWN
    rows = np.arange(len(position))
    top = case.before[rows, open_first.astype(int)]
    a = np.searchsorted(names, top)
    rivals = np.where(open_first | open_second, top, case.before[:, 1])
    b = np.searchsorted(names, rivals)
    assert np.array_equal(names[a], top) and np.array_equal(names[b], rivals)

    p = known * (1. - novelty[:, None])
    pa = np.where(open_first, novelty, p[rows, a])
    pb = np.where(open_second, novelty, p[rows, b])
    level = logit(np.maximum(np.minimum(pa, .999), .001))
    odds = np.log((pa + .001) / (pb + .001))
    votes = z.argmax(axis=1)
    agreement = (votes == a[:, None]).mean(axis=1)
    q = photo['X']
    photo_score = q[rows, a, 5]
    photo_gap = q[rows, a, 5] - q[rows, b, 5]
    peak = gallery['X'].max(axis=1)
    X = np.column_stack([odds, level, open_prior, viewed[rows, a], viewed[rows, b],
                         agreement, (votes == b[:, None]).mean(axis=1), photo_score, photo_gap,
                         z[rows, a].mean(axis=1), (z[rows, a] - z[rows, b]).mean(axis=1),
                         peak[:, 0], peak[:, -1]])
    truth = case.target
    gain = .5 * ((truth == case.before[:, 1]).astype(float) - (truth == case.before[:, 0]))
    error = truth != case.before[:, 0]
    kind = np.where(open_first, 0, np.where(open_second, 1, 2))
    assert np.isfinite(X).all()
    return SimpleNamespace(case=case, X=X, kind=kind, query=gallery['query'], gain=gain, error=error,
                           agreement=agreement, viewed=viewed[rows, a], odds=odds)


def learn_and_predict(source, target, selected, excluded):
    """Return local and boosted gain estimates with independent animal neighbors."""
    report = np.zeros((len(target.query), 5), dtype=np.float32)
    for kind in range(3):
        use = selected & (target.kind == kind)
        if not use.any():
            continue
        choose = [(c.kind == kind) & ~np.isin(c.case.groups, excluded) for c in source]
        X, gain, error, animal = (np.concatenate([values[m] for values, m in zip(col, choose)])
                                  for col in zip(*[(c.X, c.gain, c.error, c.case.groups) for c in source]))
        scale = RobustScaler(quantile_range=(15, 85)).fit(X)
        old = scale.transform(X).clip(-4, 4)
        new = scale.transform(target.X[use]).clip(-4, 4)
        shape = np.array([1.65, 1.05, 1., .85, .65, 1., .65, .80, .80, 1.0, .80, .65, .65])
        nearest = NearestNeighbors(n_neighbors=min(200, len(X)), algorithm='brute').fit(old * shape)
        distances, indices = nearest.kneighbors(new * shape)
        model = HistGradientBoostingRegressor(max_iter=110, max_leaf_nodes=9, min_samples_leaf=32,
                                               learning_rate=.057, l2_regularization=13.)
        _, code, counts = np.unique(animal, return_inverse=True, return_counts=True)
        weights = counts[code] ** -.35
        model.fit(old, gain, sample_weight=weights)
        result = np.empty((len(new), 5), dtype=np.float32)
        result[:, 1] = model.predict(new)
        for i, (idx, dist) in enumerate(zip(indices, distances)):
            _, distinct = np.unique(code[idx], return_index=True)
            distinct = np.sort(distinct)
            near = distinct[:32]
            taper = np.exp(-dist[near] / max(np.median(dist[near]), .15))
            chosen = idx[near]
            result[i, 0] = np.average(gain[chosen], weights=taper)
            result[i, 2] = np.average(error[chosen], weights=taper)
            result[i, 3] = np.median(dist[near])
            result[i, 4] = len(near)
        report[use] = result
    return report[selected]


def decision(data, predictions, policy):
    mode, mix, margin, support = policy
    local, tree, _, distance, neighbors = predictions.T
    expected = (1. - mix) * local + mix * tree
    eligible = (expected > margin) & (distance <= support) & (neighbors >= 12)
    if mode != 3:
        eligible &= data.kind == mode
    if mix not in (0., 1.):
        eligible &= (local > 0.) & (tree > 0.)
    order = data.case.before.copy()
    order[eligible, :2] = order[eligible, :2][:, ::-1]
    return order


def audit_row_metrics(case, predictions):
    p = predictions[:, 2]
    idx = np.argsort(p, kind='stable')[-max(1, len(p) // 10):]
    targets = case.case.target[idx]
    top = case.case.before[idx]
    out = {'top_decile_rows': len(idx), 'all_rank1_error': float(case.error.mean()),
           'top_decile_rank1_error': float(case.error[idx].mean()),
           'top_decile_rank2_is_correct': int((targets == top[:, 1]).sum()),
           'top_decile_truth_outside_top5': int((~(targets[:, None] == top).any(axis=1)).sum()),
           'rank1_error_auroc': float(roc_auc_score(case.error, p))}
    return out


def run(train, test, frame, x, species, baseline, output):
    active = SPLITS[species]
    checks = (TEST_LIKE_SEED, SECONDARY[species])
    cases = {s: build(train, frame, x, species, s) for s in (*active, *checks)}
    groups = np.unique(train.loc[train.species.eq(species), 'identity'].to_numpy())
    pred = {s: np.full((len(d.query), 5), np.nan, dtype=np.float32) for s, d in cases.items()}
    for _, fold in GroupKFold(4).split(groups, groups=groups):
        excluded = groups[fold]
        for s, d in cases.items():
            match = np.isin(d.case.groups, excluded)
            if match.any():
                pred[s][match] = learn_and_predict([cases[i] for i in active if i != s], d, match, excluded)
    assert all(np.isfinite(p).all() for p in pred.values())

    def measure(s, policy):
        return evaluate(cases[s].case, decision(cases[s], pred[s], policy))

    def merit(policy):
        stats = [measure(s, policy) for s in active]
        delta = [r['candidate'] - r['baseline'] for r in stats]
        return np.mean(delta) + .45 * np.mean([r['weighted_gain'] for r in stats]) + .75 * min(delta)

    settings = {}
    for kind in range(4):
        options = [(kind, mix, cutoff, distance) for mix in (.0, .55, 1.)
                   for cutoff in (.014, .035, .07, .11)
                   for distance in (1.8, 2.8, 4.2)]
        settings[kind] = max(options, key=merit)
    validation = {k: {s: measure(s, config) for s in cases} for k, config in settings.items()}
    eligible = [k for k, data in validation.items() if
                all(data[s]['candidate'] > data[s]['baseline'] and data[s]['weighted_gain'] > 0 for s in checks)
                and all(data[s]['candidate'] >= data[s]['baseline'] - .5 / data[s]['queries'] for s in active)]
    selected = max(eligible, key=lambda k: merit(settings[k]), default=None)
    test_case = build(train, frame, x, species, 'test')
    idx = frame.iloc[test_case.query].id
    assert baseline.set_index('id').loc[idx, 'predictions'].tolist() == [
        ' '.join(row) for row in test_case.case.before]
    forecast = learn_and_predict([cases[s] for s in active], test_case, np.ones(len(idx), bool), [])
    count = max(1, len(idx) // 10)
    high_risk = np.argsort(forecast[:, 2], kind='stable')[-count:]
    is_risky = np.isin(np.arange(len(idx)), high_risk)
    labels = ('new_individual_first', 'new_individual_second', 'two_known_leaders')
    records = [{'id': str(photo_id), 'species': species, 'case': labels[test_case.kind[i]],
                'high_relative_error_risk': bool(is_risky[i]),
                'validation_neighbor_error_rate': round(float(forecast[i, 2]), 4),
                'validation_neighbor_distance': round(float(forecast[i, 3]), 4),
                'known_candidate_has_same_view': bool(test_case.viewed[i]),
                'global_expert_agreement': round(float(test_case.agreement[i]), 4)}
               for i, photo_id in enumerate(idx)]
    result = {'selected': selected, 'settings': settings, 'validation': validation,
              'risk_validation': {s: audit_row_metrics(cases[s], pred[s]) for s in checks},
              'high_risk_test_count': count,
              'high_risk_test_low_support': int(((forecast[high_risk, 3] > 4.2) |
                                                  (forecast[high_risk, 4] < 12)).sum()),
              'high_risk_kind_counts': {label: int((test_case.kind[high_risk] == k).sum())
                                        for k, label in enumerate(labels)}}
    if selected is not None:
        config = settings[selected]
        ordering = decision(test_case, forecast, config)
        use = test.species.eq(species)
        output.loc[use, 'predictions'] = output.loc[use, 'id'].map(
            pd.Series([' '.join(row) for row in ordering], index=idx))
        result['changed_test_top1'] = int((ordering[:, 0] != test_case.case.before[:, 0]).sum())
        result['paired_95_percent_intervals'] = {s: paired_interval(
            cases[s].case, decision(cases[s], pred[s], config)) for s in checks}
    print(species, selected, result['risk_validation'], flush=True)
    return result, records


if __name__ == '__main__':
    train, test, frame, x = load()
    prepare(train, frame, x)
    baseline = pd.read_csv(ROOT / REFERENCE)
    output = baseline.copy()
    report = {'reference': REFERENCE, 'official_test_labels_used': False, 'species': {}}
    rows = []
    for sp in SPLITS:
        report['species'][sp], records = run(train, test, frame, x, sp, baseline, output)
        rows.extend(records)
    assert len(rows) == len(test) and len({r['id'] for r in rows}) == len(test)
    verify_submission(output, test, train)
    assert set(output.id).isdisjoint(train.id)
    if not output.equals(baseline):
        report['candidate'] = 'submission_transfer_audit.csv'
        output.to_csv(ROOT / report['candidate'], index=False)
    (ROOT / 'transfer_audit_rows.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    (ROOT / 'transfer_audit_results.json').write_text(json.dumps(report, indent=2) + '\n')
