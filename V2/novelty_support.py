"""Calibrate the leading known identity versus new_individual."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from catalog_counterfactual import CACHE as CATALOG, SECONDARY
from collaborative_ranker import evidence
from episodic_ranker import anchor_novelty, placement
from gallery_match_probability import CACHE as PHOTO
from gallery_metric_modes import TEST_LIKE_SEED
from known_identity_head import UNKNOWN
from latest_portfolio_forecasts import CACHE as BASE, REFERENCE, prepare
from pair_density_audit import retrieve
from portfolio_ranker import evaluate, paired_interval
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import SPLITS
from wildlife import ROOT, load


def features(train, frame, x, species, seed):
    pair = retrieve(train, frame, x, species, seed)
    with np.load(CATALOG / f'{species}_{seed}.npz', allow_pickle=False) as saved:
        context, catalog_query = saved['X'], saved['query']
    photo = read(PHOTO / f'{species}_{seed}.npz')
    query = pair['query']
    assert np.array_equal(query, catalog_query) and np.array_equal(query, photo['query'])
    assert np.array_equal(pair['names'], photo['names'])
    case, known, prior, _, observed, names = evidence(species, seed, pair, BASE)
    pos = placement(case.before)
    row = np.arange(len(query))
    rival = case.before[row, (pos == 0).astype(int)]
    col = np.searchsorted(names, rival)
    assert np.array_equal(names[col], rival)
    anchored = anchor_novelty(known, prior, pos)
    leader = known[row, col]
    ratio = ((1 - anchored) * leader) / ((1 - anchored) * leader + anchored)

    def support(values):
        rank = np.sort(values, axis=1)
        champion = values[row, col]
        floor = rank[:, int(.90 * (rank.shape[1] - 1))]
        other = np.where(champion == rank[:, -1], rank[:, -2], rank[:, -1])
        return np.column_stack([champion, champion - other, champion - floor])

    # Ratios compare the nominated identity against other animals in the
    # same gallery, so gallery-wide shifts in similarity do not dominate.
    pair_support = support(pair['X'])
    positive_experts = (pair_support[:, 6:12] > 0).sum(axis=1)
    X = np.column_stack([ratio, anchored, prior, leader, observed[row, col],
                         pair_support, support(photo['X']),
                         context[:, :40]]).astype(np.float32)
    data = {'case': case, 'X': X, 'query': query, 'pos': pos, 'ratio': ratio,
            'observed': observed[row, col], 'positive_experts': positive_experts,
            'target': case.target == rival, 'eligible': (case.target == rival) | (case.target == UNKNOWN)}
    assert np.isfinite(X).all()
    return SimpleNamespace(**data, known=known, names=names)


def fit(cases, excluded):
    use = [c.eligible & ~np.isin(c.case.groups, excluded) for c in cases]
    values = np.concatenate([c.X[m] for c, m in zip(cases, use)])
    y = np.concatenate([c.target[m] for c, m in zip(cases, use)])
    weight = np.concatenate([c.case.weights[m] for c, m in zip(cases, use)])
    scaler = StandardScaler().fit(values)
    linear = LogisticRegression(C=.024, max_iter=200).fit(
        scaler.transform(values).clip(-7, 7), y, sample_weight=weight)
    trees = HistGradientBoostingClassifier(max_iter=105, learning_rate=.06, max_leaf_nodes=9,
                                          min_samples_leaf=38, l2_regularization=18.)
    trees.fit(values, y, sample_weight=weight)
    return scaler, linear, trees


def predict(models, values):
    scale, linear, trees = models
    a = linear.predict_proba(scale.transform(values).clip(-7, 7))[:, 1]
    b = trees.predict_proba(values)[:, 1]
    return np.column_stack([a, b, .5 * (a + b)])


def revise(data, p, setting):
    model, mix, threshold, direction, depth, scope = setting
    p = (1 - mix) * data.ratio + mix * p[:, model]
    known_first = (data.pos == 0) & (p > threshold)
    unseen_first = (data.pos > 0) & (data.pos <= depth) & (p < 1 - threshold)
    if scope == 'cross_view':
        known_first &= ~data.observed
        unseen_first &= ~data.observed
    if scope == 'agreement':
        known_first &= data.positive_experts >= 3
        unseen_first &= data.positive_experts < 3
    result = data.case.before.copy()
    if direction != 'unknown':
        result[known_first, :2] = result[known_first, :2][:, ::-1]
    if direction != 'known':
        copy = result[unseen_first].copy()
        positions = data.pos[unseen_first]
        for position in range(1, depth + 1):
            rows = positions == position
            copy[rows, :position + 1] = np.roll(copy[rows, :position + 1], 1, axis=1)
        result[unseen_first] = copy
    return result


def run(train, test, frame, x, species, output):
    dev = SPLITS[species]
    checks = (TEST_LIKE_SEED, SECONDARY[species])
    data = {s: features(train, frame, x, species, s) for s in (*dev, *checks)}
    source = [data[s] for s in dev]
    groups = np.unique(train.loc[train.species.eq(species), 'identity'].to_numpy())
    predictions = {s: np.full((len(data[s].query), 3), np.nan) for s in data}
    for _, indices in GroupKFold(4).split(groups, groups=groups):
        excluded = groups[indices]
        model = fit(source, excluded)
        for s, case in data.items():
            m = np.isin(case.case.groups, excluded)
            if m.any():
                predictions[s][m] = predict(model, case.X[m])
    assert all(np.isfinite(p).all() for p in predictions.values())

    def metrics(seed, setting):
        case = data[seed]
        return evaluate(case.case, revise(case, predictions[seed], setting))

    def merit(setting):
        scores = [metrics(s, setting) for s in dev]
        gains = [m['candidate'] - m['baseline'] for m in scores]
        return .65 * np.mean(gains) + .35 * np.mean([m['weighted_gain'] for m in scores]) + .65 * min(gains)

    settings = {}
    for scope in ('all', 'cross_view', 'agreement'):
        for direction in ('unknown', 'known', 'both'):
            options = [(channel, mix, threshold, direction, depth, scope)
                       for channel in range(3) for mix in (.35, .65, 1.)
                       for threshold in (.52, .57, .64, .74)
                       for depth in ((1,) if direction == 'known' else (1, 2, 4))]
            settings[f'{scope}_{direction}'] = max(options, key=merit)
    validation = {name: {seed: metrics(seed, setting) for seed in data}
                  for name, setting in settings.items()}
    accepted = [name for name, rows in validation.items() if
                all(rows[s]['candidate'] > rows[s]['baseline'] and rows[s]['weighted_gain'] > 0 for s in checks) and
                all(rows[s]['candidate'] >= rows[s]['baseline'] - .5 / rows[s]['queries'] for s in dev)]
    selected = max(accepted, key=lambda name: merit(settings[name]), default=None)
    report = {'settings': settings, 'selected': selected, 'validation': validation}
    if selected:
        official = features(train, frame, x, species, 'test')
        o = revise(official, predict(fit(source, []), official.X), settings[selected])
        ids = frame.iloc[official.query].id
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'],
                              [' '.join(r) for r in official.case.before])
        use = test.species.eq(species)
        output.loc[use, 'predictions'] = output.loc[use, 'id'].map(pd.Series([' '.join(r) for r in o], index=ids))
        report['changed_test_top1'] = int((o[:, 0] != official.case.before[:, 0]).sum())
        report['paired_95_percent_intervals'] = {
            s: paired_interval(data[s].case, revise(data[s], predictions[s], settings[selected])) for s in checks}
    print(species, selected, settings, flush=True)
    return report


if __name__ == '__main__':
    train, test, frame, x = load()
    prepare(train, frame, x)
    original = pd.read_csv(ROOT / REFERENCE)
    output = original.copy()
    report = {'reference': REFERENCE, 'species': {
        s: run(train, test, frame, x, s, output) for s in SPLITS}}
    verify_submission(output, test, train)
    assert set(output.id).isdisjoint(train.id)
    if not output.equals(original):
        report['candidate'] = 'submission_novelty_support.csv'
        output.to_csv(ROOT / report['candidate'], index=False)
    (ROOT / 'novelty_support_results.json').write_text(json.dumps(report, indent=2) + '\n')
