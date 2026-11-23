"""Choose between independently adapted gallery rankings by their expected MAP@5 gain."""
import argparse
import json

import numpy as np
import pandas as pd

from catalog_counterfactual import SECONDARY
from episodic_ranker import anchor, anchor_novelty, placement
from gallery_metric_modes import TEST_LIKE_SEED
from known_identity_head import UNKNOWN
from latest_portfolio_forecasts import prepare
from mixture_gallery_em import components, mixture_difference, previous_reference
from portfolio_ranker import evaluate, paired_interval
from pose_rank_pipeline import verify_submission
from query_link_arbitration import Case, make_predictions, revise
from query_residual_metric import scores as residuals
from retrieval_refinement import SPLITS
from soft_gallery_em import make, proposal, revision
from wildlife import ROOT, load


REFERENCE = 'submission_query_residual_metric.csv'


def case_for(train, frame, x, species, seed, primary, metric):
    current = previous_reference(make(train, frame, x, species, seed), seed, primary)
    key = metric['settings'][metric['selected']] if metric['selected'] else None
    changes = residuals(current, key[0] if key else .54)
    if metric['selected']:
        baseline = revision(current, changes, *key[1:])
        if seed != 'test':
            score = evaluate(current.case, baseline)['candidate']
            wanted = metric['validation'][metric['selected']][str(seed)]['candidate']
            assert np.isclose(score, wanted, atol=1e-10, rtol=0)
        current.case.before = baseline
        current.prior = anchor((None, None, None, None, None, None, current.prior, current.names), baseline)
        current.novelty = anchor_novelty(current.prior, current.novelty, placement(baseline))
    baseline = current.case.before
    g = proposal(current, .50, 4.0)
    aspect = mixture_difference(current, *components(current, 'appearance'), .50, 4.2)
    view = mixture_difference(current, *components(current, 'view'), .50, 4.2)
    mixture = np.stack([g[:, :, 0], g[:, :, 2], aspect[:, :, 2], view[:, :, 1], changes[:, :, 0],
                        changes[:, :, 2], .35 * aspect[:, :, 2] + .35 * g[:, :, 0] + .30 * changes[:, :, 2]], axis=2)
    layouts = [
        (0, 7., 'known', 0.), (1, 5., 'known', 0.), (2, 8., 'known', 0.),
        (3, 5.5, 'known', 0.), (4, 5., 'known', 0.), (5, 5., 'known', 0.),
        (6, 6.5, 'known', 0.), (0, 6., 'calibrated', .12), (2, 6., 'calibrated', .12),
        (6, 6.5, 'calibrated', .12),
    ]
    predictions = np.stack([revision(current, mixture, *layout) for layout in layouts], axis=1)

    first = np.where(baseline[:, 0] == UNKNOWN, baseline[:, 1], baseline[:, 0])
    leader = np.searchsorted(current.names, first)
    ranks = placement(baseline)
    observed = np.stack([(current.qview[:, None] == current.gview[current.labels == i]).any(axis=1)
                         for i in range(len(current.names))], axis=1)
    credit = 1. / np.arange(1, 6)
    base_score = (baseline == current.case.target[:, None]) @ credit
    disagreement = np.sum(predictions != baseline[:, None], axis=2)
    attributes, orders, owners, gain = [], [], [], []
    unique = np.eye(len(layouts), dtype=np.float32)
    for i, base in enumerate(baseline):
        for j in np.flatnonzero(disagreement[i]):
            order = predictions[i, j]
            k = int(np.searchsorted(current.names, order[1] if order[0] == UNKNOWN else order[0]))
            actually_moved = order != base
            label = current.case.target[i]
            step = mixture[i, k] - mixture[i, leader[i]]
            simultaneous = (predictions[i] == order).all(axis=1).sum()
            # Keep independent signals attached to the specific rank edit,
            # rather than averaging over all classes for the entire query.
            slot = np.flatnonzero(actually_moved)
            affected = order[slot]
            named = affected[affected != UNKNOWN]
            cols = np.searchsorted(current.names, named)
            strongest = mixture[i, cols].mean(axis=0) if len(cols) else np.zeros(mixture.shape[2])
            novelty_moved = np.any((order == UNKNOWN) != (base == UNKNOWN))
            features_ = np.r_[unique[j], mixture[i, k], step, strongest, simultaneous,
                              current.prior[i, k], current.prior[i, leader[i]], current.novelty[i],
                              observed[i, k], observed[i, leader[i]], ranks[i], slot[0], len(slot),
                              order[0] != base[0], int(layouts[j][2] != 'known'), novelty_moved]
            attributes.append(features_)
            orders.append(order)
            owners.append(i)
            gain.append(float((order == label) @ credit - base_score[i]))
    row = np.asarray(owners, dtype=np.int32)
    fold_data = {'X': current.prior[:, :1], 'groups': current.case.groups, 'y': current.case.known}
    values = Case((fold_data, {'groups': current.case.groups}), baseline, current.case.target, np.asarray(orders),
                  np.asarray(attributes, dtype=np.float32), row, row.copy(), np.asarray(gain), current.case.weights, {})
    return current, values


def run(train, test, frame, x, species, output, primary, metric):
    dev = SPLITS[species]
    hold = (TEST_LIKE_SEED, SECONDARY[species])
    checks = (*dev, *hold)
    records = {s: case_for(train, frame, x, species, s, primary, metric) for s in checks}
    print(species, 'revisions', {s: len(c[1].gain) for s, c in records.items()}, flush=True)
    predictions = {s: make_predictions([records[j][1] for j in dev if j != s], records[s][1], s, species)
                   for s in checks}
    options = [(m, f, mode) for m in ('ridge', 'trees', 'ensemble') for f in (.002, .008, .019, .035, .055)
               for mode in ('joint', 'preserve_novelty')]

    def rank(s, setting):
        m, floor, mode = setting
        options = predictions[s]
        if mode == 'preserve_novelty':
            options = {k: np.where(records[s][1].info[:, -1] == 0, v, -np.inf) for k, v in options.items()}
        return revise(records[s][1], options, (m, floor), 'joint')

    def metrics(s, setting):
        return evaluate(records[s][0].case, rank(s, setting))

    def merit(setting):
        scores = [metrics(s, setting) for s in dev]
        changes = [a['candidate'] - a['baseline'] for a in scores]
        return .62 * np.mean([a['weighted_gain'] for a in scores]) + .38 * np.mean(changes) + .62 * min(changes)

    settings = {m: max([p for p in options if p[-1] == m], key=merit) for m in ('joint', 'preserve_novelty')}
    validation = {m: {s: metrics(s, params) for s in checks} for m, params in settings.items()}
    accepted = [m for m, rows in validation.items() if all(
        v['candidate'] >= v['baseline'] - .5 / v['queries'] for v in rows.values()) and all(
        rows[s]['candidate'] > rows[s]['baseline'] and rows[s]['weighted_gain'] > 0. for s in hold)]
    selected = max(accepted, key=lambda m: merit(settings[m])) if accepted else None
    report = {'selected': selected, 'settings': settings, 'validation': validation}
    if selected:
        m, floor, mode = settings[selected]
        actual, candidate = case_for(train, frame, x, species, 'test', primary, metric)
        forecasts = make_predictions([records[s][1] for s in dev], candidate, 'test', species)
        if mode == 'preserve_novelty':
            forecasts = {k: np.where(candidate.info[:, -1] == 0, v, -np.inf) for k, v in forecasts.items()}
        final = revise(candidate, forecasts, (m, floor), 'joint')
        ids = frame.iloc[actual.ids].id
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(r) for r in actual.case.before])
        rows = test.species.eq(species)
        output.loc[rows, 'predictions'] = output.loc[rows, 'id'].map(pd.Series([' '.join(r) for r in final], index=ids))
        report['test_first_changes'] = int((actual.case.before[:, 0] != final[:, 0]).sum())
        report['paired_95_percent_intervals'] = {
            s: paired_interval(records[s][0].case, rank(s, settings[selected])) for s in hold}
    print(species, selected, settings, flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPLITS)
    args = parser.parse_args()
    train, test, frame, features = load()
    prepare(train, frame, features)
    prior = json.loads((ROOT / 'soft_gallery_em_results.json').read_text())['species']
    metric = json.loads((ROOT / 'query_residual_metric_results.json').read_text())['species']
    previous = pd.read_csv(ROOT / REFERENCE)
    output = previous.copy()
    report = {'reference': REFERENCE, 'test_rows': len(test), 'species': {}}
    for s in ([args.species] if args.species else SPLITS):
        report['species'][s] = run(train, test, frame, features, s, output, prior[s], metric[s])
    verify_submission(output, test, train)
    assert set(output.id).isdisjoint(train.id)
    suffix = f'_{args.species}' if args.species else ''
    if not output.equals(previous):
        report['candidate'] = f'submission_adaptive_gallery_router{suffix}.csv'
        output.to_csv(ROOT / report['candidate'], index=False)
    (ROOT / f'adaptive_gallery_router_results{suffix}.json').write_text(json.dumps(report, indent=2) + '\n')
