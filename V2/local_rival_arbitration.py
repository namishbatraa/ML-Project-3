"""Learn when a direct local discriminant justifies promoting a rival identity."""
import argparse
from functools import lru_cache
import json

import numpy as np
import pandas as pd

from catalog_counterfactual import SECONDARY
from collaborative_ranker import evidence
from cross_view_specialists import features as specialists
from gallery_metric_modes import TEST_LIKE_SEED, gallery_space
from identity_likelihood import viewpoint_groups
from known_identity_head import UNKNOWN
from latest_portfolio_forecasts import CACHE, REFERENCE, prepare
from local_class_discriminants import solve_direction, summaries
from portfolio_ranker import evaluate, paired_interval
from pose_rank_pipeline import verify_submission
from query_link_arbitration import Case, make_predictions, revise
from retrieval_refinement import SPLITS
from sift_arbitration import move
from sift_query_links import catalog_split
from wildlife import ROOT, load


def comparisons(train, frame, x, species, seed):
    source = specialists(train, frame, x, species, seed)
    gallery, query = catalog_split(train, frame, species, seed)
    names, label = np.unique(frame.iloc[gallery].identity.to_numpy(), return_inverse=True)
    assert np.array_equal(names, source['names']) and np.array_equal(query, source['query'])
    before, prior, novelty, evidence_, seen, _ = evidence(species, seed, source, CACHE)
    g, q = gallery_space(x, gallery, query, label)
    views = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    pooled = summaries(g, label, views[gallery], len(names))
    votes = np.argsort(-evidence_, axis=1, kind='stable')
    placement = np.argsort(votes, axis=1, kind='stable')
    credit = 1. / np.arange(1, 6)
    starting = (before.before == before.target[:, None]) @ credit

    @lru_cache(maxsize=18000)
    def fit_pair(left, right, view):
        ml, rl, sl = pooled[left]
        mr, rr, sr = pooled[right]
        scatter = np.vstack([rl, rr])
        contrast = ml - mr
        common_pose = view in sl and view in sr
        if common_pose:
            a, b = sl[view], sr[view]
        else:
            a, b = ml, mr
        return ((ml + mr) / 2., (a + b) / 2., solve_direction(scatter, contrast, .24),
                solve_direction(scatter, contrast, .075), solve_direction(scatter, a - b, .24))

    results, attributes, gain, owners = [], [], [], []
    for i, previous in enumerate(before.before):
        if prior[i].max() * (1. - novelty[i]) > .94:
            continue
        present = previous[previous != UNKNOWN]
        head = int(np.searchsorted(names, present[0]))
        options = np.unique(np.r_[np.searchsorted(names, present[1:]), votes[i, :2, [1, 4, 5, 6, 8]].ravel()])
        for peer in options[options != head]:
            midpoint, view_center, d1, d2, d3 = fit_pair(int(peer), head, views[query[i]])
            sep = np.r_[(q[i] - midpoint) @ d1, (q[i] - midpoint) @ d2, (q[i] - view_center) @ d3]
            ranking = move(previous, names[peer], 0)
            rank = np.flatnonzero(previous == names[peer])
            delta = float((ranking == before.target[i]) @ credit - starting[i])
            features = np.r_[sep, evidence_[i, peer], evidence_[i, peer] - evidence_[i, head],
                             np.log1p(placement[i, peer]), prior[i, peer], prior[i, head], novelty[i],
                             np.log(max(prior[i, peer], 1e-8) / max(prior[i, head], 1e-8)),
                             seen[i, peer], seen[i, head], int(rank[0]) if len(rank) else 5,
                             int(previous[0] == UNKNOWN), 0.]
            results.append(ranking)
            attributes.append(features)
            gain.append(delta)
            owners.append(i)
    rows = np.asarray(owners, dtype=np.int32)
    fold_data = {'X': prior[:, :1], 'groups': before.groups, 'y': before.known}
    case = Case((fold_data, {'groups': before.groups}), before.before, before.target, np.asarray(results),
                np.asarray(attributes, dtype=np.float32), rows, rows.copy(), np.asarray(gain),
                before.weights, {})
    return case, before, query


def run(train, test, frame, x, species, output):
    development = SPLITS[species]
    held = (TEST_LIKE_SEED, SECONDARY[species])
    seeds = (*development, *held)
    cases = {s: comparisons(train, frame, x, species, s) for s in seeds}
    print(species, 'direct rivals', {s: len(t[0].gain) for s, t in cases.items()}, flush=True)
    probability = {s: make_predictions([cases[k][0] for k in development if k != s], cases[s][0], s, species)
                   for s in seeds}
    policies = [(model, threshold) for model in ('ridge', 'trees', 'ensemble')
                for threshold in (.005, .014, .027, .048, .072)]

    def trial(s, setting):
        return evaluate(cases[s][1], revise(cases[s][0], probability[s], setting, 'preserve_novelty'))

    def merit(setting):
        scores = [trial(seed, setting) for seed in development]
        delta = [r['candidate'] - r['baseline'] for r in scores]
        return .65 * np.mean([r['weighted_gain'] for r in scores]) + .35 * np.mean(delta) + .55 * min(delta)

    selected = max(policies, key=merit)
    audit = {s: trial(s, selected) for s in seeds}
    okay = all(r['candidate'] >= r['baseline'] - .5 / r['queries'] for r in audit.values()) and all(
        audit[s]['candidate'] > audit[s]['baseline'] and audit[s]['weighted_gain'] > 0. for s in held)
    report = {'selected': okay, 'setting': selected, 'validation': audit}
    if okay:
        actual, before, query = comparisons(train, frame, x, species, 'test')
        estimate = make_predictions([cases[s][0] for s in development], actual, 'test', species)
        rows = revise(actual, estimate, selected, 'preserve_novelty')
        mask = test.species.eq(species)
        index = frame.iloc[query].id
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(pd.Series([' '.join(r) for r in rows], index=index))
        report['test_first_changes'] = int((rows[:, 0] != before.before[:, 0]).sum())
        report['paired_95_percent_intervals'] = {
            s: paired_interval(cases[s][1], revise(cases[s][0], probability[s], selected, 'preserve_novelty')) for s in held}
    print(species, okay, selected, flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPLITS)
    args = parser.parse_args()
    train, test, frame, x = load()
    prepare(train, frame, x)
    previous = pd.read_csv(ROOT / REFERENCE)
    output = previous.copy()
    report = {'reference': REFERENCE, 'species': {}}
    for s in ([args.species] if args.species else SPLITS):
        report['species'][s] = run(train, test, frame, x, s, output)
    verify_submission(output, test, train)
    assert set(output.id).isdisjoint(train.id)
    suffix = f'_{args.species}' if args.species else ''
    if not output.equals(previous):
        report['candidate'] = f'submission_local_rival{suffix}.csv'
        output.to_csv(ROOT / report['candidate'], index=False)
    (ROOT / f'local_rival_results{suffix}.json').write_text(json.dumps(report, indent=2) + '\n')
