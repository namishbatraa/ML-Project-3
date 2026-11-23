"""Fit a listwise ensemble over the current catalog and independent alternatives."""
import argparse
import json

import numpy as np
import pandas as pd

from catalog_counterfactual import SECONDARY
from collaborative_ranker import CACHE as ARCHIVED, REFERENCE, evidence, joint_retrieval
from episodic_ranker import anchor_novelty, placement
from gallery_adaptation import domain_columns
from gallery_match_probability import CACHE as PHOTO
from gallery_metric_modes import TEST_LIKE_SEED
from known_identity_head import UNKNOWN
from multi_retrieval import CACHE as RETRIEVAL
from portfolio_cases import CandidateCase, OTHER, extra_arrays
from portfolio_ranker import evaluate, fit_models, forecasts, joined, paired_interval, rank, scores_by_identity
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import SPLITS
from verify_query_rank import blocks
from wildlife import ROOT, load


def build(train, frame, features, species, seed):
    gallery = joint_retrieval(train, frame, features, species, seed)
    incumbent, conditional, open_, scores, observed, names = evidence(species, seed, gallery)
    q = gallery['query']
    forecast = read(ARCHIVED / f'{species}_{seed}.npz')
    other = read(RETRIEVAL / f'{species}_{seed}.npz')
    photo = read(PHOTO / f'{species}_{seed}.npz')
    assert np.array_equal(q, photo['query']) and np.array_equal(names, photo['names'])
    assert np.array_equal(q, other['query'][blocks(other)[:-1]])
    where = placement(incumbent.before)
    open_ = anchor_novelty(conditional, open_, where)
    joint = conditional * (1. - open_[:, None])
    geometry = extra_arrays(species, seed, len(q), names, frame.identity.to_numpy())
    ranked = np.argsort(-scores, axis=1, kind='stable')
    ranks = np.argsort(ranked, axis=1, kind='stable')
    best = scores.max(axis=1)
    full = photo['X']
    recent = domain_columns(other)[:, [0, 1, 3, 4, 18, 22, 23, -3, -2, -1]]
    context = np.column_stack([open_, where, conditional.max(axis=1), best.mean(axis=1), recent])
    geometry = np.log1p(np.maximum(geometry, 0.))
    pack = {k: [] for k in ('X', 'y', 'groups', 'query', 'names', 'offset')}
    new_candidate_counts = 0
    truly_new = 0
    for i, (start, end) in enumerate(zip(forecast['span'][:-1], forecast['span'][1:])):
        previous = forecast['names'][start:end]
        previous_known = previous[(previous != UNKNOWN) & (previous != OTHER)]
        prior_ids = np.searchsorted(names, previous_known)
        proposals = np.unique(np.r_[prior_ids, ranked[i, :5].ravel()])
        listed = incumbent.before[i] != UNKNOWN
        columns = np.searchsorted(names, incumbent.before[i, listed])
        proposals = np.union1d(proposals, columns)
        added = ~np.isin(proposals, prior_ids)
        new_candidate_counts += int(added.sum())
        labels = np.r_[names[proposals], [UNKNOWN, OTHER]]
        expected = np.maximum(np.r_[joint[i, proposals], open_[i],
                                    max(0., 1. - open_[i] - joint[i, proposals].sum())], 1e-8)
        expected /= expected.sum()
        exact = incumbent.target[i]
        target = exact if exact in labels else OTHER
        truly_new += int(incumbent.known[i] and np.any(names[proposals[added]] == exact))
        prior_rank = np.full(len(proposals), 6., dtype=np.float32)
        prior_rank[np.searchsorted(proposals, columns)] = np.flatnonzero(listed)
        j = proposals
        channels = np.column_stack([
            scores[i, j], scores[i, j] - best[i], np.log1p(ranks[i, j]),
            (ranks[i, j] < 3).sum(axis=1), (ranks[i, j] < 6).sum(axis=1),
            full[i, j], full[i, j] - full[i].max(axis=0), geometry[i, j],
            observed[i, j], prior_rank, added,
        ])
        extra = np.full((len(labels), channels.shape[1]), np.nan, dtype=np.float32)
        extra[:len(j)] = channels
        predictors = np.column_stack([
            extra, expected, np.log(expected), labels == UNKNOWN, labels == OTHER,
            np.broadcast_to(context[i], (len(labels), context.shape[1])),
        ])
        for k, value in (
            ('X', predictors.astype(np.float32)), ('y', labels == target),
            ('names', labels), ('groups', np.repeat(incumbent.groups[i], len(labels))),
            ('query', np.full(len(labels), q[i])), ('offset', np.log(expected).astype(np.float32)),
        ):
            pack[k].append(value)
    packed = {k: np.concatenate(value) for k, value in pack.items()}
    case = CandidateCase(packed, np.exp(packed['offset']), incumbent.weights, incumbent.before, q,
                         incumbent.target, incumbent.groups, incumbent.known)
    details = {'rows': len(q), 'additional_candidates': new_candidate_counts,
               'true_known_identities_added': truly_new}
    return case, details


def run(train, test, frame, x, species, submission):
    development = SPLITS[species]
    checks = (*development, TEST_LIKE_SEED, SECONDARY[species])
    records, coverage = {}, {}
    for s in checks:
        records[s], coverage[s] = build(train, frame, x, species, s)
        print(species, s, coverage[s], flush=True)
    fitting = [(records[s], 1.) for s in development]
    groups = train.loc[train.species == species, 'identity'].to_numpy()
    predictions = scores_by_identity(records, fitting, checks, groups)
    print(species, 'identity-held-out ensemble estimates ready', flush=True)
    options = [(m, w, t, gate) for m in ('linear', 'trees', 'listwise', 'ensemble')
               for w in (.16, .35, .63) for t in (.0, .009, .025, .05) for gate in ('joint', 'keep_novelty')]

    def assess(s, setting):
        return evaluate(records[s], rank(records[s], predictions[s], setting))

    def quality(setting):
        score = [assess(s, setting) for s in development]
        delta = [m['candidate'] - m['baseline'] for m in score]
        return .57 * np.mean([m['weighted_gain'] for m in score]) + .43 * np.mean(delta) + .65 * min(delta)

    setting = {gate: max((o for o in options if o[-1] == gate), key=quality)
               for gate in ('joint', 'keep_novelty')}
    checked = {m: {s: assess(s, params) for s in checks} for m, params in setting.items()}
    available = [m for m, scores in checked.items() if all(
        a['candidate'] >= a['baseline'] - .5 / a['queries'] for a in scores.values()) and all(
            scores[s]['candidate'] > scores[s]['baseline'] and scores[s]['weighted_gain'] > 0
            for s in (TEST_LIKE_SEED, SECONDARY[species]))]
    selected = max(available, key=lambda s: quality(setting[s])) if available else None
    result = {'selected': selected, 'settings': setting, 'validation': checked, 'coverage': coverage}
    if selected:
        params = setting[selected]
        actual, _ = build(train, frame, x, species, 'test')
        data, weights = joined(fitting)
        scores = {key: np.full(len(actual.prior), np.nan, dtype=np.float32)
                  for key in ('linear', 'trees', 'listwise')}
        forecasts(fit_models(data, weights, None), actual, None, scores)
        scores['ensemble'] = .42 * scores['linear'] + .31 * scores['trees'] + .27 * scores['listwise']
        assert all(np.isfinite(score).all() for score in scores.values())
        proposed = rank(actual, scores, params)
        ids = frame.iloc[actual.queries].id
        mask = test.species.eq(species)
        submission.loc[mask, 'predictions'] = submission.loc[mask, 'id'].map(
            pd.Series([' '.join(row) for row in proposed], index=ids))
        result['first_changes'] = int((actual.before[:, 0] != proposed[:, 0]).sum())
        result['paired_95_percent_intervals'] = {
            s: paired_interval(records[s], rank(records[s], predictions[s], params))
            for s in (TEST_LIKE_SEED, SECONDARY[species])}
    print(species, selected, setting, flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPLITS)
    args = parser.parse_args()
    train, test, frame, x = load()
    original = pd.read_csv(ROOT / REFERENCE)
    revised = original.copy()
    report = {'reference': REFERENCE, 'species': {}, 'test_rows': len(test)}
    for s in ([args.species] if args.species else SPLITS):
        report['species'][s] = run(train, test, frame, x, s, revised)
    verify_submission(revised, test, train)
    assert set(revised.id).isdisjoint(train.id)
    suffix = f'_{args.species}' if args.species else ''
    if not revised.equals(original):
        report['candidate'] = f'submission_expanded_portfolio{suffix}.csv'
        revised.to_csv(ROOT / report['candidate'], index=False)
    (ROOT / f'expanded_portfolio_results{suffix}.json').write_text(json.dumps(report, indent=2) + '\n')
