"""Learn when the top known match should swap places with the unseen label."""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from catalog_counterfactual import SECONDARY
from collaborative_ranker import REFERENCE, evidence, joint_retrieval
from episodic_ranker import anchor_novelty, placement
from gallery_adaptation import domain_columns
from gallery_match_probability import CACHE as PHOTO
from gallery_metric_modes import TEST_LIKE_SEED
from known_identity_head import UNKNOWN
from listwise_mlp import FeatureScale
from multi_retrieval import CACHE as RETRIEVAL
from portfolio_cases import extra_arrays
from portfolio_ranker import evaluate, paired_interval
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import SPLITS
from verify_query_rank import blocks
from wildlife import ROOT, load


def table(train, frame, features, species, seed):
    gallery = joint_retrieval(train, frame, features, species, seed)
    case, prior, novel, expert, seen, names = evidence(species, seed, gallery)
    query = gallery['query']
    r = np.arange(len(query))
    position = placement(case.before)
    first = case.before[r, np.where(position == 0, 1, 0)]
    known = np.searchsorted(names, first)
    assert np.array_equal(names[known], first)
    valid = position < 2
    photo = read(PHOTO / f'{species}_{seed}.npz')
    assert np.array_equal(photo['query'], query) and np.array_equal(photo['names'], names)
    local = extra_arrays(species, seed, len(query), names, frame.identity.to_numpy())
    partner = read(RETRIEVAL / f'{species}_{seed}.npz')
    assert np.array_equal(partner['query'][blocks(partner)[:-1]], query)

    # The old rankings already express helpful priors. Retain independent
    # descriptor evidence at the exact known identity taking part in the swap.
    normalized_novel = anchor_novelty(prior, novel, position)
    known_mass = prior[r, known] * (1. - normalized_novel)
    relative = known_mass / np.maximum(known_mass + normalized_novel, 1e-6)
    voice = expert[r, known]
    difference = voice - expert.max(axis=1)
    rank = np.sum(expert > voice[:, None, :], axis=1)
    groups = (slice(0, 2), slice(2, 4), slice(4, 6), slice(6, 9))
    agree = np.column_stack([(rank[:, block] < 4).any(axis=1) for block in groups]).sum(axis=1)
    photo_score = photo['X'][r, known]
    photo_difference = photo_score - photo['X'].max(axis=1)
    context = domain_columns(partner)[:, [0, 1, 3, 4, 18, 22, 23, -3, -2, -1]]
    X = np.column_stack([voice, difference, np.log1p(rank), agree, photo_score, photo_difference,
                         np.log1p(np.maximum(local[r, known], 0.)),
                         prior[r, known], normalized_novel, novel, relative, position, context,
                         seen[r, known], np.log1p((partner['links'] > .93).sum(axis=1))]).astype(np.float32)
    target = case.target == first
    eligible = valid & (target | (case.target == UNKNOWN))
    return SimpleNamespace(case=case, X=X, valid=valid, eligible=eligible, target=target, votes=agree,
                           relative=relative, position=position, query=query)


def fit(data, omitted):
    masks = [d.eligible if omitted is None else d.eligible & ~np.isin(d.case.groups, omitted) for d in data]
    rows = np.concatenate([d.X[t] for d, t in zip(data, masks)])
    target = np.concatenate([d.target[t] for d, t in zip(data, masks)])
    weight = np.concatenate([d.case.weights[t] for d, t in zip(data, masks)])
    scaling = FeatureScale().fit(rows)
    logistic = LogisticRegression(C=.02, max_iter=240)
    logistic.fit(scaling.transform(rows), target, sample_weight=weight)
    tree = HistGradientBoostingClassifier(max_iter=93, max_leaf_nodes=9, min_samples_leaf=43,
                                          l2_regularization=19., learning_rate=.055, random_state=7117)
    tree.fit(rows, target, sample_weight=weight)
    return scaling, logistic, tree


def predict(model, x):
    scale, logistic, tree = model
    a = logistic.predict_proba(scale.transform(x))[:, 1]
    b = tree.predict_proba(x)[:, 1]
    return {'logistic': a, 'trees': b, 'ensemble': .52 * a + .48 * b}


def infer(cases, development, group):
    scores = {s: {k: np.full(len(c.X), np.nan) for k in ('logistic', 'trees', 'ensemble')}
              for s, c in cases.items()}
    for _, rows in GroupKFold(4).split(group, groups=group):
        excluded = np.unique(group[rows])
        model = fit([cases[s] for s in development], excluded)
        for s, c in cases.items():
            mask = np.isin(c.case.groups, excluded)
            if mask.any():
                for k, p in predict(model, c.X[mask]).items():
                    scores[s][k][mask] = p
    assert all(np.isfinite(p).all() for fold in scores.values() for p in fold.values())
    return scores


def swap(case, votes, option):
    expert, fraction, floor, consensus, allowed = option
    p = fraction * votes[expert] + (1. - fraction) * case.relative
    go_known = (case.position == 0) & (p > floor) & (case.votes >= consensus)
    go_novel = (case.position == 1) & (p < 1. - floor) & (case.votes <= 4 - consensus)
    if allowed == 'known':
        change = go_known
    elif allowed == 'novel':
        change = go_novel
    else:
        change = go_known | go_novel
    result = case.case.before.copy()
    result[change, :2] = case.case.before[change, :2][:, ::-1]
    return result


def run(train, test, frame, features, species, result):
    development = SPLITS[species]
    checks = (*development, TEST_LIKE_SEED, SECONDARY[species])
    group = train.loc[train.species == species, 'identity'].to_numpy()
    cases = {s: table(train, frame, features, species, s) for s in checks}
    scores = infer(cases, development, group)
    settings = [(m, w, p, votes, direction)
                for m in ('logistic', 'trees', 'ensemble') for w in (.43, .70, 1.)
                for p in (.53, .58, .66, .74) for votes in (0, 2, 3)
                for direction in ('both', 'known', 'novel')]

    def assess(s, opt):
        return evaluate(cases[s].case, swap(cases[s], scores[s], opt))

    def merit(opt):
        values = [assess(s, opt) for s in development]
        changes = [x['candidate'] - x['baseline'] for x in values]
        return .60 * np.mean([x['weighted_gain'] for x in values]) + .40 * np.mean(changes) + .65 * min(changes)

    best = {family: max([p for p in settings if p[-1] == family], key=merit)
            for family in ('both', 'known', 'novel')}
    values = {family: {s: assess(s, opt) for s in checks} for family, opt in best.items()}
    accepted = [f for f, z in values.items() if all(
        q['candidate'] >= q['baseline'] - .5 / q['queries'] for q in z.values()) and all(
            z[s]['candidate'] > z[s]['baseline'] and z[s]['weighted_gain'] > 0 for s in (TEST_LIKE_SEED, SECONDARY[species]))]
    selected = max(accepted, key=lambda family: merit(best[family])) if accepted else None
    report = {'selected': selected, 'settings': best, 'validation': values}
    if selected:
        policy = best[selected]
        actual = table(train, frame, features, species, 'test')
        model = fit([cases[s] for s in development], None)
        rows = swap(actual, predict(model, actual.X), policy)
        ids = frame.iloc[actual.query].id
        mask = test.species.eq(species)
        result.loc[mask, 'predictions'] = result.loc[mask, 'id'].map(pd.Series([' '.join(r) for r in rows], index=ids))
        report['test_first_changes'] = int((actual.case.before[:, 0] != rows[:, 0]).sum())
        report['paired_95_percent_intervals'] = {
            s: paired_interval(cases[s].case, swap(cases[s], scores[s], policy))
            for s in (TEST_LIKE_SEED, SECONDARY[species])}
    print(species, selected, best, flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPLITS)
    args = parser.parse_args()
    train, test, frame, x = load()
    previous = pd.read_csv(ROOT / REFERENCE)
    result = previous.copy()
    report = {'reference': REFERENCE, 'species': {}, 'test_rows': len(test)}
    for sp in ([args.species] if args.species else SPLITS):
        report['species'][sp] = run(train, test, frame, x, sp, result)
    verify_submission(result, test, train)
    assert set(result.id).isdisjoint(train.id)
    suffix = f'_{args.species}' if args.species else ''
    if not result.equals(previous):
        report['candidate'] = f'submission_ensemble_novelty_duel{suffix}.csv'
        result.to_csv(ROOT / report['candidate'], index=False)
    (ROOT / f'ensemble_novelty_duel_results{suffix}.json').write_text(json.dumps(report, indent=2) + '\n')
