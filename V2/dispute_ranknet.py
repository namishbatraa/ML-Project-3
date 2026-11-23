"""Learn comparative match evidence and reconcile it with anchored identity odds."""
import argparse
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier

from anchor_portfolio_forecasts import CACHE, REFERENCE, prepare
from catalog_counterfactual import SECONDARY
from collaborative_ranker import evidence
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
from retrieval_refinement import SPLITS, insert_novel
from sift_query_links import catalog_split
from verify_query_rank import blocks
from view_stable_ensemble import grouped
from wildlife import ROOT, load


@dataclass
class Disputes:
    reference: object
    candidates: np.ndarray
    proportions: np.ndarray
    features: np.ndarray
    context: np.ndarray
    query: np.ndarray


def table(train, frame, x, species, seed):
    pictures = grouped(train, frame, x, species, seed)
    base, known, novelty, z, seen, names = evidence(species, seed, pictures, CACHE)
    novelty = anchor_novelty(known, novelty, placement(base.before))
    photo = read(PHOTO / f'{species}_{seed}.npz')
    assert np.array_equal(photo['query'], pictures['query']) and np.array_equal(photo['names'], names)
    data = read(RETRIEVAL / f'{species}_{seed}.npz')
    assert np.array_equal(pictures['query'], data['query'][blocks(data)[:-1]])
    rs = np.argsort(-z, axis=1, kind='stable')
    family_rank = np.argsort(rs, axis=1, kind='stable')
    photo_score = photo['X'][:, :, [0, 1, 2, 3, 4, 5, 6, 8]]
    prior = known * (1. - novelty[:, None])
    shape = extra_arrays(species, seed, len(known), names, frame.identity.to_numpy())
    gallery, _ = catalog_split(train, frame, species, seed)
    counts = np.bincount(np.searchsorted(names, frame.iloc[gallery].identity), minlength=len(names))
    qcontext = domain_columns(data)[:, [0, 1, 3, 4, 18, 22, 23, -3, -2, -1]]
    context = np.column_stack([qcontext, novelty, known.max(axis=1), placement(base.before)]).astype(np.float32)
    tags, probability, features = [], [], []
    for i, row in enumerate(base.before):
        listed = row[row != UNKNOWN]
        published = np.searchsorted(names, listed)
        priorities = np.argsort(-known[i], kind='stable')[:5]
        who = np.unique(np.r_[published, priorities, rs[i, :2].ravel()])
        remaining = who[~np.isin(who, published)]
        count = (family_rank[i, remaining] < 3).sum(axis=1)
        tie = np.log1p(250 * known[i, remaining]) + .28 * count
        ordered = remaining[np.argsort(-tie, kind='stable')]
        columns = np.r_[published, ordered][:8]
        if len(columns) < 8:
            reserve = np.argsort(-known[i], kind='stable')
            spare = reserve[~np.isin(reserve, columns)]
            columns = np.r_[columns, spare[:8 - len(columns)]]
        candidate = np.append(names[columns], UNKNOWN)
        row_prior = np.maximum(np.r_[prior[i, columns], novelty[i]], 1e-8)
        positions = np.full(len(columns), 6., dtype=np.float32)
        positions[:len(listed)] = np.flatnonzero(row != UNKNOWN)
        vis = np.column_stack([z[i, columns], np.log1p(family_rank[i, columns]),
                               photo_score[i, columns], np.log1p(np.maximum(shape[i, columns], 0.)),
                               seen[i, columns], np.log1p(counts[columns]), positions])
        added = np.full(vis.shape[1], np.nan, dtype=np.float32)
        added[-1] = placement(base.before[i:i+1])[0]
        values = np.vstack([vis, added])
        features.append(np.column_stack([values, candidate == UNKNOWN]).astype(np.float32))
        tags.append(candidate)
        probability.append(row_prior)
    return Disputes(base, np.stack(tags), np.stack(probability), np.stack(features), context, pictures['query'])


def pair_features(case, rows, first, second):
    left = case.features[rows, first]
    right = case.features[rows, second]
    # Preserve missingness separately for the unknown label and SIFT.
    delta = np.nan_to_num(left) - np.nan_to_num(right)
    offset = np.log(case.proportions[rows, first] / case.proportions[rows, second])
    return (np.column_stack([delta, np.abs(delta), np.fmax(left, right),
                             np.isnan(left).astype(np.int8) - np.isnan(right).astype(np.int8),
                             case.context[rows], offset]).astype(np.float32), offset)


def training_pairs(cases, omit):
    design, offsets, labels, weights = [], [], [], []
    for c in cases:
        matched = c.candidates == c.reference.target[:, None]
        include = matched.any(axis=1)
        if omit is not None:
            include &= ~np.isin(c.reference.groups, omit)
        rows = np.flatnonzero(include)
        first = matched[rows].argmax(axis=1)
        width = c.candidates.shape[1]
        other = np.broadcast_to(np.arange(width), (len(rows), width))
        valid = other != first[:, None]
        a = np.repeat(first, width - 1)
        b = other[valid]
        rows = np.repeat(rows, width - 1)
        x1, p1 = pair_features(c, rows, a, b)
        x2, p2 = pair_features(c, rows, b, a)
        relevance = np.sqrt(c.proportions[rows, a] + c.proportions[rows, b])
        w = c.reference.weights[rows] * (.40 + relevance)
        design.extend([x1, x2])
        offsets.extend([p1, p2])
        labels.extend([np.ones(len(a)), np.zeros(len(a))])
        weights.extend([w, w])
    return tuple(np.concatenate(v) for v in (design, offsets, labels, weights))


def fit(cases, omit):
    x, prior, y, w = training_pairs(cases, omit)
    scale = FeatureScale().fit(x)
    values = scale.transform(x)

    def residual(beta):
        logits = prior + values @ beta
        cost = w @ (np.logaddexp(0., logits) - y * logits) + .5 * 128. * (beta @ beta)
        gradient = values.T @ (w * (expit(logits) - y)) + 128. * beta
        return cost, gradient

    fitted = minimize(residual, np.zeros(values.shape[1]), jac=True, method='L-BFGS-B',
                      options={'maxiter': 100, 'ftol': 2e-8})
    tree = HistGradientBoostingClassifier(max_iter=108, max_leaf_nodes=12, min_samples_leaf=95,
                                          learning_rate=.056, l2_regularization=27., random_state=7410)
    tree.fit(x, y, sample_weight=w)
    net = MLPClassifier(hidden_layer_sizes=(48, 24), alpha=.025, batch_size=512,
                        learning_rate_init=.001, max_iter=35, random_state=921,
                        tol=.00016, n_iter_no_change=7)
    net.fit(values, y)
    return scale, fitted.x, tree, net


def logits(fitted, case, rows):
    width = case.candidates.shape[1]
    l, r = np.triu_indices(width, 1)
    def inputs(a, b):
        return pair_features(case, np.repeat(rows, len(l)), np.tile(a, len(rows)), np.tile(b, len(rows)))

    front, p = inputs(l, r)
    rear, reverse = inputs(r, l)
    scale, direction, tree, net = fitted
    a, b = scale.transform(front), scale.transform(rear)
    linear = .5 * ((p + a @ direction) - (reverse + b @ direction))

    def logodds(model, x, z):
        yes, no = model.predict_proba(x)[:, 1], model.predict_proba(z)[:, 1]
        def logit(prob):
            prob = np.clip(prob, .006, .994)
            return np.log(prob / (1. - prob))
        return .5 * (logit(yes) - logit(no))

    trees = logodds(tree, front, rear)
    mlp = logodds(net, a, b)
    return {name: values.reshape(len(rows), -1)
            for name, values in {'linear': linear, 'trees': trees, 'mlp': mlp,
                                 'ensemble': .42 * linear + .31 * trees + .27 * mlp}.items()}


def reconcile(case, margins, rows):
    width = case.candidates.shape[1]
    first, second = np.triu_indices(width, 1)
    p = case.proportions[rows]
    prior = np.log(p)
    contrast = margins - (prior[:, first] - prior[:, second])
    # Weighted Bradley-Terry residuals. Confidence in an edge is higher
    # if at least one endpoint already has substantial catalog evidence.
    w = np.sqrt(p[:, first] + p[:, second])
    gradient = np.zeros_like(p)
    gram = np.zeros((len(rows), width, width), dtype=np.float64)
    gram[:, first, second] = gram[:, second, first] = -w
    ix = np.arange(width)
    gram[:, ix, ix] = -gram.sum(axis=2) + 2.0
    for i, (a, b) in enumerate(zip(first, second)):
        change = w[:, i] * np.clip(contrast[:, i], -3., 3.)
        gradient[:, a] += change
        gradient[:, b] -= change
    correction = np.linalg.solve(gram, gradient[:, :, None])[:, :, 0]
    posterior = softmax(prior + np.clip(correction, -1.35, 1.35), axis=1)
    return (posterior * p.sum(axis=1, keepdims=True)).astype(np.float32)


def estimates(cases, dev, groups):
    result = {s: {name: np.full(c.proportions.shape, np.nan, dtype=np.float32)
                  for name in ('linear', 'trees', 'mlp', 'ensemble')} for s, c in cases.items()}
    for _, test in GroupKFold(4).split(groups, groups=groups):
        excluded = np.unique(groups[test])
        model = fit([cases[s] for s in dev], excluded)
        for s, c in cases.items():
            use = np.flatnonzero(np.isin(c.reference.groups, excluded))
            if len(use):
                for k, vals in logits(model, c, use).items():
                    result[s][k][use] = reconcile(c, vals, use)
    assert all(np.isfinite(p).all() for by_name in result.values() for p in by_name.values())
    return result


def rank(case, votes, setting):
    model, fraction, threshold, mode = setting
    posterior = (1. - fraction) * case.proportions + fraction * votes[model]
    original = placement(case.reference.before)
    if mode == 'known':
        rank_ = np.argsort(-posterior[:, :-1], axis=1, kind='stable')[:, :5]
        proposed = insert_novel(np.take_along_axis(case.candidates, rank_, axis=1), original)
    else:
        rank_ = np.argsort(-posterior, axis=1, kind='stable')[:, :5]
        proposed = np.take_along_axis(case.candidates, rank_, axis=1)
    credit = 1. / np.arange(1, 6)
    contribution = (case.candidates[:, :, None] == proposed[:, None]) @ credit
    incumbent = (case.candidates[:, :, None] == case.reference.before[:, None]) @ credit
    value = (posterior * (contribution - incumbent)).sum(axis=1)
    changed = (value > threshold) & (case.proportions.max(axis=1) < .967)
    return np.where(changed[:, None], proposed, case.reference.before)


def run(train, test, frame, x, species, output):
    dev = SPLITS[species]
    held = (TEST_LIKE_SEED, SECONDARY[species])
    checks = (*dev, *held)
    cases = {s: table(train, frame, x, species, s) for s in checks}
    print(species, 'dispute tables ready', {s: len(c.query) for s, c in cases.items()}, flush=True)
    groups = train.loc[train.species == species, 'identity'].to_numpy()
    views = estimates(cases, dev, groups)
    options = [(m, w, level, mode) for m in ('linear', 'trees', 'mlp', 'ensemble')
               for w in (.23, .50, .78) for level in (.006, .017, .033) for mode in ('known', 'joint')]

    def assess(s, opt):
        return evaluate(cases[s].reference, rank(cases[s], views[s], opt))

    def utility(opt):
        values = [assess(s, opt) for s in dev]
        delta = [v['candidate'] - v['baseline'] for v in values]
        return .57 * np.mean([v['weighted_gain'] for v in values]) + .43 * np.mean(delta) + .6 * min(delta)

    choices = {mode: max([o for o in options if o[-1] == mode], key=utility) for mode in ('known', 'joint')}
    audits = {mode: {s: assess(s, opt) for s in checks} for mode, opt in choices.items()}
    valid = [mode for mode, result in audits.items() if all(
        r['candidate'] >= r['baseline'] - .5 / r['queries'] for r in result.values()) and all(
        result[s]['candidate'] > result[s]['baseline'] and result[s]['weighted_gain'] > 0. for s in held)]
    chosen = max(valid, key=lambda mode: utility(choices[mode])) if valid else None
    report = {'selected': chosen, 'settings': choices, 'validation': audits}
    if chosen:
        test_case = table(train, frame, x, species, 'test')
        model = fit([cases[s] for s in dev], None)
        rows = np.arange(len(test_case.query))
        probability = {k: reconcile(test_case, p, rows) for k, p in logits(model, test_case, rows).items()}
        results = rank(test_case, probability, choices[chosen])
        ids = frame.iloc[test_case.query].id
        species_mask = test.species.eq(species)
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'],
                              [' '.join(row) for row in test_case.reference.before])
        output.loc[species_mask, 'predictions'] = output.loc[species_mask, 'id'].map(
            pd.Series([' '.join(row) for row in results], index=ids))
        report['first_changes'] = int((results[:, 0] != test_case.reference.before[:, 0]).sum())
        report['paired_95_percent_intervals'] = {
            s: paired_interval(cases[s].reference, rank(cases[s], views[s], choices[chosen])) for s in held}
    print(species, chosen, choices, flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPLITS)
    args = parser.parse_args()
    train, test, frame, x = load()
    prepare(train, frame, x)
    previous = pd.read_csv(ROOT / REFERENCE)
    output = previous.copy()
    report = {'reference': REFERENCE, 'test_rows': len(test), 'species': {}}
    for sp in ([args.species] if args.species else SPLITS):
        report['species'][sp] = run(train, test, frame, x, sp, output)
    verify_submission(output, test, train)
    assert set(output.id).isdisjoint(train.id)
    suffix = f'_{args.species}' if args.species else ''
    if not output.equals(previous):
        report['candidate'] = f'submission_dispute_ranknet{suffix}.csv'
        output.to_csv(ROOT / report['candidate'], index=False)
    (ROOT / f'dispute_ranknet_results{suffix}.json').write_text(json.dumps(report, indent=2) + '\n')
