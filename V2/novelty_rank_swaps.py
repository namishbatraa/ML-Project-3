"""Calibrate the decision to rank an unseen animal above a specific known ID."""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from activation_copula import CACHE as ACTIVATIONS, retrieve as activation_scores
from catalog_counterfactual import CACHE as NOVELTY, SECONDARY, read_evidence
from catalog_novelty_ranker import fit_models as fit_novelty, predict as predict_novelty, training as novelty_training
from collaborative_ranker import CACHE as FORECASTS, REFERENCE, evidence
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
from verify_query_rank import blocks
from wildlife import ROOT, load


def table(species, seed, frame, verified=False):
    gallery = read(PHOTO / f'{species}_{seed}.npz')
    forecast = read(FORECASTS / f'{species}_{seed}.npz')
    names, query = gallery['names'], gallery['query']
    before, prior, novel, score, _, _ = evidence(
        species, seed, {**gallery, 'observed': np.zeros(gallery['X'].shape[:2], dtype=bool)})
    order = np.argsort(-prior, axis=1, kind='stable')[:, :5]
    # Recover the incumbent known order exactly, even when probabilities tie.
    for i, row in enumerate(before.before):
        known = row[row != UNKNOWN]
        cols = np.searchsorted(names, known)
        tail = order[i][~np.isin(order[i], cols)]
        order[i] = np.r_[cols, tail][:5]
    known_order = names[order].astype(before.before.dtype)
    pos = placement(before.before)
    original = anchor_novelty(prior, novel, pos)
    rows = np.arange(len(query))[:, None]
    mass = prior[rows, order] * (1. - original[:, None])
    total = (original[:, None] + mass).clip(1e-7, 1.)
    pair_prior = original[:, None] / total
    evidence_score = score[rows, order]
    novelty_heads = np.full((len(query), 3), np.nan, dtype=np.float32)
    history = NOVELTY / f'{species}_{seed}_novelty_predictions.npz'
    if seed == 'test':
        raw = read_evidence(NOVELTY / f'{species}_test.npz')
        assert np.array_equal(raw['query'], query)
        extra = predict_novelty(fit_novelty(*novelty_training(species), None), raw['X'])
        novelty_heads = np.column_stack([extra[k] for k in ('logistic', 'boosted', 'stack')])
    elif history.exists():
        extra = read(history)
        assert np.array_equal(extra['query'], query)
        novelty_heads = np.column_stack([extra[k] for k in ('logistic', 'boosted', 'stack')])
    activation_file = ACTIVATIONS / f'{species}_{seed}.npz'
    activity = np.full((len(query), 5), np.nan, dtype=np.float32)
    if activation_file.exists():
        extra = read(activation_file)
        assert np.array_equal(extra['query'], query) and np.array_equal(extra['names'], names)
        score_ = extra['X'][:, :, 1]
        activity = score_[rows, order] - score_.max(axis=1, keepdims=True)
    retrieval = read(RETRIEVAL / f'{species}_{seed}.npz')
    assert np.array_equal(retrieval['query'][blocks(retrieval)[:-1]], query)
    context = domain_columns(retrieval)[:, [0, 1, 3, 4, 18, 22, 23, -3, -2, -1]]
    common = np.column_stack([novelty_heads, context, novel, original, prior.max(axis=1), pos])
    xs = np.concatenate([
        evidence_score, evidence_score - evidence_score[:, :1], mass[:, :, None], total[:, :, None],
        pair_prior[:, :, None], activity[:, :, None],
        np.broadcast_to(common[:, None], (len(query), 5, common.shape[1])),
        np.broadcast_to(np.arange(5)[None, :, None], (len(query), 5, 1)),
    ], axis=2).astype(np.float32)
    if verified:
        local = extra_arrays(species, seed, len(query), names, frame.identity.to_numpy())
        local = np.log1p(np.maximum(local[rows, order], 0.))
        weight = np.maximum(retrieval['links'] - .89, 0.) / .11
        observations = prior[retrieval['neighbors'][:, :, None], order[:, None, :]]
        support = (observations * weight[:, :, None]).max(axis=1)
        total_weight = np.maximum(weight.sum(axis=1, keepdims=True), 1e-7)
        consensus = (observations * weight[:, :, None]).sum(axis=1) / total_weight
        xs = np.concatenate([xs, local, support[:, :, None], consensus[:, :, None]], axis=2).astype(np.float32)
    label = np.broadcast_to((before.target == UNKNOWN)[:, None], (len(query), 5))
    labeled = label | (known_order == before.target[:, None])
    assert np.array_equal(query, forecast['query'])
    return SimpleNamespace(reference=before, features=xs, labeled=labeled, y=label,
                           known=known_order, query=query, initial=pos, prior=pair_prior, total=total)


def fit(source, omit):
    x, targets, weights = [], [], []
    for case in source:
        keep = case.labeled.copy()
        if omit is not None:
            keep &= ~np.isin(case.reference.groups, omit)[:, None]
        x.append(case.features[keep])
        targets.append(case.y[keep])
        weights.append(np.broadcast_to(case.reference.weights[:, None], keep.shape)[keep])
    matrix, y, weight = (np.concatenate(v) for v in (x, targets, weights))
    scale = FeatureScale().fit(matrix)
    logistic = LogisticRegression(C=.025, max_iter=220).fit(scale.transform(matrix), y, sample_weight=weight)
    trees = HistGradientBoostingClassifier(max_iter=105, max_leaf_nodes=12, min_samples_leaf=65,
                                            l2_regularization=22., learning_rate=.055, random_state=593)
    trees.fit(matrix, y, sample_weight=weight)
    return scale, logistic, trees


def predict(fitted, matrix):
    scale, logistic, trees = fitted
    x = matrix.reshape(-1, matrix.shape[-1])
    a = logistic.predict_proba(scale.transform(x))[:, 1].reshape(matrix.shape[:2])
    b = trees.predict_proba(x)[:, 1].reshape(matrix.shape[:2])
    return {'logistic': a, 'trees': b, 'ensemble': .52 * a + .48 * b}


def out_of_fold(cases, seeds, groups):
    values = {seed: {k: np.full(c.prior.shape, np.nan) for k in ('logistic', 'trees', 'ensemble')}
              for seed, c in cases.items()}
    for _, rows in GroupKFold(4).split(groups, groups=groups):
        omit = np.unique(groups[rows])
        model = fit([cases[s] for s in seeds], omit)
        for seed, case in cases.items():
            mask = np.isin(case.reference.groups, omit)
            if mask.any():
                for k, v in predict(model, case.features[mask]).items():
                    values[seed][k][mask] = v
    assert all(np.isfinite(y).all() for x in values.values() for y in x.values())
    return values


def apply(case, forecast, settings):
    head, fraction, limit, threshold, mode = settings
    probability = (1. - fraction) * case.prior + fraction * forecast[head]
    credit = np.r_[1. / np.arange(1, 6), 0.]
    expected = (1. - 2. * probability) * case.total * (credit[:-1] - credit[1:])
    value = np.column_stack([np.zeros(len(expected)), expected.cumsum(axis=1)])
    position = np.arange(6)[None, :]
    current = case.initial[:, None]
    allowed = np.abs(position - current) <= limit
    if mode == 'demote':
        allowed &= position >= current
    if mode == 'promote':
        allowed &= position <= current
    best = np.where(allowed, value, -np.inf).argmax(axis=1)
    row = np.arange(len(best))
    choice = np.where(value[row, best] - value[row, case.initial] > threshold, best, case.initial)
    result = insert_novel(case.known.astype(case.reference.before.dtype, copy=False), choice)
    result[choice == case.initial] = case.reference.before[choice == case.initial]
    return result


def run(train, test, frame, features, species, output, verified):
    dev = SPLITS[species]
    check = (*dev, TEST_LIKE_SEED, SECONDARY[species])
    cases = {s: table(species, s, frame, verified) for s in check}
    group = train.loc[train.species == species, 'identity'].to_numpy()
    forecast = out_of_fold(cases, dev, group)

    def assess(seed, policy):
        c = cases[seed]
        return evaluate(c.reference, apply(c, forecast[seed], policy))

    def merit(policy):
        entries = [assess(s, policy) for s in dev]
        gain = [e['candidate'] - e['baseline'] for e in entries]
        return .65 * np.mean([e['weighted_gain'] for e in entries]) + .35 * np.mean(gain) + .55 * min(gain)

    options = [(m, w, max_distance, t, direction)
               for direction in ('both', 'demote', 'promote') for m in ('logistic', 'trees', 'ensemble')
               for w in (.27, .51, .77) for max_distance in (1, 3) for t in (.003, .011, .023)]
    best = {mode: max((s for s in options if s[-1] == mode), key=merit)
            for mode in ('both', 'demote', 'promote')}
    checks = {mode: {s: assess(s, policy) for s in check} for mode, policy in best.items()}
    supported = [mode for mode, d in checks.items() if all(
        v['candidate'] >= v['baseline'] - .5 / v['queries'] for v in d.values()) and all(
            d[s]['candidate'] > d[s]['baseline'] and d[s]['weighted_gain'] > 0
            for s in (TEST_LIKE_SEED, SECONDARY[species]))]
    selected = max(supported, key=lambda mode: merit(best[mode])) if supported else None
    record = {'selected': selected, 'settings': best, 'validation': checks}
    if selected:
        setting = best[selected]
        record['paired_95_percent_intervals'] = {
            s: paired_interval(cases[s].reference, apply(cases[s], forecast[s], setting))
            for s in (TEST_LIKE_SEED, SECONDARY[species])}
        activation_scores(train, frame, features, species, 'test')
        c = table(species, 'test', frame, verified)
        result = apply(c, predict(fit([cases[s] for s in dev], None), c.features), setting)
        ids = frame.iloc[c.query].id
        mask = test.species.eq(species)
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(
            pd.Series([' '.join(r) for r in result], index=ids))
        record['first_changes'] = int((c.reference.before[:, 0] != result[:, 0]).sum())
    print(species, selected, best, flush=True)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPLITS)
    parser.add_argument('--verified', action='store_true')
    args = parser.parse_args()
    train, test, frame, x = load()
    old = pd.read_csv(ROOT / REFERENCE)
    output = old.copy()
    results = {s: run(train, test, frame, x, s, output, args.verified)
               for s in (SPLITS if args.species is None else [args.species])}
    verify_submission(output, test, train)
    assert set(output.id).isdisjoint(train.id)
    report = {'reference': REFERENCE, 'species': results, 'test_rows': len(output), 'verified': args.verified}
    suffix = '_verified' if args.verified else ''
    suffix += f'_{args.species}' if args.species else ''
    if not output.equals(old):
        report['candidate'] = f'submission_novelty_rank_swaps{suffix}.csv'
        output.to_csv(ROOT / report['candidate'], index=False)
    (ROOT / f'novelty_rank_swaps_results{suffix}.json').write_text(json.dumps(report, indent=2) + '\n')
