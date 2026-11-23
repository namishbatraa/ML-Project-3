"""Learn listwise residual corrections from several complementary specialists."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from catalog_counterfactual import SECONDARY
from episodic_gallery import EPISODES, FOLDER as GALLERY, design, prepare
from episodic_ranker import placement
from gallery_metric_modes import TEST_LIKE_SEED
from known_identity_head import UNKNOWN
from listwise_mlp import CandidateMLP, FeatureScale, softmax_by_query
from multi_retrieval import CACHE, predictions, training_cases
from portfolio_cases import OTHER, build_cases
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import SPLITS
from texture_fisher import retrieve as retrieve_texture
from verify_query_rank import PairEvidence, blocks
from wildlife import ROOT, load


SOURCE = 'submission_shared_view_ensemble.csv'


def prepare_episode_forecasts(train, frame, features, species):
    missing = [s for s in EPISODES if not (CACHE / f'{species}_{s}_predictions.npz').exists()]
    if not missing:
        return
    extractor = PairEvidence(frame, species)
    descriptors = np.load(ROOT / f'sift_vlad_{species}.npy', mmap_mode='r')
    fitting, weights = training_cases(train, frame, features, species, extractor, descriptors)
    settings = design(species)
    for seed in missing:
        prepare(train, frame, features, species, extractor, descriptors, seed, settings[seed])
        original = read(GALLERY / f'{species}_{seed}.npz')
        example = read(CACHE / f'{species}_{seed}.npz')
        predictions(fitting, weights, example, original, species, seed)


def fit_residual(X, prior, y, groups, weights):
    # Regularize a listwise log-odds correction towards the incumbent.
    def objective(beta):
        probability = softmax_by_query(prior + X @ beta, groups)
        loss = -np.dot(weights * y, np.log(np.maximum(probability, 1e-12)))
        gradient = X.T @ (weights * (probability - y))
        return loss + 108. * np.dot(beta, beta) / 2, gradient + 108. * beta

    result = minimize(objective, np.zeros(X.shape[1]), method='L-BFGS-B', jac=True,
                      options={'maxiter': 120, 'ftol': 2e-8})
    return result.x


def joined(cases):
    parts, weights = [], []
    namespace = 0
    for case, scale in cases:
        data = case.data
        part = dict(data)
        span = blocks(data)
        sizes = np.diff(span)
        part['query'] = np.repeat(np.arange(namespace, namespace + len(sizes)), sizes)
        namespace += len(sizes)
        parts.append(part)
        weights.append(np.repeat(case.weights * scale, sizes))
    return ({k: np.concatenate([item[k] for item in parts]) for k in parts[0]}, np.concatenate(weights))


def fit_models(source, weight, omit):
    allowed = np.ones(len(weight), dtype=bool) if omit is None else ~np.isin(source['groups'], omit)
    x = {k: v[allowed] for k, v in source.items()}
    w = weight[allowed]
    span = blocks(x)
    lengths = np.diff(span)
    scale = FeatureScale().fit(x['X'])
    features = scale.transform(x['X'])
    linear = fit_residual(features, x['offset'], x['y'], span, w)
    balance = np.where(x['y'], w, w / np.maximum(np.repeat(lengths - 1, lengths), 1))
    trees = HistGradientBoostingClassifier(max_iter=115, max_leaf_nodes=15, min_samples_leaf=65,
                                            l2_regularization=32., learning_rate=.058, random_state=29208)
    trees.fit(x['X'], x['y'], sample_weight=balance * 4.)
    net = CandidateMLP(seed=365813, epochs=16, rr_mix=.22).fit(x, sample_weight=w)
    return scale, linear, trees, net


def forecasts(fitted, case, omit, result):
    sample = case.data
    use = np.ones(len(sample['y']), dtype=bool) if omit is None else np.isin(sample['groups'], omit)
    if not use.any():
        return
    data = {k: v[use] for k,v in sample.items()}
    span = blocks(data)
    scale, linear, trees, net = fitted
    result['linear'][use] = softmax_by_query(data['offset'] + scale.transform(data['X']) @ linear, span)
    p = trees.predict_proba(data['X'])[:, 1]
    odds = logit(np.clip(p, .001, .999))
    result['trees'][use] = softmax_by_query(.35 * data['offset'] + .65 * odds, span)
    result['listwise'][use] = net.predict(data)


def scores_by_identity(records, source_cases, use, train_groups):
    combined, weights = joined(source_cases)
    result = {seed: {name: np.full(len(case.data['y']), np.nan, dtype=np.float32)
                     for name in ('linear', 'trees', 'listwise')} for seed, case in records.items() if seed in use}
    for _, fold in GroupKFold(4).split(train_groups, groups=train_groups):
        omit = np.unique(train_groups[fold])
        fitted = fit_models(combined, weights, omit)
        for seed in use:
            forecasts(fitted, records[seed], omit, result[seed])
    for seed in use:
        assert all(np.isfinite(values).all() for values in result[seed].values())
        r = result[seed]
        r['ensemble'] = .42 * r['linear'] + .31 * r['trees'] + .27 * r['listwise']
    return result


def rank(case, predicted, setting):
    model, alpha, minimum_gain, rule = setting
    span = blocks(case.data)
    post = (1. - alpha) * case.prior + alpha * predicted[model]
    novelty = placement(case.before)
    output = case.before.copy()
    credit = 1. / np.arange(1, 6)
    for i, (a, b) in enumerate(zip(span[:-1], span[1:])):
        s = post[a:b]
        names = case.data['names'][a:b]
        if case.prior[a:b].max() > .97:
            continue
        allowed = names != OTHER
        if rule == 'keep_novelty':
            allowed &= names != UNKNOWN
        k = min(5, int(allowed.sum()))
        order = names[np.argsort(-np.where(allowed, s, -1.), kind='stable')[:k]]
        if len(order) < 5:
            fallback = case.before[i][~np.isin(case.before[i], order)]
            if rule == 'keep_novelty':
                fallback = fallback[fallback != UNKNOWN]
            order = np.r_[order, fallback][:5]
        if rule == 'keep_novelty':
            if novelty[i] >= 5 and len(order) < 5:
                order = np.r_[order, UNKNOWN]
            elif novelty[i] < 5 and len(order) >= 4:
                order = np.insert(order, novelty[i], UNKNOWN)[:5]
        if len(order) != 5 or np.array_equal(order, case.before[i]):
            continue
        # For one true identity, expected AP@5 is the probability of
        # each listed identity times its reciprocal rank.
        gain = s @ ((names[:, None] == order) - (names[:, None] == case.before[i]).astype(np.int8)) @ credit
        if gain >= minimum_gain:
            output[i] = order
    return output


def evaluate(case, revised):
    credit = 1. / np.arange(1, 6)
    base = ((case.before == case.target[:, None]) * credit).sum(axis=1)
    new = ((revised == case.target[:, None]) * credit).sum(axis=1)
    group = case.known
    return {
        'baseline': float(base.mean()), 'candidate': float(new.mean()),
        'weighted_gain': float(np.average(new - base, weights=case.weights)),
        'queries': len(base), 'known_gain': float((new[group] - base[group]).mean()),
        'unseen_gain': float((new[~group] - base[~group]).mean()),
        'first_changes': int((case.before[:, 0] != revised[:, 0]).sum()),
    }


def paired_interval(case, revised):
    credit = 1. / np.arange(1, 6)
    candidate = (revised == case.target[:, None]) @ credit
    baseline = (case.before == case.target[:, None]) @ credit
    _, group, size = np.unique(case.groups, return_inverse=True, return_counts=True)
    delta = np.bincount(group, weights=candidate - baseline)
    rng = np.random.default_rng(37915)
    sampled = rng.integers(len(size), size=(2000, len(size)))
    return np.quantile(delta[sampled].sum(axis=1) / size[sampled].sum(axis=1), [.025, .975]).tolist()


def run(train, test, frame, features, species, out):
    development = SPLITS[species]
    checks = (*development, TEST_LIKE_SEED, SECONDARY[species])
    groups = train.loc[train.species == species, 'identity'].to_numpy()
    prepare_episode_forecasts(train, frame, features, species)
    if species == 'leopard':
        for seed in (*checks, 'test'):
            retrieve_texture(train, frame, species, seed)
    records = {}
    for seed in (*checks, *EPISODES):
        records[seed] = build_cases(train, test, frame, features, species, seed, out)
        print(species, seed, len(records[seed].queries), 'sightings with combined model evidence', flush=True)
    # Development predictions exclude every occurrence of each evaluated
    # identity, including in other gallery episodes and viewpoints.
    fitting = [(records[j], .60 if j in EPISODES else 1.0) for j in (*development, *EPISODES)]
    votes = scores_by_identity(records, fitting, checks, groups)
    print(species, 'portfolio holdout folds scored', flush=True)

    options = [(m, w, cut, rule) for m in ('linear', 'trees', 'listwise', 'ensemble')
               for w in (.18, .40, .68) for cut in (.0, .009, .028) for rule in ('joint', 'keep_novelty')]

    def assess(seed, policy):
        return evaluate(records[seed], rank(records[seed], votes[seed], policy))

    def merit(policy):
        checks_ = [assess(s, policy) for s in development]
        change = [r['candidate'] - r['baseline'] for r in checks_]
        return .57 * np.mean([r['weighted_gain'] for r in checks_]) + .43 * np.mean(change) + .65 * min(change)

    families = ('joint', 'keep_novelty')
    settings = {family: max((p for p in options if p[-1] == family), key=merit) for family in families}
    validation = {family: {s: assess(s, params) for s in checks} for family, params in settings.items()}
    supported = [family for family, measured in validation.items() if all(
        r['candidate'] >= r['baseline'] - .5 / r['queries'] for r in measured.values())
        and measured[TEST_LIKE_SEED]['candidate'] > measured[TEST_LIKE_SEED]['baseline']
        and measured[TEST_LIKE_SEED]['weighted_gain'] > 0.]
    selected = max(supported, key=lambda m: merit(settings[m])) if supported else None
    result = {'selected': selected, 'settings': settings, 'validation': validation}
    if selected is None:
        return result
    result['paired_95_percent_intervals'] = {
        s: paired_interval(records[s], rank(records[s], votes[s], settings[selected]))
        for s in (TEST_LIKE_SEED, SECONDARY[species])
    }
    data, weights = joined(fitting)
    test_case = build_cases(train, test, frame, features, species, 'test', out)
    actual = {name: np.zeros(len(test_case.data['y']), dtype=np.float32) for name in ('linear', 'trees', 'listwise')}
    forecasts(fit_models(data, weights, None), test_case, None, actual)
    actual['ensemble'] = .42 * actual['linear'] + .31 * actual['trees'] + .27 * actual['listwise']
    after = rank(test_case, actual, settings[selected])
    test_mask = test.species.eq(species)
    ids = frame.iloc[test_case.queries].id
    out.loc[test_mask, 'predictions'] = out.loc[test_mask, 'id'].map(pd.Series([' '.join(row) for row in after], index=ids))
    result['test_first_changes'] = int((test_case.before[:, 0] != after[:, 0]).sum())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPLITS)
    args = parser.parse_args()
    np.random.seed(59117)
    train, test, frame, features = load()
    original = pd.read_csv(ROOT / SOURCE)
    output = original.copy()
    reports = {}
    for species in ([args.species] if args.species else SPLITS):
        reports[species] = run(train, test, frame, features, species, output)
        print(species, reports[species]['selected'], reports[species]['settings'], flush=True)
    verify_submission(output, test, train)
    assert set(output.id).isdisjoint(train.id)
    suffix = f'_{args.species}' if args.species else ''
    record = {'reference': SOURCE, 'species': reports}
    if not output.equals(original):
        record['candidate'] = f'submission_portfolio_ranker{suffix}.csv'
        output.to_csv(ROOT / record['candidate'], index=False)
    (ROOT / f'portfolio_ranker_results{suffix}.json').write_text(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    main()
