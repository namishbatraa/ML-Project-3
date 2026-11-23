"""Learn novelty from matched trials with and without a gallery identity."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from gallery_adaptation import domain_columns, sample_importance
from improve_v3 import SEEDS
from known_identity_head import UNKNOWN, novelty_fitting, score
from listwise_mlp import FeatureScale
from multi_retrieval import CACHE, DENSE_CANDIDATE_FEATURES, DENSE_CONTEXT_FEATURES, HARD_SEEDS
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import BASE, SPECIES, SPLITS, insert_novel, prepare
from run_listwise import CALIBRATION, CONFIRMATION, matched_folds
from verify_query_rank import blocks
from wildlife import ROOT, load


CHANNELS = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17])
PAIR = int(np.flatnonzero(CHANNELS == 3)[0])


def summarize(candidate):
    signals = candidate[:, CHANNELS]
    best = signals.argmax(axis=0)
    nearest = np.sort(signals, axis=0)[-2:]
    first, second = nearest[-1], nearest[-2]
    agreement = (best[:, None] == best[None, :]).sum(axis=1)
    close = candidate[best[PAIR]]
    white = candidate[best[1]]
    strongest_sift = candidate[best[4]]
    return np.r_[first, second, first - second, agreement[[0, 1, PAIR, 4, 11, 12]], agreement.max(),
                 close[[0, 1, 4, 6, 7, 8, 11, 12, 13]], white[[3, 4, 9, 10, 11, 13]],
                 strongest_sift[[0, 1, 3, 6, 11, 13]], np.log1p(len(candidate)),
                 np.log1p((candidate[:, 3] > .8).sum()),
                 np.log1p((candidate[:, 4] > np.log1p(12)).sum())].astype(np.float32)


def make_case(data, quality, manufacture):
    span = blocks(data)
    starts, ends = span[:-1], span[1:]
    query = data['query'][starts]
    groups = data['groups'][starts]
    actual = data['y'][ends - 1].astype(bool)
    start = data['X'].shape[1] - DENSE_CANDIDATE_FEATURES - DENSE_CONTEXT_FEATURES
    own = data['X'][:, start:start + DENSE_CANDIDATE_FEATURES]
    real, removed = [], []
    usable = np.zeros(len(query), dtype=bool)
    for i, (a, b) in enumerate(zip(starts, ends)):
        candidates = own[a:b-1]
        ordinary = summarize(candidates)
        real.append(ordinary)
        if manufacture and not actual[i]:
            correct = data['names'][a:b-1] == groups[i]
            if correct.any() and (~correct).sum() >= 2:
                removed.append(summarize(candidates[~correct]))
                usable[i] = True
                continue
        removed.append(ordinary)
    raw = np.stack(real)
    artificial = np.stack(removed)
    nn, links = data['neighbors'], data['links']
    weights = np.maximum(links - .81, 0) / .19
    neighbor_real = raw[nn, PAIR]
    changed_neighbor = (groups[nn] == groups[:, None]) & usable[nn]
    neighbor_fake = np.where(changed_neighbor, artificial[nn, PAIR], neighbor_real)
    similarity_context = np.column_stack([links.max(axis=1), np.log1p(weights.sum(axis=1)),
                                          (links > .96).sum(axis=1), quality[query]])

    def observations(stats, neighbor):
        linked = (weights * neighbor).max(axis=1)
        weighted = (weights * neighbor).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-7)
        absolute = stats[:, PAIR]
        return np.column_stack([stats, similarity_context, linked, weighted,
                                linked - absolute, links.max(axis=1) - absolute]).astype(np.float32)

    return {'X': observations(raw, neighbor_real), 'removed': observations(artificial, neighbor_fake),
            'paired': usable, 'y': actual, 'groups': groups, 'query': query,
            'pair_peak': raw[:, PAIR], 'link_peak': links.max(axis=1)}


def model_training(species, quality):
    seeds = [seed for seed, _ in SEEDS] + list(HARD_SEEDS)
    if species == 'leopard':
        seeds.extend((7811, 7192))
    cases = [make_case(read(CACHE / f'{species}_{seed}.npz'), quality, True) for seed in seeds]
    return {key: np.concatenate([case[key] for case in cases]) for key in cases[0]}


def align_prior(raw, true):
    center = np.clip(true.mean(), .01, .99)
    return brentq(lambda offset: expit(raw + offset).mean() - center, -18., 18.)


def fit_heads(train, keep, target):
    x = train['X'][keep]
    y = train['y'][keep]
    matched = train['paired'][keep]
    comparison = train['removed'][keep][matched]
    scaler = FeatureScale().fit(x)
    view = scaler.transform(x)
    alt = scaler.transform(comparison)
    target_view = scaler.transform(target)
    # Counterfactual differences identify gallery membership signal. The
    # ordinary observations identify the intercept and exposure prevalence.
    def with_constant(values, flag):
        return np.column_stack([values, np.full(len(values), flag)])
    diff = alt - view[matched]
    both = np.concatenate([with_constant(view, 1), with_constant(alt, 1),
                           with_constant(diff, 0), with_constant(-diff, 0)])
    truth = np.r_[y, np.ones(len(diff) * 2, bool), np.zeros(len(diff), bool)]
    weight = np.r_[np.ones(len(y)), np.full(len(diff), .34), np.full(len(diff) * 2, .28)]
    linear = LogisticRegression(C=.035, fit_intercept=False, max_iter=250)
    linear.fit(both, truth, sample_weight=weight)
    p_fit = linear.decision_function(with_constant(view, 1))
    p_target = linear.decision_function(with_constant(target_view, 1))
    log = expit(p_target + align_prior(p_fit, y))

    tree = HistGradientBoostingClassifier(max_iter=147, max_leaf_nodes=13, min_samples_leaf=85,
                                          l2_regularization=25., learning_rate=.063, random_state=2207)
    tree.fit(np.concatenate([x, comparison]), np.r_[y, np.ones(len(comparison), dtype=bool)],
             sample_weight=np.r_[np.ones(len(x)), np.full(len(comparison), .40)])
    def odds(data):
        return logit(np.clip(tree.predict_proba(data)[:, 1], .004, .996))
    boosted = expit(odds(target) + align_prior(odds(x), y))
    return {'linear': log, 'boosted': boosted, 'ensemble': .45 * log + .55 * boosted}


def predict(training, case, original, species, seed):
    n = len(case['query'])
    result = {name: np.full(n, np.nan) for name in ('linear', 'boosted', 'ensemble')}
    folds = (None,) if seed == 'test' else tuple(matched_folds(species, seed, original))
    for excluded in folds:
        train = np.ones(len(training['y']), bool) if excluded is None else ~np.isin(training['groups'], excluded)
        test = np.ones(n, bool) if excluded is None else np.isin(case['groups'], excluded)
        fitted = fit_heads(training, train, case['X'][test])
        for name, values in fitted.items():
            result[name][test] = values
    assert all(np.isfinite(values).all() for values in result.values())
    return result


def rank(pack, case, probability, config):
    head, weight, gate = config
    original, known, raw, old = pack[2:6]
    if weight == 0.:
        return original
    use = np.ones(len(original), bool)
    if gate == 'uncertain':
        use = (raw[:, 0] < .89) & (old < .90)
    elif gate == 'isolated':
        use = (case['link_peak'] < .95) & (raw[:, 0] < .92)
    elif gate == 'weak_gallery':
        use = (case['pair_peak'] < .91) & (raw[:, 0] < .90)
    p = (1 - weight) * old + weight * probability[head]
    conditional = raw / np.maximum(1. - old[:, None], 1e-12)
    position = ((1. - p[:, None]) * conditional > p[:, None]).sum(axis=1)
    previous = np.where((original == UNKNOWN).any(axis=1), (original == UNKNOWN).argmax(axis=1), 5)
    result = original.copy()
    use &= position != previous
    result[use] = insert_novel(known[use], position[use])
    return result


def ap(ranks, groups, novel):
    truth = np.where(novel, UNKNOWN, groups)
    return ((ranks == truth[:, None]) / np.arange(1, 6)).sum(axis=1)


def run_species(train, test, frame, x, quality, species, prior, current, output):
    training = model_training(species, quality)
    print(species, 'matched counterfactuals', int(training['paired'].sum()), 'natural cases',
          len(training['y']), flush=True)
    legacy_novelty = novelty_fitting(train, frame, x) if species == 'hyena' else None
    test_domain = domain_columns(read(CACHE / f'{species}_test.npz'))
    families = {name: [(head, blend, gate) for head in ('linear', 'boosted', 'ensemble')
                       for blend in (.18, .35, .55) for gate in gates]
                for name, gates in (('all', ('all',)), ('specific', ('uncertain', 'isolated', 'weak_gallery')))}
    results = {key: {} for key in families}
    for seed in SPLITS[species]:
        pack = prepare(train, frame, x, species, seed, prior, current, legacy_novelty)
        data = read(CACHE / f'{species}_{seed}.npz')
        case = make_case(data, quality, False)
        assert np.array_equal(case['query'], pack[1]['query'])
        prob = predict(training, case, pack[0], species, seed)
        importance = sample_importance(domain_columns(data), test_domain)
        if seed == CALIBRATION:
            frozen = {key: max(options, key=lambda option: score(
                pack[0], rank(pack, case, prob, option))['all']) for key, options in families.items()}
        for name, choice in frozen.items():
            result = rank(pack, case, prob, choice)
            item = {'baseline': score(pack[0], pack[2]), 'candidate': score(pack[0], result),
                    'auc': {k: float(roc_auc_score(case['y'], p)) for k, p in {'old': pack[5], **prob}.items()},
                    'test_like_baseline': float(np.average(ap(pack[2], case['groups'], case['y']), weights=importance)),
                    'test_like_candidate': float(np.average(ap(result, case['groups'], case['y']), weights=importance))}
            results[name][str(seed)] = item
            print(species, seed, name, choice, item, flush=True)
    good = [name for name, audits in results.items() if all(
        val['candidate']['all'] > val['baseline']['all'] + 1e-10 for val in audits.values())
        and audits[str(CONFIRMATION)]['test_like_candidate'] > audits[str(CONFIRMATION)]['test_like_baseline']]
    selected = max(good, key=lambda name: results[name][str(CONFIRMATION)]['candidate']['all']) if good else None
    report = {'selected': selected, 'settings': frozen, 'validation': results,
              'matched_counterfactuals': int(training['paired'].sum())}
    if selected is not None:
        pack = prepare(train, frame, x, species, 'test', prior, current, legacy_novelty)
        data = read(CACHE / f'{species}_test.npz')
        case = make_case(data, quality, False)
        assert np.array_equal(case['query'], pack[1]['query'])
        prob = predict(training, case, pack[0], species, 'test')
        ids = frame.iloc[case['query']].id
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(row) for row in pack[2]])
        candidate = rank(pack, case, prob, frozen[selected])
        mask = test.species == species
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(
            pd.Series([' '.join(row) for row in candidate], index=ids))
        report['test_first_changes'] = int((candidate[:, 0] != pack[2][:, 0]).sum())
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPECIES)
    args = parser.parse_args()
    train, test, frame, features = load()
    quality = np.column_stack([np.log1p(np.linalg.norm(features, axis=1)), features.mean(axis=1),
                               features.std(axis=1)])
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species']
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    base = pd.read_csv(ROOT / BASE)
    output = base.copy()
    reports = {sp: run_species(train, test, frame, features, quality, sp, prior[sp], current[sp]['setting'], output)
               for sp in ((args.species,) if args.species else SPECIES)}
    verify_submission(output, test, train)
    assert set(train.id).isdisjoint(output.id)
    suffix = f'_{args.species}' if args.species else ''
    filename = BASE if output.equals(base) else f'submission_counterfactual_novelty{suffix}.csv'
    if filename != BASE:
        output.to_csv(ROOT / filename, index=False)
    (ROOT / f'counterfactual_novelty_results{suffix}.json').write_text(json.dumps(
        {'recommendation': filename, 'rows': len(output), 'species': reports}, indent=2) + '\n')
    print(filename, len(output), 'verified test IDs', flush=True)


if __name__ == '__main__':
    main()
