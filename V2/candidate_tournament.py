"""Learn pairwise preferences between plausible known identities."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier

from improve_v3 import SEEDS
from known_identity_head import UNKNOWN, novelty_fitting, score
from multi_retrieval import CACHE, DENSE_CANDIDATE_FEATURES, DENSE_CONTEXT_FEATURES, HARD_SEEDS
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import BASE, SPECIES, SPLITS, insert_novel, prepare
from run_listwise import CALIBRATION, CONFIRMATION, matched_folds
from verify_query_rank import blocks, probability_consensus
from wildlife import ROOT, load


PREDICTIONS = ROOT / 'candidate_tournament_cache'


def inputs(data):
    start = data['X'].shape[1] - DENSE_CANDIDATE_FEATURES - DENSE_CONTEXT_FEATURES
    segment = data['X'][:, start:start + DENSE_CANDIDATE_FEATURES]
    local = data['X'][:, :14]
    context = data['X'][:, -DENSE_CONTEXT_FEATURES:-1]
    primary = np.column_stack([segment[:, :18], segment[:, -13:-2], segment[:, -2:], local])
    # These are query-relative rank features from the independent retrievers.
    grade = -segment[:, -13:-2].mean(axis=1)
    grade = grade + .7 * segment[:, 3] + .15 * segment[:, -1]
    return primary, context, grade


def pair_columns(primary, context, left, right):
    a, b = primary[left], primary[right]
    # Absolute similarity and support are useful even when candidates tie.
    absolute = [0, 1, 2, 3, 4, 6, 7, 9, 11, 13, 16, 29, 30]
    reliability = [0, 1, 3, 4, 5, 6, 11, 12, 14, 22, 23, 25, 26, 34]
    return np.column_stack([a - b, np.fmax(a[:, absolute], b[:, absolute]), context[left][:, reliability]])


def training_pairs(data, seed):
    primary, context, merit = inputs(data)
    rng = np.random.default_rng(seed)
    first, second, sizes, row_weights = [], [], [], []
    for start, stop in zip(blocks(data)[:-1], blocks(data)[1:]):
        b = np.arange(start, stop - 1)
        positive = b[data['y'][b].astype(bool)]
        if not len(positive):
            continue
        correct = positive[0]
        negatives = b[b != correct]
        ranked = negatives[np.argsort(-merit[negatives])]
        tough = ranked[:8]
        tail = ranked[8:]
        chosen = np.r_[tough, rng.choice(tail, min(2, len(tail)), replace=False)]
        if not len(chosen):
            continue
        first.extend([correct] * len(chosen))
        second.extend(chosen.tolist())
        sizes.extend([data['groups'][start]] * len(chosen))
        # Emphasize comparisons where the correct match has few or no
        # same-view examples and cases missing from the old shortlist.
        missing_view = primary[correct, 11] == 0.
        sparse = np.isnan(data['X'][correct, 0])
        row_weights.extend([(1. + .6 * missing_view + .45 * sparse) / len(chosen)] * len(chosen))
    a, b = np.asarray(first), np.asarray(second)
    return {'X': pair_columns(primary, context, np.r_[a, b], np.r_[b, a]).astype(np.float32),
            'y': np.r_[np.ones(len(a), dtype=np.int8), np.zeros(len(a), dtype=np.int8)],
            'weight': np.tile(np.asarray(row_weights, np.float32), 2),
            'groups': np.tile(np.asarray(sizes), 2)}


def fitting_data(species):
    seeds = [seed for seed, _ in SEEDS] + list(HARD_SEEDS)
    if species == 'leopard':
        seeds += [7811, 7192]
    cases = []
    for seed in seeds:
        candidates = read(CACHE / f'{species}_{seed}.npz')
        pairs = training_pairs(candidates, seed)
        if seed in HARD_SEEDS or seed in (7811, 7192):
            pairs['weight'] *= 1.3
        cases.append(pairs)
    fitting = {key: np.concatenate([case[key] for case in cases]) for key in cases[0]}
    fitting['weight'] /= fitting['weight'].mean()
    return fitting


def predict_preferences(model, data, eligible):
    primary, context, merit = inputs(data)
    left, right, row_score = [], [], []
    boundaries = blocks(data)
    for q, (start, stop) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        if not eligible[q]:
            continue
        candidates = np.arange(start, stop - 1)
        if not len(candidates):
            continue
        chosen = candidates[np.argsort(-merit[candidates])[:14]]
        row_score.extend(chosen.tolist())
        a, b = np.triu_indices(len(chosen), k=1)
        left.extend(chosen[a].tolist())
        right.extend(chosen[b].tolist())
    left, right = np.asarray(left), np.asarray(right)
    strength = np.exp(np.clip(merit + 2., -2., 2.))
    evidence = np.zeros(len(merit))
    weights = np.zeros(len(merit))
    for start in range(0, len(left), 25000):
        a, b = left[start:start + 25000], right[start:start + 25000]
        first = model.predict_proba(pair_columns(primary, context, a, b))[:, 1]
        second = model.predict_proba(pair_columns(primary, context, b, a))[:, 1]
        preference = logit(np.clip(.5 * (first + 1 - second), .015, .985))
        np.add.at(evidence, a, preference * strength[b])
        np.add.at(evidence, b, -preference * strength[a])
        np.add.at(weights, a, strength[b])
        np.add.at(weights, b, strength[a])
    answer = np.zeros(len(merit), dtype=np.float32)
    r = np.asarray(row_score)
    answer[r] = np.exp(.85 * evidence[r] / np.maximum(weights[r], 1e-12))
    return answer


def predict(training, data, original, species, seed):
    path = PREDICTIONS / f'{species}_{seed}.npz'
    if path.exists():
        cached = read(path)
        assert np.array_equal(cached['query'], data['query'])
        assert np.array_equal(cached['names'], data['names'])
        return cached['p']
    groups = data['groups'][blocks(data)[:-1]]
    trials = (None,) if seed == 'test' else tuple(matched_folds(species, seed, original))
    results = np.zeros(len(data['query']), np.float32)
    for fold, excluded in enumerate(trials, 1):
        fit = np.ones(len(training['y']), dtype=bool) if excluded is None else ~np.isin(training['groups'], excluded)
        target = np.ones(len(groups), dtype=bool) if excluded is None else np.isin(groups, excluded)
        model = HistGradientBoostingClassifier(max_iter=115, learning_rate=.067, max_leaf_nodes=19,
                                               min_samples_leaf=135, l2_regularization=24., random_state=147)
        model.fit(training['X'][fit], training['y'][fit], sample_weight=training['weight'][fit])
        results += predict_preferences(model, data, target)
        print(species, seed, 'paired ranker fold', fold, 'complete', flush=True)
    np.savez_compressed(path, p=results, query=data['query'], names=data['names'])
    return results


def order(pack, predictions, labels, trial):
    _, _, before, _, _, _, current, names = pack
    amount, cutoff = trial
    if amount == 0.:
        return before
    known = labels != UNKNOWN
    labels = labels[known]
    posterior = predictions[:, known]
    union = np.union1d(labels, names)
    combined = np.zeros((len(before), len(union)), np.float32)
    combined[:, np.searchsorted(union, names)] = (1 - amount) * current
    combined[:, np.searchsorted(union, labels)] += amount * posterior
    ordered = union[np.argsort(-combined, axis=1, kind='stable')[:, :5]]
    old_position = np.where((before == UNKNOWN).any(axis=1), (before == UNKNOWN).argmax(axis=1), 5)
    ranks = insert_novel(ordered, old_position)
    keep = current.max(axis=1) >= cutoff
    ranks[keep] = before[keep]
    return ranks


def run_species(train, test, frame, x, species, prior, previous, output):
    fitting = fitting_data(species)
    novelty = novelty_fitting(train, frame, x) if species == 'hyena' else None
    unchanged = (0., 1.)
    families = {'full': [unchanged, *((w, 1.) for w in (.15, .30, .50, .70))],
                'uncertain': [unchanged, *((w, c) for w in (.25, .50, .75) for c in (.75, .90))]}
    splits = {family: {} for family in families}
    for seed in SPLITS[species]:
        pack = prepare(train, frame, x, species, seed, prior, previous, novelty)
        original, _, before, *_ = pack
        data = read(CACHE / f'{species}_{seed}.npz')
        p, labels = probability_consensus(data, predict(fitting, data, original, species, seed),
                                          data['neighbors'], data['links'], .42)
        if seed == CALIBRATION:
            chosen = {family: max(choices, key=lambda setting: score(original, order(
                pack, p, labels, setting))['all']) for family, choices in families.items()}
        for family, choice in chosen.items():
            after = order(pack, p, labels, choice)
            result = {'baseline': score(original, before), 'candidate': score(original, after),
                      'top1_changes': int((before[:, 0] != after[:, 0]).sum())}
            splits[family][str(seed)] = result
            print(species, seed, family, choice, result, flush=True)
    valid = [family for family, results in splits.items()
             if all(v['candidate']['all'] > v['baseline']['all'] for v in results.values())]
    selected = max(valid, key=lambda family: splits[family][str(CONFIRMATION)]['candidate']['all']) if valid else None
    result = {'selected': selected, 'settings': chosen, 'validation': splits}
    if selected is not None:
        pack = prepare(train, frame, x, species, 'test', prior, previous, novelty)
        data = read(CACHE / f'{species}_test.npz')
        p, labels = probability_consensus(data, predict(fitting, data, pack[0], species, 'test'),
                                          data['neighbors'], data['links'], .42)
        before, after = pack[2], order(pack, p, labels, chosen[selected])
        ids = frame.iloc[pack[1]['query']].id
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(row) for row in before])
        take = test.species == species
        output.loc[take, 'predictions'] = output.loc[take, 'id'].map(
            pd.Series([' '.join(row) for row in after], index=ids))
        result['top1_changes'] = int((before[:, 0] != after[:, 0]).sum())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPECIES)
    args = parser.parse_args()
    PREDICTIONS.mkdir(exist_ok=True)
    train, test, frame, x = load()
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species']
    base = pd.read_csv(ROOT / BASE)
    output = base.copy()
    reports = {sp: run_species(train, test, frame, x, sp, prior[sp], current[sp]['setting'], output)
               for sp in ((args.species,) if args.species else SPECIES)}
    verify_submission(output, test, train)
    assert set(train.id).isdisjoint(output.id)
    suffix = f'_{args.species}' if args.species else ''
    filename = BASE if output.equals(base) else f'submission_candidate_tournament{suffix}.csv'
    if filename != BASE:
        output.to_csv(ROOT / filename, index=False)
    (ROOT / f'candidate_tournament_results{suffix}.json').write_text(json.dumps(
        {'recommendation': filename, 'rows': len(output), 'species': reports}, indent=2) + '\n')
    print(filename, len(output), 'verified test rows', flush=True)


if __name__ == '__main__':
    main()
