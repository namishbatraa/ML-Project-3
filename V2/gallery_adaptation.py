"""Fit a gallery-only ranker for sightings with weak query-neighbor support."""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from improve_v3 import SEEDS
from known_identity_head import UNKNOWN, novelty_fitting, score
from listwise_mlp import FeatureScale
from multi_retrieval import CACHE, DENSE_CANDIDATE_FEATURES, DENSE_CONTEXT_FEATURES, HARD_SEEDS
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import BASE, SPECIES, SPLITS, insert_novel, novelty_features, prepare
from run_listwise import CALIBRATION, CONFIRMATION, matched_folds
from verify_query_rank import blocks, probability_consensus
from wildlife import ROOT, load


CHECKPOINTS = ROOT / 'gallery_adaptation_cache'


def domain_columns(data):
    span = blocks(data)
    context = data['X'][span[:-1], -DENSE_CONTEXT_FEATURES:-1]
    neighbors = data['links']
    return np.column_stack([context[:, :22], context[:, 22:33], neighbors.max(axis=1),
                            (neighbors > .94).sum(axis=1), (neighbors > .985).sum(axis=1)])


def sample_importance(source, target):
    matrix = np.concatenate([source, target])
    scale = FeatureScale().fit(matrix)
    labels = np.arange(len(matrix)) >= len(source)
    learner = LogisticRegression(C=.035, max_iter=200, class_weight='balanced')
    learner.fit(scale.transform(matrix), labels)
    odds = np.exp(learner.decision_function(scale.transform(source)))
    return np.clip(odds**.65, .40, 3.).astype(np.float32)


def gallery_only(data):
    start = data['X'].shape[1] - DENSE_CANDIDATE_FEATURES - DENSE_CONTEXT_FEATURES
    # Exclude inter-query support, the linked-neighbor maximum, and the
    # inherited features that include earlier graph propagation.
    own = data['X'][:, start:start + DENSE_CANDIDATE_FEATURES]
    context = data['X'][:, -DENSE_CONTEXT_FEATURES:]
    return np.column_stack([own[:, :-2], own[:, -1], context[:, :33]]).astype(np.float32)


def training_data(species, reference):
    seeds = [seed for seed, _ in SEEDS] + list(HARD_SEEDS)
    if species == 'leopard':
        seeds += [7811, 7192]
    cases = []
    for seed in seeds:
        data = read(CACHE / f'{species}_{seed}.npz')
        spans = blocks(data)
        y = data['y'].astype(bool)
        known = data['names'] != UNKNOWN
        positives = np.add.reduceat(y & known, spans[:-1])
        group_ids = np.repeat(np.arange(len(positives)), np.diff(spans))
        mask = known & (positives[group_ids] == 1)
        weights = sample_importance(domain_columns(data), reference)
        x = gallery_only(data)
        cluster_size = np.maximum(np.diff(spans) - 2, 1)
        target = np.zeros(len(y), dtype=np.float32)
        target[mask] = weights[group_ids[mask]]
        target[mask & y] *= 2.
        target[mask & ~y] /= np.sqrt(cluster_size[group_ids[mask & ~y]])
        if seed in HARD_SEEDS:
            target *= 1.25
        cases.append({'X': x[mask], 'y': y[mask], 'g': data['groups'][mask], 'w': target[mask]})
    return {key: np.concatenate([case[key] for case in cases]) for key in cases[0]}


def adapted_scores(training, data, original, species, seed):
    path = CHECKPOINTS / f'{species}_{seed}.npz'
    if path.exists():
        saved = read(path)
        assert np.array_equal(saved['q'], data['query']) and np.array_equal(saved['n'], data['names'])
        return saved['p']
    x = gallery_only(data)
    known = data['names'] != UNKNOWN
    scores = np.zeros(len(known), np.float32)
    folds = (None,) if seed == 'test' else tuple(matched_folds(species, seed, original))
    for i, excluded in enumerate(folds, 1):
        fit = np.ones(len(training['y']), dtype=bool) if excluded is None else ~np.isin(training['g'], excluded)
        predict = known if excluded is None else known & np.isin(data['groups'], excluded)
        model = HistGradientBoostingClassifier(max_iter=125, max_leaf_nodes=17, min_samples_leaf=115,
                                               learning_rate=.069, l2_regularization=24., random_state=813)
        model.fit(training['X'][fit], training['y'][fit], sample_weight=training['w'][fit])
        values = model.predict_proba(x[predict])[:, 1]
        scores[predict] = (values / np.maximum(1. - values, .07))**1.12
        print(species, seed, 'gallery-only fold', i, 'complete', flush=True)
    np.savez_compressed(path, q=data['query'], n=data['names'], p=scores)
    return scores


def conditional(matrix, labels):
    allowed = labels != UNKNOWN
    candidate = matrix[:, allowed]
    return candidate / np.maximum(candidate.sum(axis=1, keepdims=True), 1e-12), labels[allowed]


def proposals(training, data, original, species, seed):
    pred = read(CACHE / f'{species}_{seed}_predictions.npz')
    assert np.array_equal(pred['query'], data['query']) and np.array_equal(pred['names'], data['names'])
    nn, links = data['neighbors'], data['links']
    tree, labels = probability_consensus(data, pred['hgb'], nn, links, 0.)
    net, _ = probability_consensus(data, pred['mlp'], nn, links, 0.)
    original_raw = tree if species == 'hyena' else .45 * tree + .55 * net
    raw, known = conditional(original_raw, labels)
    evidence, _ = probability_consensus(data, adapted_scores(training, data, original, species, seed),
                                        nn, links, 0.)
    new, _ = conditional(evidence, labels)
    # Permit a neighbor vote when both gallery-only branches offer compatible
    # predictions and the same-identity edge is strong.
    linked = np.zeros_like(new)
    weight = np.zeros((len(new), 1), np.float32)
    self_best = raw.argmax(axis=1)
    for col in range(nn.shape[1]):
        neighbor = nn[:, col]
        edge = np.maximum(links[:, col] - .955, 0.) / .045
        agrees = (raw[neighbor, self_best] >= .05) | (raw.max(axis=1) < .48)
        edge = (edge * agrees).astype(np.float32)[:, None]
        linked += edge * new[neighbor]
        weight += edge
    supported = (.25 * weight.clip(0., 1.)) * linked / np.maximum(weight, 1e-12)
    recalled = (1. - .25 * weight.clip(0., 1.)) * new + supported
    return {'raw': raw, 'gallery': new, 'supported': recalled, 'mixed': .55 * new + .45 * raw}, known


def order(pack, values, labels, neighbors, setting):
    _, _, before, _, _, _, old, names = pack
    model, weight, gate = setting
    if weight == 0.:
        return before
    union = np.union1d(names, labels)
    vote = np.zeros((len(before), len(union)), dtype=np.float32)
    vote[:, np.searchsorted(union, names)] = (1. - weight) * old
    vote[:, np.searchsorted(union, labels)] += weight * values[model]
    guide = union[np.argsort(-vote, axis=1, kind='stable')[:, :5]]
    novelty = np.where((before == UNKNOWN).any(axis=1), (before == UNKNOWN).argmax(axis=1), 5)
    ranks = insert_novel(guide, novelty)
    if gate == 'isolated':
        locked = (neighbors.max(axis=1) > .945) | (old.max(axis=1) > .93)
        ranks[locked] = before[locked]
    return ranks


def weighted_map(original, ranking, weight):
    start = blocks(original)[:-1]
    novel = original['y'][original['names'] == UNKNOWN].astype(bool)
    truth = np.where(novel, UNKNOWN, original['groups'][start])
    ap = ((ranking == truth[:, None]) / np.arange(1, 6)).sum(axis=1)
    return float(np.average(ap, weights=weight))


def run_species(train, test, frame, x, species, prior, current, output):
    test_context = domain_columns(read(CACHE / f'{species}_test.npz'))
    training = training_data(species, test_context)
    novelty = novelty_fitting(train, frame, x) if species == 'hyena' else None
    unchanged = ('raw', 0., 'all')
    families = {'unweighted_choice': [unchanged], 'test_like_choice': [unchanged]}
    for choices in families.values():
        choices.extend((kind, weight, gate) for kind in ('raw', 'gallery', 'supported', 'mixed')
                       for weight in (.20, .40, .60) for gate in ('all', 'isolated'))
    results = {family: {} for family in families}
    for seed in SPLITS[species]:
        pack = prepare(train, frame, x, species, seed, prior, current, novelty)
        original, case, before, *_ = pack
        data = read(CACHE / f'{species}_{seed}.npz')
        weight = sample_importance(domain_columns(data), test_context)
        values, labels = proposals(training, data, original, species, seed)
        def make(setting):
            return order(pack, values, labels, data['links'], setting)
        if seed == CALIBRATION:
            frozen = {family: max(variants, key=(
                (lambda setting: weighted_map(original, make(setting), weight)) if family == 'test_like_choice'
                else (lambda setting: score(original, make(setting))['all'])))
                      for family, variants in families.items()}
        for family, setting in frozen.items():
            after = make(setting)
            item = {'baseline': score(original, before), 'candidate': score(original, after),
                    'weighted_baseline': weighted_map(original, before, weight),
                    'weighted_candidate': weighted_map(original, after, weight),
                    'top1_changes': int((before[:, 0] != after[:, 0]).sum())}
            results[family][str(seed)] = item
            print(species, seed, family, setting, item, flush=True)
    passed = [family for family, values in results.items() if all(
        v['candidate']['all'] > v['baseline']['all'] and v['weighted_candidate'] >= v['weighted_baseline']
        for v in values.values())]
    selected = max(passed, key=lambda family: results[family][str(CONFIRMATION)]['candidate']['all']) if passed else None
    report = {'selected': selected, 'settings': frozen, 'validation': results}
    if selected is not None:
        pack = prepare(train, frame, x, species, 'test', prior, current, novelty)
        data = read(CACHE / f'{species}_test.npz')
        values, labels = proposals(training, data, pack[0], species, 'test')
        result = order(pack, values, labels, data['links'], frozen[selected])
        ids = frame.iloc[pack[1]['query']].id
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(row) for row in pack[2]])
        take = test.species == species
        output.loc[take, 'predictions'] = output.loc[take, 'id'].map(
            pd.Series([' '.join(row) for row in result], index=ids))
        report['top1_changes'] = int((result[:, 0] != pack[2][:, 0]).sum())
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPECIES)
    args = parser.parse_args()
    CHECKPOINTS.mkdir(exist_ok=True)
    train, test, frame, x = load()
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    prev = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species']
    before = pd.read_csv(ROOT / BASE)
    output = before.copy()
    reports = {sp: run_species(train, test, frame, x, sp, prior[sp], prev[sp]['setting'], output)
               for sp in ((args.species,) if args.species else SPECIES)}
    verify_submission(output, test, train)
    assert set(train.id).isdisjoint(output.id)
    suffix = f'_{args.species}' if args.species else ''
    filename = BASE if output.equals(before) else f'submission_gallery_adaptation{suffix}.csv'
    if filename != BASE:
        output.to_csv(ROOT / filename, index=False)
    (ROOT / f'gallery_adaptation_results{suffix}.json').write_text(json.dumps(
        {'recommendation': filename, 'rows': len(output), 'species': reports}, indent=2) + '\n')
    print(filename, len(output), 'verified test rows', flush=True)


if __name__ == '__main__':
    main()
