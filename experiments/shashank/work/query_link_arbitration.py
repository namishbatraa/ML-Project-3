"""Combine independent SIFT query links with the species-specific ensemble."""
import argparse
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from additional_ensemble_audit import reference as leopard_reference
from descriptor_search import index_data
from gallery_adaptation import domain_columns, sample_importance
from gallery_metric_modes import TEST_LIKE_SEED
from identity_likelihood import viewpoint_groups
from known_identity_head import UNKNOWN, novelty_fitting, score
from listwise_mlp import FeatureScale
from multi_retrieval import CACHE as RETRIEVAL_CACHE
from open_set_arbitration import apply as apply_novelty, build_options, evaluate_models
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import SPLITS
from run_listwise import matched_folds
from sift_arbitration import AUDITS, DEVELOPMENT, choose, predict, prepare_actions
from sift_query_links import CACHE, find_links
from sighting_tree import independent_mass
from test_like_hyena_audit import POLICY, reference as hyena_reference
from verify_query_rank import PairEvidence
from wildlife import ROOT, load


PUBLISHED = 'submission_species_arbitration.csv'
MODES = ('preserve_novelty', 'joint')


@dataclass
class Case:
    pack: tuple
    before: np.ndarray
    target: np.ndarray
    actions: np.ndarray
    info: np.ndarray
    receiver: np.ndarray
    donor: np.ndarray
    gain: np.ndarray
    weights: np.ndarray
    edges: dict


def placements(before, candidate):
    known = [v for v in before if v != candidate and v != UNKNOWN]
    novelty = next((j for j, v in enumerate(before) if v == UNKNOWN), 5)
    results = []
    if candidate == UNKNOWN:
        ranks = [[UNKNOWN, *known][:5]] if novelty > 0 else []
        return [(1, names) for names in ranks if len(names) == 5]
    names = [candidate, *known]
    keep = names[:5] if novelty == 5 else [*names[:novelty], UNKNOWN, *names[novelty:4]]
    results.append((0, keep))
    if novelty == 0:
        results.append((1, [candidate, UNKNOWN, *known[:3]]))
    return [(kind, row) for kind, row in results if len(row) == 5 and row != before.tolist()]


def link_actions(frame, before, pack, data, direct, edges, extractor, weights):
    query = edges['query']
    names = np.append(pack[7], UNKNOWN)
    old_column = np.searchsorted(pack[7], before[:, 0]).clip(0, len(names) - 2)
    old_column = np.where(before[:, 0] == UNKNOWN, len(names) - 1, old_column)
    assert np.array_equal(names[old_column], before[:, 0])
    queries = pack[1]
    target = np.where(queries['novel'], UNKNOWN, queries['groups'])
    assert np.array_equal(queries['query'], query)
    photo_a, photo_b = edges['a'], edges['b']
    raw = extractor.raw[query[photo_a], query[photo_b]]
    white = extractor.white[extractor.local[query[photo_a]], extractor.local[query[photo_b]]]
    view = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())[query]
    existing = np.maximum(
        np.where(data['neighbors'][photo_a] == photo_b[:, None], data['links'][photo_a], 0.).max(axis=1),
        np.where(data['neighbors'][photo_b] == photo_a[:, None], data['links'][photo_b], 0.).max(axis=1))
    count = edges['shape'][:, :2].min(axis=1)
    coverage = edges['shape'][:, 2:].min(axis=1)
    edge_value = np.log1p(count) * np.sqrt(coverage)
    numeric = np.column_stack([np.log1p(edges['shape'][:, :2]), edges['shape'][:, 2:],
                               edges['retrieval'], raw, white, existing, view[photo_a] == view[photo_b]])
    by_receiver = [[] for _ in query]
    for i, (a, b) in enumerate(zip(photo_a, photo_b)):
        by_receiver[a].append((b, i))
        by_receiver[b].append((a, i))
    old_top = direct[np.arange(len(query)), old_column]
    first = direct.argmax(axis=1)
    credit = 1. / np.arange(1, 6)
    incumbent = ((before == target[:, None]) * credit).sum(axis=1)
    actions, features, receivers, donors, gains = [], [], [], [], []
    for i, neighbors in enumerate(by_receiver):
        if not neighbors:
            continue
        js = np.array([j for j, _ in neighbors])
        ks = np.array([k for _, k in neighbors])
        same = old_column[js] == old_column[i]
        for j, k in neighbors:
            for c in set([old_column[j], first[j]]):
                candidate = names[c]
                vote = old_column[js] == c
                agreeing = (vote * edge_value[ks]).sum()
                stability = (same * edge_value[ks]).sum()
                summary = np.r_[numeric[k],
                                i == photo_a[k], direct[i, c], direct[j, c], old_top[i], old_top[j],
                                direct[i, -1], direct[j, -1], pack[5][i], pack[5][j],
                                first[j] == c, old_column[j] == c,
                                pack[4][i, 0], pack[4][j, 0], queries['pair_peak'][i], queries['pair_peak'][j],
                                agreeing, stability, len(js), candidate == UNKNOWN,
                                (before[i] == candidate).argmax() if candidate in before[i] else 5]
                for kind, revised in placements(before[i], candidate):
                    actions.append(revised)
                    features.append(np.r_[summary, kind])
                    receivers.append(i)
                    donors.append(j)
                    gains.append(np.dot(np.asarray(revised) == target[i], credit) - incumbent[i])
    group = queries['groups']
    same_identity = group[photo_a] == group[photo_b]
    edge_audit = {'tested': int(edges['tested']), 'verified': len(photo_a),
                  'novel_to_global_graph': int((existing < .94).sum()),
                  'verified_same_identity': int(same_identity.sum()),
                  'new_same_identity': int((same_identity & (existing < .94)).sum()),
                  'disagreeing_first_picks': int((before[photo_a, 0] != before[photo_b, 0]).sum())}
    return Case(pack, before, target, np.asarray(actions, dtype=before.dtype), np.asarray(features, dtype=np.float32),
                np.asarray(receivers, dtype=int), np.asarray(donors, dtype=int), np.asarray(gains), weights, edge_audit)


def make_predictions(source, target, seed, species):
    model_names = ('ridge', 'trees')
    outputs = {key: np.full(len(target.gain), -np.inf) for key in model_names}
    if not len(target.gain):
        return dict(outputs, ensemble=outputs['ridge'])
    x, y = (np.concatenate([getattr(case, field) for case in source]) for field in ('info', 'gain'))
    left, right = (np.concatenate([case.pack[1]['groups'][getattr(case, field)] for case in source])
                   for field in ('receiver', 'donor'))
    weights = np.concatenate([case.weights[case.receiver] / np.sqrt(
        np.bincount(case.receiver, minlength=len(case.before))[case.receiver]) for case in source])
    labels = target.pack[1]['groups'][target.receiver]
    folds = (None,) if seed == 'test' else tuple(matched_folds(species, seed, target.pack[0]))
    for omitted in folds:
        train = np.ones(len(x), dtype=bool) if omitted is None else ~(np.isin(left, omitted) | np.isin(right, omitted))
        query = np.ones(len(labels), dtype=bool) if omitted is None else np.isin(labels, omitted)
        if not query.any():
            continue
        scale = FeatureScale().fit(x[train])
        ridge = Ridge(alpha=52.).fit(scale.transform(x[train]), y[train], sample_weight=weights[train])
        outputs['ridge'][query] = ridge.predict(scale.transform(target.info[query]))
        tree = HistGradientBoostingRegressor(max_iter=85, max_leaf_nodes=9, l2_regularization=24.,
                                             min_samples_leaf=28, learning_rate=.062, random_state=3242)
        tree.fit(x[train], y[train], sample_weight=weights[train])
        outputs['trees'][query] = tree.predict(target.info[query])
    assert all(np.isfinite(values).all() for values in outputs.values())
    return dict(outputs, ensemble=.45 * outputs['ridge'] + .55 * outputs['trees'])


def revise(case, prediction, setting, mode):
    key, floor = setting
    output = case.before.copy()
    if not len(case.gain):
        return output
    values = prediction[key].copy()
    if mode == 'preserve_novelty':
        values[case.info[:, -1] != 0] = -np.inf
    winner = np.full(len(output), floor)
    np.maximum.at(winner, case.receiver, values)
    use = (values > floor) & (values == winner[case.receiver])
    selected = np.full(len(output), -1, dtype=int)
    np.maximum.at(selected, case.receiver[use], np.flatnonzero(use))
    active = selected >= 0
    output[active] = case.actions[selected[active]]
    return output


def metrics(case, output):
    old = ((case.before == case.target[:, None]) / np.arange(1, 6)).sum(axis=1)
    new = ((output == case.target[:, None]) / np.arange(1, 6)).sum(axis=1)
    potential = np.zeros(len(old))
    np.maximum.at(potential, case.receiver, case.gain)
    return {'baseline': score(case.pack[0], case.before), 'candidate': score(case.pack[0], output),
            'test_like_gain': float(np.average(new - old, weights=case.weights)),
            'oracle_delta': float(potential.mean()), 'first_changes': int((case.before[:, 0] != output[:, 0]).sum())}


def paired_interval(case, output):
    ranks = 1. / np.arange(1, 6)
    delta = ((output == case.target[:, None]) * ranks).sum(axis=1)
    delta -= ((case.before == case.target[:, None]) * ranks).sum(axis=1)
    _, labels = np.unique(case.pack[1]['groups'], return_inverse=True)
    effects = np.bincount(labels, weights=delta)
    sizes = np.bincount(labels)
    rng = np.random.default_rng(64219)
    sampled = rng.integers(len(effects), size=(3000, len(effects)))
    scores = effects[sampled].sum(axis=1) / sizes[sampled].sum(axis=1)
    return np.quantile(scores, [.025, .975]).tolist()


def run_species(train, frame, features, species, prior, current, published, validation_orders=None):
    domain = domain_columns(read(RETRIEVAL_CACHE / f'{species}_test.npz'))
    extractor = PairEvidence(frame, species)
    index = index_data(train, frame, species)
    dev = DEVELOPMENT if species == 'leopard' else SPLITS[species]
    if species == 'leopard':
        fusion = json.loads((ROOT / 'corroborated_ensemble_results.json').read_text())
        baseline_setting = fusion['settings'][fusion['selected']]
        baseline_model = json.loads((ROOT / 'sift_arbitration_results.json').read_text())
        baseline_mode = baseline_model['settings'][baseline_model['selected']]

        def original(seed):
            source = leopard_reference(train, frame, features, extractor, seed) if seed == TEST_LIKE_SEED else None
            return prepare_actions(train, frame, features, extractor, seed, index, domain,
                                   baseline_setting, prior, current, external=source)

        trained = {seed: original(seed) for seed in AUDITS}

        def baseline(seed):
            data = trained[seed] if seed in trained else original(seed)
            if seed == 'test':
                return data.case[0], None
            fitting = AUDITS if seed == TEST_LIKE_SEED else DEVELOPMENT
            result = choose(data, predict([trained[i] for i in fitting if i != seed], data, seed),
                            baseline_mode)
            return data.case[0], result

    else:
        novelty = novelty_fitting(train, frame, features)
        model = json.loads((ROOT / 'open_set_arbitration_results_hyena.json').read_text())['species'][species]
        baseline_mode = model['settings'][POLICY]

        def original(seed):
            source = hyena_reference(train, frame, features, extractor, prior) if seed == TEST_LIKE_SEED else None
            return build_options(train, frame, features, species, seed, prior, current, novelty,
                                 extractor, domain, None, None, external_reference=source)

        trained = {seed: original(seed) for seed in dev}

        def baseline(seed):
            data = trained[seed] if seed in trained else original(seed)
            if seed == 'test':
                return data.pack, None
            result = apply_novelty(data, evaluate_models([case for i, case in trained.items() if i != seed],
                                                       data, species, seed), baseline_mode)
            return data.pack, result

    def make_case(seed):
        path = CACHE / f'{species}_{seed}.npz'
        if not path.exists():
            find_links(train, frame, species, seed, index)
        edges = read(path)
        pack, before = baseline(seed)
        if seed == 'test':
            ids = frame.iloc[edges['query']].id
            before = np.asarray(published.loc[ids].str.split().tolist())
        data = read(RETRIEVAL_CACHE / f'{species}_{seed}.npz')
        scores = read(RETRIEVAL_CACHE / f'{species}_{seed}_predictions.npz')
        direct = independent_mass(data, scores, species, pack[7], pack[5])
        return link_actions(frame, before, pack, data, direct, edges, extractor,
                            sample_importance(domain_columns(data), domain))

    cases = {seed: make_case(seed) for seed in (*dev, TEST_LIKE_SEED)}
    predictions = {seed: make_predictions([cases[s] for s in dev if s != seed], case, seed, species)
                   for seed, case in cases.items()}
    options = [(head, floor) for head in ('ridge', 'trees', 'ensemble') for floor in (.04, .085, .16)]
    report = {'settings': {}, 'validation': {}, 'edge_audit': {seed: case.edges for seed, case in cases.items()}}
    for mode in MODES:
        setting = max(options, key=lambda cfg: min(
            metrics(cases[seed], revise(cases[seed], predictions[seed], cfg, mode))['test_like_gain'] for seed in dev))
        report['settings'][mode] = setting
        validation = {seed: metrics(case, revise(case, predictions[seed], setting, mode))
                      for seed, case in cases.items()}
        report['validation'][mode] = validation
    promotion = [mode for mode in MODES if all(
        result['candidate']['all'] - result['baseline']['all'] >= -.5 / result['baseline']['queries']
        and result['test_like_gain'] >= -.0005
        for seed, result in report['validation'][mode].items() if seed in dev
    ) and report['validation'][mode][TEST_LIKE_SEED]['test_like_gain'] > 0.]
    mode = max(promotion, key=lambda m: sum(report['validation'][m][s]['test_like_gain'] for s in dev)) if promotion else None
    report['selected'] = mode
    if validation_orders is not None:
        for seed, case in cases.items():
            order = case.before if mode is None else revise(case, predictions[seed], report['settings'][mode], mode)
            validation_orders[seed] = (case.pack, order)
    if mode is None:
        return report, None
    test = make_case('test')
    result = revise(test, make_predictions([cases[seed] for seed in dev], test, 'test', species),
                    report['settings'][mode], mode)
    report['test_first_changes'] = int((test.before[:, 0] != result[:, 0]).sum())
    matched = cases[TEST_LIKE_SEED]
    checked = revise(matched, predictions[TEST_LIKE_SEED], report['settings'][mode], mode)
    report['holdout_95_percent_interval'] = paired_interval(matched, checked)
    if species == 'leopard':
        seed = AUDITS[-1]
        separate = make_case(seed)
        checked = revise(separate, make_predictions([cases[i] for i in dev], separate, seed, species),
                         report['settings'][mode], mode)
        if validation_orders is not None:
            validation_orders[seed] = (separate.pack, checked)
        report['secondary_holdout'] = {'split': seed, **metrics(separate, checked),
                                       'paired_95_percent_interval': paired_interval(separate, checked)}
    return report, (test.pack[1]['query'], test.before, result)


def main():
    np.random.seed(29641)
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPLITS)
    args = parser.parse_args()
    train, test, frame, features = load()
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species']
    output = pd.read_csv(ROOT / PUBLISHED)
    published = output.set_index('id').predictions
    reports = {}
    for species in ([args.species] if args.species else SPLITS):
        reports[species], prediction = run_species(train, frame, features, species, prior[species],
                                                    current[species]['setting'], published)
        print(species, json.dumps(reports[species]), flush=True)
        if prediction is None:
            continue
        query, before, revised = prediction
        ids = frame.iloc[query].id
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(row) for row in before])
        mask = test.species == species
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(
            pd.Series([' '.join(row) for row in revised], index=ids))
    suffix = f'_{args.species}' if args.species else ''
    result = {'reference': PUBLISHED, 'species': reports}
    verify_submission(output, test, train)
    if not output.equals(pd.read_csv(ROOT / PUBLISHED)):
        result['candidate'] = f'submission_query_link_arbitration{suffix}.csv'
        output.to_csv(ROOT / result['candidate'], index=False)
    (ROOT / f'query_link_arbitration_results{suffix}.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
