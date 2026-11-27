"""Compare competing IDs with gallery-derived pose and stability evidence."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier

from cohort_ensemble import augment_training, baseline_mass
from confirm_anchor_gallery import extra_audit
from gallery_stability import gallery_channels, obtain
from hard_example_training import FOLDER as HARD_CACHE, SCENARIOS, mix_order
from hyena_impostor import append_features
from identity_likelihood import viewpoint_groups
from improve_v3 import SEEDS
from known_identity_head import UNKNOWN, baseline_case, novelty_fitting, score
from pose_rank_pipeline import combine, read, verify_submission
from run_listwise import CALIBRATION, CONFIRMATION, matched_folds
from verify_query_rank import PairEvidence, blocks
from wildlife import ROOT, load


BASE = 'submission_confirmed_anchors.csv'
CACHE = ROOT / 'gallery_stability_cache'
LEOPARD_EXTRA = 44291
WEIGHTS = (0., .15, .3, .5, .7)


def keep_anchor_order(base, names, anchor, setting):
    """Represent the existing anchor ranking without altering novelty mass."""
    cutoff, weight, method = setting
    assert method == 'known'
    high = anchor.max(axis=1)
    second = np.partition(anchor, -2, axis=1)[:, -2]
    active = np.flatnonzero((high >= cutoff) & (high - second >= .08))
    if not len(active):
        return base
    positions = np.flatnonzero(names != UNKNOWN)
    known = base[np.ix_(active, positions)]
    proposed = (1 - weight) * known / np.maximum(known.sum(axis=1, keepdims=True), 1e-12)
    picked = np.searchsorted(positions, anchor[active].argmax(axis=1))
    proposed[np.arange(len(active)), picked] += weight
    previous_order = np.sort(known, axis=1)[:, ::-1]
    new_order = np.argsort(-proposed, axis=1, kind='stable')
    replacement = np.zeros_like(known)
    np.put_along_axis(replacement, new_order, previous_order, axis=1)
    result = base.copy()
    result[np.ix_(active, positions)] = replacement
    return result


def reference(train, frame, features, species, seed, prior, novelty):
    if seed == LEOPARD_EXTRA:
        data, mass, names, support, _, _ = extra_audit(train, frame, features, PairEvidence(frame, species))
        linked = data['neighbors'], data['links']
    else:
        data, mass, names, nn, cc = baseline_mass(train, frame, features, species, seed, novelty, prior)
        linked = nn, cc
        support = read(ROOT / f'anchor_gallery_cache/{species}_{seed}.npz')['support'] if species == 'leopard' else None
    if species == 'leopard':
        current = json.loads((ROOT / 'confirmed_anchor_results.json').read_text())
        if current['selected']:
            mass = keep_anchor_order(mass, names, support, current['parameters'])
    return data, mass, names, linked


def expanded_case(train, frame, features, species, seed, source, gallery=None, queries=None):
    path = CACHE / f'{species}_expanded_{seed}.npz'
    original_queries = source['query'][blocks(source)[:-1]]
    if path.exists():
        cached = read(path)
        assert np.array_equal(cached['query'][blocks(cached)[:-1]], original_queries)
        return cached
    labels = frame.identity.to_numpy()
    if gallery is None:
        gallery, queries, names, values = obtain(train, frame, features, species, seed)
    else:
        views = frame.viewpoint.fillna('missing').to_numpy()
        names, values = gallery_channels(features, gallery, queries, labels, views)
    assert np.array_equal(queries, original_queries)
    result = append_features(source, names, values[:, :, [1, 2, 3, 6]], labels[gallery])
    np.savez_compressed(path, **result)
    print(species, seed, 'expanded preference candidates ready', len(queries), flush=True)
    return result


def prepare_training(train, frame, features, species, prior):
    cases = []
    ordinary = [seed for seed, _ in SEEDS] + ([7811, 7192] if species == 'leopard' else [])
    for seed in ordinary:
        data = baseline_case(train, frame, features, species, seed)
        cases.append(expanded_case(train, frame, features, species, seed, data))
    # The hard-example split uses extra galleries for hyenas. Reuse their
    # original simulated gallery construction rather than guessing a split.
    if prior['selected']:
        from hard_example_training import hard_split
        for seed, design in SCENARIOS:
            data = read(HARD_CACHE / f'{species}_{design}_{seed}.npz')
            gallery, queries = hard_split(train, frame, species, seed, design)
            cases.append(expanded_case(train, frame, features, species, seed, data, gallery, queries))
    ordinary_rows, sizes = augment_training(species, prior)
    data = combine(cases)
    a, b = blocks(ordinary_rows), blocks(data)
    assert np.array_equal(ordinary_rows['query'][a[:-1]], data['query'][b[:-1]])
    return data, np.repeat(sizes[a[:-1]], np.diff(b))


def feature_columns(width):
    values = np.r_[np.arange(14), np.arange(41, 86, 5), [92, 93], np.arange(94, width, 4)]
    context = np.array([15, 17, 23, 25, 31, 35, 37, 86, 87, 88, 89, 90, 91])
    return values, context


def comparison_features(values, a, b):
    compare, context = feature_columns(values.shape[1])
    x, y = values[np.ix_(a, compare)], values[np.ix_(b, compare)]
    shift = x - y
    return np.column_stack([shift, np.abs(shift), np.fmax(x, y), values[np.ix_(a, context)]]).astype(np.float32)


def training_pairs(data, weight):
    first, second, groups, weights = [], [], [], []
    feature = data['X']
    for lo, hi in zip(blocks(data)[:-1], blocks(data)[1:]):
        rows = np.arange(lo, hi)
        known = rows[data['names'][rows] != UNKNOWN]
        winners = known[data['y'][known].astype(bool)]
        if len(winners) != 1:
            continue
        target = winners[0]
        competitors = known[known != target]
        if not len(competitors):
            continue
        strength = np.nan_to_num(feature[competitors, 0], nan=-1.)
        extra = np.nan_to_num(feature[competitors, -16], nan=-1.)
        priorities = np.argsort(-strength)[:6]
        further = np.argsort(-extra)[:3]
        matched = competitors[np.unique(np.r_[priorities, further])]
        first.extend([target] * len(matched))
        second.extend(matched.tolist())
        groups.extend([data['groups'][target]] * len(matched))
        weights.extend([weight[target] / np.sqrt(len(matched))] * len(matched))
    left, right = np.asarray(first), np.asarray(second)
    data = {'X': comparison_features(feature, np.r_[left, right], np.r_[right, left]),
            'y': np.r_[np.ones(len(left), dtype=np.int8), np.zeros(len(left), dtype=np.int8)],
            'groups': np.tile(np.asarray(groups), 2), 'weight': np.tile(np.asarray(weights), 2)}
    return data


def new_estimator():
    return HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=13, min_samples_leaf=150,
                                          l2_regularization=25., learning_rate=.065, random_state=571)


def predict_borda(model, case, eligible):
    compact = {name: field[eligible] for name, field in case.items()}
    left, right = [], []
    for lo, hi in zip(blocks(compact)[:-1], blocks(compact)[1:]):
        ix, jx = np.triu_indices(hi - lo, k=1)
        left.extend((lo + ix).tolist())
        right.extend((lo + jx).tolist())
    left, right = np.asarray(left), np.asarray(right)
    wins, matches = np.zeros(len(compact['y'])), np.zeros(len(compact['y']))
    for start in range(0, len(left), 30000):
        a, b = left[start:start+30000], right[start:start+30000]
        p = model.predict_proba(comparison_features(compact['X'], a, b))[:, 1]
        reverse = model.predict_proba(comparison_features(compact['X'], b, a))[:, 1]
        balanced = np.clip(.5 * (p + 1 - reverse), .015, .985)
        np.add.at(wins, a, logit(balanced))
        np.add.at(wins, b, -logit(balanced))
        np.add.at(matches, a, 1.)
        np.add.at(matches, b, 1.)
    merits = wins / np.maximum(matches, 1.)
    span = blocks(compact)
    repeat = np.diff(span)
    stable = np.exp(merits - np.repeat(np.maximum.reduceat(merits, span[:-1]), repeat))
    return stable / np.repeat(np.add.reduceat(stable, span[:-1]), repeat)


def predict(train, data, original, species, seed):
    know = data['names'] != UNKNOWN
    known = {key: value[know] for key, value in data.items()}
    path = CACHE / f'{species}_preference_{seed}.npz'
    if path.exists():
        saved = read(path)
        assert np.array_equal(saved['query'], known['query']) and np.array_equal(saved['names'], known['names'])
        return known, saved['p']
    if seed == 'test':
        model = new_estimator().fit(train['X'], train['y'], sample_weight=train['weight'])
        p = predict_borda(model, data, know)
    else:
        p = np.zeros(len(known['y']))
        for fold, excluded in enumerate(matched_folds(species, seed, original), 1):
            a = ~np.isin(train['groups'], excluded)
            b = np.isin(known['groups'], excluded)
            eligible = know & np.isin(data['groups'], excluded)
            model = new_estimator().fit(train['X'][a], train['y'][a], sample_weight=train['weight'][a])
            p[b] = predict_borda(model, data, eligible)
            print(species, seed, 'paired preference fold', fold, 'ready', flush=True)
    np.savez_compressed(path, p=p, query=known['query'], names=known['names'])
    return known, p


def conditional(data, p):
    labels, cols = np.unique(data['names'], return_inverse=True)
    spans = blocks(data)
    rows = np.repeat(np.arange(len(spans) - 1), np.diff(spans))
    dense = np.zeros((len(spans) - 1, len(labels)), np.float32)
    dense[rows, cols] = p
    return dense, labels


def run_species(train, test, frame, features, species, prior, output):
    novelty = novelty_fitting(train, frame, features) if species == 'hyena' else None
    training, weights = prepare_training(train, frame, features, species, prior)
    pairs = training_pairs(training, weights)
    print(species, len(pairs['y']), 'paired supervision rows', flush=True)
    prior_score, selected = {}, 0.
    for seed in (CALIBRATION, CONFIRMATION):
        origin, base, names, _ = reference(train, frame, features, species, seed, prior, novelty)
        data = expanded_case(train, frame, features, species, seed, origin)
        known, prediction = predict(pairs, data, origin, species, seed)
        proposal, labels = conditional(known, prediction)
        trials = WEIGHTS if seed == CALIBRATION else tuple(dict.fromkeys([0., selected]))
        scores = {mix: score(data, mix_order(base, names, proposal, labels, (mix, 'known'))) for mix in trials}
        if seed == CALIBRATION:
            selected = max(trials, key=lambda mix: scores[mix]['all'])
        prior_score[seed] = {'baseline': scores[0.], 'trial': scores[selected]}
        print(species, seed, 'MAP@5', {k: v['all'] for k, v in scores.items()}, flush=True)
    valid = selected > 0 and all(item['trial']['all'] >= item['baseline']['all'] + .001 for item in prior_score.values())
    report = {'selected': valid, 'mix': selected, 'validation': prior_score}
    if valid and species == 'leopard':
        origin, base, names, _ = reference(train, frame, features, species, LEOPARD_EXTRA, prior, novelty)
        data = expanded_case(train, frame, features, species, LEOPARD_EXTRA, origin)
        known, prediction = predict(pairs, data, origin, species, LEOPARD_EXTRA)
        proposal, labels = conditional(known, prediction)
        a = score(data, mix_order(base, names, proposal, labels, (0., 'known')))
        b = score(data, mix_order(base, names, proposal, labels, (selected, 'known')))
        report['extra_leopard'] = {'baseline': a, 'trial': b}
        report['selected'] = b['all'] >= a['all']
        print(species, LEOPARD_EXTRA, report['extra_leopard'], flush=True)
    if not report['selected']:
        return report
    origin, base, names, _ = reference(train, frame, features, species, 'test', prior, novelty)
    data = expanded_case(train, frame, features, species, 'test', origin)
    known, prediction = predict(pairs, data, origin, species, 'test')
    proposal, labels = conditional(known, prediction)
    before = mix_order(base, names, proposal, labels, (0., 'joint'))
    ids = frame.iloc[data['query'][blocks(data)[:-1]]].id
    expected = output.set_index('id').loc[ids, 'predictions'].to_numpy()
    assert np.array_equal(expected, [' '.join(row) for row in before])
    after = mix_order(base, names, proposal, labels, (selected, 'known'))
    assert np.array_equal(before == UNKNOWN, after == UNKNOWN)
    values = pd.Series([' '.join(row) for row in after], index=ids)
    mask = test.species == species
    output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(values)
    report['test_rank_one_changes'] = int((before[:, 0] != after[:, 0]).sum())
    return report


def finalize(train, test, baseline, output, reports, suffix):
    verify_submission(output, test, train)
    name = f'submission_preference_ranker{suffix}.csv' if not output.equals(baseline) else BASE
    if name != BASE:
        output.to_csv(ROOT / name, index=False)
    result = {'recommendation': name, 'rows': len(output), 'species': reports}
    for seed in (CALIBRATION, CONFIRMATION):
        current = [(x['validation'][str(seed)], x['selected']) for x in reports.values()]
        sizes = [r['baseline']['queries'] for r, _ in current]
        result[str(seed)] = {'baseline': float(np.average([r['baseline']['all'] for r, _ in current], weights=sizes)),
                             'selected': float(np.average([r['trial' if use else 'baseline']['all'] for r, use in current], weights=sizes)),
                             'queries': sum(sizes)}
    (ROOT / f'preference_ranker_results{suffix}.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--species', choices=('hyena', 'leopard'))
    mode.add_argument('--finalize', action='store_true')
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    train, test, frame, features = load()
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    baseline = pd.read_csv(ROOT / BASE)
    output = baseline.copy()
    reports = {}
    for species in (args.species,) if args.species else ('hyena', 'leopard'):
        if args.finalize:
            saved = json.loads((ROOT / f'preference_ranker_results_{species}.json').read_text())
            reports[species] = saved['species'][species]
            if reports[species]['selected']:
                candidate = pd.read_csv(ROOT / saved['recommendation'])
                assert candidate.id.equals(output.id)
                subset = test.species == species
                output.loc[subset, 'predictions'] = candidate.loc[subset, 'predictions']
        else:
            reports[species] = run_species(train, test, frame, features, species, prior[species], output)
    finalize(train, test, baseline, output, json.loads(json.dumps(reports)), f'_{args.species}' if args.species else '')


if __name__ == '__main__':
    main()
