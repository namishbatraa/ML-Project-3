"""Rank new SIFT evidence according to its expected reciprocal-rank benefit."""
import argparse
import json
from dataclasses import replace

import numpy as np
import pandas as pd

from background_sift import CACHE, split_features
from additional_ensemble_audit import SEED as SEPARATE_LEOPARD
from episodic_gallery import FOLDER
from episodic_ranker import anchor, ensemble, move_rank, view_availability
from gallery_adaptation import domain_columns, sample_importance
from gallery_metric_modes import TEST_LIKE_SEED
from identity_likelihood import viewpoint_groups
from known_identity_head import UNKNOWN, novelty_fitting
from multi_retrieval import CACHE as RETRIEVAL
from pose_rank_pipeline import read, verify_submission
from query_link_arbitration import Case, make_predictions, metrics, paired_interval, placements, revise
from retrieval_refinement import SPLITS, prepare
from sift_arbitration import move
from sift_query_links import CACHE as LINKS
from sift_spatial_context import build as spatial_context
from sighting_tree import independent_mass
from verify_query_rank import PairEvidence
from wildlife import ROOT, load


SOURCE = 'submission_cross_view_specialist.csv'
DESCRIPTOR_CONTEXT = 13


def load_baseline(train, frame, species, seed, fit, target_data):
    saved = read(FOLDER / f'{species}_{seed}_reference.npz')
    original = {key: saved[value] for key, value in (('query', 'row_query'), ('names', 'row_label'),
                                                    ('groups', 'row_groups'), ('y', 'row_y'))}
    original['X'] = original['query'][:, None]
    context = {key: saved[key] for key in ('query', 'groups', 'novel')}
    pack = (original, context, None, None, None, saved['open_mass'], saved['known_mass'], saved['labels'])
    before = saved['before']
    if fit['selected'] == 'cross_view':
        forecasts = read(FOLDER / f'{species}_{seed}_posterior.npz')
        assert np.array_equal(forecasts['query'], target_data['query'])
        values = ensemble(target_data, forecasts)
        guard = view_availability(train, frame, species, seed, pack, before, values)[fit['cross_view_gate']]
        before = move_rank(pack, before, values, fit['settings']['cross_view'], anchor(pack, before), guard)
    return pack, before


def search_channels(extractor, a, b, qv, pairs):
    return np.column_stack([extractor.raw[a, b], extractor.white[extractor.local[a], extractor.local[b]],
                            qv[a] == qv[b], pairs[:, 0], pairs[:, 1]]).astype(np.float32)


def shape_features(pairs, marked):
    original, spread, covered, remaining, clean_area, left, right = pairs.T
    return np.column_stack([np.log1p(covered), covered / np.maximum(original, 1.), np.log1p(remaining), clean_area,
                            left, right, np.log1p(remaining) - np.log1p(original), marked])


def old_indices(before, names):
    idx = np.searchsorted(names[:-1], before).clip(0, len(names) - 2)
    idx = np.where(before == UNKNOWN, len(names) - 1, idx)
    assert np.array_equal(names[idx], before)
    return idx


def collect(pack, old, data, p, observations, edge, geometry, extractor, weights):
    query = observations['query']
    assert np.array_equal(query, pack[1]['query'])
    names = np.append(pack[7], UNKNOWN)
    indices = old_indices(old, names)
    label = pack[1]['groups']
    target = np.where(pack[1]['novel'], UNKNOWN, label)
    credits = 1. / np.arange(1, 6)
    score_before = ((old == target[:, None]) * credits).sum(axis=1)
    views = viewpoint_groups(extractor.views)
    locations = [[] for _ in query]
    head = p.argmax(axis=1)
    first = indices[:, 0]
    q_first = observations['edge_a']
    q_second = observations['edge_b']
    a, b = query[q_first], query[q_second]
    values = observations['edge']
    raw = search_channels(extractor, a, b, views, values)
    exists = np.maximum(
        np.where(data['neighbors'][q_first] == q_second[:, None], data['links'][q_first], 0.).max(axis=1),
        np.where(data['neighbors'][q_second] == q_first[:, None], data['links'][q_second], 0.).max(axis=1))
    overlap = shape_features(values, (values[:, 5:7].max(axis=1) > 0).astype(float))
    witness = np.column_stack([raw, edge['retrieval'], exists, np.zeros(len(a)), geometry['edges']])
    for x, y, row in zip(q_first, q_second, range(len(a))):
        for i, j in ((x, y), (y, x)):
            for candidate in {head[j], first[j]}:
                locations[i].append((candidate, j, witness[row], overlap[row]))
    q_row, photos = observations['query_row'], observations['gallery_row']
    values = observations['direct']
    track = search_channels(extractor, query[q_row], photos, views, values)
    overlap = shape_features(values, (values[:, 5:7].max(axis=1) > 0).astype(float))
    direct_names = extractor.labels[photos]
    if len(photos):
        catalog = np.searchsorted(names[:-1], direct_names)
        assert np.array_equal(names[catalog], direct_names)
        values_ok = (values[:, 0] >= 8) | (values[:, 3] >= 8)
        for idx in np.flatnonzero(values_ok):
            r, c = q_row[idx], catalog[idx]
            evidence = np.r_[track[idx], 0., 0., 0., 1., geometry['direct'][idx]]
            locations[r].append((c, r, evidence, overlap[idx]))
    features, changes, receivers, donors, gain = [], [], [], [], []
    for i, local in enumerate(locations):
        if not local:
            continue
        own = p[i]
        first_known = indices[i, old[i] != UNKNOWN][0]
        support = [item for item in local if item[0] == first_known and item[1] == i]
        strongest = max(support, key=lambda item: item[2][3]) if support else None
        removed = bool(strongest is not None and strongest[2][3] >= 11. and strongest[3][1] >= .43
                       and np.expm1(max(item[3][2] for item in support)) < 9)
        challenged = (np.r_[strongest[2][3], strongest[3][1:4]] if strongest is not None else np.zeros(4))
        included = [(*item, 0.) for item in local]
        if removed:
            alternative = np.argsort(-own[:-1], kind='stable')
            alternative = alternative[alternative != first_known][:2]
            next_known = indices[i, old[i] != UNKNOWN][1:3]
            novel = [len(names) - 1] if pack[5][i] >= .08 else []
            for candidate in np.unique(np.r_[alternative, next_known, np.asarray(novel, int)]):
                included.append((candidate, i, strongest[2], strongest[3], 1.))
        for c, witness_row, base, modified, challenge in included:
            peer = p[witness_row]
            agreement = sum(item[0] == c for item in local)
            incumbent = first[i]
            basic = np.r_[base, own[c], peer[c], own[incumbent], peer[first[witness_row]], own[-1], peer[-1],
                          pack[5][i], pack[5][witness_row], i != witness_row, c == head[witness_row],
                          own.max(), peer.max(), agreement, len(local), c == len(names) - 1]
            offered = [(kind, after) for kind, after in placements(old[i], names[c])]
            if c != len(names) - 1:
                ordinary = old[i, old[i] != UNKNOWN]
                for position in (1, 2):
                    known_position = np.flatnonzero(ordinary == names[c])
                    if not len(known_position) or known_position[0] > position:
                        offered.append((0, move(old[i], names[c], position)))
            for kind, after in offered:
                position = np.flatnonzero(np.asarray(after) == names[c])[0]
                features.append(np.r_[basic, position, modified, challenged, challenge, kind])
                changes.append(after)
                receivers.append(i)
                donors.append(witness_row)
                gain.append(np.dot(np.asarray(after) == target[i], credits) - score_before[i])
    good = label[q_first] == label[q_second]
    original, area, covered, clean, new_area, left, right = observations['edge'].T
    foreground = (clean >= 8) & (new_area >= .09)
    audit = {'verified_query_pairs': int(len(a)), 'same_identity_pairs': int(good.sum()),
             'query_pairs_with_recurring_points': int((covered > 0).sum()),
             'correct_edges_losing_geometry': int((good & (covered > 0) & ~foreground).sum()),
             'false_edges_losing_geometry': int((~good & (covered > 0) & ~foreground).sum()),
             'queries_with_direct_checks': int(len(np.unique(q_row)))}
    return Case(pack, old, target, np.asarray(changes, dtype=old.dtype), np.asarray(features, dtype=np.float32),
                np.asarray(receivers, dtype=int), np.asarray(donors, dtype=int), np.asarray(gain), weights, audit)


def ablated(case):
    if not len(case.gain):
        return case
    rows = case.info[:, -2] == 0
    keep = case.info[rows].copy()
    keep[:, -(DESCRIPTOR_CONTEXT + 1):-1] = 0.
    return replace(case, info=keep, actions=case.actions[rows], receiver=case.receiver[rows],
                   donor=case.donor[rows], gain=case.gain[rows])


def execute(train, test, frame, features, species, output, validation_orders=None):
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species'][species]
    choices = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species'][species]['setting']
    fit = json.loads((ROOT / f'episodic_ranker_results_{species}.json').read_text())
    extractor = PairEvidence(frame, species)
    reference = domain_columns(read(RETRIEVAL / f'{species}_test.npz'))
    development = SPLITS[species]

    def fetch(seed):
        dataset = read(RETRIEVAL / f'{species}_{seed}.npz')
        trial = read(RETRIEVAL / f'{species}_{seed}_predictions.npz')
        if seed == 'test':
            knownness = novelty_fitting(train, frame, features) if species == 'hyena' else None
            pack = prepare(train, frame, features, species, seed, prior, choices, knownness)
            ids = frame.iloc[pack[1]['query']].id
            before = np.asarray(output.set_index('id').loc[ids, 'predictions'].str.split().tolist())
        else:
            pack, before = load_baseline(train, frame, species, seed, fit, dataset)
        local = split_features(train, frame, extractor, species, seed)
        geometry = spatial_context(train, frame, local, species, seed)
        links = read(LINKS / f'{species}_{seed}.npz')
        p = independent_mass(dataset, trial, species, pack[7], pack[5])
        weights = sample_importance(domain_columns(dataset), reference)
        return collect(pack, before, dataset, p, local, links, geometry, extractor, weights)

    cases = {s: fetch(s) for s in (*development, TEST_LIKE_SEED)}
    alternatives = {'recurrence': cases, 'standard_geometry': {s: ablated(c) for s, c in cases.items()}}
    grid = [(model, cut) for model in ('ridge', 'trees', 'ensemble') for cut in (.025, .055, .11)]
    settings, results = {}, {}
    for model, source in alternatives.items():
        signals = {s: make_predictions([source[j] for j in development if j != s], c, s, species)
                   for s, c in source.items()}
        for mode in ('joint', 'preserve_novelty'):
            key = f'{model}_{mode}'

            def inspect(configuration, seeds):
                return {s: metrics(source[s], revise(source[s], signals[s], configuration, mode)) for s in seeds}

            def merit(configuration):
                validation = inspect(configuration, development).values()
                changes = [v['candidate']['all'] - v['baseline']['all'] for v in validation]
                return np.mean([v['test_like_gain'] for v in validation]) + .7 * min(changes)

            setting = max(grid, key=merit)
            settings[key] = setting
            results[key] = inspect(setting, source)
            held = source[TEST_LIKE_SEED]
            ordering = revise(held, signals[TEST_LIKE_SEED], setting, mode)
            results[key][TEST_LIKE_SEED]['paired_95_percent_interval'] = paired_interval(held, ordering)
    eligible = [name for name, audit in results.items() if all(
        record['candidate']['all'] >= record['baseline']['all'] - .5 / record['baseline']['queries']
        for record in audit.values())
        and audit[TEST_LIKE_SEED]['test_like_gain'] > 0.
        and audit[TEST_LIKE_SEED]['candidate']['all'] > audit[TEST_LIKE_SEED]['baseline']['all']]
    selected = max(eligible, key=lambda name: sum(results[name][seed]['test_like_gain'] for seed in development)) if eligible else None
    report = {'selected': selected, 'settings': settings, 'validation': results,
              'patch_audit': {s: case.edges for s, case in cases.items()}}
    if selected is None:
        if validation_orders is not None:
            validation_orders.update({s: (item.pack, item.before) for s, item in cases.items()})
        return report
    mode = 'joint' if selected.endswith('_joint') else 'preserve_novelty'
    kind = selected.removesuffix(f'_{mode}')
    if validation_orders is not None:
        source = alternatives[kind]
        for s, case in source.items():
            predictions = make_predictions([source[j] for j in development if j != s], case, s, species)
            validation_orders[s] = case.pack, revise(case, predictions, settings[selected], mode)
    if species == 'leopard':
        further = fetch(SEPARATE_LEOPARD)
        if kind == 'standard_geometry':
            further = ablated(further)
        predictions = make_predictions([alternatives[kind][seed] for seed in development],
                                       further, SEPARATE_LEOPARD, species)
        checked = revise(further, predictions, settings[selected], mode)
        if validation_orders is not None:
            validation_orders[SEPARATE_LEOPARD] = further.pack, checked
        report['secondary_holdout'] = {'split': SEPARATE_LEOPARD, **metrics(further, checked),
                                       'paired_95_percent_interval': paired_interval(further, checked)}
    current = fetch('test')
    if kind == 'standard_geometry':
        current = ablated(current)
    prediction = make_predictions([alternatives[kind][seed] for seed in development], current, 'test', species)
    selected_rows = revise(current, prediction, settings[selected], mode)
    before, query = current.before, current.pack[1]['query']
    ids = frame.iloc[query].id
    take = test.species == species
    output.loc[take, 'predictions'] = output.loc[take, 'id'].map(pd.Series([' '.join(r) for r in selected_rows], index=ids))
    report['test_first_changes'] = int((before[:, 0] != selected_rows[:, 0]).sum())
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPLITS)
    args = parser.parse_args()
    np.random.seed(35159)
    train, test, frame, features = load()
    baseline = pd.read_csv(ROOT / SOURCE)
    output = baseline.copy()
    reports = {}
    for species in ([args.species] if args.species else SPLITS):
        reports[species] = execute(train, test, frame, features, species, output)
        print(species, json.dumps(reports[species]), flush=True)
    verify_submission(output, test, train)
    suffix = f'_{args.species}' if args.species else ''
    report = {'reference': SOURCE, 'species': reports}
    if not output.equals(baseline):
        name = f'submission_background_sift{suffix}.csv'
        report['candidate'] = name
        output.to_csv(ROOT / name, index=False)
    (ROOT / f'background_sift_results{suffix}.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
