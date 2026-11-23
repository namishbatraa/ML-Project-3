"""Learn when independent evidence justifies changing the unseen label's rank."""
import argparse
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from additional_ensemble_audit import SEED as EXTRA_SEED, reference as extra_reference
from corroborated_ensemble import fused, neighborhood, novelty_position, pack_cases
from descriptor_search import FOLDER as SIFT_CACHE, candidates, exact_geometry, index_data
from gallery_adaptation import domain_columns, sample_importance
from gallery_metric_modes import TEST_LIKE_SEED, split_for
from gallery_sift_metric import FOLDER as METRIC_CACHE, PUBLISHED
from impostor_calibration import FOLDER as CALIBRATION_CACHE, tables
from known_identity_head import UNKNOWN, novelty_fitting, score
from listwise_mlp import FeatureScale
from multi_retrieval import CACHE
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import SPECIES, SPLITS, insert_novel, prepare
from run_listwise import CALIBRATION, CONFIRMATION, matched_folds
from sighting_tree import case_scores, independent_mass
from verify_query_rank import PairEvidence, probability_consensus
from wildlife import ROOT, load


@dataclass
class Options:
    pack: tuple
    baseline: np.ndarray
    actions: np.ndarray
    context: np.ndarray
    utility: np.ndarray
    eligible: np.ndarray
    linked: np.ndarray
    identifiable: np.ndarray
    per_identity_support: np.ndarray
    novelty_checks: np.ndarray
    weights: np.ndarray


def ordered_catalog(before, underlying):
    full = []
    for previous, ranked in zip(before, underlying):
        keep = previous[previous != UNKNOWN]
        remaining = ranked[~np.isin(ranked, keep)]
        full.append(np.concatenate([keep, remaining])[:5])
    return np.stack(full)


def local_photo_support(frame, species, seed, query, known):
    path = SIFT_CACHE / f'{species}_{seed}_retrieved.npz'
    photo_labels = frame.identity.to_numpy()
    if not path.exists():
        return np.zeros((len(query), 5, 4), dtype=np.float32)
    gallery = read(path)
    sift = read(SIFT_CACHE / f'{species}_{seed}_geometry.npz')
    assert np.array_equal(query, gallery['query']) and np.array_equal(query, sift['query'])
    accepted = gallery['photos'][:, :9]
    ids = photo_labels[accepted]
    standard = ids[:, None, :] == known[:, :, None]
    first = np.where(standard, sift['evidence'][:, None, :], 0.).max(axis=2)
    consensus = (standard & (sift['evidence'][:, None, :] >= 8.)).sum(axis=2)
    if species == 'leopard' and (METRIC_CACHE / f'{seed}_geometry.npz').exists():
        metric = read(METRIC_CACHE / f'{seed}_geometry.npz')
        assert np.array_equal(metric['query'], query)
        matching = photo_labels[metric['photos']][:, None, :] == known[:, :, None]
        raw = np.where(matching, metric['evidence'][:, None, :, 0], 0.).max(axis=2)
        transformed = np.where(matching, metric['evidence'][:, None, :, 1], 0.).max(axis=2)
    else:
        raw, transformed = np.zeros_like(first), np.zeros_like(first)
    return np.log1p(np.stack([first, consensus, raw, transformed], axis=2))


def posterior_features(pack, case, raw, graph, pre, names, old, table, local):
    num = len(pre)
    row = np.arange(num)
    C = np.searchsorted(names, pre).clip(0, len(names) - 1)
    aligned = names[C] == pre
    target = np.searchsorted(table['names'], pre).clip(0, len(table['names']) - 1)
    calibrated = table['X'][row[:, None], target].copy()
    calibrated[table['names'][target] != pre] = 0.
    independent = raw[row[:, None], C] * aligned
    graph_pred = graph[row[:, None], C] * aligned
    base = pack[6][row[:, None], C] * aligned
    nn, confidence = case['neighbors'], case['links']
    valid = confidence > .94
    peer = raw[nn, -1]
    highest_unseen = np.where(valid, peer, 0.).max(axis=1)
    lowest_unseen = np.where(valid, peer, 1.).min(axis=1)
    peer_match = raw[nn, C[:, 0:1]]
    strongest_match = (confidence * peer_match).max(axis=1)
    label_agreement = (valid & (raw[nn, :-1].argmax(axis=2) == C[:, :1])).sum(axis=1)
    values = np.column_stack([
        pack[5], raw[:, -1], graph[:, -1], highest_unseen, lowest_unseen, strongest_match, label_agreement,
        calibrated[:, 0], local[:, 0], local.max(axis=1), pack[1]['pair_peak'], confidence.max(axis=1),
        valid.sum(axis=1), pack[4][:, 0], pack[6].max(axis=1), novelty_position(old),
        pack[1]['X'][:, :16],
    ])
    # Encode the two neighbors around the proposed novelty position.
    # Position five represents a top five containing only known identities.
    output = []
    for rank in range(6):
        before = max(rank - 1, 0)
        after = min(rank, 4)
        output.append(np.column_stack([
            values, np.full(num, rank), base[:, before], base[:, after],
            independent[:, before], independent[:, after], graph_pred[:, before], graph_pred[:, after],
            calibrated[:, before], calibrated[:, after], local[:, before], local[:, after],
        ]))
    return np.stack(output, axis=1).astype(np.float32), confidence.max(axis=1), local.max(axis=(1, 2))


def build_options(train, frame, x, species, seed, prior, current, legacy_novelty, extractor, domain,
                  index, setting, external_reference=None):
    if species == 'leopard':
        if external_reference is None and seed == EXTRA_SEED:
            external_reference = extra_reference(train, frame, x, extractor)
        base = pack_cases(train, frame, x, prior, current, seed, index, domain, reference_case=external_reference)
        pack = base[0]
        old = fused(base, neighborhood(base, .92, .32), setting)
    else:
        pack = prepare(train, frame, x, species, seed, prior, current, legacy_novelty,
                       reference_case=external_reference)
        old = pack[2]
    known = ordered_catalog(old, pack[3])
    data = read(CACHE / f'{species}_{seed}.npz')
    predictions = read(CACHE / f'{species}_{seed}_predictions.npz')
    assert np.array_equal(data['query'], predictions['query'])
    raw = independent_mass(data, predictions, species, pack[7], pack[5])
    graph, _ = case_scores(pack, raw, data, .94, .32)
    table = tables(train, frame, species, seed, extractor)
    assert np.array_equal(table['query'], pack[1]['query'])
    if seed in ('test', TEST_LIKE_SEED) and species == 'hyena' and not (
            SIFT_CACHE / f'{species}_{seed}_geometry.npz').exists():
        gallery, query = split_for(train, frame, species, seed)
        local_index = index_data(train, frame, species)
        photos, _ = candidates(local_index, gallery, query, species, seed)
        exact_geometry(train, frame, query, photos, pack, species, seed)
    geometry = local_photo_support(frame, species, seed, table['query'], known)
    context, link, local_max = posterior_features(pack, data, raw, graph, known, pack[7], old, table, geometry)
    n = len(old)
    options = np.stack([insert_novel(known.astype(old.dtype), np.full(n, i)) for i in range(6)], axis=1)
    actual = np.where(pack[1]['novel'], UNKNOWN, pack[1]['groups'])
    value = ((options == actual[:, None, None]) / np.arange(1, 6)).sum(axis=2)
    reference = ((old == actual[:, None]) / np.arange(1, 6)).sum(axis=1)
    eligible = (options != old[:, None, :]).any(axis=2)
    weights = sample_importance(domain_columns(data), domain)
    return Options(pack, old, options, context, value - reference[:, None],
                   eligible, link, local_max, geometry[:, :, [0, 2, 3]].max(axis=2),
                   np.column_stack([raw[:, -1], graph[:, -1]]), weights)


def evaluate_models(samples, target, species, seed):
    def rows(item):
        groups = np.broadcast_to(item.pack[1]['groups'][:, None], item.eligible.shape)
        weights = np.broadcast_to(item.weights[:, None] / np.maximum(item.eligible.sum(axis=1)[:, None], 1),
                                  item.eligible.shape)
        return item.context[item.eligible], item.utility[item.eligible], groups[item.eligible], weights[item.eligible]
    prepared = [rows(s) for s in samples]
    x, y, g, weight = (np.concatenate(parts) for parts in zip(*prepared))
    weight = weight / weight.mean()
    state = np.broadcast_to(target.pack[1]['groups'][:, None], target.eligible.shape)
    result = {name: np.full(target.eligible.shape, -np.inf) for name in ('ridge', 'trees')}
    folds = (None,) if seed == 'test' else tuple(matched_folds(species, seed, target.pack[0]))
    for excluded in folds:
        train = np.ones(len(x), dtype=bool) if excluded is None else ~np.isin(g, excluded)
        valid = target.eligible.copy() if excluded is None else target.eligible & np.isin(state, excluded)
        if not valid.any():
            continue
        first = x[train]
        next_values = target.context[valid]
        scale = FeatureScale().fit(first)
        logistic = Ridge(alpha=105.).fit(scale.transform(first), y[train], sample_weight=weight[train])
        result['ridge'][valid] = logistic.predict(scale.transform(next_values))
        tree = HistGradientBoostingRegressor(max_iter=118, learning_rate=.049, max_leaf_nodes=13,
                                               min_samples_leaf=106, l2_regularization=34., random_state=2098)
        tree.fit(first, y[train], sample_weight=weight[train])
        result['trees'][valid] = tree.predict(next_values)
    result['ensemble'] = .50 * result['ridge'] + .50 * result['trees']
    return result


def apply(case, predicted, setting):
    name, cutoff, guard = setting
    forecast = predicted[name].copy()
    old_rank = novelty_position(case.baseline)
    if guard in ('known_neighbor', 'unseen_neighbor'):
        positions = np.arange(6)
        if guard == 'known_neighbor':
            support = case.per_identity_support[np.arange(len(old_rank)), np.minimum(old_rank, 4)]
            must = (positions == old_rank[:, None] + 1) & (support[:, None] >= np.log1p(11.))
        else:
            must = (positions == old_rank[:, None] - 1)
            must &= (case.novelty_checks.min(axis=1) >= .58)[:, None]
            must &= (case.identifiable < np.log1p(11.))[:, None]
        forecast[~must] = -np.inf
    active = forecast.max(axis=1) > cutoff
    if guard == 'ambiguous':
        active &= (case.pack[5] < .92) & (case.pack[4][:, 0] < .93)
    elif guard == 'verified':
        active &= (case.linked >= .94) | (case.identifiable >= np.log1p(11.))
    after = case.baseline.copy()
    winner = forecast.argmax(axis=1)
    after[active] = case.actions[active, winner[active]]
    return after


def metrics(case, candidate):
    old = case.baseline
    group = case.pack[1]
    target = np.where(group['novel'], UNKNOWN, group['groups'])
    before = ((old == target[:, None]) / np.arange(1, 6)).sum(axis=1)
    after = ((candidate == target[:, None]) / np.arange(1, 6)).sum(axis=1)
    oracle = np.maximum(case.utility.max(axis=1), 0.)
    return {'baseline': score(case.pack[0], old), 'candidate': score(case.pack[0], candidate),
            'test_like_baseline': float(np.average(before, weights=case.weights)),
            'test_like_candidate': float(np.average(after, weights=case.weights)),
            'best_possible_novelty_reorder': float(before.mean() + oracle.mean()),
            'first_changes': int((old[:, 0] != candidate[:, 0]).sum())}


def run_species(train, test, frame, x, species, prior, current, output):
    domain = domain_columns(read(CACHE / f'{species}_test.npz'))
    extractor = PairEvidence(frame, species)
    legacy = novelty_fitting(train, frame, x) if species == 'hyena' else None
    index, setting = None, None
    if species == 'leopard':
        index = index_data(train, frame, species)
        fusion = json.loads((ROOT / 'corroborated_ensemble_results.json').read_text())
        setting = fusion['settings'][fusion['selected']]
    dev = SPLITS[species]
    audit = (*dev, EXTRA_SEED) if species == 'leopard' else dev
    cases = {seed: build_options(train, frame, x, species, seed, prior, current, legacy, extractor,
                                 domain, index, setting) for seed in audit}
    policies = {
        'general': [(m, cutoff, 'ambiguous') for m in ('ridge', 'trees', 'ensemble') for cutoff in (.012, .028, .05)],
        'physical_evidence': [(m, cutoff, 'verified') for m in ('ridge', 'trees', 'ensemble')
                              for cutoff in (.012, .028, .05)],
        'confirmed_known_swap': [(m, cutoff, 'known_neighbor') for m in ('ridge', 'trees', 'ensemble')
                                 for cutoff in (.008, .022, .044)],
        'confirmed_unseen_swap': [(m, cutoff, 'unseen_neighbor') for m in ('ridge', 'trees', 'ensemble')
                                  for cutoff in (.008, .022, .044)],
    }
    audits = {name: {} for name in policies}
    for seed in audit:
        case = cases[seed]
        prediction = evaluate_models([cases[s] for s in dev if s != seed], case, species, seed)
        if seed == CALIBRATION:
            frozen = {name: max(settings, key=lambda cfg: score(
                case.pack[0], apply(case, prediction, cfg))['all']) for name, settings in policies.items()}
        for policy, config in frozen.items():
            item = metrics(case, apply(case, prediction, config))
            audits[policy][str(seed)] = item
            print(species, seed, policy, config, item, flush=True)
    eligible = [policy for policy, entries in audits.items() if all(
        v['candidate']['all'] > v['baseline']['all'] + 1e-10 and v['test_like_candidate'] >= v['test_like_baseline']
        for v in entries.values())]
    selected = max(eligible, key=lambda policy: audits[policy][str(CONFIRMATION)]['candidate']['all']) if eligible else None
    result = {'selected': selected, 'settings': frozen, 'validation': audits,
              'untuned_split': EXTRA_SEED if species == 'leopard' else None}
    if selected is not None:
        site = build_options(train, frame, x, species, 'test', prior, current, legacy, extractor, domain, index, setting)
        prediction = evaluate_models(list(cases.values()), site, species, 'test')
        final = apply(site, prediction, frozen[selected])
        ids = frame.iloc[site.pack[1]['query']].id
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(row) for row in site.baseline])
        mask = test.species == species
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(pd.Series([' '.join(row) for row in final], index=ids))
        result['test_first_changes'] = int((final[:, 0] != site.baseline[:, 0]).sum())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPECIES)
    args = parser.parse_args()
    CALIBRATION_CACHE.mkdir(exist_ok=True)
    train, test, frame, x = load()
    old = pd.read_csv(ROOT / PUBLISHED)
    output = old.copy()
    settings = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species']
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    result = {sp: run_species(train, test, frame, x, sp, prior[sp], settings[sp]['setting'], output)
              for sp in ((args.species,) if args.species else SPECIES)}
    verify_submission(output, test, train)
    assert set(train.id).isdisjoint(output.id)
    suffix = f'_{args.species}' if args.species else ''
    filename = PUBLISHED if output.equals(old) else f'submission_open_set_arbitration{suffix}.csv'
    if filename != PUBLISHED:
        output.to_csv(ROOT / filename, index=False)
    (ROOT / f'open_set_arbitration_results{suffix}.json').write_text(json.dumps(
        {'recommendation': filename, 'rows': len(output), 'species': result}, indent=2) + '\n')
    print(filename, len(output), 'verified test IDs', flush=True)


if __name__ == '__main__':
    main()
