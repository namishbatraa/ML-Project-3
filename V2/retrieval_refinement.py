"""Calibrate unseen-identity ranks using agreement between retrieval models."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import logit, expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from improve_v3 import SEEDS
from known_identity_head import UNKNOWN, novelty_fitting, score
from listwise_mlp import FeatureScale
from multi_retrieval import (CACHE, DENSE_CANDIDATE_FEATURES, DENSE_CONTEXT_FEATURES, HARD_SEEDS,
                             HYENA_EXTRA, LEOPARD_EXTRA, RETRIEVAL_COLUMNS, audit_reference,
                             merged_mass, rank)
from pose_rank_pipeline import read, verify_submission
from run_listwise import CALIBRATION, CONFIRMATION, matched_folds
from sighting_consensus import graph_groups
from verify_query_rank import blocks
from wildlife import ROOT, load


BASE = 'submission_multi_retrieval.csv'
SPECIES = ('hyena', 'leopard')
SPLITS = {'hyena': (CALIBRATION, CONFIRMATION, HYENA_EXTRA),
          'leopard': (CALIBRATION, CONFIRMATION, LEOPARD_EXTRA)}


def novelty_features(data):
    span = blocks(data)
    first = data['X'].shape[1] - DENSE_CANDIDATE_FEATURES - DENSE_CONTEXT_FEATURES
    rows = data['X'][:, first:first + DENSE_CANDIDATE_FEATURES]
    context = data['X'][span[:-1], -DENSE_CONTEXT_FEATURES:-1]
    legacy_context = data['X'][span[1:] - 1, 15:39]
    links = data['links']
    neighbors = data['neighbors']
    strength = np.maximum(links - .78, 0) / .22
    indices = rows[:, RETRIEVAL_COLUMNS]
    favorites = np.zeros((len(span) - 1, len(RETRIEVAL_COLUMNS)), dtype=data['names'].dtype)
    details = []
    for q, (a, b) in enumerate(zip(span[:-1], span[1:])):
        candidates = rows[a:b-1]
        evidence = indices[a:b-1]
        best = evidence.argmax(axis=0)
        favorites[q] = data['names'][a + best]
        lead = candidates[best[3]]
        global_lead = candidates[best[1]]
        local_lead = candidates[best[4]]
        # A strong pair is less convincing if its identity has no support
        # across other sightings or independent descriptors.
        agreement = best[:, None] == best[None, :]
        votes = agreement.sum(axis=1)
        summary = [votes.max(), votes[1], votes[3], votes[4], votes[8],
                   (best[0] == best[2]), (best[3] == best[7]), (best[3] == best[4]),
                   (best[3] == best[1]), (best[3] == best[8])]
        details.append(np.r_[summary, lead[:14], global_lead[[3, 4, 6, 11, 13]],
                             local_lead[[1, 3, 11]], lead[-2], global_lead[-2],
                             (candidates[:, 3] > .80).sum(), (candidates[:, 4] > np.log1p(12)).sum()])
    details = np.asarray(details, dtype=np.float32)
    leading = favorites[:, 3]
    best_pair = context[:, 3]
    matching = leading[neighbors] == leading[:, None]
    linked_pair = strength * best_pair[neighbors]
    linked = [links.max(axis=1), np.log1p(strength.sum(axis=1)),
              (links > .96).sum(axis=1), linked_pair.max(axis=1),
              np.where(matching, linked_pair, 0.).max(axis=1),
              np.where(~matching, linked_pair, 0.).max(axis=1)]
    for threshold in (.94, .985):
        groups = graph_groups(neighbors, links, threshold)
        lengths = np.bincount(groups)
        max_pair = np.zeros(len(lengths))
        np.maximum.at(max_pair, groups, best_pair)
        mean_pair = np.bincount(groups, weights=best_pair) / lengths
        linked.extend([np.log1p(lengths[groups]), max_pair[groups], mean_pair[groups],
                       max_pair[groups] - best_pair])
    peak_gap = context[:, 22:33]
    extra = np.column_stack([details, context, legacy_context, *linked,
                             best_pair * peak_gap[:, 3], best_pair * details[:, 1]])
    return {'X': extra.astype(np.float32), 'pair_peak': best_pair, 'query': data['query'][span[:-1]],
            'groups': data['groups'][span[:-1]], 'novel': data['y'][span[1:] - 1].astype(bool)}


def supervised_novelty(training, case, original, species, seed):
    y = training['novel']
    pred = {name: np.full(len(case['novel']), np.nan) for name in ('boosted', 'logistic')}
    groups = (None,) if seed == 'test' else tuple(matched_folds(species, seed, original))
    for excluded in groups:
        train = np.ones(len(y), dtype=bool) if excluded is None else ~np.isin(training['groups'], excluded)
        valid = np.ones(len(case['novel']), dtype=bool) if excluded is None else np.isin(case['groups'], excluded)
        x, target = training['X'][train], case['X'][valid]
        tree = HistGradientBoostingClassifier(max_iter=150, learning_rate=.058, max_leaf_nodes=13,
                                              min_samples_leaf=80, l2_regularization=24, random_state=586)
        tree.fit(x, y[train])
        pred['boosted'][valid] = tree.predict_proba(target)[:, 1]
        scale = FeatureScale().fit(x)
        model = LogisticRegression(C=.035, max_iter=200)
        model.fit(scale.transform(x), y[train])
        pred['logistic'][valid] = model.predict_proba(scale.transform(target))[:, 1]
    assert all(np.isfinite(p).all() for p in pred.values())
    pred['mixed'] = .7 * pred['boosted'] + .3 * pred['logistic']
    return pred


def load_training(species):
    seeds = [seed for seed, _ in SEEDS] + list(HARD_SEEDS)
    if species == 'leopard':
        seeds += [7811, 7192]
    samples = [novelty_features(read(CACHE / f'{species}_{seed}.npz')) for seed in seeds]
    return {key: np.concatenate([case[key] for case in samples]) for key in samples[0]}


def prepare(train, frame, x, species, seed, prior, current, novelty, reference_case=None):
    if reference_case is None:
        reference_case = audit_reference(train, frame, x, species, seed, prior, novelty)
    original, base, names, _ = reference_case
    data = read(CACHE / f'{species}_{seed}.npz')
    prediction = read(CACHE / f'{species}_{seed}_predictions.npz')
    assert np.array_equal(data['query'], prediction['query'])
    assert np.array_equal(data['names'], prediction['names'])
    case = novelty_features(data)
    assert np.array_equal(case['query'], original['query'][blocks(original)[:-1]])
    mass, labels = merged_mass(data, prediction['hgb'], prediction['mlp'])
    before = rank(base, names, mass, labels, current)
    # Build the full ranking of known identities used in the published
    # candidate. Its novelty position is still driven by the older mass.
    method, blend, mode, limit = current
    assert mode == 'known' and limit == 1.
    old, new = names != UNKNOWN, labels != UNKNOWN
    known_names = np.union1d(names[old], labels[new])
    current_known = np.zeros((len(base), len(known_names)), dtype=np.float32)
    old_known, learned = base[:, old], mass[method][:, new]
    current_known[:, np.searchsorted(known_names, names[old])] = (
        (1 - blend) * old_known / np.maximum(old_known.sum(axis=1, keepdims=True), 1e-12))
    current_known[:, np.searchsorted(known_names, labels[new])] += (
        blend * learned / np.maximum(learned.sum(axis=1, keepdims=True), 1e-12))
    known_order = known_names[np.argsort(-current_known, axis=1, kind='stable')[:, :5]]
    best = np.sort(old_known, axis=1)[:, -5:][:, ::-1].copy()
    p_open = base[:, np.searchsorted(names, UNKNOWN)]
    return original, case, before, known_order, best, p_open, current_known, known_names


def insert_novel(known, position):
    out = known.copy()
    for k in range(5):
        select = position == k
        out[select, k] = UNKNOWN
        out[select, k+1:] = known[select, k:4]
    return out


def recalibrate(pack, forecast, choice):
    method, amount, mechanism = choice
    _, case, before, known, old_peaks, p_open, candidate_mass, _ = pack
    if amount == 0.:
        return before
    fresh = forecast[method]
    best = old_peaks[:, 0]
    if mechanism == 'log_odds':
        new = expit((1 - amount) * logit(np.clip(p_open, .002, .998))
                    + amount * logit(np.clip(fresh, .002, .998)))
    else:
        influence = amount * np.ones(len(fresh))
        if mechanism == 'ambiguous':
            influence *= (best < .82) & (p_open < .87)
        if mechanism == 'weak_pair':
            influence *= (case['pair_peak'] < .90) & (best < .87)
        new = (1 - influence) * p_open + influence * fresh
    ratios = old_peaks / np.maximum(1 - p_open[:, None], 1e-12)
    if mechanism == 'posterior':
        conditional = candidate_mass / np.maximum(candidate_mass.sum(axis=1, keepdims=True), 1e-12)
        ratios = np.sort(conditional, axis=1)[:, -5:][:, ::-1]
    position = ((1 - new[:, None]) * ratios > new[:, None]).sum(axis=1)
    output = insert_novel(known, position)
    if mechanism != 'posterior':
        output[new == p_open] = before[new == p_open]
    return output


def run_species(train, test, frame, x, species, prior, current, output):
    data = load_training(species)
    novelty = novelty_fitting(train, frame, x) if species == 'hyena' else None
    baseline = ('mixed', 0., 'blend')
    families = {'full': [baseline], 'conditional': [baseline]}
    for method in ('boosted', 'logistic', 'mixed'):
        families['full'].extend((method, weight, mode) for weight in (.25, .5, .75, 1.)
                                for mode in ('blend', 'log_odds', 'posterior'))
        families['conditional'].extend((method, weight, mode) for weight in (.25, .5, .75)
                                       for mode in ('ambiguous', 'weak_pair'))
    reports = {name: {} for name in families}
    for seed in SPLITS[species]:
        pack = prepare(train, frame, x, species, seed, prior, current, novelty)
        original, case, before, *_ = pack
        predicted = supervised_novelty(data, case, original, species, seed)
        before_score = score(original, before)
        if seed == CALIBRATION:
            frozen = {name: max(choices, key=lambda choice: score(
                original, recalibrate(pack, predicted, choice))['all']) for name, choices in families.items()}
        for name, choice in frozen.items():
            after = recalibrate(pack, predicted, choice)
            item = {'baseline': before_score, 'candidate': score(original, after),
                    'top1_changes': int((before[:, 0] != after[:, 0]).sum())}
            print(species, seed, name, choice, item, flush=True)
            reports[name][str(seed)] = item
    positive = [name for name, result in reports.items()
                if all(v['candidate']['all'] > v['baseline']['all'] for v in result.values())]
    selected = max(positive, key=lambda name: reports[name][str(CONFIRMATION)]['candidate']['all']) if positive else None
    report = {'selected': selected, 'frozen': frozen, 'validation': reports}
    if selected is not None:
        pack = prepare(train, frame, x, species, 'test', prior, current, novelty)
        original, case, before, *_ = pack
        ids = frame.iloc[case['query']].id
        expected = output.set_index('id').loc[ids, 'predictions']
        assert np.array_equal(expected, [' '.join(row) for row in before])
        predicted = supervised_novelty(data, case, original, species, 'test')
        after = recalibrate(pack, predicted, frozen[selected])
        values = pd.Series([' '.join(row) for row in after], index=ids)
        rows = test.species == species
        output.loc[rows, 'predictions'] = output.loc[rows, 'id'].map(values)
        report['top1_changes'] = int((before[:, 0] != after[:, 0]).sum())
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPECIES)
    args = parser.parse_args()
    train, test, frame, x = load()
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species']
    before = pd.read_csv(ROOT / BASE)
    output = before.copy()
    species = (args.species,) if args.species else SPECIES
    reports = {sp: run_species(train, test, frame, x, sp, prior[sp], current[sp]['setting'], output) for sp in species}
    suffix = f'_{args.species}' if args.species else ''
    verify_submission(output, test, train)
    name = f'submission_retrieval_refinement{suffix}.csv' if not output.equals(before) else BASE
    if name != BASE:
        output.to_csv(ROOT / name, index=False)
    result = {'recommendation': name, 'rows': len(output), 'species': reports}
    (ROOT / f'retrieval_refinement_results{suffix}.json').write_text(json.dumps(result, indent=2) + '\n')
    print(name, len(output), 'verified test IDs', flush=True)


if __name__ == '__main__':
    main()
