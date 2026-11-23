"""Rerank known candidates with gallery metrics while preserving novelty ranks."""
import argparse
import json

import numpy as np
import pandas as pd

from appearance_training import TRAINING_SEEDS
from compare_original_audit import training_cases
from gallery_metric_modes import features_for
from hyena_impostor import append_features
from improve_v3 import SEEDS
from listwise_mlp import CandidateMLP
from novelty_gate import build_cases, new_estimator, predict_oof
from pose_rank_pipeline import combine, read, verify_submission
from run_listwise import CALIBRATION, CONFIRMATION, audit_case, matched_folds
from sighting_consensus import apply_configuration, test_scores, validation_data
from uncertain_novelty import adjust
from verify_query_rank import blocks, probability_consensus
from wildlife import ROOT, load


SUBMISSION = 'submission_uncertain_novelty.csv'
UNKNOWN = 'new_individual'


def baseline_case(train, frame, features, species, seed):
    if seed in (CALIBRATION, CONFIRMATION):
        return audit_case(species, seed, train, frame, features)
    if seed in TRAINING_SEEDS:
        return read(ROOT / f'engineered_cache/{species}_appearance_training_{seed}.npz')
    return read(ROOT / f'engineered_cache/{species}_{seed}_gallery.npz')


def prepare(train, frame, features, species):
    seeds = [seed for seed, _ in SEEDS] + (list(TRAINING_SEEDS) if species == 'leopard' else [])
    old, new = {}, {}
    cache = ROOT / 'metric_modes_cache'
    cache.mkdir(exist_ok=True)
    labels = frame.identity.to_numpy()
    for seed in [*seeds, CALIBRATION, CONFIRMATION, 'test']:
        data = baseline_case(train, frame, features, species, seed)
        old[seed] = data
        path = cache / f'{species}_candidates_{seed}.npz'
        if path.exists():
            new[seed] = read(path)
            assert np.array_equal(data['query'][blocks(data)[:-1]], new[seed]['query'][blocks(new[seed])[:-1]])
            continue
        gallery, queries, names, score = features_for(train, frame, features, species, seed)
        assert np.array_equal(queries, data['query'][blocks(data)[:-1]])
        # An unclustered paired metric, two prototype channels and a mixture.
        new[seed] = append_features(data, names, score[:, :, [1, 2, 4, 6]], labels[gallery])
        np.savez_compressed(path, **new[seed])
        print(species, 'known-candidate features ready', seed, len(queries), flush=True)
    return old, new, seeds


def novelty_fitting(train, frame, features):
    per_split = build_cases(train, frame, features, 'hyena')
    parts = [m for seed, m in per_split.items() if seed not in (CALIBRATION, CONFIRMATION, 'test')]
    fitted = {key: np.concatenate([part[key] for part in parts]) for key in ('X', 'groups', 'y')}
    return per_split, fitted


def current_reference(train, frame, features, species, seed, novelty):
    linked = json.loads((ROOT / 'sighting_consensus_results.json').read_text())['species'][species]
    config = json.loads((ROOT / 'listwise_results.json').read_text())['species'][species]
    blend = config['weight'] if config['selected'] else 0.
    if seed == 'test':
        data, mass, names, nn, cc = test_scores(species, frame, blend)
    else:
        data, mass, names, nn, cc = validation_data(train, frame, features, species, seed, blend)
    if linked['selected']:
        mass = apply_configuration(mass, names, nn, cc, linked['first_trial']['config'])
    if novelty is not None:
        per_split, fitted = novelty
        current = per_split[seed]
        assert np.array_equal(current['queries'], data['query'][blocks(data)[:-1]])
        if seed == 'test':
            p = new_estimator().fit(fitted['X'], fitted['y']).predict_proba(current['X'])[:, 1]
        else:
            p = predict_oof(species, seed, data, fitted, current)
        mass = adjust(mass, names, p, current['X'])
    return mass, names, nn, cc


def training_set(new, seeds, species):
    _, old_training, _, original_weight = training_cases(species)
    data = combine([new[seed] for seed in seeds])
    a, b = blocks(old_training), blocks(data)
    assert np.array_equal(old_training['query'][a[:-1]], data['query'][b[:-1]])
    known = data['names'] != UNKNOWN
    positives = np.add.reduceat(data['y'] & known, b[:-1]) == 1
    fit_rows = np.repeat(positives, np.diff(b)) & known
    weights = np.repeat(original_weight[a[:-1]], np.diff(b))
    # Focus on hard known cases for which the highest existing retrieval score
    # belongs to an impostor. This uses only labels in the training fold.
    evidence = np.nan_to_num(data['X'][:, 0], nan=-1)
    maximum = np.maximum.reduceat(np.where(known, evidence, -1), b[:-1])
    correct = np.maximum.reduceat(np.where(data['y'] & known, evidence, -1), b[:-1])
    weights *= np.repeat(1. + .35 * (maximum > correct + .015), np.diff(b))
    return {key: value[fit_rows] for key, value in data.items()}, weights[fit_rows]


def known_head(training, weight, target, fold_data, species, seed):
    path = ROOT / 'metric_modes_cache' / f'{species}_known_head_{seed}.npz'
    keep = target['names'] != UNKNOWN
    candidate = {key: value[keep] for key, value in target.items()}
    if path.exists():
        checkpoint = read(path)
        assert np.array_equal(checkpoint['queries'], candidate['query']) and np.array_equal(checkpoint['names'], candidate['names'])
        return candidate, checkpoint['probability']
    probability = np.zeros(len(candidate['y']), dtype=np.float32)
    if seed == 'test':
        probability = CandidateMLP().fit(training, weight).predict(candidate)
    else:
        for fold, excluded in enumerate(matched_folds(species, seed, fold_data), 1):
            a = ~np.isin(training['groups'], excluded)
            b = np.isin(candidate['groups'], excluded)
            fit = {key: value[a] for key, value in training.items()}
            query = {key: value[b] for key, value in candidate.items()}
            probability[b] = CandidateMLP(seed=390 + fold).fit(fit, weight[a]).predict(query)
            print(species, seed, 'known-only fold', fold, 'ready', flush=True)
    np.savez_compressed(path, probability=probability, queries=candidate['query'], names=candidate['names'])
    return candidate, probability


def ranks_with_fixed_novelty(reference, names, proposal, labels, mix):
    old_order = names[np.argsort(-reference, axis=1)[:, :5]]
    if mix == 0:
        return old_order
    known = names != UNKNOWN
    proposals = np.union1d(names[known], labels)
    known_p = reference[:, known]
    conditional = known_p / np.maximum(known_p.sum(axis=1, keepdims=True), 1e-12)
    scores = np.zeros((len(reference), len(proposals)), np.float32)
    scores[:, np.searchsorted(proposals, names[known])] = (1 - mix) * conditional
    scores[:, np.searchsorted(proposals, labels)] += mix * proposal
    ordered = proposals[np.argsort(-scores, axis=1, kind='stable')[:, :5]]
    result = ordered.astype(old_order.dtype)
    # Preserve the novelty position, including whether it fell outside top 5.
    for i in np.flatnonzero((old_order == UNKNOWN).any(axis=1)):
        position = np.flatnonzero(old_order[i] == UNKNOWN)[0]
        result[i, position + 1:] = ordered[i, position:4]
        result[i, position] = UNKNOWN
    return result


def score(data, order):
    groups = data['groups'][blocks(data)[:-1]]
    novel = data['y'][data['names'] == UNKNOWN].astype(bool)
    target = np.where(novel, UNKNOWN, groups)
    ap = ((target[:, None] == order) / np.arange(1, 6)).sum(axis=1)
    return {'all': float(ap.mean()), 'known': float(ap[~novel].mean()), 'unseen': float(ap[novel].mean()), 'queries': len(ap)}


def run_species(train, test, frame, features, species, output):
    baseline, new, seeds = prepare(train, frame, features, species)
    training, weights = training_set(new, seeds, species)
    novelty = novelty_fitting(train, frame, features) if species == 'hyena' else None
    report, choice = {}, 0.
    for seed in (CALIBRATION, CONFIRMATION):
        reference, names, neighbors, confidence = current_reference(train, frame, features, species, seed, novelty)
        candidate, probability = known_head(training, weights, new[seed], baseline[seed], species, seed)
        proposal, labels = probability_consensus(candidate, probability, neighbors, confidence, .35)
        choices = (0., .20, .40, .60, .80) if seed == CALIBRATION else (0., choice)
        result = {mix: score(new[seed], ranks_with_fixed_novelty(reference, names, proposal, labels, mix)) for mix in choices}
        if seed == CALIBRATION:
            choice = max(choices, key=lambda w: result[w]['all'])
        report[seed] = result
        print(species, seed, 'known identity MAP@5', result, flush=True)
    improved = choice > 0 and all(report[seed][choice]['all'] > report[seed][0.]['all'] + .001
                                  for seed in (CALIBRATION, CONFIRMATION))
    summary = {'selected': improved, 'mixture': choice, 'validation': report}
    if not improved:
        return summary
    reference, names, nn, confidence = current_reference(train, frame, features, species, 'test', novelty)
    data = new['test']
    candidate, unchanged = known_head(training, weights, data, baseline['test'], species, 'test')
    proposal, labels = probability_consensus(candidate, unchanged, nn, confidence, .35)
    queries = data['query'][blocks(data)[:-1]]
    index = frame.iloc[queries].id
    before = ranks_with_fixed_novelty(reference, names, proposal, labels, 0.)
    before = [' '.join(row) for row in before]
    expected = output.set_index('id').loc[index, 'predictions'].to_numpy()
    assert np.array_equal(before, expected)
    after = ranks_with_fixed_novelty(reference, names, proposal, labels, choice)
    mapped = pd.Series([' '.join(row) for row in after], index=index)
    mask = test.species == species
    output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(mapped)
    return summary


def summarize(report, original, output, test, train, suffix=''):
    verify_submission(output, test, train)
    # The final ordering must leave novelty in exactly the old position.
    def positions(value):
        return value.split().index(UNKNOWN) if UNKNOWN in value.split() else -1
    assert original.predictions.map(positions).equals(output.predictions.map(positions))
    name = f'submission_identity_head{suffix}.csv' if not output.equals(original) else SUBMISSION
    if name != SUBMISSION:
        output.to_csv(ROOT / name, index=False)
    result = {'recommendation': name, 'rows': len(output), 'species': report,
              'changed_first_predictions': int((original.predictions.str.split().str[0] != output.predictions.str.split().str[0]).sum())}
    for seed in (CALIBRATION, CONFIRMATION):
        scores, chosen, count = [], [], []
        for stats in report.values():
            data = stats['validation'][str(seed)]
            scores.append(data['0.0']['all'])
            chosen.append(data[str(stats['mixture'])]['all'] if stats['selected'] else data['0.0']['all'])
            count.append(data['0.0']['queries'])
        result[f'combined_{seed}'] = {'baseline': float(np.average(scores, weights=count)),
                                      'selected': float(np.average(chosen, weights=count)), 'queries': sum(count)}
    (ROOT / f'known_identity_head_results{suffix}.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--species', choices=('hyena', 'leopard'))
    mode.add_argument('--finalize', action='store_true')
    args = parser.parse_args()
    train, test, frame, features = load()
    original = pd.read_csv(ROOT / SUBMISSION)
    output = original.copy()
    report = {}
    for species in (args.species,) if args.species else ('hyena', 'leopard'):
        if args.finalize:
            saved = json.loads((ROOT / f'known_identity_head_results_{species}.json').read_text())
            report[species] = saved['species'][species]
            if report[species]['selected']:
                predictions = pd.read_csv(ROOT / saved['recommendation'])
                assert output.id.equals(predictions.id)
                rows = test.species == species
                output.loc[rows, 'predictions'] = predictions.loc[rows, 'predictions']
        else:
            report[species] = run_species(train, test, frame, features, species, output)
    suffix = f'_{args.species}' if args.species else ''
    summarize(json.loads(json.dumps(report)), original, output, test, train, suffix)


if __name__ == '__main__':
    main()
