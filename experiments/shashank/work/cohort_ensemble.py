"""Test independent sighting support and an identity-bootstrap ranker."""
import argparse
import json
from itertools import product

import numpy as np
import pandas as pd

from compare_original_audit import training_cases
from hard_example_training import FOLDER as HARD_CACHE, SCENARIOS, mix_order, trial_mass
from known_identity_head import UNKNOWN, baseline_case, current_reference, novelty_fitting, score
from listwise_mlp import CandidateMLP
from pose_rank_pipeline import combine, read, verify_submission
from run_listwise import CALIBRATION, CONFIRMATION, matched_folds
from sighting_consensus import graph_groups
from verify_query_rank import blocks
from wildlife import ROOT, load


BASE = 'submission_hard_examples.csv'
CACHE = ROOT / 'cohort_cache'
VOTE_GRID = tuple(product((.88, .94), (.25, .50, .80)))
BAG_GRID = tuple(product((.25, .50, .75), ('joint', 'known')))


def baseline_mass(train, frame, features, species, seed, novelty, hard):
    data = baseline_case(train, frame, features, species, seed)
    base, names, nn, cc = current_reference(train, frame, features, species, seed, novelty)
    if hard['selected']:
        blend, method = hard['mix']
        assert method == 'joint'
        saved = read(HARD_CACHE / f'{species}_{seed}_probability.npz')
        assert np.array_equal(saved['query'], data['query']) and np.array_equal(saved['names'], data['names'])
        other, other_names = trial_mass(data, saved['p'], nn, cc, frame, species, seed, novelty)
        union = np.union1d(names, other_names)
        both = np.zeros((len(base), len(union)), dtype=np.float32)
        both[:, np.searchsorted(union, names)] = (1 - blend) * base
        both[:, np.searchsorted(union, other_names)] += blend * other
        base, names = both, union
    return data, base, names, nn, cc


def cohort_prior(base, names, groups, threshold, strength):
    """Give a vote to each independent confident group, then leave it out."""
    columns = names != UNKNOWN
    known = base[:, columns]
    confidence = base.max(axis=1)
    winners = base.argmax(axis=1)
    is_known = names[winners] != UNKNOWN
    counts = np.zeros((int(groups.max()) + 1, len(names)), dtype=np.float32)
    eligible = is_known & (confidence >= threshold)
    vote = np.clip((confidence[eligible] - threshold) / (1 - threshold), 0., 1.)
    np.maximum.at(counts, (groups[eligible], winners[eligible]), vote)
    # A component with two confident identities is suspect and has no vote.
    counts[(counts > 0).sum(axis=1) > 1] = 0
    elsewhere = counts.sum(axis=0)[None, :] - counts[groups]
    # Saturating support keeps a long sequence of the same animal from
    # overwhelming the query's own descriptor evidence.
    factor = 1 + strength * np.minimum(np.log1p(np.maximum(elsewhere[:, columns], 0)), 1.50)
    new = known * factor
    return new / np.maximum(new.sum(axis=1, keepdims=True), 1e-12), names[columns]


def augment_training(species, hard):
    _, ordinary, _, weight = training_cases(species)
    if not hard['selected']:
        return ordinary, weight
    extra = [read(HARD_CACHE / f'{species}_{scenario}_{seed}.npz') for seed, scenario in SCENARIOS]
    training = combine([ordinary, *extra])
    return training, np.r_[weight, np.full(len(extra[0]['y']), .80), np.full(len(extra[1]['y']), .65)]


def bootstrap_probabilities(data, training, weights, species, seed):
    path = CACHE / f'{species}_{seed}_boot.npz'
    if path.exists():
        other = read(path)
        assert np.array_equal(other['query'], data['query']) and np.array_equal(other['names'], data['names'])
        return other['p']
    _, identity = np.unique(training['groups'], return_inverse=True)
    rng = np.random.default_rng(7330)
    animal_weight = np.clip(rng.gamma(18., 1. / 18., size=identity.max() + 1), .55, 1.50)
    weights = weights * animal_weight[identity]
    p = np.zeros(len(data['y']), dtype=np.float32)
    if seed == 'test':
        p = CandidateMLP(seed=7110).fit(training, weights).predict(data)
    else:
        for fold, e in enumerate(matched_folds(species, seed, data), 1):
            keep = ~np.isin(training['groups'], e)
            held = np.isin(data['groups'], e)
            a = {key: v[keep] for key, v in training.items()}
            b = {key: data[key][held] for key in a}
            p[held] = CandidateMLP(seed=7110 + fold).fit(a, weights[keep]).predict(b)
            print(species, seed, 'identity-bootstrap fold', fold, 'ready', flush=True)
    np.savez_compressed(path, p=p, query=data['query'], names=data['names'])
    return p


def scoring_methods(train, frame, features, species, seed, novelty, previous, training, weights):
    data, base, names, nn, cc = baseline_mass(train, frame, features, species, seed, novelty, previous)
    groups = graph_groups(nn, cc, .97)
    p = bootstrap_probabilities(data, training, weights, species, seed)
    bag, labels = trial_mass(data, p, nn, cc, frame, species, seed, novelty)
    return data, base, names, groups, bag, labels


def rank_variant(prepared, variant):
    _, base, names, groups, bag, labels = prepared
    step, settings = variant
    if step == 'baseline':
        return mix_order(base, names, bag, labels, (0., 'joint'))
    if step == 'bootstrap':
        return mix_order(base, names, bag, labels, settings)
    prior, known = cohort_prior(base, names, groups, *settings)
    return mix_order(base, names, prior, known, (1., 'known'))


def run_species(train, test, frame, features, species, previous, output):
    novelty = novelty_fitting(train, frame, features) if species == 'hyena' else None
    training, weight = augment_training(species, previous)
    base = ('baseline', ())
    methods = {'cohort': [('cohort', pars) for pars in VOTE_GRID],
               'bootstrap': [('bootstrap', pars) for pars in BAG_GRID]}
    frozen, scores = {}, {}
    for seed in (CALIBRATION, CONFIRMATION):
        prepared = scoring_methods(train, frame, features, species, seed, novelty, previous, training, weight)
        candidates = [base, *[v for values in methods.values() for v in values]] if seed == CALIBRATION else [base, *frozen.values()]
        metrics = {key: score(prepared[0], rank_variant(prepared, key)) for key in candidates}
        if seed == CALIBRATION:
            frozen = {k: max(v, key=lambda choice: metrics[choice]['all']) for k, v in methods.items()}
        scores[seed] = {'baseline': metrics[base], **{k: metrics[v] for k, v in frozen.items()}}
        print(species, seed, scores[seed], flush=True)
    adequate = [k for k in frozen if all(s[k]['all'] >= s['baseline']['all'] + .001 for s in scores.values())]
    name = max(adequate, key=lambda k: scores[CALIBRATION][k]['all']) if adequate else 'baseline'
    result = {'selected': name, 'frozen': frozen, 'scores': scores}
    if name == 'baseline':
        return result
    prepared = scoring_methods(train, frame, features, species, 'test', novelty, previous, training, weight)
    data = prepared[0]
    ids = frame.iloc[data['query'][blocks(data)[:-1]]].id
    before = rank_variant(prepared, base)
    expected = output.set_index('id').loc[ids, 'predictions'].to_numpy()
    assert np.array_equal(expected, [' '.join(row) for row in before])
    after = rank_variant(prepared, frozen[name])
    assignments = pd.Series([' '.join(row) for row in after], index=ids)
    mask = test.species == species
    output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(assignments)
    result['changed_first'] = int((before[:, 0] != after[:, 0]).sum())
    return result


def finalize(train, test, original, output, reports, suffix):
    verify_submission(output, test, train)
    file = f'submission_cohort_ensemble{suffix}.csv' if not output.equals(original) else BASE
    if file != BASE:
        output.to_csv(ROOT / file, index=False)
    result = {'recommendation': file, 'rows': len(output), 'species': reports}
    for split in (CALIBRATION, CONFIRMATION):
        pairs = [(stats['scores'][str(split)], stats['selected']) for stats in reports.values()]
        sizes = [data['baseline']['queries'] for data, _ in pairs]
        result[str(split)] = {'queries': sum(sizes), 'baseline': float(np.average([data['baseline']['all'] for data, _ in pairs], weights=sizes)),
                              'selected': float(np.average([data[method]['all'] for data, method in pairs], weights=sizes))}
    (ROOT / f'cohort_ensemble_results{suffix}.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument('--species', choices=('hyena', 'leopard'))
    choice.add_argument('--finalize', action='store_true')
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    train, test, frame, features = load()
    original = pd.read_csv(ROOT / BASE)
    output = original.copy()
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    report = {}
    for species in (args.species,) if args.species else ('hyena', 'leopard'):
        if args.finalize:
            saved = json.loads((ROOT / f'cohort_ensemble_results_{species}.json').read_text())
            report[species] = saved['species'][species]
            if report[species]['selected'] != 'baseline':
                other = pd.read_csv(ROOT / saved['recommendation'])
                assert other.id.equals(output.id)
                subset = test.species == species
                output.loc[subset, 'predictions'] = other.loc[subset, 'predictions']
        else:
            report[species] = run_species(train, test, frame, features, species, prior[species], output)
    finalize(train, test, original, output, json.loads(json.dumps(report)), f'_{args.species}' if args.species else '')


if __name__ == '__main__':
    main()
