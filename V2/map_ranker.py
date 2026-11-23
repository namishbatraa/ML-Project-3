"""Train a known-identity MLP with a reciprocal-rank-weighted objective."""
import argparse
import json

import numpy as np
import pandas as pd

from candidate_tournament import order
from improve_v3 import SEEDS
from known_identity_head import UNKNOWN, novelty_fitting, score
from listwise_mlp import CandidateMLP
from multi_retrieval import CACHE, DENSE_CANDIDATE_FEATURES, DENSE_CONTEXT_FEATURES, HARD_SEEDS
from pose_rank_pipeline import combine, read, verify_submission
from retrieval_refinement import BASE, SPECIES, SPLITS, prepare
from run_listwise import CALIBRATION, CONFIRMATION, matched_folds
from verify_query_rank import blocks, probability_consensus
from wildlife import ROOT, load


RANK_CACHE = ROOT / 'map_ranker_cache'


def known_data(data):
    names = data['names'] != UNKNOWN
    new = {key: data[key][names] for key in ('X', 'query', 'names', 'groups', 'y')}
    dense_width = DENSE_CANDIDATE_FEATURES + DENSE_CONTEXT_FEATURES
    x = new['X']
    new['X'] = np.column_stack([x[:, :14], x[:, 39:41], x[:, 86:94], x[:, -dense_width:]])
    return new, names


def training_for(species):
    ordinary = [seed for seed, _ in SEEDS] + list(HARD_SEEDS)
    if species == 'leopard':
        ordinary.extend((7811, 7192))
    cases, weights = [], []
    for seed in ordinary:
        data, _ = known_data(read(CACHE / f'{species}_{seed}.npz'))
        span = blocks(data)
        same_view = data['X'][:, -DENSE_CANDIDATE_FEATURES - DENSE_CONTEXT_FEATURES + 11]
        missing = np.add.reduceat((same_view == 0) & data['y'].astype(bool), span[:-1])
        weight = np.repeat(1. + .45 * missing, np.diff(span))
        if seed in HARD_SEEDS:
            weight *= 1.12
        cases.append(data)
        weights.append(weight)
    return combine(cases), np.concatenate(weights).astype(np.float32)


def predicted(training, weight, data, original, species, seed):
    filename = RANK_CACHE / f'{species}_{seed}.npz'
    if filename.exists():
        saved = read(filename)
        assert np.array_equal(saved['query'], data['query']) and np.array_equal(saved['names'], data['names'])
        return saved['p']
    known, rows = known_data(data)
    chosen = np.zeros(len(known['y']), np.float32)
    folds = (None,) if seed == 'test' else tuple(matched_folds(species, seed, original))
    for fold, excluded in enumerate(folds, 1):
        keep = np.ones(len(training['y']), bool) if excluded is None else ~np.isin(training['groups'], excluded)
        hold = np.ones(len(known['y']), bool) if excluded is None else np.isin(known['groups'], excluded)
        source = {k: field[keep] for k, field in training.items()}
        target = {key: value[hold] for key, value in known.items()}
        candidate = CandidateMLP(seed=351 + fold, epochs=13, rr_mix=.7)
        chosen[hold] = candidate.fit(source, weight[keep]).predict(target)
        print(species, seed, 'reciprocal-rank fold', fold, 'complete', flush=True)
    result = np.zeros(len(data['y']), dtype=np.float32)
    result[rows] = chosen
    np.savez_compressed(filename, query=data['query'], names=data['names'], p=result)
    return result


def run_species(train, test, frame, x, species, prior, current, output):
    fitting, weight = training_for(species)
    novelty = novelty_fitting(train, frame, x) if species == 'hyena' else None
    zero = (0., 1.01)
    options = [zero, *((w, limit) for w in (.18, .35, .55, .75) for limit in (.85, 1.01))]
    reports = {}
    for seed in SPLITS[species]:
        pack = prepare(train, frame, x, species, seed, prior, current, novelty)
        case = read(CACHE / f'{species}_{seed}.npz')
        p = predicted(fitting, weight, case, pack[0], species, seed)
        mass, names = probability_consensus(case, p, case['neighbors'], case['links'], .42)
        if seed == CALIBRATION:
            choice = max(options, key=lambda item: score(pack[0], order(pack, mass, names, item))['all'])
        before, after = pack[2], order(pack, mass, names, choice)
        row = {'baseline': score(pack[0], before), 'candidate': score(pack[0], after),
               'first_changes': int((before[:, 0] != after[:, 0]).sum())}
        reports[str(seed)] = row
        print(species, seed, choice, row, flush=True)
        if seed in (CALIBRATION, CONFIRMATION) and row['candidate']['all'] <= row['baseline']['all'] + 1e-10:
            break
    accept = len(reports) == len(SPLITS[species]) and all(
        row['candidate']['all'] > row['baseline']['all'] + 1e-10 for row in reports.values())
    result = {'selected': accept, 'settings': choice, 'validation': reports}
    if accept:
        pack = prepare(train, frame, x, species, 'test', prior, current, novelty)
        case = read(CACHE / f'{species}_test.npz')
        p = predicted(fitting, weight, case, pack[0], species, 'test')
        mass, names = probability_consensus(case, p, case['neighbors'], case['links'], .42)
        ids = frame.iloc[pack[1]['query']].id
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(row) for row in pack[2]])
        after = order(pack, mass, names, choice)
        mask = test.species == species
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(
            pd.Series([' '.join(row) for row in after], index=ids))
        result['test_top1_changes'] = int((after[:, 0] != pack[2][:, 0]).sum())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPECIES)
    args = parser.parse_args()
    RANK_CACHE.mkdir(exist_ok=True)
    train, test, frame, features = load()
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species']
    base = pd.read_csv(ROOT / BASE)
    output = base.copy()
    results = {sp: run_species(train, test, frame, features, sp, prior[sp], current[sp]['setting'], output)
               for sp in ((args.species,) if args.species else SPECIES)}
    verify_submission(output, test, train)
    suffix = f'_{args.species}' if args.species else ''
    filename = BASE if output.equals(base) else f'submission_map_ranker{suffix}.csv'
    if filename != BASE:
        output.to_csv(ROOT / filename, index=False)
    (ROOT / f'map_ranker_results{suffix}.json').write_text(json.dumps(
        {'recommendation': filename, 'rows': len(output), 'species': results}, indent=2) + '\n')
    print(filename, len(output), 'verified test IDs', flush=True)


if __name__ == '__main__':
    main()
