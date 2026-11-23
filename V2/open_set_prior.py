"""Estimate held-out novelty prevalence from unlabeled match evidence."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from scipy.special import expit, logit

from improve_v3 import SEEDS
from known_identity_head import UNKNOWN, novelty_fitting, score
from multi_retrieval import CACHE, DENSE_CONTEXT_FEATURES, HARD_SEEDS
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import BASE, SPECIES, SPLITS, insert_novel, prepare
from run_listwise import CALIBRATION, CONFIRMATION, matched_folds
from verify_query_rank import blocks
from wildlife import ROOT, load


def counts(data):
    span = blocks(data)
    context = data['X'][span[:-1], -DENSE_CONTEXT_FEATURES:-1]
    x = context[:, [0, 1, 3, 4, 23, 25]]
    return x, data['groups'][span[:-1]], data['y'][span[1:] - 1].astype(bool)


def pool_source(species):
    seeds = [seed for seed, _ in SEEDS] + ([7811, 7192] if species == 'leopard' else [])
    seeds += list(HARD_SEEDS)
    cases = [counts(read(CACHE / f'{species}_{seed}.npz')) for seed in seeds]
    return tuple(np.concatenate(columns) for columns in zip(*cases))


def histogram_pair(a, b, excluded, left, right, grid):
    # Model likelihoods for joint bins of direct match and geometry evidence.
    part = a[excluded]
    boundaries = [np.unique(np.quantile(part[:, i], grid)) for i in (left, right)]
    dim = len(boundaries[1]) + 1
    count = (len(boundaries[0]) + 1) * dim

    def indices(x):
        return (np.searchsorted(boundaries[0], x[:, left]) * dim
                + np.searchsorted(boundaries[1], x[:, right]))

    ix = indices(part)
    query = np.bincount(indices(b), minlength=count)
    return ix, query


def estimate_novelty(data, target, original, species, seed):
    source, groups, novelty = data
    predictors, _, _ = counts(target)
    folds = (None,) if seed == 'test' else tuple(matched_folds(species, seed, original))
    candidates = {'pair_sift': [], 'cosine_margin': [], 'joint': []}
    for excluded in folds:
        usable = np.ones(len(source), dtype=bool) if excluded is None else ~np.isin(groups, excluded)
        true = novelty[usable]
        terms = []
        for label, dimensions, grid in (('pair_sift', (2, 3), [.10, .25, .43, .62, .80, .93]),
                                        ('cosine_margin', (1, 5), [.08, .22, .40, .59, .77, .93])):
            ids, query = histogram_pair(source, predictors, usable, *dimensions, grid)
            actual = np.bincount(ids[true], minlength=len(query)) + 1.7
            known = np.bincount(ids[~true], minlength=len(query)) + 1.7
            a, b = actual / actual.sum(), known / known.sum()
            terms.append((query, a, b))
            def objective(p, term=terms[-1]):
                n, unseen_likelihood, known_likelihood = term
                return -np.dot(n, np.log(p * unseen_likelihood + (1. - p) * known_likelihood))
            candidates[label].append(minimize_scalar(objective, bounds=(.035, .68), method='bounded').x)
        def objective(p):
            return -sum(np.dot(n, np.log(p * a + (1. - p) * b)) for n, a, b in terms)
        candidates['joint'].append(minimize_scalar(objective, bounds=(.035, .68), method='bounded').x)
    return {key: float(np.median(estimates)) for key, estimates in candidates.items()}


def apply(pack, priors, choice):
    method, blend, cap = choice
    _, _, before, known, previous_scores, p, _, _ = pack
    if blend == 0.:
        return before
    odds = logit(np.clip(p, 1e-6, 1 - 1e-6))
    estimated = priors[method]
    transport = brentq(lambda offset: expit(odds + offset).mean() - estimated, -20., 20.)
    changed = expit(odds + blend * np.clip(transport, -cap, cap))
    conditional = previous_scores / np.maximum(1. - p[:, None], 1e-9)
    new_rank = ((1 - changed[:, None]) * conditional > changed[:, None]).sum(axis=1)
    last_pos = np.where((before == UNKNOWN).any(axis=1), (before == UNKNOWN).argmax(axis=1), 5)
    result = insert_novel(known, new_rank)
    result[last_pos == new_rank] = before[last_pos == new_rank]
    return result


def run_species(train, test, frame, x, species, prior, current, output):
    fitting = pool_source(species)
    novelty = novelty_fitting(train, frame, x) if species == 'hyena' else None
    fallback = ('joint', 0., .4)
    grid = [fallback, *((name, blend, cap) for name in ('pair_sift', 'cosine_margin', 'joint')
                        for blend in (.35, .7, 1.) for cap in (.4, .85))]
    report = {}
    for seed in SPLITS[species]:
        pack = prepare(train, frame, x, species, seed, prior, current, novelty)
        case = read(CACHE / f'{species}_{seed}.npz')
        estimates = estimate_novelty(fitting, case, pack[0], species, seed)
        if seed == CALIBRATION:
            selected = max(grid, key=lambda item: score(pack[0], apply(pack, estimates, item))['all'])
        candidate = apply(pack, estimates, selected)
        result = {'baseline': score(pack[0], pack[2]), 'candidate': score(pack[0], candidate),
                  'actual_novelty': float(pack[1]['novel'].mean()), 'previous_mean': float(pack[5].mean()),
                  'estimated_novelty': estimates}
        report[str(seed)] = result
        print(species, seed, selected, result, flush=True)
    okay = selected != fallback and all(v['candidate']['all'] > v['baseline']['all'] for v in report.values())
    pack = prepare(train, frame, x, species, 'test', prior, current, novelty)
    case = read(CACHE / f'{species}_test.npz')
    estimates = estimate_novelty(fitting, case, pack[0], species, 'test')
    assert np.array_equal(case['query'][blocks(case)[:-1]], pack[1]['query'])
    result = {'selected': okay, 'setting': selected, 'validation': report,
              'unlabeled_test': {'estimated_novelty': estimates, 'previous_mean': float(pack[5].mean())}}
    if okay:
        ids = frame.iloc[pack[1]['query']].id
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(row) for row in pack[2]])
        after = apply(pack, estimates, selected)
        mask = test.species == species
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(
            pd.Series([' '.join(row) for row in after], index=ids))
        result['top1_changes'] = int((after[:, 0] != pack[2][:, 0]).sum())
    return result


def main():
    train, test, frame, features = load()
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species']
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    base = pd.read_csv(ROOT / BASE)
    output = base.copy()
    reports = {sp: run_species(train, test, frame, features, sp, prior[sp], current[sp]['setting'], output)
               for sp in SPECIES}
    verify_submission(output, test, train)
    filename = BASE if output.equals(base) else 'submission_open_set_prior.csv'
    if filename != BASE:
        output.to_csv(ROOT / filename, index=False)
    (ROOT / 'open_set_prior_results.json').write_text(json.dumps(
        {'recommendation': filename, 'rows': len(output), 'species': reports}, indent=2) + '\n')
    print(filename, len(output), 'verified test IDs', flush=True)


if __name__ == '__main__':
    main()
