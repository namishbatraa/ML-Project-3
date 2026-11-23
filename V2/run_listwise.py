"""Paired hard-validation comparison for the query-level ranking architecture."""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from appearance_stress import stress_features, stress_split
from compare_original_audit import training_cases
from listwise_mlp import CandidateMLP
from pose_rank_pipeline import density, learn, read, verify_submission
from select_pose_sift import apply_evidence, evidence
from verify_query_rank import blocks, evaluate, split_indices
from wildlife import ROOT, load


BASELINE = 'submission_pose_sift.csv'
CALIBRATION = 6300
CONFIRMATION = 51901


def audit_case(species, seed, train, frame, features):
    file = f'{species}_{seed}_gallery.npz' if seed == CALIBRATION else f'{species}_audit_{seed}_gallery.npz'
    path = ROOT / 'engineered_cache' / file
    if not path.exists() and seed == CONFIRMATION:
        _, _, case, neighbors, links = stress_features(train, frame, features, species, seed=seed)
        np.savez_compressed(path, **case, neighbors=neighbors, links=links)
    return read(path)


def matched_folds(species, seed, data):
    # Match the identity assignment used in the original 88.48% comparison.
    fold_source = read(ROOT / f'query_rank_cache/{species}_{seed}.npz') if seed == CALIBRATION else data
    for _, rows in GroupKFold(4).split(fold_source['X'], fold_source['y'], fold_source['groups']):
        yield np.unique(fold_source['groups'][rows])


def fit_scores(data, training, weight, species, seed):
    path = ROOT / 'listwise_cache' / f'{species}_{seed}_paired.npz'
    if path.exists():
        saved = read(path)
        assert np.array_equal(saved['query'], data['query']) and np.array_equal(saved['names'], data['names'])
        return saved['hgb'], saved['mlp']
    hgb, mlp = np.zeros(len(data['y'])), np.zeros(len(data['y']))
    for fold, excluded in enumerate(matched_folds(species, seed, data), 1):
        keep = ~np.isin(training['groups'], excluded)
        check = np.isin(data['groups'], excluded)
        hgb[check] = learn(training, data['X'][check], weight, keep)
        subtrain = {key: training[key][keep] for key in ('X', 'y', 'names', 'query')}
        subtest = {key: data[key][check] for key in ('X', 'y', 'names', 'query')}
        mlp[check] = CandidateMLP(seed=110 + fold).fit(subtrain, sample_weight=weight[keep]).predict(subtest)
        print(species, seed, 'paired fold', fold, 'complete', flush=True)
    np.savez_compressed(path, hgb=hgb, mlp=mlp, query=data['query'], names=data['names'])
    return hgb, mlp


def posterior(data, p, q, choice, neighbors, links, local):
    a, names = density(data, p, neighbors, links)
    b, b_names = density(data, q, neighbors, links)
    assert np.array_equal(names, b_names)
    result = (1 - choice) * a + choice * b
    if local is not None:
        confidence, label, threshold, mix = local
        result, names = apply_evidence({'probabilities': result, 'names': names}, confidence, label, threshold, mix)
    return result, names


def sift_support(species, seed, frame, case):
    if species != 'leopard':
        return None
    config = json.loads((ROOT / 'pose_sift_results.json').read_text())
    if not config['sift_selected']:
        return None
    data = read(ROOT / f'distinct_sift_leopard_{seed}.npz')
    assert np.array_equal(data['queries'], case['query'][blocks(case)[:-1]])
    return (*evidence(data, frame.identity.to_numpy()), config['sift_threshold'], config['chosen_sift_weight'])


def audit(species, seed, training, weight, train, frame, features, choices):
    data = audit_case(species, seed, train, frame, features)
    p, q = fit_scores(data, training, weight, species, seed)
    if seed == CALIBRATION:
        link = read(ROOT / f'query_rank_cache/{species}_{seed}.npz')
        neighbors, links = link['neighbors'], link['link_probability']
        gallery, queries = split_indices(train, frame, species, seed)
    else:
        neighbors, links = data['neighbors'], data['links']
        gallery, queries = stress_split(train, species, np.load(ROOT / 'cosine.npy', mmap_mode='r'), seed=seed)
    assert np.array_equal(queries, data['query'][blocks(data)[:-1]])
    labels = frame.identity.to_numpy()
    known = np.isin(labels[queries], labels[gallery])
    view = frame.viewpoint.fillna('missing').to_numpy()
    same = ((labels[queries, None] == labels[gallery]) & (view[queries, None] == view[gallery])).any(axis=1)
    cross = known & ~same
    local = sift_support(species, seed, frame, data)
    results = {}
    for choice in choices:
        ap, _ = evaluate(data, *posterior(data, p, q, choice, neighbors, links, local))
        results[choice] = {'all': float(ap.mean()), 'known': float(ap[known].mean()),
                           'unseen': float(ap[~known].mean()), 'different_view': float(ap[cross].mean())}
    print(species, seed, json.dumps(results), flush=True)
    return results, len(queries)


def run_species(species, train, frame, features):
    _, training, _, weight = training_cases(species)
    choices = (0., .25, .5, .75, 1.)
    creation, n_creation = audit(species, CALIBRATION, training, weight, train, frame, features, choices)
    choice = max(choices, key=lambda w: creation[w]['all'])
    # Confirm that the mixture carries over before touching the test rankings.
    confirmation, n_confirmation = audit(species, CONFIRMATION, training, weight, train, frame, features, (0., choice))
    supported = choice > 0 and confirmation[choice]['all'] >= confirmation[0.]['all'] + .0005
    if supported:
        test = read(ROOT / f'engineered_cache/{species}_test_gallery.npz')
        p = learn(training, test['X'], weight, np.ones(len(training['y']), dtype=bool))
        q = CandidateMLP().fit(training, sample_weight=weight).predict(test)
        link = read(ROOT / f'query_rank_cache/{species}_test.npz')
        local = sift_support(species, 'test', frame, test)
        _, ordered = evaluate(test, *posterior(test, p, q, choice, link['neighbors'], link['link_probability'], local))
        queries = test['query'][blocks(test)[:-1]]
        np.savez_compressed(ROOT / 'listwise_cache' / f'{species}_test_ranks.npz', queries=queries, ordered=ordered)
    result = {'selected': supported, 'weight': choice, 'calibration': creation, 'confirmation': confirmation,
              'calibration_queries': n_creation, 'confirmation_queries': n_confirmation}
    (ROOT / 'listwise_cache' / f'{species}_results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(species, 'selected' if supported else 'baseline retained', flush=True)


def finalize(train, test, frame):
    base = pd.read_csv(ROOT / BASELINE)
    output = base.copy()
    reports = {}
    for species in ('hyena', 'leopard'):
        report = json.loads((ROOT / 'listwise_cache' / f'{species}_results.json').read_text())
        reports[species] = report
        if report['selected']:
            ranked = read(ROOT / 'listwise_cache' / f'{species}_test_ranks.npz')
            predictions = pd.Series([' '.join(row) for row in ranked['ordered']], index=frame.iloc[ranked['queries']].id)
            mask = test.species == species
            output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(predictions)
    verify_submission(output, test, train)
    changed = not output.equals(base)
    name = 'submission_listwise.csv' if changed else BASELINE
    if changed:
        output.to_csv(ROOT / name, index=False)
    report = {'recommended': name, 'test_rows': len(output), 'species': reports,
              'rank_one_changes': int((output.predictions.str.split().str[0] != base.predictions.str.split().str[0]).sum())}
    for key in ('calibration', 'confirmation'):
        n = [item[f'{key}_queries'] for item in reports.values()]
        old = [item[key]['0.0']['all'] for item in reports.values()]
        new = [item[key][str(item['weight']) if item['selected'] else '0.0']['all'] for item in reports.values()]
        report[f'{key}_combined'] = {'queries': sum(n), 'baseline_map5': float(np.average(old, weights=n)),
                                     'selected_map5': float(np.average(new, weights=n))}
    (ROOT / 'listwise_results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(name, len(output), 'verified rows', report['calibration_combined'], report['confirmation_combined'], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=('hyena', 'leopard'))
    parser.add_argument('--finalize', action='store_true')
    args = parser.parse_args()
    train, test, frame, features = load()
    (ROOT / 'listwise_cache').mkdir(exist_ok=True)
    if not args.finalize:
        for species in (args.species,) if args.species else ('hyena', 'leopard'):
            run_species(species, train, frame, features)
    if args.finalize or args.species is None:
        finalize(train, test, frame)


if __name__ == '__main__':
    main()
