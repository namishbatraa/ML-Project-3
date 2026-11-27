"""Compare the two submitted pipelines on the same original hard split."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from appearance_training import TRAINING_SEEDS
from improve_v3 import SEEDS
from pose_rank_pipeline import combine, density, learn, read, verify_submission
from select_pose_sift import apply_evidence, evidence
from verify_query_rank import blocks, estimate_query_weights, evaluate, split_indices
from wildlife import ROOT, load


AUDIT = 6300
OLD = 'submission_private_candidate.csv'
NEW = 'submission_pose_sift.csv'


def training_cases(species):
    sources = [ROOT / 'query_rank_cache', ROOT / 'engineered_cache']
    seeds = [seed for seed, _ in SEEDS]
    old = combine([read(sources[0] / f'{species}_{seed}.npz') for seed in seeds])
    newer = [read(sources[1] / f'{species}_{seed}_gallery.npz') for seed in seeds]
    new_part = []
    if species == 'leopard':
        new_part = [read(sources[1] / f'{species}_appearance_training_{s}.npz') for s in TRAINING_SEEDS]
    new = combine(newer + new_part)
    if species == 'hyena':
        target = read(sources[0] / 'hyena_test.npz')
        weight = estimate_query_weights(old, target)(old)
        return old, new, np.repeat(weight, np.diff(blocks(old))), np.repeat(weight, np.diff(blocks(new)))
    count = sum(len(data['y']) for data in new_part)
    weight = np.ones(len(new['y']), dtype=np.float32)
    weight[-count:] = 1.5
    return old, new, np.ones(len(old['y']), dtype=np.float32), weight


def paired_models(old_train, new_train, old, new, old_weight, new_weight, species):
    old_p, new_p = np.zeros(len(old['y'])), np.zeros(len(new['y']))
    folds = GroupKFold(4).split(old['X'], old['y'], old['groups'])
    for fold, (_, held_out) in enumerate(folds, 1):
        identities = np.unique(old['groups'][held_out])
        new_rows = np.isin(new['groups'], identities)
        old_p[held_out] = learn(old_train, old['X'][held_out], old_weight, ~np.isin(old_train['groups'], identities))
        new_p[new_rows] = learn(new_train, new['X'][new_rows], new_weight, ~np.isin(new_train['groups'], identities))
        print(f'{species}: paired fold {fold}/4 ready', flush=True)
    return old_p, new_p


def compare_outputs(train, test):
    a, b = [pd.read_csv(ROOT / file) for file in (OLD, NEW)]
    for frame in (a, b):
        verify_submission(frame, test, train)
    first = a.predictions.str.split().str[0] != b.predictions.str.split().str[0]
    changed = a.predictions != b.predictions
    return {'rows': len(a), 'rank_one_changes': int(first.sum()), 'ranking_changes': int(changed.sum()),
            'by_species': {name: {'rows': int(mask.sum()), 'rank_one_changes': int(first[mask].sum()),
                                  'ranking_changes': int(changed[mask].sum())}
                           for name in test.species.unique() if (mask := test.species == name).any()}}


def main():
    train, test, frame, _ = load()
    outputs = compare_outputs(train, test)
    print('Test CSV comparison:', json.dumps(outputs), flush=True)
    original = json.loads((ROOT / 'private_candidate_results.json').read_text())
    pose_sift = json.loads((ROOT / 'pose_sift_results.json').read_text())
    assert pose_sift['recommended'] == NEW and pose_sift['sift_selected'] and not pose_sift['pose_selected']
    result = {'old_csv': OLD, 'new_csv': NEW, 'audit': AUDIT, 'test_predictions': outputs, 'species': {}}
    differences = []
    labels = frame.identity.to_numpy()
    for species in ('hyena', 'leopard'):
        old = read(ROOT / f'query_rank_cache/{species}_{AUDIT}.npz')
        new = read(ROOT / f'engineered_cache/{species}_{AUDIT}_gallery.npz')
        gallery, queries = split_indices(train, frame, species, AUDIT)
        for case in (old, new):
            assert np.array_equal(case['query'][blocks(case)[:-1]], queries)
        old_train, new_train, old_weight, new_weight = training_cases(species)
        p, q = paired_models(old_train, new_train, old, new, old_weight, new_weight, species)
        links = (old['neighbors'], old['link_probability'])
        old_ap, _ = evaluate(old, *density(old, p, *links))
        new_mass, names = density(new, q, *links)
        if species == 'leopard':
            geometry = read(ROOT / f'distinct_sift_leopard_{AUDIT}.npz')
            assert np.array_equal(queries, geometry['queries'])
            posterior = {'probabilities': new_mass, 'names': names}
            new_mass, names = apply_evidence(posterior, *evidence(geometry, labels),
                                             pose_sift['sift_threshold'], pose_sift['chosen_sift_weight'])
        new_ap, _ = evaluate(new, new_mass, names)
        known = np.isin(labels[queries], labels[gallery])
        stats = {'queries': len(queries), 'old_map5': float(old_ap.mean()), 'new_map5': float(new_ap.mean()),
                 'old_known_map5': float(old_ap[known].mean()), 'new_known_map5': float(new_ap[known].mean()),
                 'old_unseen_map5': float(old_ap[~known].mean()), 'new_unseen_map5': float(new_ap[~known].mean()),
                 'wins': int((new_ap > old_ap).sum()), 'losses': int((new_ap < old_ap).sum())}
        assert np.isclose(stats['old_map5'], original['selected'][species]['audit_6300'], atol=1e-7)
        result['species'][species] = stats
        differences.append(pd.DataFrame({'identity': labels[queries], 'species': species, 'delta': new_ap - old_ap}))
        print(species, json.dumps(stats), flush=True)

    populations = list(result['species'].values())
    counts = [row['queries'] for row in populations]
    totals = {key: float(np.average([row[key] for row in populations], weights=counts))
              for key in ('old_map5', 'new_map5')}
    totals['queries'] = sum(counts)
    totals['map5_change'] = totals['new_map5'] - totals['old_map5']
    # Resample animal IDs to preserve dependence among repeated sightings.
    rng = np.random.default_rng(6300)
    groups = pd.concat(differences).groupby(['species', 'identity']).delta.agg(['sum', 'size'])
    bootstrap = []
    for species in result['species']:
        values = groups.loc[species].to_numpy()
        sample = rng.integers(0, len(values), size=(2500, len(values)))
        bootstrap.append(values[sample].sum(axis=1))
    aggregates = np.sum(bootstrap, axis=0)
    totals['paired_identity_bootstrap_95_percent'] = np.quantile(aggregates[:, 0] / aggregates[:, 1], [.025, .975]).tolist()
    result['overall'] = totals
    (ROOT / 'original_audit_comparison.json').write_text(json.dumps(result, indent=2) + '\n')
    print('Original harder validation:', json.dumps(totals), flush=True)


if __name__ == '__main__':
    main()
