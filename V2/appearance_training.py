"""Train the leopard ranker on additional grouped-appearance simulations."""
import argparse
import json

import numpy as np
import pandas as pd

from appearance_stress import read_train, stress_features
from engineered_reid import rerank
from improve_v3 import SEEDS
from verify_query_rank import blocks, concatenate, fit_predict
from wildlife import ROOT, load


TRAINING_SEEDS = (7811, 7192)
FIELDS = ('X', 'query', 'names', 'groups', 'y')


def arrays(path):
    with np.load(path) as data:
        return dict(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    train, test, frame, features = load()
    species = 'leopard'
    cache = ROOT / 'engineered_cache'
    cache.mkdir(exist_ok=True)
    simulations = []
    for seed in TRAINING_SEEDS:
        path = cache / f'{species}_appearance_training_{seed}.npz'
        if not path.exists():
            _, _, data, _, _ = stress_features(train, frame, features, species, seed=seed)
            np.savez_compressed(path, **data)
            print(f'Prepared grouped-appearance training seed {seed}', flush=True)
        simulations.append(arrays(path))
    if args.prepare:
        return
    normal = read_train(species, 'gallery')
    augmented = {key: np.concatenate([normal[key], *[data[key] for data in simulations]]) for key in FIELDS}
    # Keep the original setups in training while increasing the weight of
    # examples whose nearest visual burst is absent from the gallery.
    sample_weight = np.ones(len(augmented['y']), dtype=np.float32)
    sample_weight[len(normal['y']):] = 1.5
    validation = [
        (f'audit_{seed}', arrays(cache / f'{species}_{seed}_gallery.npz'),
         arrays(ROOT / f'query_rank_cache/{species}_{seed}.npz'), 'link_probability')
        for seed in (6300, 8881)
    ]
    stress = arrays(cache / f'{species}_stress_gallery.npz')
    validation.append(('appearance_holdout', stress, stress, 'links'))
    grouped_records = []
    for seed, _ in SEEDS:
        data = arrays(cache / f'{species}_{seed}_gallery.npz')
        related = arrays(ROOT / f'query_rank_cache/{species}_{seed}.npz')
        grouped_records.append((data, related['neighbors'], related['link_probability']))
    grouped, neighbors, probability = concatenate(grouped_records)
    validation.append(('grouped_map', grouped, {'neighbors': neighbors, 'links': probability}, 'links'))

    # Use the same identity fold assignments across all four validations, so
    # each held-out individual is excluded from ranker training in every query.
    combined_target = {key: np.concatenate([data[key] for _, data, _, _ in validation]) for key in FIELDS}
    print(species, 'evaluating grouped-appearance training', flush=True)
    validation_p = fit_predict(augmented, combined_target, grouped_oof=True, sample_weight=sample_weight)
    scores = {}
    offset = 0
    for label, data, links, link_key in validation:
        end = offset + len(data['y'])
        p = validation_p[offset:end]
        offset = end
        ap, _ = rerank(data, (p, None), links['neighbors'], links[link_key], 0.)
        scores[label] = float(ap.mean())
        count_key = 'grouped_queries' if label == 'grouped_map' else f'{label}_queries'
        scores[count_key] = len(ap)
        if label == 'appearance_holdout':
            unknown = data['y'][data['names'] == 'new_individual'].astype(bool)
            scores['appearance_known_map'] = float(ap[~unknown].mean())
            scores['appearance_unseen_map'] = float(ap[unknown].mean())
        print(label, scores[label], flush=True)

    final = arrays(cache / f'{species}_test_gallery.npz')
    links = arrays(ROOT / f'query_rank_cache/{species}_test.npz')
    previous = pd.read_csv(ROOT / 'submission_private_candidate.csv')
    p = fit_predict(augmented, final, sample_weight=sample_weight)
    _, labels = rerank(final, (p, None), links['neighbors'], links['link_probability'], 0.)
    indices = final['query'][blocks(final)[:-1]]
    replacements = pd.Series([' '.join(group) for group in labels], index=frame.iloc[indices].id)
    mask = test.species == species
    previous.loc[mask, 'predictions'] = previous.loc[mask, 'id'].map(replacements)
    previous.to_csv(ROOT / 'submission_appearance_training_trial.csv', index=False)
    (ROOT / 'appearance_training_results.json').write_text(json.dumps(scores, indent=2) + '\n')


if __name__ == '__main__':
    main()
