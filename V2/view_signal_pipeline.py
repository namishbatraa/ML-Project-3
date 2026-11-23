"""Test cross-view scores in the existing ranker on matched validation queries."""
import argparse
import json

import numpy as np
import pandas as pd

from appearance_stress import stress_features, stress_split
from appearance_training import TRAINING_SEEDS
from cross_view_signal import view_affinity
from engineered_reid import rerank
from improve_v3 import SEEDS
from verify_query_rank import blocks, estimate_query_weights, fit_predict, split_indices
from wildlife import DATA, ROOT, load


FIELDS = ('X', 'query', 'names', 'groups', 'y')
AUDITS = (44291, 51901)
UNKNOWN = 'new_individual'


def append_signal(data, names, metric, canonical):
    blend = metric + .15 * np.nan_to_num(canonical[:, :, 0], nan=0.)
    sources = np.dstack([canonical, blend])
    ranked = np.sort(np.nan_to_num(sources, nan=-1), axis=1)
    margin = ranked[:, -1] - ranked[:, -2]
    best = ranked[:, -1]
    lookup = {name: i for i, name in enumerate(names)}
    spans = blocks(data)
    columns = np.array([lookup.get(name, -1) for name in data['names']])
    rows = np.repeat(np.arange(len(spans) - 1), np.diff(spans))
    candidate = sources[rows, np.maximum(columns, 0)].copy()
    candidate[columns < 0] = 0
    extra = np.concatenate([candidate, best[rows], margin[rows], candidate - best[rows]], axis=1)
    return {**data, 'X': np.column_stack([data['X'], extra.astype(np.float32)])}


def arrays(path):
    with np.load(path) as data:
        return dict(data)


def prepare_records(train, frame, features, species, kind, seed):
    cache = ROOT / 'engineered_cache'
    raw = np.load(ROOT / 'cosine.npy', mmap_mode='r')
    if kind == 'appearance_training':
        source = cache / f'{species}_{kind}_{seed}.npz'
        gallery, queries = stress_split(train, species, raw, seed=seed)
    elif kind == 'audit':
        source = cache / (f'{species}_stress_gallery.npz' if seed == 44291 else f'{species}_audit_{seed}_gallery.npz')
        gallery, queries = stress_split(train, species, raw, seed=seed)
        if not source.exists():
            _, _, records, neighbors, links = stress_features(train, frame, features, species, seed=seed)
            np.savez_compressed(source, **records, neighbors=neighbors, links=links)
    else:
        gallery, queries = split_indices(train, frame, species, seed)
        source = cache / f'{species}_{seed}_gallery.npz'

    path = cache / f'{species}_{kind}_{seed}_view.npz'
    if path.exists():
        return arrays(path)
    data = arrays(source)
    assert np.array_equal(queries, data['query'][blocks(data)[:-1]])
    labels = frame.identity.to_numpy()
    views = frame.viewpoint.fillna('missing').to_numpy()
    named, metric, canonical = view_affinity(features, gallery, queries, labels, views)
    result = append_signal(data, named, metric, canonical)
    np.savez_compressed(path, **result)
    print(species, kind, seed, 'cross-view scores ready', flush=True)
    return result


def join(parts):
    return {key: np.concatenate([data[key] for data in parts]) for key in FIELDS}


def without_signal(data):
    return {**data, 'X': data['X'][:, :-12]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=('hyena', 'leopard'))
    args = parser.parse_args()
    train, test, frame, features = load()
    baseline_csv = pd.read_csv(ROOT / 'submission_feature_pipeline.csv')
    previous_selection = json.loads((ROOT / 'feature_pipeline_results.json').read_text())['species']
    result = baseline_csv.copy()
    report = {}
    for species in (args.species,) if args.species else ('leopard', 'hyena'):
        normal = [prepare_records(train, frame, features, species, 'normal', seed) for seed, _ in SEEDS]
        target = prepare_records(train, frame, features, species, 'normal', 'test')
        audits = [prepare_records(train, frame, features, species, 'audit', seed) for seed in AUDITS]
        conditional_training = previous_selection[species]['source'] == 'grouped appearance training'
        extra = ([prepare_records(train, frame, features, species, 'appearance_training', seed)
                  for seed in TRAINING_SEEDS] if conditional_training else [])
        development = join(normal + extra)
        all_audits = join(audits)
        if species == 'hyena':
            weight = estimate_query_weights(development, target)(development)
            weight = np.repeat(weight, np.diff(blocks(development)))
        else:
            weight = np.ones(len(development['y']), dtype=np.float32)
            if extra:
                weight[-sum(len(data['y']) for data in extra):] = 1.5

        print(species, 'training matched baseline and cross-view rankers', flush=True)
        old_p = fit_predict(without_signal(development), without_signal(all_audits), grouped_oof=True, sample_weight=weight)
        view_p = fit_predict(development, all_audits, grouped_oof=True, sample_weight=weight)
        scores = {}
        offset = 0
        views = frame.viewpoint.fillna('missing').to_numpy()
        labels = frame.identity.to_numpy()
        raw = np.load(ROOT / 'cosine.npy', mmap_mode='r')
        for seed, data in zip(AUDITS, audits):
            end = offset + len(data['y'])
            old, _ = rerank(data, (old_p[offset:end], None), data['neighbors'], data['links'], 0.)
            new, _ = rerank(data, (view_p[offset:end], None), data['neighbors'], data['links'], 0.)
            gallery, queries = stress_split(train, species, raw, seed=seed)
            assert np.array_equal(queries, data['query'][blocks(data)[:-1]])
            known = np.isin(labels[queries], labels[gallery])
            same = (labels[queries, None] == labels[gallery]) & (views[queries, None] == views[gallery])
            harder = known & ~same.any(axis=1)
            scores[seed] = {'queries': len(old), 'baseline': float(old.mean()), 'cross_view': float(new.mean()),
                            'different_view_queries': int(harder.sum()),
                            'different_view_baseline': float(old[harder].mean()),
                            'different_view_new': float(new[harder].mean())}
            offset = end
        use_new = (scores[51901]['cross_view'] > scores[51901]['baseline'] + .001
                   and scores[44291]['cross_view'] >= scores[44291]['baseline'] - .002)
        report[species] = {'selected': use_new, 'scores': scores}
        print(species, json.dumps(report[species]), flush=True)
        if use_new:
            prob = fit_predict(development, target, sample_weight=weight)
            links = arrays(ROOT / f'query_rank_cache/{species}_test.npz')
            _, selected = rerank(target, (prob, None), links['neighbors'], links['link_probability'], 0.)
            queries = target['query'][blocks(target)[:-1]]
            mapping = pd.Series([' '.join(row) for row in selected], index=frame.iloc[queries].id)
            mask = test.species == species
            result.loc[mask, 'predictions'] = result.loc[mask, 'id'].map(mapping)

    sample = pd.read_csv(DATA / 'reid_student_data_main/sample_submission.csv')
    assert result.columns.equals(sample.columns) and result.id.equals(test.id) and result.id.is_unique
    by_id = train.set_index('identity').species.to_dict()
    for prediction, species in zip(result.predictions.str.split(), test.species):
        assert len(prediction) == len(set(prediction)) == 5
        assert all(label == UNKNOWN or by_id.get(label) == species for label in prediction)
    filename = 'submission_cross_view.csv' if not result.equals(baseline_csv) else 'submission_feature_pipeline.csv'
    if filename == 'submission_cross_view.csv':
        result.to_csv(ROOT / filename, index=False)
    (ROOT / 'cross_view_results.json').write_text(json.dumps({'recommended': filename, 'species': report}, indent=2) + '\n')
    print(filename, 'validated', len(result), 'rows', flush=True)


if __name__ == '__main__':
    main()
