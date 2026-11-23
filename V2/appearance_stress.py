"""Compare pipelines when nearby sightings are withheld as whole groups."""
import json

import numpy as np
from scipy.sparse import csr_matrix

from combine import prepare
from engineered_reid import add_appearance, predict, rerank
from gallery_evidence import append_gallery_channels, gallery_channels
from graph_experiment import jaccard
from identity_likelihood import appearance_channels
from improve_v2 import candidates
from improve_v3 import SEEDS, extra_features, transition
from metric_graph_v4 import append_metric_graph
from verify_query_rank import (PairEvidence, augment, blocks,
                               estimate_query_weights, fit_predict)
from wildlife import ROOT, load


def stress_split(train, species, raw, seed=44291):
    """Hide visual bursts of known individuals plus entirely unseen identities."""
    rng = np.random.default_rng(seed)
    part = train[train.species == species]
    identities = part.identity.unique()
    unknown = set(rng.choice(identities, size=round(.23 * len(identities)), replace=False))
    gallery, queries = [], []
    for label, group in part.groupby('identity'):
        ix = group.index.to_numpy()
        seed = rng.choice(ix)
        local = np.argsort(-raw[seed, ix])
        if label in unknown:
            queries.extend(ix[local[:max(1, round(.45 * len(ix)))]])
        elif len(ix) > 1:
            # Hold out a cohesive cluster, keeping at least one gallery photo.
            n = min(len(ix) - 1, max(1, round(.30 * len(ix))))
            queries.extend(ix[local[:n]])
            gallery.extend(ix[local[n:]])
        else:
            gallery.extend(ix)
    return np.array(gallery), np.array(queries)


def stress_features(train, frame, features, species, seed=44291):
    evidence = PairEvidence(frame, species)
    gallery, queries = stress_split(train, species, evidence.raw, seed)
    return features_for_gallery(frame, features, species, gallery, queries, evidence)


def features_for_gallery(frame, features, species, gallery, queries, evidence=None):
    if evidence is None:
        evidence = PairEvidence(frame, species)
    prepared = prepare(species, frame)
    indices, inverse, raw, white, graph, sift, describe = prepared
    pool = np.r_[inverse[gallery], inverse[queries]]
    subset = white[np.ix_(pool, pool)]
    isolated = np.zeros_like(graph)
    isolated[np.ix_(pool, pool)] = jaccard(subset, 20, 3)
    sparse = transition(subset).tocoo()
    edges = csr_matrix((sparse.data, (pool[sparse.row], pool[sparse.col])), shape=white.shape)
    records = (indices, inverse, raw, white, isolated, sift, describe)
    extra = extra_features(gallery, queries, frame, features, records, edges)
    data = candidates(gallery, queries, frame, features, records, extra=extra)
    del records, prepared, raw, graph, sift, isolated
    data = append_metric_graph(data, np.r_[gallery, queries], gallery, queries, frame, features)
    nearest, link_prob, test_sim, gallery_sim = evidence.links(gallery, queries)
    data = augment(data, nearest, link_prob, test_sim, gallery_sim)
    labels = frame.identity.to_numpy()
    views = frame.viewpoint.fillna('missing').to_numpy()
    names, channels = appearance_channels(features, labels, views[gallery], views[queries], gallery, queries)
    engineered = add_appearance(data, names, channels, labels[gallery])
    local = append_gallery_channels(engineered, *gallery_channels(evidence, gallery, queries))
    return data, engineered, local, nearest, link_prob


def read_train(species, variant):
    folder = ROOT / ('query_rank_cache' if variant == 'old' else 'engineered_cache')
    suffix = '_gallery' if variant == 'gallery' else ''
    parts = []
    for seed, _ in SEEDS:
        with np.load(folder / f'{species}_{seed}{suffix}.npz') as records:
            parts.append({key: records[key] for key in ('X', 'query', 'names', 'groups', 'y')})
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--baseline', action='store_true')
    args = parser.parse_args()
    train, _, frame, features = load()
    original = json.loads((ROOT / 'private_candidate_results.json').read_text())['selected']
    cache = ROOT / 'engineered_cache'
    cache.mkdir(exist_ok=True)
    results = {}
    for species in ('hyena', 'leopard'):
        paths = [cache / f'{species}_stress_{suffix}.npz' for suffix in ('old', 'appearance', 'gallery')]
        if not all(path.exists() for path in paths):
            *versions, neighbors, links = stress_features(train, frame, features, species)
            for path, data in zip(paths, versions):
                np.savez_compressed(path, **data, neighbors=neighbors, links=links)
            print(species, 'appearance holdout cached', flush=True)
        if args.prepare:
            continue

        with np.load(paths[0]) as saved:
            data = dict(saved)
        neighbors, links = data.pop('neighbors'), data.pop('links')
        old_train = read_train(species, 'old')
        weight, old_weight = None, None
        if original[species]['model'] == 'test weighted':
            with np.load(ROOT / f'query_rank_cache/{species}_test.npz') as test:
                weight = estimate_query_weights(old_train, test)(old_train)
            old_weight = np.repeat(weight, np.diff(blocks(old_train)))

        baseline_file = cache / f'{species}_stress_previous_ap.npy'
        if baseline_file.exists():
            previous_ap = np.load(baseline_file)
        else:
            print(species, 'appearance holdout, previous pipeline', flush=True)
            baseline = fit_predict(old_train, data, grouped_oof=True, sample_weight=old_weight)
            previous_ap, _ = rerank(data, (baseline, None), neighbors, links, 0.)
            np.save(baseline_file, previous_ap)
        if args.baseline:
            print(species, 'appearance holdout baseline', float(previous_ap.mean()), flush=True)
            continue

        previous = json.loads((ROOT / 'engineered_results.json').read_text())['species'][species]
        gallery = json.loads((ROOT / 'engineered_results_gallery.json').read_text())['species'][species]
        variants = [('appearance', previous), ('gallery', gallery)]
        viable = [(name, item) for name, item in variants if item['appearance_selected']]
        name, best = max(viable or variants,
                         key=lambda item: item[1]['selected']['audit_6300'] + item[1]['selected']['audit_8881'])
        with np.load(paths[2 if name == 'gallery' else 1]) as saved:
            engineered = {key: saved[key] for key in ('X', 'query', 'names', 'groups', 'y')}
        new_train = read_train(species, name)
        new_weight = None if weight is None else np.repeat(weight, np.diff(blocks(new_train)))
        print(species, 'appearance holdout, engineered pipeline', flush=True)
        scores = predict(new_train, engineered, new_weight)
        # Use the best development setting, even if it was rejected there.
        config = max(best['configurations'], key=lambda row: row['audit_6300'] + row['audit_8881'])
        engineered_ap, _ = rerank(engineered, scores, neighbors, links, config['novelty_mix'])
        unknown = data['y'][data['names'] == 'new_individual'].astype(bool)
        results[species] = {'variant': name, 'development_gate_passed': bool(viable),
                            'queries': len(previous_ap), 'unknown_queries': int(unknown.sum()),
                            'previous_map': float(previous_ap.mean()), 'engineered_map': float(engineered_ap.mean()),
                            'previous_known_map': float(previous_ap[~unknown].mean()),
                            'engineered_known_map': float(engineered_ap[~unknown].mean()),
                            'previous_unseen_map': float(previous_ap[unknown].mean()),
                            'engineered_unseen_map': float(engineered_ap[unknown].mean())}
        print(species, results[species], flush=True)
    if not args.prepare and not args.baseline:
        (ROOT / 'appearance_stress_results.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
