"""Rank identities using independently verified links between query sightings."""
import json

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from improve_v2 import model, simulated_split
from improve_v3 import SEEDS
from wildlife import ROOT, load


def blocks(data):
    return np.r_[0, np.flatnonzero(np.diff(data['query'])) + 1, len(data['query'])]


def split_indices(train, frame, species, seed):
    species_mask = frame.species.to_numpy() == species
    if seed == 'test':
        return np.flatnonzero(species_mask[:len(train)]), len(train) + np.flatnonzero(species_mask[len(train):])
    gallery, queries = simulated_split(train, seed, dict(SEEDS + [(6300, .15), (8881, .15)])[seed])
    return gallery[species_mask[gallery]], queries[species_mask[queries]]


class PairEvidence:
    def __init__(self, frame, species):
        self.image_indices = np.flatnonzero(frame.species.to_numpy() == species)
        self.local = np.full(len(frame), -1)
        self.local[self.image_indices] = np.arange(len(self.image_indices))
        self.white = np.load(ROOT / f'sim_{species}_0.5.npy', mmap_mode='r')
        self.raw = np.load(ROOT / 'cosine.npy', mmap_mode='r')
        self.views = frame.viewpoint.fillna('missing').to_numpy()
        self.labels = frame.identity.to_numpy()
        pairs, evidence = [], []
        paths = sorted((ROOT / 'sift_cache').glob('*.npz')) + [ROOT / f'query_sift_{species}.npz']
        for path in paths:
            with np.load(path) as saved:
                endpoints = saved['pairs']
                mask = (self.local[endpoints] >= 0).all(axis=1)
                pairs.append(endpoints[mask])
                evidence.append(saved['values'][mask])
        self.pairs = np.concatenate(pairs)
        values = np.concatenate(evidence)
        self.features = self.describe(self.pairs[:, 0], self.pairs[:, 1], values)
        self.evidence_index = csr_matrix(
            (np.arange(1, len(self.pairs) + 1), (self.pairs[:, 0], self.pairs[:, 1])),
            shape=(len(frame), len(frame)),
        )
        self.evidence_index += self.evidence_index.T
        self.values = np.vstack([np.zeros((1, 8), dtype=np.float32), values])

    def describe(self, a, b, values):
        return np.column_stack([
            self.raw[a, b], self.white[self.local[a], self.local[b]],
            self.views[a] == self.views[b], np.log1p(values[:, :6]), values[:, 6],
            values[:, 4] / np.maximum(values[:, 2], 1), np.log1p(values[:, 7]),
        ]).astype(np.float32)

    def fit_pair_classifier(self, gallery):
        train = np.isin(self.pairs, gallery).all(axis=1)
        features = self.features[train]
        a, b = self.pairs[train].T
        pair_model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15,
                                                    min_samples_leaf=80, l2_regularization=20)
        pair_model.fit(features, self.labels[a] == self.labels[b])
        return pair_model

    def links(self, gallery, queries):
        pair_model = self.fit_pair_classifier(gallery)
        local = self.local[queries]
        white = self.white[np.ix_(local, local)].copy()
        np.fill_diagonal(white, -1)
        nearest = np.argpartition(-white, 12, axis=1)[:, :12]
        left = np.repeat(np.arange(len(queries)), 12)
        right = nearest.ravel()
        found = np.asarray(self.evidence_index[queries[left], queries[right]]).ravel()
        pair_features = self.describe(queries[left], queries[right], self.values[found])
        confidence = pair_model.predict_proba(pair_features)[:, 1]
        gallery_best = self.white[np.ix_(local, self.local[gallery])].max(axis=1)
        return nearest, confidence.reshape(nearest.shape), white.max(axis=1), gallery_best


def augment(data, neighbors, link_probability, query_similarity, gallery_similarity):
    spans = blocks(data)
    # Every candidate already has gallery retrieval features. For each query,
    # also show the ranker how much its verified neighbours support each label.
    name_values = []
    for lo, hi in zip(spans[:-1], spans[1:]):
        name_values.append(dict(zip(data['names'][lo:hi], data['X'][lo:hi, 0])))
    appended = []
    for i, (lo, hi) in enumerate(zip(spans[:-1], spans[1:])):
        weights = np.maximum(link_probability[i] - .7, 0) / .3
        matches = neighbors[i]
        linked_gallery = gallery_similarity[matches]
        if weights.sum() > 0:
            linked_quality = np.dot(weights, linked_gallery) / weights.sum()
        else:
            linked_quality = 0
        summary = [query_similarity[i], gallery_similarity[i], query_similarity[i] - gallery_similarity[i],
                   link_probability[i].max(), weights.sum(), linked_quality]
        for identity in data['names'][lo:hi]:
            support = np.array([name_values[j].get(identity, 0) for j in matches])
            strongest = (support * weights).max()
            average = np.dot(support, weights) / max(weights.sum(), 1e-8)
            appended.append([*summary, strongest, average])
    data['X'] = np.column_stack([data['X'], np.asarray(appended, dtype=np.float32)])
    return data


def probability_consensus(data, probabilities, neighbors, confidence, mix):
    spans = blocks(data)
    names, columns = np.unique(data['names'], return_inverse=True)
    rows = np.repeat(np.arange(len(spans) - 1), np.diff(spans))
    dense = np.zeros((len(spans) - 1, len(names)), dtype=np.float32)
    dense[rows, columns] = probabilities
    dense /= np.maximum(dense.sum(axis=1, keepdims=True), 1e-12)
    weights = np.maximum(confidence - .94, 0) / .06
    total = weights.sum(axis=1, keepdims=True)
    support = (dense[neighbors] * weights[:, :, None]).sum(axis=1) / np.maximum(total, 1e-12)
    blend = mix * weights.max(axis=1, keepdims=True)
    result = dense * (1 - blend) + blend * support
    return result, names


def evaluate(data, dense, names):
    bounds = blocks(data)
    answers = data['groups'][bounds[:-1]].astype(names.dtype)
    unknown = (data['y'] == 1) & (data['names'] == 'new_individual')
    row = np.repeat(np.arange(len(answers)), np.diff(bounds))
    answers[row[unknown]] = 'new_individual'
    order = np.argsort(-dense, axis=1)[:, :5]
    ap = ((names[order] == answers[:, None]) / np.arange(1, 6)).sum(axis=1)
    return ap, names[order]


def fit_predict(train, target, grouped_oof=False, sample_weight=None):
    p = np.zeros(len(target['y']))
    if grouped_oof:
        folds = GroupKFold(4).split(target['X'], target['y'], target['groups'])
        for _, validation in folds:
            keep = ~np.isin(train['groups'], np.unique(target['groups'][validation]))
            weights = None if sample_weight is None else sample_weight[keep]
            ranker = model().fit(train['X'][keep], train['y'][keep], sample_weight=weights)
            p[validation] = ranker.predict_proba(target['X'][validation])[:, 1]
    else:
        ranker = model().fit(train['X'], train['y'], sample_weight=sample_weight)
        p = ranker.predict_proba(target['X'])[:, 1]
    return p


def estimate_query_weights(development, test):
    """Estimate test-to-validation density ratios from unlabelled query summaries."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    def query_features(data):
        starts = blocks(data)[:-1]
        # Direct match, gallery gap, and query-only link summaries. Avoid
        # local-SIFT coverage features because test/test links were cached separately.
        x = data['X'][starts]
        return x[:, [15, 17, 23, 25, 31, 35, 86, 87, 88]]

    dev = query_features(development)
    target = query_features(test)
    features = np.concatenate([dev, target])
    labels = np.r_[np.zeros(len(dev)), np.ones(len(target))]
    scale = StandardScaler().fit(features)
    classifier = LogisticRegression(C=.3, class_weight='balanced').fit(scale.transform(features), labels)
    def weights(data):
        log_ratio = classifier.decision_function(scale.transform(query_features(data)))
        return np.clip(np.exp(log_ratio), .35, 4.)
    return weights


def get_records(species, seed, evidence, train, frame):
    gallery, queries = split_indices(train, frame, species, seed)
    path = ROOT / f'query_rank_cache/{species}_{seed}.npz'
    if path.exists():
        with np.load(path) as saved:
            data = {key: saved[key] for key in ('X', 'query', 'names', 'groups', 'y')}
            return data, saved['neighbors'], saved['link_probability']
    with np.load(ROOT / f'v4_cache/{species}_{seed}.npz') as saved:
        data = dict(saved)
    assert np.array_equal(queries, data['query'][blocks(data)[:-1]])
    links = evidence.links(gallery, queries)
    data = augment(data, *links)
    np.savez_compressed(path, **data, neighbors=links[0], link_probability=links[1])
    print(species, seed, 'candidate queries', len(queries), 'strongly linked', int((links[1].max(axis=1) > .94).sum()), flush=True)
    return data, links[0], links[1]


def add_local_descriptor_features(data, gallery, queries, evidence, vlad):
    va = vlad[evidence.local[queries]]
    vb = vlad[evidence.local[gallery]]
    similarity = va @ vb.T
    global_similarity = evidence.white[np.ix_(evidence.local[queries], evidence.local[gallery])]
    combined_similarity = global_similarity + .25 * similarity
    gallery_labels = evidence.labels[gallery]
    identities = np.unique(gallery_labels)
    def aggregate(matrix):
        return np.stack([matrix[:, gallery_labels == identity].max(axis=1)
                         for identity in identities], axis=1)
    scores = [aggregate(similarity), aggregate(combined_similarity)]
    lookup = {label: i for i, label in enumerate(identities)}
    spans = blocks(data)
    features = []
    for k, (lo, hi) in enumerate(zip(spans[:-1], spans[1:])):
        top = [np.sort(column[k])[-2:] for column in scores]
        for name in data['names'][lo:hi]:
            j = lookup.get(name)
            row = []
            for estimates, (second, best) in zip(scores, top):
                value = estimates[k, j] if j is not None else 0
                row.extend([value, best, best - second, value - best])
            features.append(row)
    return {**data, 'X': np.column_stack([data['X'], np.asarray(features, dtype=np.float32)])}


def concatenate(parts):
    rows = {key: np.concatenate([part[0][key] for part in parts]) for key in parts[0][0]}
    lengths = [len(part[1]) for part in parts]
    offsets = np.r_[0, np.cumsum(lengths[:-1])]
    neighbors = np.concatenate([part[1] + offset for part, offset in zip(parts, offsets)])
    return rows, neighbors, np.concatenate([part[2] for part in parts])


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--vlad', action='store_true')
    parser.add_argument('--test-weighted', action='store_true')
    args = parser.parse_args()
    train, test, frame, _ = load()
    (ROOT / 'query_rank_cache').mkdir(exist_ok=True)
    previous = pd.read_csv(ROOT / 'submission_best.csv').set_index('id').predictions
    selection = json.loads((ROOT / 'best_model_selection.json').read_text())
    reports, predictions = {}, {}
    for species in ('hyena', 'leopard'):
        evidence = PairEvidence(frame, species)
        if args.vlad:
            vlad = np.load(ROOT / f'sift_vlad_{species}.npy')

        def records(seed):
            data, neighbors, links = get_records(species, seed, evidence, train, frame)
            if args.vlad:
                gallery, queries = split_indices(train, frame, species, seed)
                data = add_local_descriptor_features(data, gallery, queries, evidence, vlad)
            return data, neighbors, links

        development, neighbors, link_p = concatenate([
            records(seed) for seed, _ in SEEDS
        ])
        audits = {seed: records(seed) for seed in (6300, 8881)}
        test_data, test_neighbors, test_links = records('test')
        del evidence
        weight = estimate_query_weights(development, test_data)
        sample_weight = (np.repeat(weight(development), np.diff(blocks(development)))
                         if args.test_weighted else None)
        oof = fit_predict(development, development, grouped_oof=True, sample_weight=sample_weight)
        audit_scores = {seed: fit_predict(development, data, grouped_oof=True, sample_weight=sample_weight)
                        for seed, (data, _, _) in audits.items()}
        # The hard split was already used to choose V4 and is a development check.
        # Seed 8881 uses additional folds with matching evaluation identities removed.
        configs = []
        for mix in (0, .2, .4, .6):
            dense, names = probability_consensus(development, oof, neighbors, link_p, mix)
            ap, _ = evaluate(development, dense, names)
            record = dict(mix=mix, grouped_map=float(ap.mean()), grouped_queries=len(ap),
                          test_weighted_grouped_map=float(np.average(ap, weights=weight(development))))
            for seed, (data, local_neighbors, local_links) in audits.items():
                dp, labels = probability_consensus(data, audit_scores[seed], local_neighbors, local_links, mix)
                audit_ap, _ = evaluate(data, dp, labels)
                record[f'audit_{seed}'] = float(audit_ap.mean())
                record[f'audit_{seed}_queries'] = len(audit_ap)
                record[f'test_weighted_audit_{seed}'] = float(np.average(audit_ap, weights=weight(data)))
            configs.append(record)
        best = max(configs, key=lambda row: (row['audit_6300'] + row['audit_8881']) / 2)
        baseline = selection[species]['selected']
        use_verified = (best['grouped_map'] >= baseline['grouped_map'] - .001
                        and best['audit_6300'] >= baseline['isolated_map'] - .001)
        reports[species] = dict(selected=best, compared=configs, previous=baseline, use_verified=use_verified)
        print(species, reports[species], flush=True)
        if use_verified:
            p = fit_predict(development, test_data, sample_weight=sample_weight)
            dense, names = probability_consensus(test_data, p, test_neighbors, test_links, best['mix'])
            _, ranked = evaluate(test_data, dense, names)
            queries = test_data['query'][blocks(test_data)[:-1]]
            for qi, labels in zip(queries, ranked):
                predictions[frame.iloc[qi].id] = ' '.join(labels)
    output = test[['id']].copy()
    output['predictions'] = [predictions.get(image_id, previous[image_id]) for image_id in output.id]
    identity_species = train.set_index('identity').species.to_dict()
    assert output.id.equals(test.id) and output.id.is_unique
    for labels, species in zip(output.predictions.str.split(), test.species):
        assert len(labels) == len(set(labels)) == 5
        assert all(label == 'new_individual' or identity_species.get(label) == species for label in labels)
    suffix = ('_vlad' if args.vlad else '') + ('_weighted' if args.test_weighted else '')
    output.to_csv(ROOT / f'submission_verified{suffix}.csv', index=False)
    (ROOT / f'verified_results{suffix}.json').write_text(json.dumps(reports, indent=2) + '\n')


if __name__ == '__main__':
    main()
