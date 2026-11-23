"""Probe pose-conditioned metrics and identity support across PCA subspaces."""
import json

import numpy as np
from scipy.linalg import eigh

from gallery_metric_modes import gallery_space, split_for
from identity_likelihood import viewpoint_groups
from wildlife import ROOT, load, normalize


def max_by_class(similarity, classes, size):
    return np.stack([similarity[:, classes == label].max(axis=1) for label in range(size)], axis=1)


def gallery_channels(features, gallery, queries, identities, viewpoint):
    names, classes = np.unique(identities[gallery], return_inverse=True)
    g, q = gallery_space(features, gallery, queries, classes)
    sizes, width = len(names), g.shape[1]
    reference_views = viewpoint_groups(viewpoint[gallery])
    query_views = viewpoint_groups(viewpoint[queries])
    ordinary = q @ g.T
    original = max_by_class(ordinary, classes, sizes)

    residual = g.copy()
    for identity in range(sizes):
        same = classes == identity
        residual[same] -= residual[same].mean(axis=0)
    pooled = residual.T @ residual / len(residual)
    pose = ordinary.copy()
    ridge = .65 * np.trace(pooled) / width
    for view in np.unique(query_views):
        gallery_mask = reference_views == view
        query_mask = query_views == view
        count = gallery_mask.sum()
        if count < 75:
            continue
        weight = min(.55, count / (count + 400.))
        partial = residual[gallery_mask]
        scatter = (1 - weight) * pooled + weight * (partial.T @ partial / count)
        values, axis = eigh(scatter, check_finite=False)
        transform = axis / np.sqrt(np.maximum(values, 0.) + ridge)
        pose[query_mask] = normalize(q[query_mask] @ transform) @ normalize(g @ transform).T
    pose = max_by_class(pose, classes, sizes)

    # Each half is a disjoint set of gallery PCA coordinates. A stable
    # identity should be supported in both halves of several partitions.
    rng = np.random.default_rng(8631)
    parts = []
    same_sighting = np.zeros_like(ordinary)
    for _ in range(3):
        first, second = np.array_split(rng.permutation(width), 2)
        for subset in (first, second):
            similarity = normalize(q[:, subset]) @ normalize(g[:, subset]).T
            same_sighting += similarity / 6
            parts.append(max_by_class(similarity, classes, sizes))
    scores = np.stack(parts, axis=-1)
    mean = scores.mean(axis=-1)
    stability = mean - .20 * scores.std(axis=-1)
    aligned_sighting = max_by_class(same_sighting, classes, sizes)

    # Calibrate reference examples by their leave-one-out gallery margin.
    # Single-photo identities receive a neutral score.
    within = g @ g.T
    np.fill_diagonal(within, -2.)
    same_class = classes[:, None] == classes
    positive = np.where(same_class, within, -2.).max(axis=1)
    negative = np.where(~same_class, within, -2.).max(axis=1)
    trust = np.where(positive > -1, np.clip(positive - negative, -.2, .35), 0.)
    trusted = max_by_class(ordinary + .12 * trust, classes, sizes)
    combined = .35 * original + .25 * pose + .25 * stability + .15 * trusted
    return names.astype(str), np.stack([original, pose, mean, stability, aligned_sighting, trusted, combined], axis=2)


def obtain(train, frame, features, species, seed):
    cache = ROOT / 'gallery_stability_cache'
    cache.mkdir(exist_ok=True)
    gallery, query = split_for(train, frame, species, seed)
    path = cache / f'{species}_{seed}.npz'
    if path.exists():
        with np.load(path) as saved:
            assert np.array_equal(saved['queries'], query)
            return gallery, query, saved['names'], saved['scores']
    names, values = gallery_channels(features, gallery, query, frame.identity.to_numpy(),
                                    frame.viewpoint.fillna('missing').to_numpy())
    np.savez_compressed(path, names=names, scores=values, queries=query)
    return gallery, query, names, values


def main():
    train, _, frame, x = load()
    labels = frame.identity.to_numpy()
    views = frame.viewpoint.fillna('missing').to_numpy()
    report = {}
    types = ('pooled_metric', 'view_metric', 'mean_halves', 'stable_halves', 'same_photo_halves', 'gallery_trust', 'combined')
    for species in ('hyena', 'leopard'):
        report[species] = {}
        for seed in (6300, 51901, 44291):
            gallery, query, names, scores = obtain(train, frame, x, species, seed)
            known = np.isin(labels[query], names)
            shared = ((labels[query, None] == labels[gallery]) & (views[query, None] == views[gallery])).any(axis=1)
            different = known & ~shared
            result = {}
            for i, source in enumerate(types):
                order = names[np.argsort(-scores[:, :, i], axis=1)[:, :5]]
                ap = ((order == labels[query, None]) / np.arange(1, 6)).sum(axis=1)
                result[source] = {'known': float(ap[known].mean()), 'other_view': float(ap[different].mean())}
            report[species][seed] = result
            print(species, seed, {key: round(item['known'], 5) for key, item in result.items()}, flush=True)
    (ROOT / 'gallery_stability_probe.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
