"""Learn a pairwise linear metric and appearance prototypes from the gallery."""
import argparse

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.linalg import eigh
from scipy.special import logsumexp
from sklearn.utils.extmath import randomized_svd

from appearance_stress import stress_split
from identity_likelihood import viewpoint_groups
from verify_query_rank import split_indices
from wildlife import ROOT, load, normalize


TEST_LIKE_SEED = 73991


def gallery_space(features, gallery, queries, classes):
    a, b = normalize(features[gallery]), normalize(features[queries])
    center = a.mean(axis=0)
    a, b = a - center, b - center
    _, singular, axes = randomized_svd(a, n_components=448, n_iter=4, random_state=9564)
    projection = axes.T / np.maximum(singular, np.median(singular) * .5)**.17
    a, b = a @ projection, b @ projection
    residual = a.copy()
    for label in np.unique(classes):
        mask = classes == label
        residual[mask] -= residual[mask].mean(axis=0)
    eigenvalues, rotation = eigh(residual.T @ residual / len(a), check_finite=False)
    within = rotation / np.sqrt(np.maximum(eigenvalues, 0) + .9 * eigenvalues.mean())
    return normalize(a @ within), normalize(b @ within)


def sampled_differences(a, classes, views):
    rng = np.random.default_rng(1401)
    score = a @ a.T
    left, right = [], []
    for identity in np.unique(classes):
        selected = np.flatnonzero(classes == identity)
        if len(selected) < 2:
            continue
        for image in selected:
            other = selected[selected != image]
            cross_view = other[views[other] != views[image]]
            nearby = other[np.argsort(-score[image, other])[:2]]
            candidates = np.unique(np.r_[nearby, rng.choice(other, min(3, len(other)), replace=False),
                                          rng.choice(cross_view, min(2, len(cross_view)), replace=False)])
            left.extend([image] * len(candidates))
            right.extend(candidates.tolist())
    aa, ab = np.array(left), np.array(right)
    delta = a[aa] - a[ab]
    cross = views[aa] != views[ab]
    other_labels = classes[:, None] != classes[None, :]
    score[~other_labels] = -1.
    nearest = np.argpartition(-score, 59, axis=1)[:, :60]
    examples = []
    for i, local in enumerate(nearest):
        # Provincial negatives near a known identity supplement random pairs.
        near = rng.choice(local, 3, replace=False)
        far = rng.choice(np.flatnonzero(other_labels[i]), 3, replace=False)
        examples.append(np.r_[near, far])
    other = np.concatenate(examples)
    anchors = np.repeat(np.arange(len(a)), 6)
    return delta, cross, a[anchors] - a[other]


def regularized_covariance(values):
    return values.T @ values / len(values)


def inverse(covariance, reg):
    eig, rotation = eigh(covariance, check_finite=False)
    inv = 1. / (np.maximum(0, eig) + reg)
    return (rotation * inv) @ rotation.T


def pair_projection(a, classes, views, crossing=False):
    positive, cross, negative = sampled_differences(a, classes, views)
    covariance = regularized_covariance(positive)
    if crossing and cross.sum() > 100:
        covariance = .55 * covariance + .45 * regularized_covariance(positive[cross])
    impostor = regularized_covariance(negative)
    reg = np.trace(impostor) * .85 / len(impostor)
    matrix = inverse(covariance, reg) - inverse(impostor, reg)
    eigenvalues, axes = eigh(matrix, check_finite=False)
    strengths = np.maximum(eigenvalues, 0)
    # Mild shrinkage preserves dimensions with little observed pair evidence.
    return axes * np.sqrt(strengths + .75 * strengths.mean())


def prototype_scores(a, b, classes, count):
    channels = []
    for identity in range(count):
        gallery = a[classes == identity]
        n_modes = min(5, max(1, round(np.sqrt(len(gallery) / 2))))
        cluster = cut_tree(linkage(gallery, method='ward'), n_clusters=[n_modes]).ravel() if n_modes > 1 else np.zeros(len(gallery), dtype=int)
        centers = []
        weights = []
        for c in np.unique(cluster):
            selected = gallery[cluster == c]
            centers.append(selected.mean(axis=0))
            weights.append(np.sqrt(len(selected)))
        sim = b @ normalize(np.stack(centers)).T
        weight = np.asarray(weights)
        # A soft maximum reduces the effect of large-gallery impostor counts.
        evidence = logsumexp(12 * sim + np.log(weight / weight.sum()), axis=1) / 12
        channels.append(np.column_stack([sim.max(axis=1), evidence]))
    return np.stack(channels, axis=1)


def score_channels(features, gallery, queries, labels, views):
    names, classes = np.unique(labels[gallery], return_inverse=True)
    a, b = gallery_space(features, gallery, queries, classes)
    gv, qv = viewpoint_groups(views[gallery]), viewpoint_groups(views[queries])
    primary = b @ a.T
    normal = pair_projection(a, classes, gv)
    angle = pair_projection(a, classes, gv, crossing=True)
    ag, aq = normalize(a @ normal), normalize(b @ normal)
    nonlinear = aq @ ag.T
    cross = normalize(b @ angle) @ normalize(a @ angle).T
    pair = np.where(qv[:, None] == gv, nonlinear, .5 * (nonlinear + cross))
    expanded = prototype_scores(a, b, classes, len(names))
    clusters = prototype_scores(ag, aq, classes, len(names))
    summary = []
    for k in range(len(names)):
        mask = classes == k
        maximum = primary[:, mask].max(axis=1)
        adjusted = pair[:, mask].max(axis=1)
        prototype = expanded[:, k, 0]
        combined = .50 * maximum + .30 * adjusted + .20 * prototype
        summary.append(np.column_stack([maximum, adjusted, prototype, expanded[:, k, 1], clusters[:, k, 0],
                                        clusters[:, k, 1], combined]))
    return names.astype(str), np.stack(summary, axis=1).astype(np.float32)


def split_for(train, frame, species, seed):
    if seed == TEST_LIKE_SEED:
        with np.load(ROOT / f'test_like_{species}_{seed}.npz') as saved:
            return saved['gallery'], saved['query']
    if seed in (51901, 44291, 69761, 7811, 7192):
        raw = np.load(ROOT / 'cosine.npy', mmap_mode='r')
        return stress_split(train, species, raw, seed=seed)
    return split_indices(train, frame, species, seed)


def features_for(train, frame, x, species, seed):
    root = ROOT / 'metric_modes_cache'
    root.mkdir(exist_ok=True)
    gallery, queries = split_for(train, frame, species, seed)
    path = root / f'{species}_{seed}.npz'
    if path.exists():
        with np.load(path) as d:
            assert np.array_equal(d['queries'], queries)
            return gallery, queries, d['names'], d['scores']
    identities = frame.identity.to_numpy()
    views = frame.viewpoint.fillna('missing').to_numpy()
    names, scores = score_channels(x, gallery, queries, identities, views)
    np.savez_compressed(path, names=names, scores=scores, queries=queries)
    return gallery, queries, names, scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', required=True, choices=('hyena', 'leopard'))
    args = parser.parse_args()
    train, _, frame, x = load()
    truth = frame.identity.to_numpy()
    views = frame.viewpoint.fillna('missing').to_numpy()
    for seed in (6300, 51901, 44291):
        gallery, queries, names, scores = features_for(train, frame, x, args.species, seed)
        known = np.isin(truth[queries], names)
        same = (truth[queries, None] == truth[gallery]) & (views[queries, None] == views[gallery])
        cross = known & ~same.any(axis=1)
        for i, caption in [(0, 'linear'), (1, 'paired metric'), (2, 'appearance modes'), (4, 'learned metric modes'), (6, 'combined')]:
            order = names[np.argsort(-scores[:, :, i], axis=1)[:, :5]]
            ap = ((order == truth[queries, None]) / np.arange(1, 6)).sum(axis=1)
            print(args.species, seed, caption, f'known={ap[known].mean():.5f}', f'other view={ap[cross].mean():.5f}', flush=True)


if __name__ == '__main__':
    main()
