"""A gallery-trained, symmetric same-animal classifier for difficult pairs."""
import argparse

import numpy as np
from scipy.linalg import eigh
from scipy.special import logit
from sklearn.neural_network import MLPClassifier
from sklearn.utils.extmath import randomized_svd

from appearance_stress import stress_split
from identity_likelihood import viewpoint_groups
from verify_query_rank import split_indices
from wildlife import ROOT, load, normalize


def projected_features(features, gallery, queries, labels):
    g = features[gallery].copy()
    q = features[queries].copy()
    # Remove descriptor-wide offsets before estimating directions specific to
    # the gallery. Preserve the original cosine as a separate input.
    g = normalize(g - g.mean(axis=1, keepdims=True))
    q = normalize(q - q.mean(axis=1, keepdims=True))
    center = g.mean(axis=0)
    g -= center
    q -= center
    _, spectrum, vt = randomized_svd(g, n_components=320, random_state=79921, n_iter=4)
    pca = vt.T / np.maximum(spectrum, np.median(spectrum) * .5)**.30
    g, q = g @ pca, q @ pca
    ids, classes = np.unique(labels, return_inverse=True)
    centroids = np.stack([g[classes == i].mean(axis=0) for i in range(len(ids))])
    residual = g - centroids[classes]
    within = residual.T @ residual / len(g)
    variance, axes = eigh(within, check_finite=False)
    whitening = axes / np.sqrt(np.maximum(variance, 0) + .8 * variance.mean())
    g, q, centroids = g @ whitening, q @ whitening, centroids @ whitening
    centroids -= centroids.mean(axis=0)
    _, identity_basis = eigh(centroids.T @ centroids / len(ids), check_finite=False)
    p1, p2 = normalize(g), normalize(q)
    # The full projected space scores candidates. Retain 160 directions of
    # high between-animal variance for the elementwise pair features.
    basis = identity_basis[:, -160:]
    return p1, p2, normalize(g @ basis) * 8, normalize(q @ basis) * 8


def pair_features(a, b, full_a, full_b, raw, side_a, side_b):
    difference = np.abs(a - b)
    product = a * b
    cosine = np.einsum('ij,ij->i', full_a, full_b)
    part_cosine = np.einsum('ij,ij->i', a, b) / 64
    # A symmetric encoder cannot infer a match from arbitrary pair order.
    return np.column_stack([difference, product, 6 * cosine, 6 * part_cosine, 5 * raw,
                            side_a == side_b, (side_a == 'missing') | (side_b == 'missing')]).astype(np.float32)


def sample_pairs(similarity, classes, views):
    rng = np.random.default_rng(42701)
    pos_a, pos_b = [], []
    for identity in np.unique(classes):
        images = np.flatnonzero(classes == identity)
        if len(images) < 2:
            continue
        for anchor in images:
            eligible = images[images != anchor]
            ranked = eligible[np.argsort(-similarity[anchor, eligible])]
            other_view = ranked[views[ranked] != views[anchor]]
            cross = rng.choice(other_view, min(3, len(other_view)), replace=False)
            far = ranked[len(ranked) // 2:]
            endpoints = np.unique(np.r_[ranked[:2], cross, rng.choice(far, min(2, len(far)), replace=False)])
            pos_a.extend([anchor] * len(endpoints))
            pos_b.extend(endpoints.tolist())

    # Include nearest impostors and a wider range of different animals.
    masked = np.where(classes[:, None] != classes[None, :], similarity, -2.)
    closest = np.argpartition(-masked, 79, axis=1)[:, :80]
    similarity = np.take_along_axis(masked, closest, axis=1)
    closest = np.take_along_axis(closest, np.argsort(-similarity, axis=1), axis=1)
    harder = closest[:, :3]
    wider = np.take_along_axis(closest[:, 3:], rng.integers(0, 77, size=(len(classes), 4)), axis=1)
    negatives = np.concatenate([harder, wider], axis=1)
    return (np.r_[pos_a, np.repeat(np.arange(len(classes)), negatives.shape[1])],
            np.r_[pos_b, negatives.ravel()],
            np.r_[np.ones(len(pos_a), dtype=np.int8), np.zeros(negatives.size, dtype=np.int8)])


def pair_scores(features, gallery, queries, labels, viewpoints):
    gallery_labels = labels[gallery]
    sides = viewpoint_groups(viewpoints)
    vg, vq = sides[gallery], sides[queries]
    names, classes = np.unique(gallery_labels, return_inverse=True)
    g, q, gg, qq = projected_features(features, gallery, queries, gallery_labels)
    raw = np.load(ROOT / 'cosine.npy', mmap_mode='r')
    a, b, target = sample_pairs(g @ g.T, classes, vg)
    data = pair_features(gg[a], gg[b], g[a], g[b], raw[gallery[a], gallery[b]], vg[a], vg[b])
    classifier = MLPClassifier(hidden_layer_sizes=(128, 32), activation='relu', solver='adam',
                               batch_size=384, alpha=.04, learning_rate_init=.0015, max_iter=1,
                               shuffle=False, random_state=187)
    rng = np.random.default_rng(187)
    for _ in range(16):
        keep = rng.permutation(len(data))
        classifier.partial_fit(data[keep], target[keep], classes=np.array([0, 1]))
    del data

    linear = q @ g.T
    pair_prob = np.full(linear.shape, -12., dtype=np.float32)
    local = raw[np.ix_(queries, gallery)]
    # Evaluate the nonlinear network on a union of matching photo shortlists.
    # The two similarities preserve good alternatives when one misses a view.
    for start in range(0, len(queries), 64):
        end = min(start + 64, len(queries))
        near = np.argpartition(-linear[start:end], 159, axis=1)[:, :160]
        near_raw = np.argpartition(-local[start:end], 59, axis=1)[:, :60]
        selected = np.zeros((end - start, len(g)), dtype=bool)
        np.put_along_axis(selected, np.column_stack([near, near_raw]), True, axis=1)
        r, c = np.where(selected)
        r += start
        v = pair_features(qq[r], gg[c], q[r], g[c], local[r, c], vq[r], vg[c])
        pair_prob[r, c] = logit(np.clip(classifier.predict_proba(v)[:, 1], 1e-5, 1 - 1e-5))

    result = []
    for identity in range(len(names)):
        mask = classes == identity
        candidates = pair_prob[:, mask]
        best = np.sort(candidates, axis=1)[:, -2:]
        cross = vg[mask][None, :] != vq[:, None]
        best_other = np.where(cross, candidates, -12).max(axis=1)
        result.append(np.column_stack([linear[:, mask].max(axis=1), best[:, -1], best.mean(axis=1), best_other]))
    return names.astype(str), np.stack(result, axis=1).astype(np.float32)


def standardize(values):
    return (values - values.mean(axis=1, keepdims=True)) / np.maximum(values.std(axis=1, keepdims=True), 1e-8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', default='leopard', choices=('hyena', 'leopard'))
    args = parser.parse_args()
    train, _, frame, features = load()
    labels = frame.identity.to_numpy()
    viewpoints = frame.viewpoint.fillna('missing').to_numpy()
    raw = np.load(ROOT / 'cosine.npy', mmap_mode='r')
    cache = ROOT / 'pair_network_cache'
    cache.mkdir(exist_ok=True)
    for seed in (6300, 51901, 44291):
        if seed == 6300:
            gallery, queries = split_indices(train, frame, args.species, seed)
        else:
            gallery, queries = stress_split(train, args.species, raw, seed=seed)
        path = cache / f'{args.species}_{seed}.npz'
        if path.exists():
            with np.load(path) as saved:
                names, values = saved['names'], saved['values']
                assert np.array_equal(queries, saved['queries'])
        else:
            names, values = pair_scores(features, gallery, queries, labels, viewpoints)
            np.savez_compressed(path, names=names, values=values, queries=queries)
        truth = labels[queries]
        known = np.isin(truth, names)
        same = (truth[:, None] == labels[gallery]) & (viewpoints[queries, None] == viewpoints[gallery])
        cross = known & ~same.any(axis=1)
        for tag, v in [('linear', values[:, :, 0]), ('pair MLP', values[:, :, 1]),
                       ('blend', standardize(values[:, :, 0]) + .35 * standardize(values[:, :, 1]))]:
            ranked = names[np.argsort(-v, axis=1)[:, :5]]
            ap = ((ranked == truth[:, None]) / np.arange(1, 6)).sum(axis=1)
            print(args.species, seed, tag, f'known={ap[known].mean():.5f}',
                  f'cross-view={ap[cross].mean():.5f}', flush=True)


if __name__ == '__main__':
    main()
