"""Estimate context from supplied SIFT features near the edge of the keypoint cloud."""
import argparse

import numpy as np
from scipy.special import softmax
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA

from collaborative_gallery import audit
from gallery_metric_modes import TEST_LIKE_SEED
from identity_likelihood import viewpoint_groups
from local_match_audit import points_for
from pose_rank_pipeline import read
from retrieval_refinement import SPLITS
from sift_inverted import read_descriptors
from sift_query_links import catalog_split
from sift_vlad import root_sift
from wildlife import ROOT, load, normalize


CACHE = ROOT / 'scene_context_cache'


def peripheral(points):
    if not len(points):
        return np.empty(0, dtype=np.float32)
    lo, hi = np.quantile(points, [.05, .95], axis=0)
    position = (points - lo) / np.maximum(hi - lo, 1.)
    distance = np.max(np.abs(position - .5), axis=1)
    # Edge texture is a weak context cue, so pool it without pretending that
    # a specific point is in the background.
    return (.10 + .90 * np.clip((distance - .17) / .37, 0., 1.)**2).astype(np.float32)


def fit_dictionary(photos, count):
    rng = np.random.default_rng(966153)
    take = []
    for x, weight in photos[:count]:
        if len(x):
            j = rng.choice(len(x), min(15, len(x)), replace=False, p=weight / weight.sum())
            take.append(x[j])
    samples = np.concatenate(take)
    if len(samples) > 44000:
        samples = samples[rng.choice(len(samples), 44000, replace=False)]
    pca = PCA(n_components=25, random_state=8917, whiten=True).fit(samples)
    vectors = pca.transform(samples)
    dictionary = MiniBatchKMeans(n_clusters=72, n_init=2, batch_size=2048, random_state=95111)
    dictionary.fit(vectors)
    return pca, dictionary


def describe(photo, dictionary):
    x, weight = photo
    pca, words = dictionary
    k = words.n_clusters
    if not len(x):
        return np.zeros(k, dtype=np.float32), np.zeros(k * (1 + pca.n_components_), dtype=np.float32)
    values = pca.transform(x)
    assignment = words.predict(values)
    histogram = np.bincount(assignment, weights=weight, minlength=k)
    histogram /= np.maximum(histogram.sum(), 1e-7)
    residual = np.zeros(words.cluster_centers_.shape, dtype=np.float32)
    np.add.at(residual, assignment, (values - words.cluster_centers_[assignment]) * weight[:, None])
    pooled = normalize(residual).ravel()
    return np.sqrt(histogram).astype(np.float32), np.r_[np.sqrt(histogram), .20 * pooled].astype(np.float32)


def prevalence(g, q, labels, size, n_classes):
    model = MiniBatchKMeans(n_clusters=size, n_init=3, batch_size=768, random_state=88677).fit(g)
    gd = model.transform(g)**2
    qd = model.transform(q)**2
    scale = np.maximum(np.median(np.min(gd, axis=1)) * .42, 1e-5)
    group_g, group_q = softmax(-gd / scale, axis=1), softmax(-qd / scale, axis=1)
    count = np.bincount(labels, minlength=n_classes)
    summed = np.zeros((len(count), size), dtype=np.float32)
    np.add.at(summed, labels, group_g)
    population = group_g.mean(axis=0)
    density = (summed + 2.2 * population) / (count[:, None] + 2.2)
    return np.log(np.maximum(group_q @ (density / np.maximum(population, 1e-7)).T, 1e-5))


def retrieve(train, frame, features, species, seed):
    del features
    gallery, query = catalog_split(train, frame, species, seed)
    path = CACHE / f'{species}_{seed}.npz'
    if path.exists():
        saved = read(path)
        assert np.array_equal(saved['query'], query)
        return saved
    names, y = np.unique(frame.iloc[gallery].identity.to_numpy(), return_inverse=True)
    views = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    chosen = np.r_[gallery, query]
    photos = []
    for row, identifier in zip(chosen, frame.iloc[chosen].id):
        is_train = row < len(train)
        raw = root_sift(read_descriptors(identifier, is_train))
        xy = points_for(identifier, is_train)
        assert len(raw) == len(xy)
        photos.append((raw, peripheral(xy)))
    fit = fit_dictionary(photos, len(gallery))
    histogram, residual = (np.stack(x) for x in zip(*(describe(p, fit) for p in photos)))
    del photos
    residual = normalize(residual)
    g, q = len(gallery), len(query)
    has_sift = (histogram**2).sum(axis=1) > 0
    keep = has_sift[:g]
    # Some photos have no keypoints. Their context has no evidentiary value.
    order = np.argsort(y, kind='stable')
    splits = np.r_[0, np.cumsum(np.bincount(y))[:-1]]
    h = histogram[g:] @ histogram[:g][order].T
    v = residual[g:] @ residual[:g][order].T
    best_h = np.maximum.reduceat(h, splits, axis=1)
    best_v = np.maximum.reduceat(v, splits, axis=1)
    # An identity without SIFT observations falls back to the population
    # context distribution rather than learning from all-zero descriptors.
    coarse = prevalence(histogram[:g][keep], histogram[g:], y[keep], 28, len(names))
    fine = prevalence(histogram[:g][keep], histogram[g:], y[keep], 77, len(names))
    joint = .57 * best_h + .43 * best_v + .063 * (.45 * coarse + .55 * fine)
    x = np.stack([best_h, best_v, coarse, fine, joint], axis=2)
    x[~has_sift[g:]] = 0.
    observed = np.stack([(views[query, None] == views[gallery][y == i]).any(axis=1)
                         for i in range(len(names))], axis=1)
    assert len(query) == q and x.shape[:2] == observed.shape
    result = {'names': names.astype(str), 'query': query, 'X': x, 'observed': observed}
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(path, **result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', default='leopard', choices=SPLITS)
    args = parser.parse_args()
    train, _, frame, x = load()
    for seed in (TEST_LIKE_SEED, SPLITS[args.species][-1]):
        audit(args.species, seed, retrieve(train, frame, x, args.species, seed))
