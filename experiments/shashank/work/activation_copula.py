"""Compare descriptor activation ranks with marginal calibrations fitted on the gallery."""
import argparse

import numpy as np
from scipy.special import ndtri
from sklearn.utils.extmath import randomized_svd

from collaborative_gallery import audit
from gallery_metric_modes import TEST_LIKE_SEED
from identity_likelihood import viewpoint_groups
from pose_rank_pipeline import read
from retrieval_refinement import SPLITS
from sift_query_links import catalog_split
from wildlife import ROOT, load, normalize


CACHE = ROOT / 'activation_copula_cache'


def empirical_ranks(gallery, query):
    reference = np.sort(gallery, axis=0)
    train = np.empty_like(gallery)
    test = np.empty_like(query)
    for j in range(reference.shape[1]):
        ranked = reference[:, j]
        for vector, result in ((gallery, train), (query, test)):
            low = np.searchsorted(ranked, vector[:, j], side='left')
            high = np.searchsorted(ranked, vector[:, j], side='right')
            result[:, j] = (.5 + (low + high) / 2) / (len(gallery) + 1)
    return train, test


def residual_metric(gallery, query, labels, gv, qv):
    count = np.bincount(labels)
    total = np.zeros((len(count), gallery.shape[1]), dtype=np.float32)
    np.add.at(total, labels, gallery)
    center = (total / count[:, None]).astype(np.float32)
    residual = gallery - center[labels]
    for pose in ('left', 'right', 'front', 'back'):
        take = gv == pose
        if take.sum() < 20:
            continue
        offset = residual[take].sum(axis=0) / (take.sum() + 35.)
        gallery[take] -= offset
        query[qv == pose] -= offset
    _, s, basis = randomized_svd(residual, n_components=288, n_iter=4, random_state=7409)
    attenuation = 1. - (s / np.maximum(s + np.median(s) * 1.4, 1e-6))**.8
    axes = basis.T * (1. - attenuation)
    gallery -= (gallery @ axes) @ basis
    query -= (query @ axes) @ basis
    return normalize(gallery), normalize(query)


def retrieve(train, frame, x, species, seed):
    gallery, query = catalog_split(train, frame, species, seed)
    path = CACHE / f'{species}_{seed}.npz'
    if path.exists():
        out = read(path)
        assert np.array_equal(out['query'], query)
        return out
    names, labels = np.unique(frame.iloc[gallery].identity.to_numpy(), return_inverse=True)
    g, q = empirical_ranks(x[gallery], x[query])
    u, v = [ndtri(p).astype(np.float32) for p in (g, q)]
    vg = viewpoint_groups(frame.iloc[gallery].viewpoint.fillna('missing').to_numpy())
    vq = viewpoint_groups(frame.iloc[query].viewpoint.fillna('missing').to_numpy())

    def energy(g, q):
        return normalize(q) @ normalize(g).T

    full = energy(u, v)
    a, b = residual_metric(u.copy(), v.copy(), labels, vg, vq)
    filtered = b @ a.T
    rare_high = energy(np.maximum(u - 1.06, 0), np.maximum(v - 1.06, 0))
    rare_low = energy(np.maximum(-u - 1.06, 0), np.maximum(-v - 1.06, 0))
    robust = energy(np.tanh(u), np.tanh(v))
    combined = .33 * full + .39 * filtered + .13 * rare_high + .07 * rare_low + .08 * robust
    values = (full, filtered, rare_high, rare_low, robust, combined)
    ranks = np.argsort(labels, kind='stable')
    starts = np.r_[0, np.cumsum(np.bincount(labels))[:-1]]
    features = np.stack([np.maximum.reduceat(s[:, ranks], starts, axis=1) for s in values], axis=2)
    same = np.stack([(vq[:, None] == vg[labels == j]).any(axis=1) for j in range(len(names))], axis=1)
    out = {'names': names.astype(str), 'query': query, 'X': features, 'observed': same}
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(path, **out)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', default='leopard', choices=SPLITS)
    args = parser.parse_args()
    train, _, frame, features = load()
    for seed in (TEST_LIKE_SEED, SPLITS[args.species][-1]):
        audit(args.species, seed, retrieve(train, frame, features, args.species, seed))
