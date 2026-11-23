"""Estimate which gallery identities contribute unique reconstruction evidence."""
import argparse

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from sklearn.kernel_approximation import PolynomialCountSketch

from catalog_counterfactual import CACHE as ANCHORS, SECONDARY
from gallery_metric_modes import TEST_LIKE_SEED, gallery_space
from identity_likelihood import viewpoint_groups
from pose_rank_pipeline import read
from retrieval_refinement import SPLITS
from sift_query_links import catalog_split
from wildlife import ROOT, load, normalize


CACHE = ROOT / 'collaborative_gallery_cache'


def removal_scores(g, q, classes, gv, qv, ridge, by_pose=False):
    """Compare ridge reconstruction with and without each candidate identity."""
    count = np.bincount(classes)
    result = np.empty((len(q), len(count), 3), dtype=np.float32)
    orientation = qv if by_pose else np.full(len(q), 'all')
    by_identity = [np.flatnonzero(classes == col) for col in range(len(count))]
    for side in np.unique(orientation):
        use = orientation == side
        same_side = (gv == side) & (side != 'missing')
        scale = count[classes] ** -.28
        if by_pose:
            # Fit the nuisance covariance for this pose while pooling other
            # viewpoints so candidates with no matching view still contribute.
            scale *= np.where(same_side, 1.4, .74)
        weighted = (g * scale[:, None]).astype(np.float32)
        cov = weighted.T @ weighted
        cov.flat[::len(cov) + 1] += ridge * np.trace(cov) / len(cov)
        triangle = cholesky(cov, lower=True, check_finite=False)
        gal = solve_triangular(triangle, weighted.T, lower=True, check_finite=False).T
        qry = solve_triangular(triangle, q[use].T, lower=True, check_finite=False).T
        score = qry @ gal.T
        for col, images in enumerate(by_identity):
            a = gal[images]
            influence = np.eye(len(images), dtype=a.dtype) - a @ a.T
            block = cholesky(influence, lower=True, check_finite=False)
            # The Woodbury identity computes every leave-class-out comparison
            # from one covariance fit. The corrected residual is squared, so
            # retain a signed channel to distinguish alignment from opposition.
            response = score[:, images].T
            adjusted = solve_triangular(block, response, lower=True, check_finite=False)
            norm = (a * a).sum(axis=1)
            strongest = np.max(response / np.sqrt(np.maximum(norm[:, None], 1e-8)), axis=0)
            energy = np.square(adjusted).sum(axis=0)
            expected = max(float(norm.sum()), 1e-8)
            result[use, col, :] = np.column_stack([
                strongest, energy / expected**.55, np.maximum(strongest, 0) * np.sqrt(energy / expected**.45),
            ])
    return result


def retrieve(train, frame, features, species, seed):
    gallery, query = catalog_split(train, frame, species, seed)
    path = CACHE / f'{species}_{seed}.npz'
    if path.exists():
        saved = read(path)
        assert np.array_equal(saved['query'], query)
        return saved
    truth = frame.identity.to_numpy()
    names, labels = np.unique(truth[gallery], return_inverse=True)
    views = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    g, q = gallery_space(features, gallery, query, labels)
    gv, qv = views[gallery], views[query]
    polynomial = PolynomialCountSketch(degree=2, gamma=.70, coef0=.30, n_components=576, random_state=20891)
    kg, kq = polynomial.fit_transform(g), polynomial.transform(q)
    center = kg.mean(axis=0)
    kg, kq = normalize(kg - center).astype(np.float32), normalize(kq - center).astype(np.float32)
    scores = [removal_scores(g, q, labels, gv, qv, ridge=.72),
              removal_scores(g, q, labels, gv, qv, ridge=.36, by_pose=True),
              removal_scores(kg, kq, labels, gv, qv, ridge=.78)]
    observed = np.stack([(qv[:, None] == gv[labels == i]).any(axis=1) for i in range(len(names))], axis=1)
    result = {'names': names.astype(str), 'query': query, 'X': np.concatenate(scores, axis=2), 'observed': observed}
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(path, **result)
    return result


def audit(species, seed, data):
    before = read(ANCHORS / f'{species}_{seed}_anchor.npz')
    assert np.array_equal(before['query'], data['query']) and np.array_equal(before['names'], data['names'])
    known = ~before['novel']
    truth = before['groups'][known]
    baseline = before['before'][known]
    count = len(truth)
    cols = np.searchsorted(data['names'], truth)
    cross = ~data['observed'][known][np.arange(count), cols]
    missed = ~(baseline == truth[:, None]).any(axis=1)
    score = data['X'][known]
    ordering = data['names'][np.argsort(-score, axis=1, kind='stable')[:, :10, :]]
    rr = (ordering[:, :5] == truth[:, None, None]) / np.arange(1, 6)[None, :, None]
    rescued = (ordering[:, :5] == truth[:, None, None]).any(axis=1) & missed[:, None]
    print(species, seed, 'MAP known', np.round(rr.sum(axis=1).mean(axis=0), 4).tolist(),
          'MAP cross-view', np.round(rr[cross].sum(axis=1).mean(axis=0), 4).tolist(),
          'top-five rescues', rescued.sum(axis=0).tolist(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', default='leopard', choices=SPLITS)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    t, _, f, x = load()
    seeds = (TEST_LIKE_SEED, SPLITS[args.species][-1]) if args.pilot else (
        *SPLITS[args.species], TEST_LIKE_SEED, *((SECONDARY[args.species],) if args.species == 'leopard' else ()))
    for split in seeds:
        audit(args.species, split, retrieve(t, f, x, args.species, split))
