"""Summarize spatial support for verified local descriptor matches."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from background_sift import matched_points, photos
from pose_rank_pipeline import read
from wildlife import ROOT


CACHE = ROOT / 'sift_spatial_context_cache'
WIDTH = 19


def limits(cloud):
    return cloud.min(axis=0), np.maximum(np.ptp(cloud, axis=0), 1.)


def point_layout(points):
    h = cv2.convexHull(points.astype(np.float32))
    hull_area = cv2.contourArea(h)
    grid = (points.clip(0, .999) * 4).astype(int)
    bounds = points.max(axis=0) - points.min(axis=0)
    position = np.abs(np.median(points, axis=0) - .5)
    center = ((points > .20) & (points < .80)).all(axis=1)
    return np.array([hull_area, grid[:, 0].max() - grid[:, 0].min(),
                     len(np.unique(grid[:, 0] * 4 + grid[:, 1])),
                     np.min(bounds), np.max(bounds), np.linalg.norm(position), center.mean()], dtype=np.float32)


def context(a, b, xy, yy):
    u, v, _ = matched_points(a, b, xy, yy)
    if not len(u):
        return np.zeros(WIDTH, dtype=np.float32)
    l0, l1 = limits(xy)
    r0, r1 = limits(yy)
    l, r = (xy[u] - l0) / l1, (yy[v] - r0) / r1
    e, f = point_layout(l), point_layout(r)
    design = np.column_stack([l, np.ones(len(l))])
    affine = np.linalg.lstsq(design, r, rcond=None)[0]
    predicted = design @ affine
    residual = np.linalg.norm(predicted - r, axis=1)
    singular = np.linalg.svd(affine[:2], compute_uv=False)
    unit_shape = np.linalg.norm(affine[:2] - np.eye(2))
    patch = np.abs(np.median(l, axis=0) - np.median(r, axis=0)).sum()
    descriptor = np.linalg.norm(a[u] - b[v], axis=1)
    return np.r_[np.minimum(e, f), np.maximum(e, f),
                 np.median(residual), np.quantile(residual, .85),
                 np.log1p(np.max(singular) / max(np.min(singular), 1e-4)), unit_shape,
                 .6 * patch + .4 * np.median(descriptor)].astype(np.float32)


def build(train, frame, features, species, seed):
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f'{species}_{seed}.npz'
    query = features['query']
    ql, qr = features['edge_a'], features['edge_b']
    gq, gg = features['query_row'], features['gallery_row']
    if path.exists():
        found = read(path)
        assert np.array_equal(found['query'], query)
        assert np.array_equal(found['gallery_row'], gg)
        assert np.array_equal(found['query_row'], gq)
        return found
    get = photos(frame, len(train))
    cv2.setNumThreads(1)

    def examine(pair):
        a, b = pair
        x, xy = get(a)
        y, yy = get(b)
        return context(x, y, xy, yy)

    left = np.r_[query[ql], query[gq]]
    right = np.r_[query[qr], gg]
    with ThreadPoolExecutor(max_workers=6) as pool:
        shape = np.asarray(list(pool.map(examine, zip(left, right))), dtype=np.float32).reshape(-1, WIDTH)
    result = {'query': query, 'query_row': gq, 'gallery_row': gg,
              'edges': shape[:len(ql)], 'direct': shape[len(ql):]}
    np.savez_compressed(path, **result)
    return result
