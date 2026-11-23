"""Verify whole-gallery discoveries by expanding locally aligned SIFT matches."""
import argparse
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.spatial import cKDTree

from background_sift import CACHE as PATCHES, photos
from catalog_counterfactual import CACHE as ANCHOR, SECONDARY
from gallery_match_probability import CACHE as FULL
from gallery_metric_modes import TEST_LIKE_SEED
from multi_retrieval import CACHE as RETRIEVAL
from pose_rank_pipeline import read
from retrieval_refinement import SPLITS
from sift_query_links import catalog_split
from verify_query_rank import PairEvidence, blocks
from wildlife import ROOT, load


CACHE = ROOT / 'targeted_gallery_geometry_cache'


def correspondences(a, b, xy, yy):
    if len(a) < 9 or len(b) < 9:
        return np.zeros(6, dtype=np.float32)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = matcher.knnMatch(a, b, k=2)
    reverse = matcher.match(b, a)
    related = np.full(len(b), -1, dtype=int)
    for m in reverse:
        related[m.queryIdx] = m.trainIdx
    initial = [m for m, second in forward if m.distance < .86 * second.distance
               and related[m.trainIdx] == m.queryIdx]
    if len(initial) < 8:
        return np.zeros(6, dtype=np.float32)
    aa = np.array([m.queryIdx for m in initial])
    bb = np.array([m.trainIdx for m in initial])
    p, q = xy[aa], yy[bb]
    method, affine = cv2.estimateAffine2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=4.2,
                                          maxIters=450, confidence=.995)
    perspective, homography = cv2.findHomography(p, q, cv2.RANSAC, 4.0, maxIters=450, confidence=.995)
    tree = cKDTree(yy)
    result = np.zeros(6, dtype=np.float32)
    for i, (transform, mask) in enumerate(((method, affine), (perspective, homography))):
        if transform is None or mask is None or mask.sum() < 8:
            continue
        mapped = (xy @ transform[:, :2].T + transform[:, 2] if i == 0
                  else cv2.perspectiveTransform(xy[None], transform)[0])
        if not np.isfinite(mapped).all():
            continue
        close, candidates = tree.query(mapped, k=min(4, len(yy)), distance_upper_bound=6.2)
        rows, cols = np.where(np.isfinite(close))
        if len(rows) < 8:
            continue
        nearby = candidates[rows, cols]
        desc = np.linalg.norm(a[rows] - b[nearby], axis=1)
        perm = np.argsort(desc + .016 * close[rows, cols], kind='stable')
        chosen = set()
        matched = set()
        selected = []
        for j in perm:
            s, t = rows[j], nearby[j]
            if desc[j] > .345 or s in chosen or t in matched:
                continue
            chosen.add(s)
            matched.add(t)
            selected.append((s, t))
        if len(selected) < 8:
            continue
        first, second = np.array(selected).T
        x = np.ptp(xy[first], axis=0) / np.maximum(np.ptp(xy, axis=0), 1.)
        y = np.ptp(yy[second], axis=0) / np.maximum(np.ptp(yy, axis=0), 1.)
        area = np.sqrt(min(np.prod(x), np.prod(y)))
        result[3 * i:3 * i + 3] = mask.sum(), len(selected), area
    return result


def candidates_for(species, seed, extractor, gallery, query, incumbent):
    full = read(FULL / f'{species}_{seed}.npz')
    recent = read(RETRIEVAL / f'{species}_{seed}.npz')
    starts = blocks(recent)
    assert np.array_equal(full['query'], query) and np.array_equal(recent['query'][starts[:-1]], query)
    ids = extractor.labels[gallery]
    similarity = .48 * extractor.raw[np.ix_(query, gallery)] + .52 * extractor.white[
        np.ix_(extractor.local[query], extractor.local[gallery])]
    candidates = np.argsort(-full['X'][:, :, 2], axis=1, kind='stable')[:, :12]
    selected = []
    for row, ordering in enumerate(full['names'][candidates]):
        if incumbent['p_known'][row].max() > .94 and incumbent['p_open'][row] < .12:
            continue
        known = recent['names'][starts[row]:starts[row + 1]]
        missing = ordering[~np.isin(ordering, known)][:4]
        previously = ordering[~np.isin(ordering, incumbent['before'][row])][:2]
        for name in np.unique(np.r_[missing, previously]):
            positions = np.flatnonzero(ids == name)
            photos_ = positions[np.argsort(-similarity[row, positions], kind='stable')[:2]]
            selected.extend((row, gallery[p]) for p in photos_)
    return np.asarray(selected, dtype=int).reshape(-1, 2)


def verify(train, frame, species, seed, extractor, incumbent=None):
    CACHE.mkdir(exist_ok=True)
    file = CACHE / f'{species}_{seed}.npz'
    gallery, query = catalog_split(train, frame, species, seed)
    if file.exists():
        found = read(file)
        assert np.array_equal(found['query'], query)
        return found
    before = read(ANCHOR / f'{species}_{seed}_anchor.npz') if incumbent is None else incumbent
    pairs = candidates_for(species, seed, extractor, gallery, query, before)
    get = photos(frame, len(train))
    mark = read(PATCHES / f'{species}_{seed}_marks.npz')
    point = {i: mark['points'][l:r] for i, l, r in zip(mark['chosen'], mark['offsets'][:-1], mark['offsets'][1:])}
    cv2.setNumThreads(1)

    def match(pair):
        a, b = query[pair[0]], pair[1]
        x, xy = get(a)
        y, yy = get(b)
        normal = correspondences(x, y, xy, yy)
        if not point[a].any() and not point[b].any():
            return normal, normal
        i, j = ~point[a], ~point[b]
        filtered = correspondences(x[i], y[j], xy[i], yy[j])
        return normal, filtered

    with ThreadPoolExecutor(max_workers=5) as pool:
        values = np.asarray(list(pool.map(match, pairs)), dtype=np.float32).reshape(-1, 2, 6)
    result = {'query': query, 'pairs': pairs, 'geometry': values}
    np.savez_compressed(file, **result)
    print(species, seed, len(pairs), 'targeted gallery pairs checked', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', required=True, choices=SPLITS)
    args = parser.parse_args()
    train, _, frame, _ = load()
    extractor = PairEvidence(frame, args.species)
    for seed in (TEST_LIKE_SEED, *SPLITS[args.species],
                 *((SECONDARY[args.species],) if args.species == 'leopard' else ())):
        verify(train, frame, args.species, seed, extractor)


if __name__ == '__main__':
    main()
