"""Check whether independent local retrieval gives reliable geometric matches."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from sift_inverted import read_descriptors
from sift_vlad import root_sift
from verify_query_rank import PairEvidence
from wildlife import DATA, ROOT, load


def points_for(image, is_train):
    partition = 'train' if is_train else 'test'
    path = DATA / f'sift_features_{partition}.npz' / f'{image}_xy.npy'
    return np.load(path).astype(np.float32)


def match(a, b, pa, pb):
    if min(len(a), len(b)) < 4:
        return 0, 0
    # One descriptor can explain at most one keypoint on the other sighting.
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(a, b, k=2)
    good = sorted((m for m, second in pairs if m.distance < .77 * second.distance), key=lambda m: m.distance)
    unique = {}
    for m in good:
        unique.setdefault(m.trainIdx, m.queryIdx)
    if len(unique) < 5:
        return 0, 0
    src = pa[list(unique.values())]
    dst = pb[list(unique)]
    _, verified = cv2.findHomography(src, dst, cv2.RANSAC, 4, maxIters=500, confidence=.995)
    if verified is None:
        return 0, 0
    inlier = verified.ravel() > 0
    if inlier.sum() < 4:
        return 0, 0
    def spread(points, catalog):
        extent = np.maximum(np.ptp(catalog, axis=0), 1)
        return np.sqrt(np.prod(np.ptp(points, axis=0) / extent))
    return int(inlier.sum()), min(spread(src[inlier], pa), spread(dst[inlier], pb))


def main():
    cv2.setNumThreads(1)
    train, _, frame, _ = load()
    path = ROOT / 'sift_inverted_audit_leopard.npz'
    with np.load(path) as saved:
        audit = dict(saved)
    queries = audit['queries']
    candidates = audit['candidates'][:, :8]
    pair_data = PairEvidence(frame, 'leopard')
    ids = np.unique(np.r_[queries, candidates.ravel()])
    data = {}
    for idx in ids:
        image = frame.iloc[idx].id
        training = idx < len(train)
        data[idx] = (root_sift(read_descriptors(image, training)), points_for(image, training))
    pairs = [(a, b) for a, row in zip(queries, candidates) for b in row]
    def verify(pair):
        a, b = pair
        da, pa = data[a]
        db, pb = data[b]
        return match(da, db, pa, pb)

    print('Verifying', len(pairs), 'independent shortlist pairs', flush=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        features = np.array(list(pool.map(verify, pairs))).reshape(*candidates.shape, 2)
    correct = audit['local_correct'][:, :candidates.shape[1]]
    matching = np.asarray(pair_data.evidence_index[np.repeat(queries, candidates.shape[1]), candidates.ravel()])
    matching = matching.reshape(candidates.shape) > 0
    for threshold in (7, 10, 14, 20):
        verified = (features[:, :, 0] >= threshold) & (features[:, :, 1] >= .12)
        selected = verified & ~matching
        hits = (verified & correct).any(axis=1)
        baseline_miss = ~audit['existing_hit']
        print(f'Inliers {threshold}: {verified.sum()} verified, {(verified & correct).sum()} correct, '
              f'{selected.sum()} outside old pair cache ({(selected & correct).sum()} correct), '
              f'{(hits & baseline_miss).sum()} rescued shortlist misses', flush=True)
    np.savez_compressed(ROOT / 'local_match_audit_leopard.npz', candidates=candidates, queries=queries,
                        correct=correct, verification=features, previously_matched=matching)


if __name__ == '__main__':
    main()
