"""Measure whether a second geometric match improves SIFT verification."""
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from local_match_audit import points_for
from pose_rank_pipeline import read
from sift_inverted import read_descriptors
from sift_vlad import root_sift
from wildlife import ROOT, load


def geometry(a, b, pa, pb):
    if min(len(a), len(b)) < 8:
        return 0., 0., 0.
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    found = matcher.knnMatch(a, b, k=2)
    valid = sorted((p for p, q in found if p.distance < .80 * q.distance), key=lambda item: item.distance)
    unique = {}
    for item in valid:
        unique.setdefault(item.trainIdx, item.queryIdx)
    if len(unique) < 10:
        return 0., 0., 0.
    source, target = pa[list(unique.values())], pb[list(unique)]
    _, primary = cv2.findHomography(source, target, cv2.RANSAC, 4, maxIters=600, confidence=.995)
    if primary is None:
        return 0., 0., 0.
    hit = primary.ravel().astype(bool)
    if hit.sum() < 8:
        return 0., 0., 0.
    def normalized(points, cloud):
        minimum = np.min(cloud, axis=0)
        return (points - minimum) / np.maximum(np.ptp(cloud, axis=0), 1)
    a_norm = normalized(source[hit], pa)
    b_norm = normalized(target[hit], pb)
    motion = np.median(np.linalg.norm(a_norm - b_norm, axis=1))
    remaining = ~hit
    extra = 0.
    if remaining.sum() >= 9:
        a_remaining, b_remaining = source[remaining], target[remaining]
        _, secondary = cv2.estimateAffinePartial2D(a_remaining, b_remaining, method=cv2.RANSAC,
                    ransacReprojThreshold=3.5, maxIters=500, confidence=.995)
        if secondary is not None and secondary.sum() >= 8:
            selected = secondary.ravel().astype(bool)
            a_second = normalized(a_remaining[selected], pa)
            b_second = normalized(b_remaining[selected], pb)
            separation = np.median(np.linalg.norm(a_second - b_second, axis=1))
            area = np.sqrt(np.prod(np.ptp(a_second, axis=0)))
            if separation > max(.035, motion * 1.6) and area > .06:
                extra = float(selected.sum())
    return float(hit.sum()), float(motion), extra


def prepare(train, frame, seed):
    path = ROOT / f'secondary_geometry_leopard_{seed}.npz'
    if path.exists():
        return read(path)
    data = read(ROOT / f'distinct_sift_leopard_{seed}.npz')
    old = data['features']
    rows, cols = np.where(old[:, :, 0] >= 8)
    q = data['queries'][rows]
    g = data['candidates'][rows, cols]
    photos = {}
    for index in np.unique(np.r_[q, g]):
        image = frame.iloc[index].id
        is_train = index < len(train)
        photos[index] = root_sift(read_descriptors(image, is_train)), points_for(image, is_train)
    def calc(pair):
        first, second = pair
        a, pa = photos[first]
        b, pb = photos[second]
        return geometry(a, b, pa, pb)
    print(seed, 'checking secondary models for', len(q), 'verified pairs', flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        verified = np.array(list(pool.map(calc, zip(q, g))))
    features = np.zeros((*old.shape[:2], 3), dtype=np.float32)
    features[rows, cols] = verified
    result = {**data, 'secondary': features}
    np.savez_compressed(path, **result)
    return result


def precision(scores, labels, data, threshold):
    best = scores.argmax(axis=1)
    r = np.arange(len(best))
    confidence = scores[r, best]
    valid = confidence >= threshold
    correct = labels[data['queries']] == labels[data['candidates'][r, best]]
    return {'verified': int(valid.sum()), 'correct': int((valid & correct).sum()),
            'precision': float(correct[valid].mean())}


def main():
    cv2.setNumThreads(1)
    train, _, frame, _ = load()
    labels = frame.identity.to_numpy()
    results = {}
    reference_thresholds = {}
    for seed in (6300, 51901):
        data = prepare(train, frame, seed)
        old = data['features'][:, :, 3]
        primary, motion, extra = np.moveaxis(data['secondary'], -1, 0)
        stationary = (primary > 0) & (motion < .045)
        for key, scores in [('original', old), ('moving_support', old + .7 * extra),
                            ('discount_static', old * (1 - .20 * stationary) + .7 * extra)]:
            if seed == 6300:
                reference_thresholds[key] = np.quantile(scores.max(axis=1), .80)
            result = precision(scores, labels, data, reference_thresholds[key])
            results.setdefault(seed, {})[key] = result
            print(seed, key, result, 'secondary supports', int((extra > 0).sum()), flush=True)
    (ROOT / 'secondary_geometry_probe.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
