"""Downweight geometric keypoints shared by competing gallery identities."""
import argparse
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.sparse import load_npz

from appearance_stress import stress_split
from local_match_audit import points_for
from sift_inverted import nearest, read_descriptors
from sift_vlad import root_sift
from verify_query_rank import split_indices
from wildlife import ROOT, load


SEEDS = (44291, 51901)


def verify(a, b, source, target):
    if min(len(a), len(b)) < 5:
        return np.empty(0, dtype=int), 0.
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(a, b, k=2)
    good = sorted((m for m, second in pairs if m.distance < .77 * second.distance), key=lambda m: m.distance)
    unique = {}
    for match in good:
        unique.setdefault(match.trainIdx, match.queryIdx)
    if len(unique) < 6:
        return np.empty(0, dtype=int), 0.
    query = np.array(list(unique.values()))
    a_pts = source[query]
    b_pts = target[list(unique)]
    _, mask = cv2.findHomography(a_pts, b_pts, cv2.RANSAC, 4, maxIters=500, confidence=.995)
    if mask is None or mask.sum() < 6:
        return np.empty(0, dtype=int), 0.
    keep = mask.ravel().astype(bool)
    def spread(points, cloud):
        extent = np.maximum(np.ptp(cloud, axis=0), 1.)
        return float(np.sqrt(np.prod(np.ptp(points, axis=0) / extent)))
    coverage = min(spread(a_pts[keep], source), spread(b_pts[keep], target))
    return query[keep], coverage


def competition(labels, inliers, coverage, gallery_similarity, n_points):
    # Count a keypoint once per competing identity, irrespective of that
    # identity's number of gallery photographs.
    by_identity = {name: np.zeros(n_points, dtype=bool) for name in np.unique(labels)}
    for label, inlier, spread in zip(labels, inliers, coverage):
        if len(inlier) >= 8 and spread >= .12:
            by_identity[label][inlier] = True
    frequency = np.sum(list(by_identity.values()), axis=0)
    count = np.array([len(p) for p in inliers])
    weighted = np.empty(len(labels), dtype=float)
    for i, (label, p) in enumerate(zip(labels, inliers)):
        competing = frequency[p] - by_identity[label][p]
        weighted[i] = np.sum(1 / (1 + 2 * competing))
    strength = weighted * np.sqrt(np.clip(np.array(coverage) / .25, 0, 1))
    confidence = np.zeros(len(labels))
    for i, label in enumerate(labels):
        different_shot = gallery_similarity[i] < .92
        support = (labels == label) & different_shot
        second = strength[support].max(initial=0)
        confidence[i] = strength[i] + .30 * min(second, strength[i])
    return np.column_stack([count, coverage, weighted, confidence])


def features_for_split(train, frame, gallery, queries, index, pool, raw):
    inverse = np.full(len(frame), -1)
    inverse[pool] = np.arange(len(pool))
    indices, _ = nearest(index, inverse[queries], inverse[gallery], 10)
    local = pool[indices]
    affinity = raw[np.ix_(queries, gallery)]
    rank = np.argsort(-affinity, axis=1)[:, :4]
    differences = [list(dict.fromkeys([*row, *gallery[global_top]])) for row, global_top in zip(local, rank)]
    ids = np.unique(np.r_[queries, np.concatenate(differences)])
    photos = {}
    for image_id in ids:
        image = frame.iloc[image_id].id
        is_train = image_id < len(train)
        photos[image_id] = (root_sift(read_descriptors(image, is_train)), points_for(image, is_train))
    labels = frame.identity.to_numpy()

    def compute(item):
        query, candidates = item
        a, src = photos[query]
        matches = [verify(a, photos[other][0], src, photos[other][1]) for other in candidates]
        inliers, coverage = zip(*matches)
        sim = raw[np.ix_(candidates, candidates)]
        values = competition(labels[candidates], inliers, coverage, sim, len(src))
        pad = 14 - len(candidates)
        return np.pad(np.asarray(candidates), (0, pad), constant_values=-1), np.pad(values, ((0, pad), (0, 0)))

    print(f'Verifying {sum(map(len, differences))} sighting pairs', flush=True)
    with ThreadPoolExecutor(max_workers=5) as pool_exec:
        rows = list(pool_exec.map(compute, zip(queries, differences)))
    candidates, values = zip(*rows)
    return dict(queries=queries, candidates=np.stack(candidates), features=np.stack(values))


def top_matches(data, frame, column):
    match = data['features'][:, :, column].argmax(axis=1)
    candidates = data['candidates'][np.arange(len(match)), match]
    score = data['features'][np.arange(len(match)), match, column]
    truth = frame.identity.to_numpy()
    return score, (truth[candidates] == truth[data['queries']]) & (candidates >= 0)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--test', action='store_true')
    mode.add_argument('--original-hard', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    train, _, frame, _ = load()
    index = load_npz(ROOT / 'sift_inverted_leopard.npz')
    items = np.flatnonzero(frame.species.to_numpy() == 'leopard')
    raw = np.load(ROOT / 'cosine.npy', mmap_mode='r')
    all_data = {}
    for seed in ('test',) if args.test else ((6300,) if args.original_hard else SEEDS):
        if seed == 'test':
            gallery, queries = items[items < len(train)], items[items >= len(train)]
        elif seed == 6300:
            gallery, queries = split_indices(train, frame, 'leopard', seed)
        else:
            gallery, queries = stress_split(train, 'leopard', raw, seed=seed)
        filename = ROOT / f'distinct_sift_leopard_{seed}.npz'
        if filename.exists():
            with np.load(filename) as saved:
                data = dict(saved)
        else:
            data = features_for_split(train, frame, gallery, queries, index, items, raw)
            np.savez_compressed(filename, **data)
        all_data[seed] = data
        print(seed, 'ready', len(queries), flush=True)
    if args.test or args.original_hard:
        return
    for column, name in [(0, 'inliers'), (3, 'identity-distinct evidence')]:
        s0, y0 = top_matches(all_data[SEEDS[0]], frame, column)
        # Set an equal-coverage threshold on the first split, then carry it
        # unchanged into the second. No threshold selection on the second set.
        threshold = np.quantile(s0, .80)
        for seed in SEEDS:
            score, correct = top_matches(all_data[seed], frame, column)
            selected = score >= threshold
            print(name, seed, f'threshold={threshold:.2f}', int(selected.sum()), 'high confidence',
                  f'precision={correct[selected].mean():.4f}', int((correct & selected).sum()), 'true matches', flush=True)


if __name__ == '__main__':
    main()
