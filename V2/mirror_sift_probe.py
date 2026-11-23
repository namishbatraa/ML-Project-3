"""Audit reflected SIFT descriptors using only supplied points and features."""
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from cohort_ensemble import baseline_mass
from gallery_metric_modes import split_for
from known_identity_head import novelty_fitting
from local_match_audit import points_for
from pose_rank_pipeline import read
from sift_inverted import read_descriptors
from sift_vlad import root_sift
from wildlife import ROOT, load


REFLECT_BINS = (-np.arange(8)) % 8


def reflect_descriptors(descriptors):
    # A reflection flips one axis in SIFT's orientation-aligned grid and
    # reverses the relative orientation bins.
    values = descriptors.reshape(-1, 4, 4, 8)
    return [np.ascontiguousarray(reflected[:, :, :, REFLECT_BINS].reshape(-1, 128))
            for reflected in (values[:, ::-1], values[:, :, ::-1])]


def verified_mirror(alternates, target, source_points, target_points):
    if len(target) < 8 or len(source_points) < 8:
        return 0.
    result = 0.
    for source in alternates:
        matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(source, target, k=2)
        good = sorted((m for m, second in matches if m.distance < .77 * second.distance), key=lambda m: m.distance)
        unique = {}
        for m in good:
            unique.setdefault(m.trainIdx, m.queryIdx)
        if len(unique) < 10:
            continue
        a, b = source_points[list(unique.values())], target_points[list(unique)]
        h, mask = cv2.findHomography(a, b, cv2.RANSAC, 4, maxIters=500, confidence=.995)
        if h is None or mask is None or mask.sum() < 10:
            continue
        keep = mask.ravel().astype(bool)
        center = a[keep].mean(axis=0)
        sample = np.float32([center, center + [10, 0], center + [0, 10]])
        mapped = cv2.perspectiveTransform(sample[None], h)[0]
        dx, dy = mapped[1:] - mapped[:1]
        if np.linalg.det(np.stack([dx, dy])) >= 0:
            continue
        coverage_a = np.sqrt(np.prod(np.ptp(a[keep], axis=0) / np.maximum(np.ptp(source_points, axis=0), 1)))
        coverage_b = np.sqrt(np.prod(np.ptp(b[keep], axis=0) / np.maximum(np.ptp(target_points, axis=0), 1)))
        coverage = min(coverage_a, coverage_b)
        result = max(result, float(keep.sum() * np.sqrt(np.clip(coverage / .25, 0, 1))))
    return result


def audit(train, frame, features, species, seed, novelty, previous):
    gallery, queries = split_for(train, frame, species, seed)
    _, posterior, names, _, _ = baseline_mass(train, frame, features, species, seed, novelty, previous)
    labels = frame.identity.to_numpy()
    ranked = names[np.argsort(-posterior, axis=1)[:, :5]]
    eligible = posterior.max(axis=1) < .80
    rows = np.flatnonzero(eligible)
    path = ROOT / f'mirror_{species}_{seed}.npz'
    if path.exists():
        saved = read(path)
        assert np.array_equal(queries[rows], saved['queries'])
        candidates, estimated = saved['candidates'], saved['scores']
    else:
        full = np.flatnonzero(frame.species.to_numpy() == species)
        lookup = np.full(len(frame), -1)
        lookup[full] = np.arange(len(full))
        white = np.load(ROOT / f'sim_{species}_0.5.npy', mmap_mode='r')
        sim = white[np.ix_(lookup[queries[rows]], lookup[gallery])]
        top = np.argpartition(-sim, 6, axis=1)[:, :7]
        candidates = gallery[top]
        store = {}
        for index in np.unique(np.r_[queries[rows], candidates.ravel()]):
            image = frame.iloc[index].id
            is_train = index < len(train)
            store[index] = root_sift(read_descriptors(image, is_train)), points_for(image, is_train)
        query_data = {index: (reflect_descriptors(store[index][0]), store[index][1]) for index in queries[rows]}

        def assess(pair):
            a, b = pair
            alternatives, pa = query_data[a]
            direct, pb = store[b]
            return verified_mirror(alternatives, direct, pa, pb)

        print(species, seed, 'verifying reflected descriptors on', candidates.size, 'pairs', flush=True)
        jobs = zip(np.repeat(queries[rows], candidates.shape[1]), candidates.ravel())
        with ThreadPoolExecutor(max_workers=4) as pool:
            estimated = np.array(list(pool.map(assess, jobs))).reshape(candidates.shape)
        np.savez_compressed(path, queries=queries[rows], candidates=candidates, scores=estimated)
    best = estimated.argmax(axis=1)
    actual = labels[queries[rows]]
    proposed = labels[candidates[np.arange(len(rows)), best]]
    max_score = estimated.max(axis=1)
    known = np.isin(actual, labels[gallery])
    top_correct = ranked[rows, 0] == np.where(known, actual, 'new_individual')
    matches = proposed == actual
    results = {}
    for threshold in (12, 18, 27):
        mask = max_score >= threshold
        result = {'predictions': int(mask.sum()), 'matched': int((mask & matches).sum()),
                  'recoveries': int((mask & matches & ~top_correct).sum()),
                  'would_disrupt_correct_first': int((mask & ~matches & top_correct).sum())}
        results[threshold] = result
        print(species, seed, threshold, result, flush=True)
    return results


def main():
    cv2.setNumThreads(1)
    train, _, frame, features = load()
    earlier = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    report = {}
    # Leopards have the greater viewpoint gap and the larger local-feature pool.
    for seed in (6300, 51901):
        report[seed] = audit(train, frame, features, 'leopard', seed, None, earlier['leopard'])
    (ROOT / 'mirror_sift_probe.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
