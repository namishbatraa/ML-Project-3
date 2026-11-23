"""Learn a RootSIFT metric from verified gallery correspondences."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans

from additional_ensemble_audit import SEED as EXTRA_SEED, reference as extra_reference
from corroborated_ensemble import (SPECIES, fused, neighborhood, novelty_position,
                                   pack_cases, receipt)
from descriptor_search import CELLS, SAMPLE_PER_IMAGE, index_data, vote_index
from distinct_sift import verify
from gallery_adaptation import domain_columns
from gallery_metric_modes import split_for
from known_identity_head import UNKNOWN, score
from local_match_audit import points_for
from multi_retrieval import CACHE
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import insert_novel
from run_listwise import CALIBRATION, CONFIRMATION
from sift_inverted import read_descriptors
from sift_vlad import root_sift
from verify_query_rank import PairEvidence
from wildlife import ROOT, load


FOLDER = ROOT / 'gallery_sift_metric_cache'
PUBLISHED = 'submission_corroborated_ensemble.csv'
VALIDATION = (CALIBRATION, CONFIRMATION, 44291, EXTRA_SEED)


def size_adjusted_covariance(groups):
    average = np.zeros((128, 128), dtype=np.float64)
    weights = 0.
    total = 0
    for value in groups:
        if len(value):
            weight = np.sqrt(min(30, len(value)))
            average += weight * (value.T @ value) / len(value)
            weights += weight
            total += len(value)
    if not weights:
        raise RuntimeError('No usable local descriptor correspondences.')
    return average / weights, total


def draw_pairs(extractor, gallery, seed):
    rng = np.random.default_rng(seed)
    eligible = np.flatnonzero(np.isin(extractor.pairs, gallery).all(axis=1))
    first, second = extractor.pairs[eligible].T
    labels = extractor.labels
    views = extractor.views
    different = views[first] != views[second]
    similarity = extractor.raw[first, second]
    verified = extractor.values[eligible + 1, 5]
    genuine = labels[first] == labels[second]
    pos = np.flatnonzero(genuine & (verified >= 14))
    dominant = pd.Series(labels[first[pos]]).value_counts()
    rarity = 1. / np.sqrt(dominant.reindex(labels[first[pos]]).to_numpy())
    p = rarity * (1. + .60 * different[pos]) * np.where(similarity[pos] > .91, .42, 1.)
    chosen = rng.choice(pos, size=min(540, len(pos)), p=p / p.sum(), replace=False)
    neg = np.flatnonzero(~genuine & (similarity >= .41))
    weight = 1. + 1.8 * (verified[neg] >= 10) + 1.8 * (similarity[neg] >= .59)
    rival = rng.choice(neg, size=min(410, len(neg)), p=weight / weight.sum(), replace=False)
    return extractor.pairs[eligible[chosen]], extractor.pairs[eligible[rival]]


def sample_points(a, b, pa, pb, genuine):
    empty = np.empty((0, 128), dtype=np.float32)
    if min(len(a), len(b)) < 12:
        return empty, empty
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(a, b, k=2)
    if not genuine:
        # Learn from difficult nearest descriptors of a different animal,
        # including background features that survive a geometric check.
        chosen = sorted((m for m, n in pairs if m.distance < .91 * n.distance),
                        key=lambda m: m.distance)
        return empty, np.array([a[m.queryIdx] - b[m.trainIdx] for m in chosen[:48]],
                               dtype=np.float32).reshape(-1, 128)
    good = sorted((m for m, n in pairs if m.distance < .79 * n.distance), key=lambda m: m.distance)
    distinct = {}
    for m in good:
        distinct.setdefault(m.trainIdx, m.queryIdx)
    if len(distinct) < 11:
        return empty, empty
    source = np.array(list(distinct.values()))
    target = np.array(list(distinct))
    h, mask = cv2.findHomography(pa[source], pb[target], cv2.RANSAC, 4., maxIters=500, confidence=.995)
    if h is None or mask is None or mask.sum() < 11:
        return empty, empty
    inlier = mask.ravel().astype(bool)
    src, dst = pa[source[inlier]], pb[target[inlier]]
    coverage = min(np.prod(np.ptp(src, axis=0) / np.maximum(np.ptp(pa, axis=0), 1.)),
                   np.prod(np.ptp(dst, axis=0) / np.maximum(np.ptp(pb, axis=0), 1.)))
    if coverage < .035:
        return empty, empty
    projected = cv2.perspectiveTransform(pa[None, :, :], h)[0]
    same, alternative = [], []
    for m, n in pairs:
        p = projected[m.queryIdx]
        if np.linalg.norm(p - pb[m.trainIdx]) <= 4.2 and m.distance < .92 * n.distance:
            same.append(a[m.queryIdx] - b[m.trainIdx])
            if np.linalg.norm(p - pb[n.trainIdx]) > 9.:
                alternative.append(a[m.queryIdx] - b[n.trainIdx])
    return (np.array(same, dtype=np.float32).reshape(-1, 128),
            np.array(alternative, dtype=np.float32).reshape(-1, 128))


def projection(train, frame, extractor, gallery, seed):
    path = FOLDER / f'{seed}_projection.npz'
    if path.exists():
        saved = read(path)
        assert np.array_equal(saved['gallery'], gallery)
        return saved['projection']
    pick_seed = 487332 if seed == 'test' else 5003 + seed
    positive, negative = draw_pairs(extractor, gallery, pick_seed)
    ids = frame.id.to_numpy()
    cv2.setNumThreads(1)

    @lru_cache(maxsize=490)
    def load_photo(i):
        return root_sift(read_descriptors(ids[i], i < len(train))), points_for(ids[i], i < len(train))

    def analyze(row):
        first, second, label = row
        a, pa = load_photo(first)
        b, pb = load_photo(second)
        return sample_points(a, b, pa, pb, label)

    marked = np.column_stack([np.concatenate([positive, negative]),
                              np.r_[np.ones(len(positive), bool), np.zeros(len(negative), bool)]])
    with ThreadPoolExecutor(max_workers=5) as pool:
        stats = list(pool.map(analyze, marked))
    a, pos = size_adjusted_covariance([p for p, _ in stats])
    b, neg = size_adjusted_covariance([n for _, n in stats])
    average_scale = np.trace(a + b) / (2 * len(a))
    regularizer = np.eye(len(a)) * average_scale
    # Generalized eigenvectors maximize separation of hard impostors while
    # shrinking the directions that underrepresented views cannot estimate.
    values, basis = eigh(b + .35 * regularizer, a + .70 * regularizer, check_finite=False)
    dims = 26
    relevant = basis[:, -dims:]
    scale = np.sqrt(np.clip(values[-dims:] / np.median(values[-dims:]), .55, 2.))
    transform = relevant * scale
    transform *= np.sqrt(dims / np.sum(transform * transform))
    transform = transform.astype(np.float32)
    np.savez_compressed(path, gallery=gallery, projection=transform)
    print(seed, pos, 'geometry-confirmed local points', neg, 'hard negative points', flush=True)
    return transform


def sampled_descriptors(train, frame):
    keys = (FOLDER / 'descriptor_samples.npy', FOLDER / 'descriptor_images.npy')
    if all(k.exists() for k in keys):
        return tuple(np.load(k, mmap_mode='r') for k in keys)
    rng = np.random.default_rng(190475)
    descriptors, sources = [], []
    for i, name in frame.loc[frame.species == SPECIES].id.items():
        d = read_descriptors(name, i < len(train))
        if len(d) > SAMPLE_PER_IMAGE:
            d = d[rng.choice(len(d), SAMPLE_PER_IMAGE, replace=False)]
        descriptors.append(root_sift(d).astype(np.float16))
        sources.append(np.full(len(d), i, dtype=np.int32))
    vectors, images = np.concatenate(descriptors), np.concatenate(sources)
    np.save(keys[0], vectors)
    np.save(keys[1], images)
    return vectors, images


def metrics_retrieval(train, frame, extractor, gallery, query, seed):
    path = FOLDER / f'{seed}_retrieved.npz'
    if path.exists():
        saved = read(path)
        assert np.array_equal(saved['query'], query) and np.array_equal(saved['gallery'], gallery)
        return saved['photos'], saved['weights']
    transform = projection(train, frame, extractor, gallery, seed)
    vectors, parents = sampled_descriptors(train, frame)
    selected = np.flatnonzero(np.isin(parents, np.r_[gallery, query]))
    transformed = np.empty((len(selected), transform.shape[1]), dtype=np.float32)
    for start in range(0, len(selected), 50000):
        stop = min(start + 50000, len(selected))
        transformed[start:stop] = vectors[selected[start:stop]].astype(np.float32) @ transform
    images = parents[selected]
    choices = np.flatnonzero(np.isin(images, gallery))
    rng = np.random.default_rng(1981)
    core = transformed[rng.choice(choices, min(65000, len(choices)), replace=False)]
    centers = MiniBatchKMeans(n_clusters=CELLS, max_iter=26, n_init=1, batch_size=4096,
                              random_state=4771).fit(core).cluster_centers_
    _, coarse = cKDTree(centers).query(transformed, k=2, workers=3)
    votes, sorted_gallery = vote_index({'vectors': transformed, 'image': images,
                                       'cells': coarse.astype(np.int16)}, gallery, query)
    chosen = np.argpartition(-votes, 15, axis=1)[:, :16]
    value = np.take_along_axis(votes, chosen, axis=1)
    order = np.argsort(-value, axis=1, kind='stable')
    photos = sorted_gallery[np.take_along_axis(chosen, order, axis=1)]
    weights = np.take_along_axis(value, order, axis=1)
    np.savez_compressed(path, gallery=gallery, query=query, photos=photos, weights=weights)
    print(seed, len(query), 'queries searched with the learned metric', flush=True)
    return photos, weights


def geometry(train, frame, gallery, query, pairs, baseline_case, extractor, seed):
    path = FOLDER / f'{seed}_geometry.npz'
    if path.exists():
        saved = read(path)
        assert np.array_equal(saved['query'], query) and np.array_equal(saved['photos'], pairs[:, :9])
        return saved['evidence']
    transform = projection(train, frame, extractor, gallery, seed)
    ids = frame.id.to_numpy()
    original = baseline_case[0]
    easy_known = (original[6].max(axis=1) > .94) & (original[5] < .12)
    easy_new = original[5] > .93
    active = np.flatnonzero(~easy_known & ~easy_new)
    cv2.setNumThreads(1)

    @lru_cache(maxsize=460)
    def get(i):
        raw = root_sift(read_descriptors(ids[i], i < len(train)))
        return raw, np.ascontiguousarray(raw @ transform), points_for(ids[i], i < len(train))

    def pair_group(i):
        ra, ma, a = get(query[i])
        results = []
        for p in pairs[i, :9]:
            rb, mb, b = get(p)
            old, original_coverage = verify(ra, rb, a, b)
            new, metric_coverage = verify(ma, mb, a, b)
            results.append([len(old) * np.sqrt(np.clip(original_coverage / .20, 0, 1)),
                            len(new) * np.sqrt(np.clip(metric_coverage / .20, 0, 1))])
        return results

    data = np.zeros((len(query), 9, 2), dtype=np.float32)
    if len(active):
        with ThreadPoolExecutor(max_workers=5) as workers:
            data[active] = list(workers.map(pair_group, active))
    np.savez_compressed(path, query=query, photos=pairs[:, :9], evidence=data)
    print(seed, 9 * len(active), 'retrieved pairs checked in both descriptor spaces', flush=True)
    return data


def combine_candidates(case, before, photos, evidence, frozen):
    pack, _, _, _, _, labels, _, _ = case
    raw, metric = evidence[:, :, 0], evidence[:, :, 1]
    included, coefficient, cutoff = frozen
    weights = np.maximum(raw, included * metric)
    best = weights.argmax(axis=1)
    peak = weights[np.arange(len(best)), best]
    label = labels[photos[np.arange(len(best)), best]]
    known = pack[7]
    candidate = np.searchsorted(known, label).clip(0, len(known) - 1)
    use = (peak >= cutoff) & (pack[5] < .80) & (known[candidate] == label)
    # The published corroborated ensemble already has independent geometry.
    # A weaker conflicting learned match does not replace it.
    published_local = case[6].max(axis=1)
    use &= (peak > published_local * 1.14) | (published_local < 11.)
    active = np.flatnonzero(use)
    result = before.copy()
    value = (1. - coefficient) * pack[6][active]
    value[np.arange(len(active)), candidate[active]] += coefficient
    ranked = known[np.argsort(-value, axis=1, kind='stable')[:, :5]].astype(before.dtype)
    result[active] = insert_novel(ranked, novelty_position(before[active]))
    return result


def inspect(case, before, after, photos, evidence, setting, retrieved_base):
    pack, _, _, _, _, labels, _, _ = case
    truth = pack[1]['groups']
    novel = pack[1]['novel']
    known_miss = ~novel & ~(before == truth[:, None]).any(axis=1)
    original_hit = (labels[retrieved_base] == truth[:, None]).any(axis=1)
    match = labels[photos] == truth[:, None]
    verified = np.maximum(evidence[:, :, 0], evidence[:, :, 1] * setting[0]) >= setting[2]
    changed = receipt(case, after)
    # Compare with the stronger published candidate, not the original pack.
    changed['baseline'] = score(pack[0], before)
    target = np.where(novel, UNKNOWN, truth)
    previous_ap = ((before == target[:, None]) / np.arange(1, 6)).sum(axis=1)
    next_ap = ((after == target[:, None]) / np.arange(1, 6)).sum(axis=1)
    changed['test_like_baseline'] = float(np.average(previous_ap, weights=case[-1]))
    changed['new_top5_hits'] = int(((previous_ap == 0) & (next_ap > 0)).sum())
    changed['top1_changes'] = int((after[:, 0] != before[:, 0]).sum())
    return {'map5': changed, 'known_missing_top5': int(known_miss.sum()),
            'standard_retrieves_missed': int((known_miss & original_hit).sum()),
            'learned_retrieves_missed': int((known_miss & match.any(axis=1)).sum()),
            'new_only_retrievals': int((known_miss & ~original_hit & match.any(axis=1)).sum()),
            'learned_verified_retrievals': int((known_miss & (match[:, :9] & verified).any(axis=1)).sum())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--first-two', action='store_true')
    args = parser.parse_args()
    FOLDER.mkdir(exist_ok=True)
    train, test, frame, x = load()
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species'][SPECIES]
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species'][SPECIES]['setting']
    fusion = json.loads((ROOT / 'corroborated_ensemble_results.json').read_text())
    recipe = fusion['settings'][fusion['selected']]
    reference_index = index_data(train, frame, SPECIES)
    domain = domain_columns(read(CACHE / f'{SPECIES}_test.npz'))
    extractor = PairEvidence(frame, SPECIES)
    settings = [(scale, w, cutoff) for scale in (.55, .76, 1.) for w in (.12, .20, .32)
                for cutoff in (11., 15., 22.)]
    reports = {}
    seeds = VALIDATION[:2] if args.first_two else VALIDATION
    for seed in seeds:
        external = extra_reference(train, frame, x, extractor) if seed == EXTRA_SEED else None
        case = pack_cases(train, frame, x, prior, current, seed, reference_index, domain, reference_case=external)
        before = fused(case, neighborhood(case, .92, .32), recipe)
        gallery, query = split_for(train, frame, SPECIES, seed)
        photos, _ = metrics_retrieval(train, frame, extractor, gallery, query, seed)
        evidence = geometry(train, frame, gallery, query, photos, case, extractor, seed)
        if seed == CALIBRATION:
            chosen = max(settings, key=lambda cfg: score(
                case[0][0], combine_candidates(case, before, photos[:, :9], evidence, cfg))['all'])
        result = combine_candidates(case, before, photos[:, :9], evidence, chosen)
        retrieved = read(ROOT / f'descriptor_search_cache/{SPECIES}_{seed}_retrieved.npz')['photos']
        details = inspect(case, before, result, photos, evidence, chosen, retrieved)
        reports[str(seed)] = details
        print(seed, chosen, details, flush=True)
    use = not args.first_two and all(report['map5']['candidate']['all'] > report['map5']['baseline']['all'] + 1e-10
                                     for report in reports.values())
    baseline = pd.read_csv(ROOT / PUBLISHED)
    output = baseline.copy()
    summary = {'reference': PUBLISHED, 'validation': reports, 'settings': chosen, 'selected': use}
    if use:
        seed = 'test'
        case = pack_cases(train, frame, x, prior, current, seed, reference_index, domain)
        before = fused(case, neighborhood(case, .92, .32), recipe)
        gallery, query = split_for(train, frame, SPECIES, seed)
        ids = frame.iloc[query].id
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(row) for row in before])
        photos, _ = metrics_retrieval(train, frame, extractor, gallery, query, seed)
        evidence = geometry(train, frame, gallery, query, photos, case, extractor, seed)
        result = combine_candidates(case, before, photos[:, :9], evidence, chosen)
        mask = test.species == SPECIES
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(
            pd.Series([' '.join(row) for row in result], index=ids))
        summary['test_first_changes'] = int((result[:, 0] != before[:, 0]).sum())
    verify_submission(output, test, train)
    assert set(train.id).isdisjoint(output.id)
    filename = PUBLISHED if output.equals(baseline) else 'submission_gallery_sift_metric.csv'
    if filename != PUBLISHED:
        output.to_csv(ROOT / filename, index=False)
    summary['recommendation'] = filename
    name = 'gallery_sift_metric_probe.json' if args.first_two else 'gallery_sift_metric_results.json'
    (ROOT / name).write_text(json.dumps(summary, indent=2) + '\n')
    print(filename, len(output), 'verified test rows', flush=True)


if __name__ == '__main__':
    main()
