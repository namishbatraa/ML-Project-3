"""Identify recurring image patches from SIFT matches between gallery identities."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2
import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA

from gallery_metric_modes import TEST_LIKE_SEED
from local_match_audit import points_for
from pose_rank_pipeline import read
from retrieval_refinement import SPLITS
from sift_inverted import read_descriptors
from sift_query_links import CACHE as LINKS, catalog_split
from sift_vlad import root_sift
from verify_query_rank import PairEvidence
from wildlife import ROOT, load, normalize


CACHE = ROOT / 'background_sift_affine_cache'
EMPTY = np.empty(0, dtype=np.int32)


def matched_points(a, b, xy, yy, ratio=.80, floor=8, affine=False):
    if min(len(a), len(b)) < floor:
        return EMPTY, EMPTY, 0.
    search = cv2.BFMatcher(cv2.NORM_L2)
    nearest = search.knnMatch(a, b, k=2)
    accepted = sorted((m for m, n in nearest if m.distance < ratio * n.distance), key=lambda m: m.distance)
    unique = {}
    for match in accepted:
        unique.setdefault(match.trainIdx, match.queryIdx)
    if len(unique) < floor:
        return EMPTY, EMPTY, 0.
    left = np.fromiter(unique.values(), dtype=np.int32)
    right = np.fromiter(unique.keys(), dtype=np.int32)
    if affine:
        _, mask = cv2.estimateAffinePartial2D(xy[left], yy[right], method=cv2.RANSAC,
                                              ransacReprojThreshold=4., maxIters=500, confidence=.995)
    else:
        _, mask = cv2.findHomography(xy[left], yy[right], cv2.RANSAC, 4., maxIters=500, confidence=.995)
    if mask is None or mask.sum() < floor:
        return EMPTY, EMPTY, 0.
    take = mask.ravel().astype(bool)
    src, dst = left[take], right[take]
    area = lambda pts, cloud: np.sqrt(np.prod(np.ptp(pts, axis=0) / np.maximum(np.ptp(cloud, axis=0), 1.)))
    spread = min(area(xy[src], xy), area(yy[dst], yy))
    return src, dst, float(spread)


def photos(frame, n_train):
    names = frame.id.to_numpy()

    @lru_cache(maxsize=780)
    def get(i):
        known = i < n_train
        return root_sift(read_descriptors(names[i], known)), points_for(names[i], known)

    return get


def templates(extractor, gallery, get):
    cv2.setNumThreads(1)
    a, b = extractor.pairs.T
    evidence = extractor.values[1:, 4:6].max(axis=1)
    rival = (extractor.labels[a] != extractor.labels[b]) & (evidence >= 11)
    rival &= np.isin(a, gallery) & np.isin(b, gallery)
    pairs = np.unique(np.sort(extractor.pairs[rival], axis=1), axis=0)

    def recover(pair):
        i, j = pair
        a, xy = get(i)
        b, yy = get(j)
        u, v, area = matched_points(a, b, xy, yy, ratio=.81, floor=10)
        if len(u) < 12 or area < .055:
            u, v, area = matched_points(normalize(a**2), normalize(b**2), xy, yy,
                                        ratio=.84, floor=11, affine=True)
        if area < .055:
            return i, j, EMPTY, EMPTY
        return i, j, u, v

    by_photo = {}
    with ThreadPoolExecutor(max_workers=5) as workers:
        matches = list(workers.map(recover, pairs))
    for i, j, left, right in matches:
        if len(left):
            by_photo.setdefault(i, []).append(left)
            by_photo.setdefault(j, []).append(right)
    marks = {i: np.unique(np.concatenate(items)) for i, items in by_photo.items()}
    print(len(pairs), 'different-identity pairs searched', len(marks), 'background templates', flush=True)
    return marks


class PatchIndex:
    """Select candidate background templates using local descriptor matches."""

    def __init__(self, landmarks, get):
        self.ids = list(sorted(landmarks))
        self.template = []
        for i in self.ids:
            d, p = get(i)
            points = landmarks[i]
            self.template.append((d[points], p[points]))
        self.ordinary_sift = [normalize(d**2) for d, _ in self.template]
        vectors = np.concatenate([d for d, _ in self.template])
        photo = np.repeat(np.arange(len(self.ids)), [len(d) for d, _ in self.template])
        rng = np.random.default_rng(59138)
        sample = vectors[rng.choice(len(vectors), min(len(vectors), 16000), replace=False)]
        self.project = PCA(n_components=20, random_state=59138).fit(sample)
        embedded = self.project.transform(vectors)
        self.clusters = MiniBatchKMeans(n_clusters=48, n_init=2, batch_size=2048, random_state=3196).fit(embedded)
        self.vertices = cKDTree(self.clusters.cluster_centers_)
        assigned = self.clusters.predict(embedded)
        self.tables = []
        for k in range(48):
            slice_ = assigned == k
            self.tables.append((cKDTree(embedded[slice_]), photo[slice_]))

    def mask(self, d, p):
        if len(d) < 10:
            return np.zeros(len(d), dtype=bool)
        values = self.project.transform(d)
        _, cells = self.vertices.query(values, k=2)
        votes = np.zeros(len(self.ids), dtype=np.float32)
        for k, (tree, photo) in enumerate(self.tables):
            if len(photo) < 3:
                continue
            positions = (cells == k).any(axis=1)
            if not positions.any():
                continue
            score, index = tree.query(values[positions], k=3, eps=.20)
            nearby = score < .19
            np.add.at(votes, photo[index[nearby]], np.exp(-9. * score[nearby]))
        top = np.argsort(-votes, kind='stable')[:14]
        observed = np.zeros(len(d), dtype=bool)
        raw = normalize(d**2)
        for i in top[votes[top] >= .7]:
            b, q = self.template[i]
            left, _, coverage = matched_points(d, b, p, q, ratio=.80, floor=8)
            if len(left) < 9 or coverage < .11:
                left, _, coverage = matched_points(raw, self.ordinary_sift[i], p, q, ratio=.83, floor=9, affine=True)
            if len(left) >= 9 and coverage >= .11:
                observed[left] = True
        return observed


def marks_for(train, frame, extractor, gallery, query, species, seed, get):
    path = CACHE / f'{species}_{seed}_marks.npz'
    chosen = np.unique(np.r_[gallery, query])
    if path.exists():
        saved = read(path)
        assert np.array_equal(saved['chosen'], chosen)
        return {int(i): saved['points'][a:b].astype(bool)
                for i, a, b in zip(chosen, saved['offsets'][:-1], saved['offsets'][1:])}
    landmarks = templates(extractor, gallery, get)
    index = PatchIndex(landmarks, get)

    def locate(photo):
        d, p = get(photo)
        result = index.mask(d, p)
        if photo in landmarks:
            result[landmarks[photo]] = True
        return result

    with ThreadPoolExecutor(max_workers=5) as workers:
        masks = list(workers.map(locate, chosen))
    offsets = np.r_[0, np.cumsum([len(mask) for mask in masks])]
    points = np.concatenate(masks)
    np.savez_compressed(path, chosen=chosen, offsets=offsets, points=points)
    print(species, seed, int(points.sum()), 'keypoints matched a recurring patch', flush=True)
    return dict(zip(chosen.tolist(), masks))


def features_for_pairs(left, right, masks, get):
    cv2.setNumThreads(1)

    def verify(pair):
        i, j = pair
        a, xy = get(i)
        b, yy = get(j)
        x, y, spread = matched_points(a, b, xy, yy)
        li, rj = masks[i], masks[j]
        covered = (li[x] | rj[y]).sum()
        if not li.any() and not rj.any():
            return len(x), spread, covered, len(x), spread, li.mean() if len(li) else 0., rj.mean() if len(rj) else 0.
        x2, _, second = matched_points(a[~li], b[~rj], xy[~li], yy[~rj])
        # Record both systems so a partial match to a template is evidence,
        # without requiring a hard interpretation of every masked keypoint.
        return (len(x), spread, covered, len(x2), second,
                (li.sum() / max(len(li), 1)), (rj.sum() / max(len(rj), 1)))

    with ThreadPoolExecutor(max_workers=6) as workers:
        return np.array(list(workers.map(verify, zip(left, right))), dtype=np.float32).reshape(-1, 7)


def split_features(train, frame, extractor, species, seed):
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f'{species}_{seed}_features.npz'
    gallery, query = catalog_split(train, frame, species, seed)
    if path.exists():
        saved = read(path)
        assert np.array_equal(saved['query'], query) and np.array_equal(saved['gallery'], gallery)
        return saved
    get = photos(frame, len(train))
    masks = marks_for(train, frame, extractor, gallery, query, species, seed, get)
    edges = read(LINKS / f'{species}_{seed}.npz')
    assert np.array_equal(edges['query'], query)
    pair = descriptor_pairs(extractor, gallery, query, species, seed, masks)
    witness = features_for_pairs(query[edges['a']], query[edges['b']], masks, get)
    direct = features_for_pairs(query[pair[:, 0]], pair[:, 1], masks, get)
    output = {'gallery': gallery, 'query': query, 'edge_a': edges['a'], 'edge_b': edges['b'], 'edge': witness,
              'query_row': pair[:, 0], 'gallery_row': pair[:, 1], 'direct': direct}
    np.savez_compressed(path, **output)
    print(species, seed, len(witness), 'query links and', len(direct), 'gallery matches rechecked', flush=True)
    return output


def descriptor_pairs(extractor, gallery, query, species, seed, masks):
    from descriptor_search import FOLDER as LOCAL
    saved = read(LOCAL / f'{species}_{seed}_retrieved.npz')
    assert np.array_equal(saved['query'], query)
    photos = saved['photos'][:, :8]
    sim = extractor.white[np.ix_(extractor.local[query], extractor.local[gallery])]
    strongest = np.argpartition(-sim, 5, axis=1)[:, :6]
    near = np.column_stack([photos, gallery[strongest]])
    # Most matches cannot change if the two photos have no marked points.
    # Retain a few verified candidates for these photos as a comparison.
    marked = np.array([masks[i].any() for i in query])
    return np.unique(np.column_stack([np.repeat(np.flatnonzero(marked), near.shape[1]), near[marked].ravel()]), axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', required=True, choices=SPLITS)
    args = parser.parse_args()
    train, _, frame, _ = load()
    extractor = PairEvidence(frame, args.species)
    for seed in (*SPLITS[args.species], TEST_LIKE_SEED, 'test'):
        split_features(train, frame, extractor, args.species, seed)


if __name__ == '__main__':
    main()
