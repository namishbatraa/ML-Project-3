"""Verify candidate edges between unlabeled sightings with the supplied SIFT data."""
from concurrent.futures import ThreadPoolExecutor

import cv2
from wildlife import DATA, ROOT, load, np


def main():
    cv2.setNumThreads(1)
    train, test, frame, _ = load()
    for species in test.species.unique():
        path = ROOT / f'query_sift_{species}.npz'
        if path.exists():
            continue
        species_ids = np.flatnonzero(frame.species.to_numpy() == species)
        test_start = np.searchsorted(species_ids, len(train))
        query_ids = species_ids[test_start:]
        n = len(query_ids)
        white = np.load(ROOT / f'sim_{species}_0.5.npy', mmap_mode='r')[test_start:, test_start:]
        raw = np.load(ROOT / 'cosine.npy', mmap_mode='r')[np.ix_(query_ids, query_ids)]
        candidates = set()
        for sim, count in [(white, 10), (raw, 5)]:
            for i, neighbors in enumerate(np.argpartition(-sim, count + 1, axis=1)[:, :count + 1]):
                for j in neighbors:
                    if i != j:
                        candidates.add((min(i, j), max(i, j)))
        pairs = np.array(sorted(candidates))
        sift_dir = DATA / 'sift_features_test.npz'
        desc = [np.load(sift_dir / f'{image}_desc.npy') for image in frame.iloc[query_ids].id]
        xy = [np.load(sift_dir / f'{image}_xy.npy') for image in frame.iloc[query_ids].id]
        matcher = cv2.BFMatcher(cv2.NORM_L2)

        def verify(pair):
            a, b = pair
            result = np.zeros(8, dtype=np.float32)
            if len(desc[a]) < 2 or len(desc[b]) < 2:
                return result
            matches = matcher.knnMatch(desc[a], desc[b], k=2)
            good = [m for m, second in matches if m.distance < .8 * second.distance]
            result[:4] = [sum(m.distance < ratio * second.distance for m, second in matches)
                          for ratio in (.6, .7, .8, .9)]
            if len(good) < 4:
                return result
            src = np.float32([xy[a][m.queryIdx] for m in good])
            dst = np.float32([xy[b][m.trainIdx] for m in good])
            _, affine = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                                     ransacReprojThreshold=5, maxIters=500)
            _, projective = cv2.findHomography(src, dst, cv2.RANSAC, 5, maxIters=500)
            result[4] = 0 if affine is None else affine.sum()
            result[5] = 0 if projective is None else projective.sum()
            result[6] = result[4] / len(good)
            result[7] = min(len(desc[a]), len(desc[b]))
            return result

        print(f'{species}: verifying {len(pairs)} pairs across {n} test sightings', flush=True)
        with ThreadPoolExecutor(max_workers=6) as pool:
            values = np.array(list(pool.map(verify, pairs)))
        np.savez_compressed(path, pairs=query_ids[pairs], values=values)
        print(f'{species}: saved {path.name}', flush=True)


if __name__ == '__main__':
    main()
