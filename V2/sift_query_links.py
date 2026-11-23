"""Find geometrically verified query links beyond global-descriptor neighbors."""
import argparse
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from descriptor_search import index_data, vote_index
from distinct_sift import verify
from gallery_metric_modes import TEST_LIKE_SEED, split_for
from hard_example_training import hard_split
from local_match_audit import points_for
from pose_rank_pipeline import read
from retrieval_refinement import SPLITS
from sift_inverted import read_descriptors
from sift_vlad import root_sift
from wildlife import ROOT, load


CACHE = ROOT / 'sift_query_links_cache'


def catalog_split(train, frame, species, seed):
    if species == 'hyena' and seed == SPLITS['hyena'][-1]:
        return hard_split(train, frame, species, seed, 'view')
    return split_for(train, frame, species, seed)


def local_pairs(index, query):
    n = len(query)
    rng = np.random.default_rng(928734)
    candidates = np.zeros((n, n), dtype=np.float32)
    for _ in range(2):
        order = rng.permutation(n)
        left, right = np.array_split(order, 2)
        for source, target in ((left, right), (right, left)):
            weighted, gallery = vote_index(index, query[target], query[source])
            k = min(6, len(target))
            columns = np.argpartition(-weighted, k - 1, axis=1)[:, :k]
            values = np.take_along_axis(weighted, columns, axis=1)
            lookup = {photo: j for photo, j in zip(query[target], target)}
            positions = np.array([lookup[photo] for photo in gallery])
            endpoints = source[:, None], positions[columns]
            candidates[endpoints] = np.maximum(candidates[endpoints], values)
    strong = np.maximum(candidates, candidates.T)
    a, b = np.where(np.triu(strong > 0., 1))
    return a, b, np.column_stack([strong[a, b], np.minimum(candidates[a, b], candidates[b, a])])


def find_links(train, frame, species, seed, index):
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f'{species}_{seed}.npz'
    _, query = catalog_split(train, frame, species, seed)
    if path.exists():
        result = read(path)
        assert np.array_equal(query, result['query'])
        return result
    a, b, retrieval = local_pairs(index, query)
    print(species, seed, len(a), 'independent query pairs to verify', flush=True)
    items = []
    for i, name in zip(query, frame.iloc[query].id):
        is_train = i < len(train)
        items.append((root_sift(read_descriptors(name, is_train)), points_for(name, is_train)))
    cv2.setNumThreads(1)

    def match(pair):
        i, j = pair
        x, xy = items[i]
        y, yy = items[j]
        u, area = verify(x, y, xy, yy)
        if len(u) < 8 or area < .08:
            return 0., 0., 0., 0.
        v, reverse = verify(y, x, yy, xy)
        return len(u), len(v), area, reverse

    with ThreadPoolExecutor(max_workers=6) as workers:
        checked = np.asarray(list(workers.map(match, zip(a, b))), dtype=np.float32)
    good = (checked[:, :2].min(axis=1) >= 7) & (checked[:, 2:].min(axis=1) >= .08)
    result = {'query': query, 'a': a[good], 'b': b[good], 'shape': checked[good],
              'retrieval': retrieval[good], 'tested': np.array(len(a))}
    np.savez_compressed(path, **result)
    print(species, seed, int(good.sum()), 'bidirectional links verified', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPLITS, required=True)
    args = parser.parse_args()
    train, _, frame, _ = load()
    index = index_data(train, frame, args.species)
    for seed in (*SPLITS[args.species], TEST_LIKE_SEED, 'test'):
        find_links(train, frame, args.species, seed, index)


if __name__ == '__main__':
    main()
