"""Check SIFT texture retrieval proposals against spatial correspondences."""
import argparse
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from background_sift import CACHE as MARKS, photos
from catalog_counterfactual import CACHE as ANCHORS, SECONDARY
from gallery_metric_modes import TEST_LIKE_SEED
from pose_rank_pipeline import read
from retrieval_refinement import SPLITS
from sift_query_links import catalog_split
from targeted_gallery_geometry import correspondences
from texture_fisher import CACHE as TEXTURE
from verify_query_rank import PairEvidence
from wildlife import ROOT, load


CACHE = ROOT / 'texture_geometry_cache'


def check_texture(train, frame, seed, extractor, incumbent=None):
    species = 'leopard'
    CACHE.mkdir(exist_ok=True)
    file = CACHE / f'{species}_{seed}.npz'
    gallery, query = catalog_split(train, frame, species, seed)
    if file.exists():
        saved = read(file)
        assert np.array_equal(saved['query'], query)
        return saved
    before = read(ANCHORS / f'{species}_{seed}_anchor.npz') if incumbent is None else incumbent
    local = read(TEXTURE / f'{species}_{seed}.npz')
    assert np.array_equal(local['query'], query)
    texture = local['X'][:, :, 3]
    order = np.argsort(-texture, axis=1, kind='stable')[:, :3]
    photos_by_label = {name: gallery[extractor.labels[gallery] == name] for name in local['names']}
    pairs = []
    for i, (row, options) in enumerate(zip(query, order)):
        if before['p_known'][i].max() > .94 and before['p_open'][i] < .12:
            continue
        for col in options:
            label = local['names'][col]
            if label in before['before'][i] or texture[i, col] <= 0:
                continue
            g = photos_by_label[label]
            s = .48 * extractor.raw[row, g] + .52 * extractor.white[extractor.local[row], extractor.local[g]]
            pairs.extend((i, photo) for photo in g[np.argsort(-s, kind='stable')[:2]])
    pairs = np.asarray(pairs, dtype=np.int32).reshape(-1, 2)
    get = photos(frame, len(train))
    saved = read(MARKS / f'{species}_{seed}_marks.npz')
    marked = {i: saved['points'][l:r].astype(bool)
              for i, l, r in zip(saved['chosen'], saved['offsets'][:-1], saved['offsets'][1:])}
    cv2.setNumThreads(1)

    def match(pair):
        a, b = query[pair[0]], pair[1]
        x, xy = get(a)
        y, yy = get(b)
        raw = correspondences(x, y, xy, yy)
        if not marked[a].any() and not marked[b].any():
            return raw, raw
        u, v = ~marked[a], ~marked[b]
        return raw, correspondences(x[u], y[v], xy[u], yy[v])

    with ThreadPoolExecutor(max_workers=4) as workers:
        geometry = np.asarray(list(workers.map(match, pairs)), dtype=np.float32).reshape(-1, 2, 6)
    values = {'query': query, 'pairs': pairs, 'geometry': geometry}
    np.savez_compressed(file, **values)
    return values


def summarize(seed, results, extractor):
    rows, sightings = results['pairs'].T
    evidence = results['geometry'][:, 1].reshape(-1, 2, 3)
    incumbent = read(ANCHORS / f'leopard_{seed}_anchor.npz')
    truth = incumbent['groups']
    hit = ~incumbent['novel'][rows] & (truth[rows] == extractor.labels[sightings])
    for n, spread in ((10, .085), (14, .13), (19, .17)):
        reliable = ((evidence[:, :, 0] >= 8) & (evidence[:, :, 1] >= n) & (evidence[:, :, 2] >= spread)).any(axis=1)
        print(seed, len(rows), n, spread, int(reliable.sum()), int(np.unique(rows[hit & reliable]).size),
              int(np.unique(rows[~hit & reliable]).size), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--full', action='store_true')
    args = parser.parse_args()
    train, _, frame, _ = load()
    ext = PairEvidence(frame, 'leopard')
    seeds = [TEST_LIKE_SEED, SECONDARY['leopard']]
    if args.full:
        seeds.extend(SPLITS['leopard'])
    for seed in seeds:
        summarize(seed, check_texture(train, frame, seed, ext), ext)
