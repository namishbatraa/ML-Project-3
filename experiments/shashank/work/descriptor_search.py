"""Search an independent gallery index of approximate RootSIFT neighbors."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA

from distinct_sift import verify
from gallery_metric_modes import split_for
from hard_example_training import hard_split
from known_identity_head import UNKNOWN, novelty_fitting, score
from local_match_audit import points_for
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import BASE, SPECIES, SPLITS, prepare
from run_listwise import CALIBRATION
from sift_inverted import read_descriptors
from sift_vlad import root_sift
from wildlife import ROOT, load


FOLDER = ROOT / 'descriptor_search_cache'
SAMPLE_PER_IMAGE = 110
CELLS = 112
NN = 8


def photo_sample(train_size, i, name, rng):
    desc = read_descriptors(name, i < train_size)
    if len(desc) > SAMPLE_PER_IMAGE:
        chosen = rng.choice(len(desc), SAMPLE_PER_IMAGE, replace=False)
        desc = desc[chosen]
    return root_sift(desc)


def index_data(train, frame, species):
    path = FOLDER / f'{species}_index.npz'
    if path.exists():
        return read(path)
    pool = frame.loc[frame.species == species]
    rng = np.random.default_rng(917216)
    gallery = []
    for image, name in pool.id.items():
        if image >= len(train):
            break
        desc = photo_sample(len(train), image, name, rng)
        if len(desc):
            gallery.append(desc[rng.choice(len(desc), min(len(desc), 18), replace=False)])
    sample = np.concatenate(gallery)
    projection = PCA(n_components=22, random_state=6931).fit(sample)
    scale = (np.maximum(projection.explained_variance_, 1e-6) /
             np.median(projection.explained_variance_))**.13
    centered = projection.transform(sample) / scale
    vocab = MiniBatchKMeans(n_clusters=CELLS, n_init=2, max_iter=35, batch_size=4096,
                            random_state=6931).fit(centered)
    tree = cKDTree(vocab.cluster_centers_)
    vectors, parents, cells = [], [], []
    for image, name in pool.id.items():
        desc = photo_sample(len(train), image, name, rng)
        if not len(desc):
            continue
        values = (projection.transform(desc) / scale).astype(np.float32)
        _, shortlist = tree.query(values, k=2)
        vectors.append(values)
        parents.append(np.full(len(desc), image, dtype=np.int32))
        cells.append(shortlist.astype(np.int16))
    result = {'vectors': np.concatenate(vectors), 'image': np.concatenate(parents),
              'cells': np.concatenate(cells)}
    np.savez_compressed(path, **result)
    print(species, len(result['image']), 'RootSIFT descriptors indexed', flush=True)
    return result


def vote_index(index, gallery, query):
    vector, photo, cells = (index[key] for key in ('vectors', 'image', 'cells'))
    in_gallery = np.isin(photo, gallery)
    take = np.flatnonzero(np.isin(photo, query))
    query_cells = cells[take]
    gallery_indices = np.searchsorted(np.sort(gallery), photo)
    distance = np.full((len(take), NN * 2), np.inf, dtype=np.float32)
    retrieved = np.zeros(distance.shape, dtype=np.int32)
    for cell in range(CELLS):
        entries = np.flatnonzero(in_gallery & (cells[:, 0] == cell))
        if len(entries) < NN:
            continue
        rows, cols = np.where(query_cells == cell)
        if not len(rows):
            continue
        tree = cKDTree(vector[entries])
        distances, candidates = tree.query(vector[take[rows]], k=NN, eps=.40, workers=3)
        dst = cols[:, None] * NN + np.arange(NN)
        distance[rows[:, None], dst] = distances
        retrieved[rows[:, None], dst] = gallery_indices[entries[candidates]]
    # Each query keypoint can vote for a gallery image at most once.
    smallest = distance.min(axis=1)
    finite = np.isfinite(smallest)
    reference = np.partition(distance[finite], 5, axis=1)[:, 5]
    loc = smallest[finite]
    relative = np.clip(1. - loc / np.maximum(reference, 1e-7), .02, .95)
    relative[~np.isfinite(reference)] = .02
    diff = distance[finite] - loc[:, None]
    strengths = relative[:, None]**1.4 * np.exp(-diff / (.016 + .22 * loc[:, None]))
    encoded = (np.arange(len(loc), dtype=np.int64)[:, None] * len(gallery) + retrieved[finite]).ravel()
    strengths = strengths.ravel()
    keep = strengths > .002
    if not keep.any():
        return np.zeros((len(query), len(gallery)), dtype=np.float32), np.sort(gallery)
    encoded, strengths = encoded[keep], strengths[keep]
    order = np.argsort(encoded, kind='stable')
    encoded = encoded[order]
    span = np.r_[0, np.flatnonzero(np.diff(encoded)) + 1]
    chosen = encoded[span]
    values = np.maximum.reduceat(strengths[order], span)
    query_group = np.searchsorted(np.sort(query), photo[take[finite]])
    counts = np.bincount(query_group, minlength=len(query))
    votes = np.zeros((len(query), len(gallery)), np.float32)
    np.add.at(votes, (query_group[chosen // len(gallery)], chosen % len(gallery)), values)
    votes /= np.maximum(counts, 1)[:, None]**.48
    query_order = np.searchsorted(np.sort(query), query)
    return votes[query_order], np.sort(gallery)


def candidates(index, gallery, query, species, seed):
    path = FOLDER / f'{species}_{seed}_retrieved.npz'
    if path.exists():
        record = read(path)
        assert np.array_equal(query, record['query'])
        return record['photos'], record['weights']
    votes, sorted_gallery = vote_index(index, gallery, query)
    best = np.argpartition(-votes, 15, axis=1)[:, :16]
    strength = np.take_along_axis(votes, best, axis=1)
    order = np.argsort(-strength, axis=1, kind='stable')
    photos = sorted_gallery[np.take_along_axis(best, order, axis=1)]
    weight = np.take_along_axis(strength, order, axis=1)
    np.savez_compressed(path, query=query, photos=photos, weights=weight)
    print(species, seed, len(query), 'queries independently retrieved', flush=True)
    return photos, weight


def exact_geometry(train, frame, query, retrieved, pack, species, seed):
    path = FOLDER / f'{species}_{seed}_geometry.npz'
    if path.exists():
        record = read(path)
        assert np.array_equal(query, record['query'])
        return record['evidence']
    # Verify all uncertain queries and keep incumbent high-confidence cases
    # outside the more expensive local search.
    certain_known = (pack[6].max(axis=1) > .94) & (pack[5] < .12)
    certain_new = pack[5] > .93
    active = np.flatnonzero(~certain_known & ~certain_new)
    ids = frame.id.to_numpy()
    cv2.setNumThreads(1)

    @lru_cache(maxsize=520)
    def features(i):
        return root_sift(read_descriptors(ids[i], i < len(train))), points_for(ids[i], i < len(train))

    def for_query(i):
        first, source = features(query[i])
        values = []
        for match in retrieved[i, :9]:
            second, target = features(match)
            inliers, coverage = verify(first, second, source, target)
            values.append(len(inliers) * np.sqrt(np.clip(coverage / .20, 0., 1.)))
        return values
    matrix = np.zeros((len(query), 9), np.float32)
    if len(active):
        with ThreadPoolExecutor(max_workers=5) as pool:
            matrix[active] = list(pool.map(for_query, active))
    np.savez_compressed(path, query=query, evidence=matrix)
    print(species, seed, len(active) * 9, 'independent geometry checks', flush=True)
    return matrix


def ranking(pack, retrieved, identity, evidence, setting):
    cutoff, portion = setting
    before = pack[2]
    values, names = pack[6:8]
    if portion == 0.:
        return before
    peak = evidence.max(axis=1)
    use = (peak >= cutoff) & (pack[5] < .80)
    match = evidence.argmax(axis=1)
    winning = identity[retrieved[np.arange(len(before)), match]]
    col = np.searchsorted(names, winning).clip(0, len(names) - 1)
    use &= names[col] == winning
    active = np.flatnonzero(use)
    if not len(active):
        return before
    output = before.copy()
    merged = (1. - portion) * values[active]
    merged[np.arange(len(active)), col[active]] += portion
    by_id = names[np.argsort(-merged, axis=1, kind='stable')[:, :5]].astype(before.dtype)
    old = before[active]
    for k in range(5):
        at = old[:, k] == UNKNOWN
        by_id[at, k+1:] = by_id[at, k:4]
        by_id[at, k] = UNKNOWN
    output[active] = by_id
    return output


def process(train, test, frame, x, species, prior, prev, output):
    index = index_data(train, frame, species)
    truth = frame.identity.to_numpy()
    novelty = novelty_fitting(train, frame, x) if species == 'hyena' else None
    choices = [(k, w) for k in (11., 15., 22., 32.) for w in (.18, .32, .52)]
    report = {}
    for seed in SPLITS[species]:
        gallery, query = (hard_split(train, frame, species, seed, 'view')
                          if species == 'hyena' and seed == SPLITS['hyena'][-1] else split_for(train, frame, species, seed))
        pack = prepare(train, frame, x, species, seed, prior, prev, novelty)
        assert np.array_equal(query, pack[1]['query'])
        retrieved, weights = candidates(index, gallery, query, species, seed)
        evidence = exact_geometry(train, frame, query, retrieved, pack, species, seed)
        if seed == CALIBRATION:
            chosen = max(choices, key=lambda p: score(pack[0], ranking(pack, retrieved[:, :9], truth, evidence, p))['all'])
        after = ranking(pack, retrieved[:, :9], truth, evidence, chosen)
        already = (pack[2] == truth[query, None]).any(axis=1)
        known = ~pack[1]['novel']
        recovered = (truth[retrieved] == truth[query, None]).any(axis=1) & known & ~already
        confirmed = ((truth[retrieved[:, :9]] == truth[query, None]) & (evidence >= chosen[0])).any(axis=1)
        summary = {'baseline': score(pack[0], pack[2]), 'candidate': score(pack[0], after),
                   'known_queries': int(known.sum()), 'known_missing_top5': int((known & ~already).sum()),
                   'independent_retrieval_recoveries': int(recovered.sum()),
                   'geometry_confirmed_recoveries': int((recovered & confirmed).sum()),
                   'first_changes': int((after[:, 0] != pack[2][:, 0]).sum())}
        report[str(seed)] = summary
        print(species, seed, chosen, summary, flush=True)
    include = all(v['candidate']['all'] > v['baseline']['all'] + 1e-10 for v in report.values())
    result = {'selected': include, 'settings': chosen, 'validation': report}
    if include:
        pack = prepare(train, frame, x, species, 'test', prior, prev, novelty)
        gallery, query = split_for(train, frame, species, 'test')
        assert np.array_equal(query, pack[1]['query'])
        retrieved, _ = candidates(index, gallery, query, species, 'test')
        evidence = exact_geometry(train, frame, query, retrieved, pack, species, 'test')
        ids = frame.iloc[query].id
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(row) for row in pack[2]])
        after = ranking(pack, retrieved[:, :9], truth, evidence, chosen)
        mask = test.species == species
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(
            pd.Series([' '.join(row) for row in after], index=ids))
        result['test_first_changes'] = int((after[:, 0] != pack[2][:, 0]).sum())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', default='leopard', choices=SPECIES)
    args = parser.parse_args()
    species = args.species
    FOLDER.mkdir(exist_ok=True)
    train, test, frame, x = load()
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species'][species]
    previous = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species'][species]['setting']
    base = pd.read_csv(ROOT / BASE)
    output = base.copy()
    report = process(train, test, frame, x, species, prior, previous, output)
    verify_submission(output, test, train)
    assert set(train.id).isdisjoint(output.id)
    filename = BASE if output.equals(base) else f'submission_descriptor_search_{species}.csv'
    if filename != BASE:
        output.to_csv(ROOT / filename, index=False)
    (ROOT / f'descriptor_search_results_{species}.json').write_text(json.dumps(
        {'recommendation': filename, 'rows': len(output), 'species': {species: report}}, indent=2) + '\n')
    print(filename, len(output), 'verified rows', flush=True)


if __name__ == '__main__':
    main()
