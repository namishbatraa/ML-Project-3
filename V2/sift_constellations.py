"""Retrieve potential matches from the geometry of supplied SIFT keypoints."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, load_npz, save_npz
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize

from gallery_metric_modes import split_for
from hard_example_training import hard_split
from known_identity_head import novelty_fitting, score
from pose_rank_pipeline import verify_submission
from retrieval_refinement import BASE, SPECIES, SPLITS, prepare
from run_listwise import CALIBRATION, CONFIRMATION
from sift_inverted import read_descriptors
from sift_vlad import root_sift
from viewpoint_transfer import order
from wildlife import DATA, ROOT, load


WORDS = 72
PAIR_SPACE = 4 * WORDS * WORDS
HASH_SPACE = 1 << 19
CACHED = ROOT / 'sift_constellation_cache'


def local_codes(points, words):
    _, keep = np.unique(np.round(points, 2), axis=0, return_index=True)
    if len(keep) < 4:
        return np.empty(0, dtype=np.int64)
    points, words = points[keep], words[keep]
    distances, nn = cKDTree(points).query(points, k=min(7, len(points)))
    first = nn[:, 1:]
    scale = np.maximum(np.median(distances[:, -1]), 1e-3)
    relative = np.digitize(distances[:, 1:] / scale, [.35, .70, 1.10])
    word = words[:, None]
    other = words[first]
    pair_codes = 4 * (WORDS * np.minimum(word, other) + np.maximum(word, other)) + relative

    triples = []
    for a, b in ((0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 5)):
        if b >= first.shape[1]:
            continue
        u = points[first[:, a]] - points
        v = points[first[:, b]] - points
        angle = np.einsum('ij,ij->i', u, v) / np.maximum(distances[:, a + 1] * distances[:, b + 1], 1e-8)
        angle_bins = np.digitize(angle, [-.65, -.2, .2, .6, .9])
        ratio = distances[:, a + 1] / np.maximum(distances[:, b + 1], 1e-4)
        side_ratio = np.digitize(ratio, [.45, .72])
        lo, hi = np.minimum(other[:, a], other[:, b]), np.maximum(other[:, a], other[:, b])
        signature = (WORDS * (WORDS * words + lo) + hi) * 18 + 3 * angle_bins + side_ratio
        triples.append(PAIR_SPACE + (signature * 1299709) % HASH_SPACE)
    return np.unique(np.concatenate([pair_codes.ravel(), *triples]))


def build_index(train, frame, species):
    path = CACHED / f'{species}.npz'
    if path.exists():
        return load_npz(path)
    pool = frame[frame.species == species]
    rng = np.random.default_rng(524713)
    samples = []
    for i, name in pool.id.items():
        if i >= len(train):
            break
        desc = read_descriptors(name, True)
        if len(desc):
            samples.append(desc[rng.choice(len(desc), min(len(desc), 23), replace=False)])
    sample = root_sift(np.concatenate(samples))
    project = PCA(n_components=28, random_state=148).fit(sample)
    vocabulary = MiniBatchKMeans(n_clusters=WORDS, max_iter=30, batch_size=4096,
                                 random_state=148, n_init=2).fit(project.transform(sample))
    print(species, 'local vocabulary learned', flush=True)
    rows, columns = [], []
    for row, (i, name) in enumerate(pool.id.items()):
        labeled = i < len(train)
        desc = read_descriptors(name, labeled)
        if len(desc) < 4:
            continue
        partition = 'train' if labeled else 'test'
        coords = np.load(DATA / f'sift_features_{partition}.npz' / f'{name}_xy.npy')
        assert len(desc) == len(coords)
        words = vocabulary.predict(project.transform(root_sift(desc)))
        codes = local_codes(coords, words.astype(np.int64))
        if len(codes):
            rows.append(np.full(len(codes), row, dtype=np.int32))
            columns.append(codes.astype(np.int32))
    columns, rows = np.concatenate(columns), np.concatenate(rows)
    width = PAIR_SPACE + HASH_SPACE
    n_train = int((pool.index < len(train)).sum())
    hits = np.bincount(columns[rows < n_train], minlength=width)
    rarity = np.log1p(n_train / np.maximum(hits, 1)).astype(np.float32)
    index = csr_matrix((rarity[columns], (rows, columns)), shape=(len(pool), width))
    save_npz(path, index)
    print(species, len(rows), 'spatial SIFT features indexed', flush=True)
    return index


def retrieve(index, gallery, query, labels):
    names, identities = np.unique(labels[gallery], return_inverse=True)
    sort = np.argsort(identities, kind='stable')
    identity_sizes = np.bincount(identities)
    starts = np.r_[0, identity_sizes.cumsum()[:-1]]
    variants = []
    for left, right in ((0, PAIR_SPACE), (PAIR_SPACE, index.shape[1])):
        a = normalize(index[gallery[sort], left:right]).T.tocsr()
        b = normalize(index[query, left:right])
        parts = []
        for start in range(0, len(query), 128):
            raw = (b[start:start+128] @ a).toarray()
            parts.append(np.maximum.reduceat(raw, starts, axis=1))
        variants.append(np.concatenate(parts))
    pair, triangle = variants
    scores = np.stack([pair, triangle, .42 * pair + .58 * triangle], axis=2)
    return {'names': names.astype(str), 'scores': scores, 'observed': np.ones(pair.shape, dtype=bool)}


def run_species(train, test, frame, x, species, prior, current, output):
    gallery_index = build_index(train, frame, species)
    pool = np.full(len(frame), -1, dtype=int)
    species_rows = frame.species.to_numpy() == species
    pool[species_rows] = np.arange(gallery_index.shape[0])
    labels = frame.identity.to_numpy()
    novelty = novelty_fitting(train, frame, x) if species == 'hyena' else None
    unchanged = (0, 0., 'all')
    grid = [unchanged, *((column, w, 'all') for column in (0, 1, 2) for w in (.15, .30, .5))]
    audit = {}
    for seed in SPLITS[species]:
        pack = prepare(train, frame, x, species, seed, prior, current, novelty)
        gallery, query = (hard_split(train, frame, species, seed, 'view')
                          if species == 'hyena' and seed == SPLITS['hyena'][-1] else split_for(train, frame, species, seed))
        assert np.array_equal(pack[1]['query'], query)
        matrices = retrieve(gallery_index, pool[gallery], pool[query], labels[species_rows])
        if seed == CALIBRATION:
            frozen = max(grid, key=lambda candidate: score(pack[0], order(pack, matrices, candidate))['all'])
        original = pack[2]
        after = order(pack, matrices, frozen)
        estimated = matrices['names'][np.argsort(-matrices['scores'][:, :, 2], axis=1)[:, :5]]
        ap = ((estimated == labels[query, None]) / np.arange(1, 6)).sum(axis=1)
        result = {'baseline': score(pack[0], original), 'candidate': score(pack[0], after),
                  'standalone_known': float(ap[~pack[1]['novel']].mean())}
        audit[str(seed)] = result
        print(species, seed, frozen, result, flush=True)
    accepted = frozen != unchanged and all(v['candidate']['all'] > v['baseline']['all'] for v in audit.values())
    result = {'selected': accepted, 'setting': frozen, 'validation': audit}
    if accepted:
        seed = 'test'
        pack = prepare(train, frame, x, species, seed, prior, current, novelty)
        gallery, query = split_for(train, frame, species, seed)
        assert np.array_equal(query, pack[1]['query'])
        matrices = retrieve(gallery_index, pool[gallery], pool[query], labels[species_rows])
        ids = frame.iloc[query].id
        expected = output.set_index('id').loc[ids, 'predictions']
        assert np.array_equal(expected, [' '.join(row) for row in pack[2]])
        after = order(pack, matrices, frozen)
        mask = test.species == species
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(
            pd.Series([' '.join(row) for row in after], index=ids))
        result['top1_changes'] = int((after[:, 0] != pack[2][:, 0]).sum())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPECIES)
    args = parser.parse_args()
    CACHED.mkdir(exist_ok=True)
    train, test, frame, features = load()
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species']
    base = pd.read_csv(ROOT / BASE)
    output = base.copy()
    reports = {sp: run_species(train, test, frame, features, sp, prior[sp], current[sp]['setting'], output)
               for sp in ((args.species,) if args.species else SPECIES)}
    verify_submission(output, test, train)
    suffix = f'_{args.species}' if args.species else ''
    name = BASE if output.equals(base) else f'submission_sift_constellations{suffix}.csv'
    if name != BASE:
        output.to_csv(ROOT / name, index=False)
    (ROOT / f'sift_constellation_results{suffix}.json').write_text(json.dumps(
        {'recommendation': name, 'rows': len(output), 'species': reports}, indent=2) + '\n')


if __name__ == '__main__':
    main()
