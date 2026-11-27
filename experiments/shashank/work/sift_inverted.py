"""Independent retrieval from visual words and local descriptor signatures."""
import argparse

import numpy as np
from scipy.sparse import csr_matrix, load_npz, save_npz
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize

from appearance_stress import stress_split
from sift_vlad import root_sift
from verify_query_rank import blocks
from wildlife import DATA, ROOT, load


WORDS = 256
BITS = 8
TABLES = 3
HASH_SIZE = 1 << BITS


def read_descriptors(image, is_train):
    partition = 'train' if is_train else 'test'
    return np.load(DATA / f'sift_features_{partition}.npz' / f'{image}_desc.npy')


def build_index(train, frame, species):
    path = ROOT / f'sift_inverted_{species}.npz'
    if path.exists():
        return load_npz(path)
    pool = frame[frame.species == species]
    rng = np.random.default_rng(66127)
    sample = []
    for index, image in pool.id.items():
        if index >= len(train):
            break
        desc = read_descriptors(image, True)
        if len(desc):
            choice = rng.choice(len(desc), min(28, len(desc)), replace=False)
            sample.append(desc[choice])
    sample = root_sift(np.concatenate(sample))
    pca = PCA(n_components=32, random_state=66127).fit(sample)
    words = MiniBatchKMeans(n_clusters=WORDS, batch_size=4096, n_init=1, max_iter=35,
                            max_no_improvement=16, random_state=66127).fit(pca.transform(sample))
    directions = rng.normal(size=(32, TABLES * BITS)).astype(np.float32)
    shifts = 1 << np.arange(BITS)
    print(species, 'descriptor vocabulary fitted', flush=True)

    rows, columns = [], []
    for row, (index, image) in enumerate(pool.id.items()):
        desc = read_descriptors(image, index < len(train))
        if not len(desc):
            continue
        projected = pca.transform(root_sift(desc))
        codes = words.predict(projected)
        residual = projected - words.cluster_centers_[codes]
        signs = (residual @ directions > 0).reshape(len(desc), TABLES, BITS)
        signatures = signs @ shifts
        packed = (np.arange(TABLES) * WORDS + codes[:, None]) * HASH_SIZE + signatures
        unique = np.unique(packed)
        rows.append(np.full(len(unique), row, dtype=np.int32))
        columns.append(unique.astype(np.int32))
    row, column = np.concatenate(rows), np.concatenate(columns)
    freq = np.bincount(column, minlength=TABLES * WORDS * HASH_SIZE)
    idf = np.minimum(np.log1p(len(pool) / np.maximum(freq, 1)), 7.).astype(np.float32)
    # Binary term frequency limits the influence of repetitive background texture.
    index = normalize(csr_matrix((idf[column], (row, column)), shape=(len(pool), len(freq))))
    save_npz(path, index)
    print(species, 'indexed', len(pool), 'sightings', flush=True)
    return index


def nearest(index, rows, cols, k):
    gallery = index[cols].T.tocsr()
    results, values = [], []
    for start in range(0, len(rows), 128):
        scores = (index[rows[start:start+128]] @ gallery).toarray()
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        sim = np.take_along_axis(scores, top, axis=1)
        order = np.argsort(-sim, axis=1)
        results.append(cols[np.take_along_axis(top, order, axis=1)])
        values.append(np.take_along_axis(sim, order, axis=1))
    return np.concatenate(results), np.concatenate(values)


def audit(train, frame, species, index):
    pool = np.flatnonzero(frame.species.to_numpy() == species)
    local = np.full(len(frame), -1)
    local[pool] = np.arange(len(pool))
    raw = np.load(ROOT / 'cosine.npy', mmap_mode='r')
    gallery, queries = stress_split(train, species, raw)
    top, score = nearest(index, local[queries], local[gallery], 30)
    top = pool[top]
    labels = frame.identity.to_numpy()
    known = np.isin(labels[queries], labels[gallery])
    honest = labels[top] == labels[queries, None]
    with np.load(ROOT / f'engineered_cache/{species}_stress_gallery.npz') as records:
        bounds = blocks(records)
        assert np.array_equal(records['query'][bounds[:-1]], queries)
        covered = np.array([records['y'][a:b].any() for a, b in zip(bounds[:-1], bounds[1:])])
    print(species, 'known queries', int(known.sum()), 'existing shortlist hits', int((covered & known).sum()), flush=True)
    for cutoff in (1, 5, 10, 30):
        has_hit = honest[:, :cutoff].any(axis=1) & known
        rescued = has_hit & ~covered
        print(f'  local top {cutoff}: {has_hit.sum()} hits, {rescued.sum()} outside old shortlist', flush=True)
    np.savez_compressed(ROOT / f'sift_inverted_audit_{species}.npz', queries=queries, gallery=gallery,
                        candidates=top, similarity=score, known=known, existing_hit=covered, local_correct=honest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=('hyena', 'leopard'), default='leopard')
    args = parser.parse_args()
    train, _, frame, _ = load()
    audit(train, frame, args.species, build_index(train, frame, args.species))


if __name__ == '__main__':
    main()
