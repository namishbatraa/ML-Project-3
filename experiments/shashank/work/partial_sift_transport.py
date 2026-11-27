"""Compare SIFT texture distributions using partially matched descriptor mass."""
import argparse

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA

from collaborative_gallery import audit
from gallery_metric_modes import TEST_LIKE_SEED
from identity_likelihood import viewpoint_groups
from local_match_audit import points_for
from pose_rank_pipeline import read
from retrieval_refinement import SPLITS
from sift_inverted import read_descriptors
from sift_query_links import catalog_split
from sift_vlad import root_sift
from verify_query_rank import PairEvidence
from wildlife import ROOT, load, normalize


CACHE = ROOT / 'partial_sift_transport_cache'


def dictionary(items, gallery_size):
    rng = np.random.default_rng(48501)
    samples = [x[rng.choice(len(x), min(16, len(x)), replace=False)]
               for x, _ in items[:gallery_size] if len(x)]
    samples = np.concatenate(samples)
    if len(samples) > 48000:
        samples = samples[rng.choice(len(samples), 48000, replace=False)]
    pca = PCA(n_components=24, random_state=80116).fit(samples)
    scale = (pca.explained_variance_ / np.median(pca.explained_variance_))**.27
    centers = MiniBatchKMeans(n_clusters=36, n_init=2, batch_size=2048, random_state=9751)
    centers.fit(pca.transform(samples) / scale)
    return pca, scale, centers


def summarize(descriptors, xy, model):
    pca, scale, codebook = model
    shape = codebook.cluster_centers_.shape
    weight = np.zeros(shape[0], dtype=np.float32)
    centers = np.zeros(shape, dtype=np.float32)
    position = weight.copy()
    if not len(descriptors):
        return centers, weight, position
    projected = pca.transform(descriptors) / scale
    component = codebook.predict(projected)
    lo, hi = np.quantile(xy, (.05, .95), axis=0)
    point = (xy - lo) / np.maximum(hi - lo, 1.)
    radius = np.minimum(np.linalg.norm(point - .5, axis=1), .85)
    np.add.at(weight, component, 1)
    np.add.at(centers, component, projected)
    np.add.at(position, component, radius)
    count = np.maximum(weight, 1.)
    return (centers / count[:, None], weight, position / count)


def transport(x, y, a, b, left, right):
    valid = (a[:, :, None] > 0.) & (b[:, None, :] > 0.)
    # Descriptor means represent the patches that actually occur in a
    # sighting. A weak radial constraint discourages moving all mass from
    # the center of one keypoint cloud to the edge of another.
    xx = np.einsum('bid,bid->bi', x, x)[:, :, None]
    yy = np.einsum('bid,bid->bi', y, y)[:, None, :]
    cost = (xx + yy - 2 * (x @ y.transpose(0, 2, 1))) / x.shape[2]
    cost = np.maximum(cost, 0.) + .075 * np.abs(left[:, :, None] - right[:, None, :])
    k = np.where(valid, np.exp(-np.minimum(cost / .083, 60.)), 0.)
    u, v = a.copy(), b.copy()
    # Unbalanced entropic transport can leave unmatched keypoints behind.
    for _ in range(8):
        u = (a / np.maximum((k @ v[:, :, None])[:, :, 0], 1e-14))**.69
        v = (b / np.maximum((k.transpose(0, 2, 1) @ u[:, :, None])[:, :, 0], 1e-14))**.69
    coupling = k * u[:, :, None] * v[:, None, :]
    agreement = (coupling * np.exp(-cost / .23)).sum(axis=(1, 2))
    minimum_a = np.max(np.where(valid, np.exp(-cost / .15), 0.), axis=2)
    minimum_b = np.max(np.where(valid, np.exp(-cost / .15), 0.), axis=1)
    nearest = np.sqrt((minimum_a * a).sum(axis=1) * (minimum_b * b).sum(axis=1))
    return agreement, nearest


def retrieve(train, frame, features, species, seed):
    del features
    gallery, query = catalog_split(train, frame, species, seed)
    file = CACHE / f'{species}_{seed}.npz'
    if file.exists():
        result = read(file)
        assert np.array_equal(result['query'], query)
        return result
    names, labels = np.unique(frame.iloc[gallery].identity.to_numpy(), return_inverse=True)
    ids = np.r_[gallery, query]
    items = []
    for i, identifier in zip(ids, frame.iloc[ids].id):
        known = i < len(train)
        items.append((root_sift(read_descriptors(identifier, known)), points_for(identifier, known)))
    model = dictionary(items, len(gallery))
    desc, hist, radius = (np.stack(values).astype(np.float32)
                          for values in zip(*(summarize(x, p, model) for x, p in items)))
    del items

    # Different texture channels propose pairs before the more expensive
    # distribution comparison. Include global nearest neighbors as well.
    split = len(gallery)
    weights = hist**.62
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-7)
    normalized = normalize(np.sqrt(weights))
    texture = normalized[split:] @ normalized[:split].T
    residual = (desc - model[2].cluster_centers_[None, :, :]) * weights[:, :, None]**.42
    pooled = normalize(residual.reshape(len(ids), -1))
    patches = pooled[split:] @ pooled[:split].T
    extractor = PairEvidence(frame, species)
    raw = np.asarray(extractor.raw[np.ix_(query, gallery)])
    white = np.asarray(extractor.white[np.ix_(extractor.local[query], extractor.local[gallery])])
    support = np.zeros(raw.shape, dtype=bool)
    for values, width in ((texture, 30), (patches, 42), (raw, 16), (white, 22)):
        indices = np.argpartition(-values, width - 1, axis=1)[:, :width]
        np.put_along_axis(support, indices, True, axis=1)
    support &= (hist[split:].sum(axis=1) > 0.)[:, None] & (hist[:split].sum(axis=1) > 0.)[None, :]
    rows, columns = np.where(support)
    scores = np.full((len(query), len(names), 5), -.50, dtype=np.float32)
    for start in range(0, len(rows), 2048):
        r, c = rows[start:start+2048], columns[start:start+2048]
        j = r + split
        a, b = transport(desc[j], desc[c], weights[j], weights[c], radius[j], radius[c])
        coarse = .73 * patches[r, c] + .27 * texture[r, c]
        global_ = .65 * white[r, c] + .35 * raw[r, c]
        blend = .34 * a + .24 * b + .42 * coarse
        channels = (a, b, coarse, blend, .61 * global_ + .39 * blend)
        for k, values in enumerate(channels):
            np.maximum.at(scores[:, :, k], (r, labels[c]), values)
    views = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    observed = np.stack([(views[query, None] == views[gallery][labels == i]).any(axis=1)
                         for i in range(len(names))], axis=1)
    result = {'query': query, 'names': names.astype(str), 'X': scores, 'observed': observed}
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(file, **result)
    print(species, seed, len(rows), 'distribution comparisons', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPLITS, default='leopard')
    args = parser.parse_args()
    t, _, f, x = load()
    for seed in (TEST_LIKE_SEED, SPLITS[args.species][-1]):
        audit(args.species, seed, retrieve(t, f, x, args.species, seed))
