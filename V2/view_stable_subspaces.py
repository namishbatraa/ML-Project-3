"""Learn identity directions that agree across gallery viewpoints."""
import argparse

import numpy as np
from scipy.linalg import eigh
from sklearn.utils.extmath import randomized_svd

from collaborative_gallery import audit
from gallery_metric_modes import TEST_LIKE_SEED
from identity_likelihood import viewpoint_groups
from pose_rank_pipeline import read
from retrieval_refinement import SPLITS
from sift_query_links import catalog_split
from wildlife import ROOT, load, normalize


CACHE = ROOT / 'view_stable_subspaces_cache'
POSES = ('left', 'right', 'front', 'back')


def summarize(g, code, view, number):
    total = np.zeros((number, g.shape[1]), dtype=np.float32)
    np.add.at(total, code, g)
    sizes = np.bincount(code, minlength=number)
    centers = total / sizes[:, None]
    # Balanced centering keeps an animal with many sightings from setting
    # the population mean for an entire viewpoint.
    overall = centers.mean(axis=0)
    by_view = []
    for pose in POSES:
        take = view == pose
        count = np.bincount(code[take], minlength=number)
        values = np.zeros_like(total)
        np.add.at(values, code[take], g[take])
        values = values / np.maximum(count[:, None], 1.)
        real = count != 0
        if real.any():
            center = overall + (values[real].mean(axis=0) - overall) * (real.sum() / (real.sum() + 34.))
            values[real] -= center
        by_view.append((values.astype(np.float32), count))
    return centers, overall, by_view


def covariances(z, ids, means, profiles):
    contrast = z - means[ids]
    number = np.bincount(ids)
    weight = (1. / np.sqrt(number[ids])).astype(np.float32)
    same = (contrast.T * weight) @ contrast / weight.sum()
    means = means - means.mean(axis=0)
    across = (means.T @ means / len(means)).astype(np.float32)
    matrices = {}
    pooled = np.zeros_like(across)
    total = 0.
    for i, (a, na) in enumerate(profiles):
        for j, (b, nb) in enumerate(profiles[:i]):
            use = (na > 0) & (nb > 0)
            n = use.sum()
            if n < 12:
                continue
            reliability = np.minimum(np.sqrt(na[use] * nb[use] / (na[use] + nb[use])), 1.85).astype(np.float32)
            between = (a[use].T * reliability) @ b[use] / reliability.sum()
            between = .5 * (between + between.T)
            matrices[(POSES[j], POSES[i])] = (between, n)
            pooled += min(n, 130) * between
            total += min(n, 130)
    if total > 0:
        pooled /= total
    else:
        pooled = across.copy()
    return same, across, pooled, matrices


def projection(within):
    spread, basis = eigh(within, check_finite=False)
    rho = 1.25 * np.mean(np.maximum(spread, 0.))
    return basis / np.sqrt(np.maximum(spread, 0.) + max(float(rho), 1e-8))


def stable_axes(sphering, stable, power, size):
    joint = sphering.T @ stable @ sphering
    strength, axis = eigh(joint, check_finite=False)
    use = np.arange(max(0, len(axis) - size), len(axis))
    weight = np.maximum(strength[use], 0.)
    weight = (weight + .24 * np.mean(weight) + 1e-7)**power
    return sphering @ (axis[:, use] * weight)


def coordinates(g, q):
    # A diagonal variance floor preserves informative low-variance
    # coordinates before estimating metric directions from identity means.
    center = g.mean(axis=0)
    variance = g.std(axis=0)
    spread = np.maximum(variance, max(np.median(variance) * .68, 1e-7))
    a, b = (g - center) / spread**.62, (q - center) / spread**.62
    _, _, basis = randomized_svd(a, n_components=min(420, min(a.shape) - 1), n_iter=4, random_state=7363)
    return (a @ basis.T).astype(np.float32), (b @ basis.T).astype(np.float32)


def view_embedding(g, q, ids, gv, n):
    g, q = coordinates(g, q)
    centers, _, views = summarize(g, ids, gv, n)
    within, between, shared, _ = covariances(g, ids, centers, views)
    transform = stable_axes(projection(within), .42 * between + .58 * shared, .28, 290)
    return normalize(g @ transform), normalize(q @ transform)


def build_subspaces(g, q, ids, gv, qv, n):
    g, q = coordinates(g, q)
    centers, _, views = summarize(g, ids, gv, n)
    within, between, shared, by_pair = covariances(g, ids, centers, views)
    whitening = projection(within)
    baseline = normalize(q @ whitening) @ normalize(g @ whitening).T
    first = stable_axes(whitening, between * .52 + shared * .48, .26, 310)
    second = stable_axes(whitening, between * .25 + shared * .75, .32, 245)
    common, extreme = [normalize(q @ w) @ normalize(g @ w).T for w in (first, second)]
    alternative = extreme.copy()
    for (a, b), (estimate, count) in by_pair.items():
        local = count / (count + 115.)
        signal = .20 * between + .80 * ((1. - local) * shared + local * estimate)
        transform = stable_axes(whitening, signal, .32, 240)
        for origin, dest in ((a, b), (b, a)):
            qi, gi = np.flatnonzero(qv == origin), np.flatnonzero(gv == dest)
            if len(qi) and len(gi):
                alternative[np.ix_(qi, gi)] = normalize(q[qi] @ transform) @ normalize(g[gi] @ transform).T
    return (baseline, common, extreme, alternative, .55 * baseline + .29 * common + .16 * alternative)


def retrieve(train, frame, features, species, seed):
    gallery, query = catalog_split(train, frame, species, seed)
    path = CACHE / f'{species}_{seed}.npz'
    if path.exists():
        saved = read(path)
        assert np.array_equal(saved['query'], query)
        return saved
    names, codes = np.unique(frame.iloc[gallery].identity.to_numpy(), return_inverse=True)
    view = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    gv, qv = view[gallery], view[query]
    options = build_subspaces(normalize(features[gallery]), normalize(features[query]), codes, gv, qv, len(names))
    sorted_ = np.argsort(codes, kind='stable')
    breaks = np.r_[0, np.bincount(codes).cumsum()[:-1]]
    values = np.stack([np.maximum.reduceat(a[:, sorted_], breaks, axis=1) for a in options], axis=2)
    seen = np.stack([(qv[:, None] == gv[codes == i]).any(axis=1) for i in range(len(names))], axis=1)
    result = {'query': query, 'names': names.astype(str), 'X': values.astype(np.float32), 'observed': seen}
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(path, **result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPLITS, default='leopard')
    args = parser.parse_args()
    train, _, frame, x = load()
    for seed in (TEST_LIKE_SEED, SPLITS[args.species][-1]):
        audit(args.species, seed, retrieve(train, frame, x, args.species, seed))
