"""Class-balanced kernel regression with cross-view evidence and uncertainty."""
import json

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from catalog_counterfactual import SECONDARY
from collaborative_ranker import SIGNALS, run
from gallery_metric_modes import TEST_LIKE_SEED, gallery_space
from identity_likelihood import viewpoint_groups
from latest_portfolio_forecasts import CACHE as BASE, REFERENCE, prepare
from pose_rank_pipeline import read
from retrieval_refinement import SPLITS
from sift_query_links import catalog_split
from wildlife import ROOT, load, normalize


CACHE = ROOT / 'view_kernel_evidence_cache'


def map_coordinates(gallery, query, labels, vg, vq):
    """Remove viewpoint offsets estimated by comparing the same animals."""
    count = np.bincount(labels)
    mean = np.zeros((len(count), gallery.shape[1]), dtype=np.float32)
    np.add.at(mean, labels, gallery)
    mean /= count[:, None]
    residual = gallery - mean[labels]
    weight = 1. / np.sqrt(count[labels])
    corrected_g, corrected_q = gallery.copy(), query.copy()
    for v in np.unique(vg):
        m = vg == v
        offset = weight[m] @ residual[m] / (weight[m].sum() + 12.)
        corrected_g[m] -= offset
        corrected_q[vq == v] -= offset
    return normalize(corrected_g), normalize(corrected_q)


def kernel(a, b, aw, bw, va, vb):
    linear = aw @ bw.T
    raw = a @ b.T
    pose = va[:, None] == vb
    # A shared kernel retains cross-view coverage. A smaller same-view
    # component models signals that recur only within a viewpoint.
    pooled = .28 * linear + .18 * np.exp(1.7 * (raw - 1.)) + .38 * np.exp(3.6 * (linear - 1.))
    return (pooled + .16 * np.exp(7. * (linear - 1.)) * pose).astype(np.float32)


def regression(train_kernel, observation_kernel, labels):
    counts = np.bincount(labels)
    n = len(counts)
    indicator = np.eye(n, dtype=np.float32)[labels]
    scores = []
    for ridge in (.24, .95):
        matrix = train_kernel.copy()
        matrix.flat[::len(matrix) + 1] += ridge * np.clip((counts[labels] / np.median(counts)) ** .4, .55, 3.)
        factor = cho_factor(matrix, lower=True, overwrite_a=True, check_finite=False)
        inverse = cho_solve(factor, indicator, check_finite=False)
        raw = observation_kernel @ inverse
        # Normalize the amount of class evidence captured by the kernel.
        # This shrinks large identities when many examples are redundant.
        effective = np.maximum((indicator * inverse).sum(axis=0), .08)
        reliability = raw / effective ** .32
        scores.extend([raw, reliability])
    return scores


def retrieve(train, frame, features, species, seed):
    gallery, query = catalog_split(train, frame, species, seed)
    path = CACHE / f'{species}_{seed}.npz'
    if path.exists():
        result = read(path)
        assert np.array_equal(result['query'], query)
        return result
    names, classes = np.unique(frame.iloc[gallery].identity.to_numpy(), return_inverse=True)
    view = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    gv, qv = view[gallery], view[query]
    g, q = gallery_space(features, gallery, query, classes)
    g, q = map_coordinates(g, q, classes, gv, qv)
    a, b = normalize(features[gallery]), normalize(features[query])
    base = kernel(a, a, g, g, gv, gv)
    observation = kernel(b, a, q, g, qv, gv)
    scores = regression(base, observation, classes)
    count = np.bincount(classes)
    start = np.r_[0, count.cumsum()[:-1]]
    order = np.argsort(classes, kind='stable')
    local = np.maximum.reduceat((q @ g.T)[:, order], start, axis=1)
    observed = np.maximum.reduceat((qv[:, None] == gv)[:, order], start, axis=1)
    result = {'query': query, 'names': names.astype(str), 'X': np.stack([*scores, local], axis=2),
              'observed': observed}
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(path, **result)
    return result


def diagnostic(train, frame, x, species, seed):
    data = retrieve(train, frame, x, species, seed)
    archive = read(BASE / f'{species}_{seed}.npz')
    assert np.array_equal(data['query'], archive['query'])
    known = archive['known']
    labels = archive['target']
    missed = known & ~(archive['before'] == labels[:, None]).any(axis=1)
    ranks = np.argsort(-data['X'], axis=1, kind='stable')[:, :5]
    hits = (data['names'][ranks] == labels[:, None, None]).any(axis=1)
    result = {'missing_from_baseline_top5': int(missed.sum()),
              'recovered_by_channel': hits[missed].sum(axis=0).tolist()}
    print(species, seed, result, flush=True)
    return result


if __name__ == '__main__':
    train, test, frame, x = load()
    prepare(train, frame, x)
    SIGNALS['view_kernel_evidence'] = (retrieve, (0, 1, 2, 3, 4))
    result = {}
    for species, dev in SPLITS.items():
        checks = (TEST_LIKE_SEED, SECONDARY[species])
        result[species] = {s: diagnostic(train, frame, x, species, s) for s in checks}
        run(train, test, frame, x, species, (*dev, *checks), 'view_kernel_evidence', archive=BASE,
            reference=REFERENCE)
    (ROOT / 'view_kernel_evidence_audit.json').write_text(json.dumps(result, indent=2) + '\n')
