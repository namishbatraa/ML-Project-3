"""Check regularized linear alignment of gallery and query descriptors."""
import json

import numpy as np
from scipy.linalg import eigh

from gallery_metric_modes import gallery_space, split_for
from identity_likelihood import viewpoint_groups
from wildlife import ROOT, load, normalize


def covariance(x, reg):
    centered = x - x.mean(axis=0)
    return centered.T @ centered / len(centered) + np.eye(x.shape[1], dtype=x.dtype) * reg


def matrix_power(matrix, power):
    eig, vectors = eigh(matrix, check_finite=False)
    return (vectors * np.maximum(eig, 1e-7)**power) @ vectors.T


def align(reference, cohort, shrink=.65):
    # A symmetric linear map transports the regularized query covariance
    # toward the gallery while limiting rotation of identity axes.
    reg = shrink / reference.shape[1]
    a, b = covariance(reference, reg), covariance(cohort, reg)
    root = matrix_power(b, .5)
    inv = matrix_power(b, -.5)
    transport = inv @ matrix_power(root @ a @ root, .5) @ inv
    return (cohort - cohort.mean(axis=0)) @ transport + reference.mean(axis=0)


def scores_by_identity(g, q, labels, ids):
    similarity = normalize(q) @ g.T
    return np.stack([similarity[:, labels == label].max(axis=1) for label in ids], axis=1)


def channels(features, gallery, query, labels, viewpoints):
    reference, cohort = gallery_space(features, gallery, query, labels[gallery])
    aligned = align(reference, cohort)
    ref_views, query_views = viewpoint_groups(viewpoints[gallery]), viewpoint_groups(viewpoints[query])
    pose_aligned = aligned.copy()
    for view in np.unique(query_views):
        a, b = ref_views == view, query_views == view
        if a.sum() >= 60 and b.sum() >= 60:
            pose_aligned[b] = .55 * aligned[b] + .45 * align(reference[a], cohort[b], shrink=1.25)
    ids = np.unique(labels[gallery])
    methods = {'identity metric': cohort, 'mild global alignment': .60 * cohort + .40 * aligned,
               'mild pose alignment': .60 * cohort + .40 * pose_aligned,
               'strong pose alignment': .25 * cohort + .75 * pose_aligned}
    return ids, {method: scores_by_identity(reference, q, labels[gallery], ids) for method, q in methods.items()}


def main():
    train, _, frame, features = load()
    labels = frame.identity.to_numpy()
    views = frame.viewpoint.fillna('missing').to_numpy()
    results = {}
    for species in ('hyena', 'leopard'):
        results[species] = {}
        for seed in (6300, 51901):
            gallery, query = split_for(train, frame, species, seed)
            known = np.isin(labels[query], labels[gallery])
            names, scores = channels(features, gallery, query, labels, views)
            results[species][seed] = {}
            for tag, s in scores.items():
                top = names[np.argsort(-s, axis=1)[:, :5]]
                ap = ((top == labels[query, None]) / np.arange(1, 6)).sum(axis=1)
                results[species][seed][tag] = float(ap[known].mean())
            print(species, seed, results[species][seed], flush=True)
    (ROOT / 'descriptor_alignment_results.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
