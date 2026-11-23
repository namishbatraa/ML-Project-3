"""Regularized cross-view descriptor alignment learned from gallery identities."""
import numpy as np
from scipy.linalg import eigh, svd

from appearance_stress import stress_split
from identity_likelihood import viewpoint_groups
from wildlife import ROOT, load, normalize


def canonical_projection(left, right, ridge):
    left_u, la, left_v = svd(left, full_matrices=False, check_finite=False)
    right_u, lb, right_v = svd(right, full_matrices=False, check_finite=False)
    dl = np.sqrt(la * la + ridge)
    dr = np.sqrt(lb * lb + ridge)
    correlation = (la / dl)[:, None] * (left_u.T @ right_u) * (lb / dr)[None, :]
    u, s, v = svd(correlation, full_matrices=False, check_finite=False)
    keep = min(80, len(s) - 1)
    weights = np.sqrt(s[:keep])
    return (left_v.T / dl) @ (u[:, :keep] * weights), (right_v.T / dr) @ (v[:keep].T * weights)


def gallery_projection(x, y):
    mean = x.mean(axis=0)
    centered = x - mean
    residual = centered.copy()
    for identity in np.unique(y):
        mask = y == identity
        residual[mask] -= centered[mask].mean(axis=0)
    eig, basis = eigh(residual.T @ residual / len(x), check_finite=False)
    eig = np.maximum(eig, 0)
    # Shrink the full metric, including low-variance dimensions.
    return mean, basis / np.sqrt(eig + .8 * eig.mean())


def view_affinity(x, gallery, queries, labels, views):
    labels = labels[gallery]
    names = np.unique(labels)
    g, q = normalize(x[gallery]), normalize(x[queries])
    center, transform = gallery_projection(g, labels)
    g, q = normalize((g - center) @ transform), normalize((q - center) @ transform)
    gv = viewpoint_groups(views[gallery])
    qv = viewpoint_groups(views[queries])
    linear = q @ g.T
    base = np.stack([linear[:, labels == name].max(axis=1) for name in names], axis=1)

    poses = {}
    for pose in np.unique(gv):
        mask = gv == pose
        if mask.sum() < 20:
            continue
        ids = np.unique(labels[mask])
        vectors = normalize(np.stack([g[mask & (labels == identity)].mean(axis=0) for identity in ids]))
        poses[pose] = ids, vectors

    scores = [np.full_like(base, np.nan) for _ in range(2)]
    for origin in np.unique(qv):
        if origin not in poses:
            continue
        q_mask = np.flatnonzero(qv == origin)
        a, va = poses[origin]
        for dest, (b, vb) in poses.items():
            if dest == origin:
                continue
            common, ia, ib = np.intersect1d(a, b, return_indices=True)
            if len(common) < 24:
                continue
            ac, bc = va[ia].mean(axis=0), vb[ib].mean(axis=0)
            ax, bx = va[ia] - ac, vb[ib] - bc
            for output, ridge in zip(scores, (.6, 3.)):
                p, r = canonical_projection(ax, bx, ridge)
                dest_scores = normalize((q[q_mask] - ac) @ p) @ normalize((vb - bc) @ r).T
                index = np.ix_(q_mask, np.searchsorted(names, b))
                output[index] = np.fmax(output[index], dest_scores)
    return names, base, np.stack(scores, axis=2)


def main():
    train, _, frame, x = load()
    raw = np.load(ROOT / 'cosine.npy', mmap_mode='r')
    labels = frame.identity.to_numpy()
    views = frame.viewpoint.fillna('missing').to_numpy()
    for species in ('hyena', 'leopard'):
        g, q = stress_split(train, species, raw)
        names, metric, scores = view_affinity(x, g, q, labels, views)
        known = np.isin(labels[q], names)
        shared = ((labels[q, None] == labels[g]) & (views[q, None] == views[g])).any(axis=1)
        # The calibrator can use the raw score. This standalone comparison
        # checks whether the new signal is useful before integrating it.
        for name, values in [('metric', metric), ('bridge', np.nan_to_num(scores[:, :, 0], nan=-1)),
                             ('bridge+metric', metric + .15 * np.nan_to_num(scores[:, :, 0]))]:
            rank = np.argsort(-values, axis=1)[:, :5]
            ap = ((names[rank] == labels[q, None]) / np.arange(1, 6)).sum(axis=1)
            print(species, name, f'known={ap[known].mean():.4f}',
                  f'cross_view={ap[known & ~shared].mean():.4f}', flush=True)


if __name__ == '__main__':
    main()
