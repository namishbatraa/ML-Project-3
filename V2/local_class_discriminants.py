"""Separate confusable gallery identities using their own local discriminant directions."""
import argparse

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit

from appearance_hulls import diverse
from collaborative_gallery import audit
from gallery_match_probability import CACHE as PHOTOS
from gallery_metric_modes import TEST_LIKE_SEED, gallery_space
from identity_likelihood import viewpoint_groups
from pose_rank_pipeline import read
from retrieval_refinement import SPLITS
from sift_query_links import catalog_split
from wildlife import ROOT, load, normalize


CACHE = ROOT / 'local_class_discriminants_cache'


def solve_direction(contrast, delta, ridge):
    """Apply a ridge inverse to a direction without a full-dimensional solve."""
    cov = contrast @ contrast.T
    cov.flat[::len(cov) + 1] += ridge
    lower = cho_factor(cov, lower=True, check_finite=False)
    adjusted = delta - contrast.T @ cho_solve(lower, contrast @ delta, check_finite=False)
    return adjusted / np.maximum(np.linalg.norm(adjusted), 1e-7)


def summaries(g, label, gv, classes):
    result = []
    for c in range(classes):
        take = label == c
        images, views = g[take], gv[take]
        center = images.mean(axis=0)
        kept = diverse(images, views, 22)
        contrast = (images[kept] - center) / np.sqrt(max(len(kept) - 1, 1))
        specific = {}
        for view in np.unique(views):
            if view == 'missing':
                continue
            group = images[views == view]
            coefficient = len(group) / (len(group) + 2.7)
            specific[view] = (1. - coefficient) * center + coefficient * group.mean(axis=0)
        result.append((center, contrast, specific))
    return result


def retrieve(train, frame, features, species, seed):
    gallery, query = catalog_split(train, frame, species, seed)
    path = CACHE / f'{species}_{seed}.npz'
    if path.exists():
        saved = read(path)
        assert np.array_equal(query, saved['query'])
        return saved
    names, classes = np.unique(frame.iloc[gallery].identity.to_numpy(), return_inverse=True)
    observed = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    gv, qv = observed[gallery], observed[query]
    g, q = gallery_space(features, gallery, query, classes)
    count = np.bincount(classes)
    start = np.r_[0, count.cumsum()[:-1]]
    score = (q @ g.T)[:, np.argsort(classes, kind='stable')]
    direct = np.maximum.reduceat(score, start, axis=1)
    photo = read(PHOTOS / f'{species}_{seed}.npz')
    assert np.array_equal(photo['query'], query) and np.array_equal(photo['names'], names)
    chosen = np.zeros(direct.shape, dtype=bool)
    for mat, width in ((direct, 7), (photo['X'][:, :, 2], 5), (photo['X'][:, :, 5], 4)):
        choice = np.argpartition(-mat, width - 1, axis=1)[:, :width]
        np.put_along_axis(chosen, choice, True, axis=1)
    summary = summaries(g, classes, gv, len(names))
    owners, a, b = [], [], []
    for row, mask in enumerate(chosen):
        group = np.flatnonzero(mask)
        l, r = np.triu_indices(len(group), k=1)
        owners.extend([row] * len(l))
        a.extend(group[l].tolist())
        b.extend(group[r].tolist())
    rows, left, right = (np.asarray(v, dtype=np.int32) for v in (owners, a, b))
    key = left * len(names) + right
    ordered = np.argsort(key, kind='stable')
    groups = np.r_[0, np.flatnonzero(np.diff(key[ordered])) + 1, len(ordered)]
    votes = np.zeros((*direct.shape, 3), dtype=np.float32)
    weights = np.zeros_like(direct)
    for begin, end in zip(groups[:-1], groups[1:]):
        linked = ordered[begin:end]
        l, r = left[linked[0]], right[linked[0]]
        sample = rows[linked]
        ml, rl, sl = summary[l]
        mr, rr, sr = summary[r]
        local = np.vstack([rl, rr])
        center = (ml + mr) / 2.
        direction = ml - mr
        a = (q[sample] - center) @ solve_direction(local, direction, .24)
        b = (q[sample] - center) @ solve_direction(local, direction, .075)
        pose_score = a.copy()
        for view in sl.keys() & sr.keys():
            same = qv[sample] == view
            if same.any():
                contrast = sl[view] - sr[view]
                midpoint = (sl[view] + sr[view]) / 2.
                pose_score[same] = .55 * a[same] + .45 * ((q[sample[same]] - midpoint)
                                                          @ solve_direction(local, contrast, .24))
        difference = direct[sample, l] - direct[sample, r]
        # A contrast compares two identity hypotheses. The original
        # nearest-photo margin is an independent confidence cue.
        logit = 12. * np.column_stack([a, b, pose_score]) + 4.5 * difference[:, None]
        p = expit(logit)
        wl = np.exp(5.5 * direct[sample, l])
        wr = np.exp(5.5 * direct[sample, r])
        votes[sample, l] += wr[:, None] * p
        votes[sample, r] += wl[:, None] * (1. - p)
        weights[sample, l] += wr
        weights[sample, r] += wl
    p = votes / np.maximum(weights[:, :, None], 1e-7)
    p = np.where(chosen[:, :, None], p, -.5)
    blend = .61 * direct + .39 * p[:, :, 2]
    seen = np.stack([(qv[:, None] == gv[classes == i]).any(axis=1) for i in range(len(names))], axis=1)
    X = np.concatenate([p, direct[:, :, None], blend[:, :, None]], axis=2).astype(np.float32)
    result = {'query': query, 'names': names.astype(str), 'X': X, 'observed': seen}
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(path, **result)
    print(species, seed, len(groups) - 1, 'confusable identity pairs compared', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPLITS, default='leopard')
    args = parser.parse_args()
    train, _, frame, x = load()
    for seed in (TEST_LIKE_SEED, SPLITS[args.species][-1]):
        audit(args.species, seed, retrieve(train, frame, x, args.species, seed))
