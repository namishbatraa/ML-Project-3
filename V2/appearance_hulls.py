"""Match a query to pose-spanning interpolation cones of gallery appearances."""
import argparse

import numpy as np

from collaborative_gallery import audit
from gallery_metric_modes import TEST_LIKE_SEED, gallery_space
from identity_likelihood import viewpoint_groups
from pose_rank_pipeline import read
from retrieval_refinement import SPLITS
from sift_query_links import catalog_split
from wildlife import ROOT, load, normalize


CACHE = ROOT / 'appearance_hulls_cache'


def pair_scores(sightings, matches, gallery_views, query_views):
    """Project onto units in the positive span of two known sightings."""
    one = matches.max(axis=1)
    i, j = np.triu_indices(matches.shape[1], 1)
    if not len(i):
        return one, one, one
    correlation = np.einsum('ij,ij->i', sightings[i], sightings[j])
    # Very different appearances make an implausible interpolation. Very
    # similar photos provide almost no extra direction.
    reliable = (correlation > .06) & (correlation < .988)
    if not reliable.any():
        return one, one, one
    i, j, correlation = i[reliable], j[reliable], correlation[reliable]
    a, b = matches[:, i], matches[:, j]
    u = a - b * correlation
    v = b - a * correlation
    cone = (u > 0.) & (v > 0.)
    projection = np.sqrt(np.maximum((a * u + b * v) / (1. - correlation**2), 0.))
    individual = np.maximum(a, b)
    gain = np.where(cone, np.maximum(projection - individual, 0.), 0.)
    gain *= np.clip((correlation + .13) / .51, .25, 1.)
    same = gallery_views[i] == gallery_views[j]
    cross = ~same & (gallery_views[i] != 'missing') & (gallery_views[j] != 'missing')
    other = (query_views[:, None] != gallery_views[i]) & (query_views[:, None] != gallery_views[j])
    # Prefer interpolation when a gallery pose is absent and an actual
    # cross-view pair supplies the extra direction.
    adjustment = np.where(other, .80, .67)
    all_pairs = np.maximum(one, (individual + adjustment * gain).max(axis=1))
    mixed_view = np.maximum(one, np.where(cross, individual + .89 * gain, -1.).max(axis=1))
    maximum = np.maximum(one, (individual + gain).max(axis=1))
    return all_pairs, mixed_view, maximum


def tangent_score(gallery, query, direct):
    if len(gallery) < 3:
        return direct
    center = normalize(gallery.mean(axis=0, keepdims=True))[0]
    contrast = gallery - (gallery @ center)[:, None] * center
    _, spectrum, axes = np.linalg.svd(contrast, full_matrices=False)
    dimension = min(5, max(1, round(np.sqrt(len(gallery)) - 1)))
    reliability = spectrum[:dimension]**2 / (spectrum[:dimension]**2 + .73)
    along = query @ center
    tangent = np.square(query @ axes[:dimension].T) @ reliability
    projected = np.sqrt(np.maximum(along, 0.)**2 + .48 * tangent)
    return np.maximum(direct, .37 * direct + .63 * projected)


def diverse(sightings, view, max_count):
    if len(sightings) <= max_count:
        return np.arange(len(sightings))
    center = normalize(sightings.mean(axis=0, keepdims=True))[0]
    similarities = sightings @ sightings.T
    chosen = []
    for pose in np.unique(view):
        rows = np.flatnonzero(view == pose)
        local = sightings[rows] @ center
        chosen.append(rows[local.argmax()])
    coverage = similarities[chosen].max(axis=0)
    while len(chosen) < max_count:
        room = coverage.copy()
        room[chosen] = np.inf
        best = np.argmin(room)
        chosen.append(best)
        coverage = np.maximum(coverage, similarities[best])
    return np.asarray(chosen)


def channels(g, q, y, gv, qv, n_classes):
    score = q @ g.T
    output = []
    for i in range(n_classes):
        component = np.flatnonzero(y == i)
        direct = score[:, component].max(axis=1)
        keep = diverse(g[component], gv[component], 26)
        members = component[keep]
        pair, cross, maximum = pair_scores(g[members], score[:, members], gv[members], qv)
        pair, cross, maximum = (np.maximum(direct, x) for x in (pair, cross, maximum))
        tangent = tangent_score(g[members], q, direct)
        best = .47 * direct + .32 * cross + .21 * tangent
        output.append(np.column_stack([direct, pair, cross, maximum, tangent, best]))
    return np.stack(output, axis=1).astype(np.float32)


def retrieve(train, frame, features, species, seed):
    gallery, query = catalog_split(train, frame, species, seed)
    path = CACHE / f'{species}_{seed}.npz'
    if path.exists():
        saved = read(path)
        assert np.array_equal(query, saved['query'])
        return saved
    names, y = np.unique(frame.iloc[gallery].identity.to_numpy(), return_inverse=True)
    views = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    vg, vq = views[gallery], views[query]
    g, q = gallery_space(features, gallery, query, y)
    fitted = channels(g, q, y, vg, vq, len(names))
    observed = np.stack([(vq[:, None] == vg[y == j]).any(axis=1) for j in range(len(names))], axis=1)
    value = {'names': names.astype(str), 'query': query, 'X': fitted, 'observed': observed}
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(path, **value)
    return value


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPLITS, default='leopard')
    args = parser.parse_args()
    train, _, frame, x = load()
    for seed in (TEST_LIKE_SEED, SPLITS[args.species][-1]):
        audit(args.species, seed, retrieve(train, frame, x, args.species, seed))
