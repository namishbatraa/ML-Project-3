"""Make a validation catalog match unlabeled query evidence more closely."""
import json
from itertools import product

import numpy as np

from gallery_metric_modes import TEST_LIKE_SEED as SPLIT_SEED, split_for
from identity_likelihood import viewpoint_groups
from verify_query_rank import PairEvidence
from wildlife import ROOT, load


PROFILE_QUANTILES = [.10, .25, .50, .75, .90]
PROFILE_NAMES = ('raw_gallery', 'white_gallery', 'raw_query_neighbor', 'white_query_neighbor',
                 'gallery_minus_query', 'third_gallery_neighbor')


def profile(extractor, gallery, query):
    gi, qi = extractor.local[gallery], extractor.local[query]
    gallery_raw = extractor.raw[np.ix_(query, gallery)]
    gallery_white = extractor.white[np.ix_(qi, gi)]
    query_raw = extractor.raw[np.ix_(query, query)]
    query_white = extractor.white[np.ix_(qi, qi)]
    np.fill_diagonal(query_raw, -1.)
    np.fill_diagonal(query_white, -1.)
    observations = np.column_stack([gallery_raw.max(axis=1), gallery_white.max(axis=1),
                                    query_raw.max(axis=1), query_white.max(axis=1),
                                    gallery_white.max(axis=1) - query_white.max(axis=1),
                                    np.partition(gallery_white, -3, axis=1)[:, -3]])
    views = viewpoint_groups(extractor.views[query])
    return (np.quantile(observations, PROFILE_QUANTILES, axis=0),
            np.array([(views == name).mean() for name in ('left', 'right', 'front', 'back', 'missing')]),
            observations[:, 3])


def simulated(train, extractor, species, unknown_fraction, cohort_rate, held_view, retained_novel,
              known_fraction, spread, seed=SPLIT_SEED):
    rng = np.random.default_rng(seed)
    subset = train[train.species == species]
    identities = subset.identity.unique().copy()
    rng.shuffle(identities)
    unseen = set(identities[:round(unknown_fraction * len(identities))])
    views = viewpoint_groups(extractor.views)
    gallery, query = [], []
    for label, pictures in subset.groupby('identity', sort=True):
        rows = pictures.index.to_numpy()
        order = rng.permutation(rows)
        if label in unseen:
            # A camera may capture several views of an unregistered animal
            # without every sighting reaching the query set.
            count = max(1, round(retained_novel * len(rows)))
        elif len(rows) < 2:
            gallery.extend(rows)
            continue
        else:
            count = min(len(rows) - 1, max(1, round(known_fraction * len(rows))))
        if rng.random() < cohort_rate:
            anchor = order[0]
            order = rows[np.argsort(-extractor.raw[anchor, rows], kind='stable')]
        elif spread and count > 1:
            chosen = [order[0]]
            remaining = order[1:]
            # Limit near-duplicate queries while allowing a held-out animal
            # to appear in several views.
            for _ in range(count - 1):
                relation = extractor.raw[np.ix_(remaining, chosen)].max(axis=1)
                selected = int(np.argmin(relation))
                chosen.append(remaining[selected])
                remaining = np.delete(remaining, selected)
            order = np.r_[chosen, remaining]
        if label not in unseen and rng.random() < held_view:
            poses, numbers = np.unique(views[rows], return_counts=True)
            options = poses[(numbers <= .60 * len(rows)) & (poses != 'missing')]
            if len(options):
                pose = rng.choice(options)
                away = views[order] == pose
                # Preserve the gallery's examples in other views, while
                # respecting the approximate requested query count.
                hidden = order[away]
                if 1 <= len(hidden) <= max(2, 2 * count):
                    query.extend(hidden)
                    gallery.extend(order[~away])
                    continue
        query.extend(order[:count])
        if label not in unseen:
            gallery.extend(order[count:])
    return np.asarray(gallery, dtype=np.int32), np.asarray(query, dtype=np.int32)


def distance(estimate, expected, size, actual_size, threshold, link_target):
    a, views, neighbors = estimate
    b, view_reference, _ = expected
    variation = np.maximum(b[3] - b[1], .035)
    delta = ((a - b) / variation)**2
    weight = np.array([.18, .24, .12, .18, .16, .12])
    return float(np.sqrt(np.dot(delta.mean(axis=0), weight))
                 + .4 * np.abs(views - view_reference).sum() + .24 * abs(np.log(size / actual_size))
                 + .28 * abs((neighbors > threshold).mean() - link_target))


def describe(extractor, gallery, query, expected, actual_size, threshold, link_target):
    p = profile(extractor, gallery, query)
    unknown = ~np.isin(extractor.labels[query], extractor.labels[gallery])
    _, links, _, _ = extractor.links(gallery, query)
    return {'profile_distance': distance(p, expected, len(query), actual_size, threshold, link_target),
            'strong_link_fraction': float((links.max(axis=1) > .94).mean()),
            'novel_query_fraction': float(unknown.mean()), 'rows': len(query),
            'gallery_rows': len(gallery),
            'quantiles': dict(zip(PROFILE_NAMES, p[0].T.tolist())),
            'viewpoint_fractions': p[1].tolist()}


def select(train, frame, species):
    extractor = PairEvidence(frame, species)
    gallery, query = split_for(train, frame, species, 'test')
    expected = profile(extractor, gallery, query)
    _, links, _, _ = extractor.links(gallery, query)
    target_link = float((links.max(axis=1) > .94).mean())
    threshold = float(np.quantile(expected[2], 1. - target_link))
    fractions = (.31, .42) if species == 'hyena' else (.24, .32)
    options = product((.16, .23, .30), (.10, .40), (.08, .27), (.38, .57), fractions, (True, False))
    candidates = []
    for params in options:
        g, q = simulated(train, extractor, species, *params)
        diff = distance(profile(extractor, g, q), expected, len(q), len(query), threshold, target_link)
        candidates.append((diff, params, g, q))
    reranked = []
    for _, params, g, q in sorted(candidates, key=lambda row: row[0])[:8]:
        description = describe(extractor, g, q, expected, len(query), threshold, target_link)
        distance_with_link = description['profile_distance'] + 1.45 * abs(description['strong_link_fraction'] - target_link)
        reranked.append((distance_with_link, params, g, q, description))
    _, chosen, gallery_sim, query_sim, best = min(reranked, key=lambda row: row[0])
    assert set(gallery_sim).isdisjoint(query_sim)
    assert gallery_sim.min() >= 0 and query_sim.min() >= 0
    assert int(gallery_sim.max()) < len(train)
    assert int(query_sim.max()) < len(train)
    assert 0. < best['novel_query_fraction'] < 1.
    name = f'test_like_{species}_{SPLIT_SEED}.npz'
    np.savez_compressed(ROOT / name, gallery=gallery_sim, query=query_sim)
    comparisons = {str(seed): describe(extractor, *split_for(train, frame, species, seed), expected,
                                      len(query), threshold, target_link)
                   for seed in (6300, 51901, 44291 if species == 'leopard' else 8881)}
    result = {'file': name, 'split_seed': SPLIT_SEED, 'simulation_settings': chosen,
              'target': {'rows': len(query), 'strong_link_fraction': target_link,
                         'quantiles': dict(zip(PROFILE_NAMES, expected[0].T.tolist())),
                         'viewpoint_fractions': expected[1].tolist()},
              'test_like': best,
              'other_splits': comparisons}
    print(species, result['test_like']['profile_distance'], 'profile distance, strong links',
          result['test_like']['strong_link_fraction'], 'target',
          result['target']['strong_link_fraction'], flush=True)
    return result


def main():
    train, _, frame, _ = load()
    report = {species: select(train, frame, species) for species in ('hyena', 'leopard')}
    (ROOT / 'test_like_split_results.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
