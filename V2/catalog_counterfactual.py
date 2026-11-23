"""Build same-sighting known and unseen trials without shortening the gallery."""
import argparse

import numpy as np

from episodic_gallery import EPISODES, FOLDER as EPISODIC
from gallery_metric_modes import TEST_LIKE_SEED
from novelty_gate import pair_predictions
from pose_rank_pipeline import read
from retrieval_refinement import SPLITS
from sift_query_links import catalog_split
from verify_query_rank import PairEvidence
from wildlife import ROOT, load


CACHE = ROOT / 'catalog_counterfactual_cache'
SECONDARY = {'leopard': 8881, 'hyena': 69761}


def read_evidence(path):
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key] for key in ('X', 'novel', 'query', 'groups')}


def projection_inputs(extractor, gallery, query, model, hide_same_pose=False):
    raw = np.asarray(extractor.raw[np.ix_(query, gallery)]).copy()
    white = np.asarray(extractor.white[np.ix_(extractor.local[query], extractor.local[gallery])]).copy()
    views = extractor.views[query, None] == extractor.views[gallery]
    banned = query[:, None] == gallery
    if hide_same_pose:
        truth = extractor.labels
        same = truth[query, None] == truth[gallery]
        live = same & ~views
        select = (query % 3 == 0) & live.any(axis=1)
        banned |= same & views & select[:, None]
        banned |= same & (white >= .965)
    candidate = np.zeros(raw.shape, dtype=bool)
    for values, number in ((raw, 49), (white, 86)):
        ranked = np.argpartition(-np.where(banned, -2., values), number - 1, axis=1)[:, :number]
        np.put_along_axis(candidate, ranked, True, axis=1)
    verified = extractor.evidence_index[query][:, gallery]
    candidate[verified.nonzero()] = True
    candidate &= ~banned
    a, b = np.where(candidate)
    linked = np.zeros(raw.shape, dtype=np.float32)
    sift = np.zeros_like(linked)
    for offset in range(0, len(a), 45000):
        rows, cols = a[offset:offset + 45000], b[offset:offset + 45000]
        value, geometry = pair_predictions(extractor, model, query[rows], gallery[cols])
        linked[rows, cols] = value
        sift[rows, cols] = np.log1p(np.maximum(geometry[:, 4], geometry[:, 5]))
    raw[banned], white[banned] = -1., -1.
    return raw, white, views, linked, sift


def blocks_of_gallery(extractor, gallery, query, model, simulated):
    labels = extractor.labels
    order = np.argsort(labels[gallery], kind='stable')
    gallery = gallery[order]
    names, starts, sizes = np.unique(labels[gallery], return_index=True, return_counts=True)
    raw, white, same, pair, sift = projection_inputs(extractor, gallery, query, model, simulated)

    def largest(values):
        return np.maximum.reduceat(values, starts, axis=1)

    def sum_by_identity(mask):
        return np.log1p(np.add.reduceat(mask, starts, axis=1))

    values = np.stack([largest(raw), largest(white), largest(np.where(same, white, -1.)),
                       largest(np.where(~same, white, -1.)), largest(pair), largest(sift),
                       sum_by_identity(sift >= np.log1p(10.)), sum_by_identity(white >= .48)], axis=2)
    return names, values, sizes


def top_evidence(values, sizes):
    # Context comes from the full gallery, with no dependence on a ranked
    # shortlist that might have been generated when the animal was present.
    order = np.argsort(-values, axis=1, kind='stable')
    top = np.take_along_axis(values, order[:, :5], axis=1)
    winners = order[:, 0]
    row = np.arange(len(values))
    agree = (winners[:, :, None] == winners[:, None, :]).sum(axis=2)
    chosen = (0, 1, 2, 4, 5)
    leaders = np.stack([values[row, winners[:, c], :] for c in chosen], axis=1)
    group_size = np.log1p(sizes[winners[:, list(chosen)]])
    valid = values[:, :, 0] > -1.
    competition = np.where(valid[:, :, None], values, np.nan)
    q25 = np.nanquantile(competition[:, :, :5], .25, axis=1)
    q75 = np.nanquantile(competition[:, :, :5], .75, axis=1)
    coverage = np.column_stack([(values[:, :, 0] > t).sum(axis=1) for t in (.45, .65, .80)]
                               + [(values[:, :, 4] > t).sum(axis=1) for t in (.55, .80, .95)])
    return np.column_stack([top[:, 0], top[:, 1], top[:, 0] - top[:, 1], top[:, 4], agree,
                            leaders.reshape(len(values), -1), group_size, q25, q75,
                            np.log1p(coverage), np.log1p(valid.sum(axis=1))]).astype(np.float32)


def query_edges(extractor, query, model):
    local = extractor.local[query]
    matrix = np.asarray(extractor.white[np.ix_(local, local)], dtype=np.float32).copy()
    np.fill_diagonal(matrix, -1.)
    near = np.argpartition(-matrix, 11, axis=1)[:, :12]
    a = np.repeat(query, near.shape[1])
    b = query[near.ravel()]
    estimate, _ = pair_predictions(extractor, model, a, b)
    return near, estimate.reshape(near.shape), np.take_along_axis(matrix, near, axis=1)


def rows_and_counterfactual(extractor, gallery, query, model, simulated):
    near, edge, cosine = query_edges(extractor, query, model)
    names, table, sizes = blocks_of_gallery(extractor, gallery, query, model, simulated)
    known = np.isin(extractor.labels[query], names)
    remove = np.searchsorted(names, extractor.labels[query].astype(str)).clip(0, len(names) - 1)
    if simulated:
        known = (names[remove] == extractor.labels[query]) & (table[np.arange(len(query)), remove, 0] > -1)
    full = top_evidence(table, sizes)
    # Corroboration asks whether a similarly appearing query independently
    # matches the same catalog identity.
    peaks = table[:, :, 4]
    valid = np.maximum((edge - .82) / .18, 0.)
    posterior = peaks.max(axis=1)
    leader = peaks.argmax(axis=1)
    compatible = peaks[near, leader[:, None]]

    def support(p, agreeing, neighbor):
        return np.column_stack([p, edge.max(axis=1), cosine.max(axis=1), (edge >= .94).sum(axis=1),
                                (valid * agreeing).max(axis=1), (valid * neighbor).max(axis=1),
                                (valid * (neighbor - p[:, None])).max(axis=1)]).astype(np.float32)

    full = np.column_stack([full, support(posterior, compatible, posterior[near])])
    if not simulated:
        return full, known
    absent = table.copy()
    absent[np.arange(len(query))[known], remove[known], :4] = -1.
    absent[np.arange(len(query))[known], remove[known], 4:] = 0.
    other = top_evidence(absent, sizes)
    best = absent[:, :, 4].max(axis=1)
    winner = absent[:, :, 4].argmax(axis=1)
    alternative = peaks[near, winner[:, None]]
    second = np.partition(peaks, -2, axis=1)[:, -2]
    neighbor = np.where((leader[near] == remove[:, None]) & known[:, None], second[near], posterior[near])
    revised = np.column_stack([other, support(best, alternative, neighbor)])
    return full, revised, known


def training_trials(train, frame, species, extractor):
    path = CACHE / f'{species}_training.npz'
    if path.exists():
        return read(path)
    gallery = train.index[train.species == species].to_numpy()
    y = extractor.labels
    rng = np.random.default_rng(24887)
    columns = np.unique(y[gallery])
    rng.shuffle(columns)
    all_actual, all_alternate, all_id, all_query = [], [], [], []
    for fold, groups in enumerate(np.array_split(columns, 5), 1):
        take = np.isin(y[gallery], groups)
        # The pair classifier may not train on the animals whose
        # counterfactual open-set trials it scores.
        model = extractor.fit_pair_classifier(gallery[~take])
        full, alternate, use = rows_and_counterfactual(extractor, gallery, gallery[take], model, True)
        all_actual.append(full[use])
        all_alternate.append(alternate[use])
        all_id.append(y[gallery[take]][use].astype(str))
        all_query.append(gallery[take][use])
        print(species, 'counterfactual fold', fold, int(use.sum()), 'paired sightings', flush=True)
    data = dict(X=np.concatenate(all_actual), removed=np.concatenate(all_alternate), groups=np.concatenate(all_id),
                query=np.concatenate(all_query))
    np.savez_compressed(path, **data)
    return data


def evaluation(train, frame, species, seed, extractor):
    path = CACHE / f'{species}_{seed}.npz'
    if seed in EPISODES:
        episode = read(EPISODIC / f'{species}_{seed}.npz')
        gallery, query = episode['gallery'], episode['held_out']
    else:
        gallery, query = catalog_split(train, frame, species, seed)
    if path.exists():
        data = read_evidence(path)
        assert np.array_equal(data['query'], query)
        return data
    model = extractor.fit_pair_classifier(gallery)
    x, known = rows_and_counterfactual(extractor, gallery, query, model, False)
    data = dict(X=x, novel=~known, query=query, groups=extractor.labels[query].astype(str))
    np.savez_compressed(path, **data)
    print(species, seed, 'full catalog evidence for', len(query), 'queries', flush=True)
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', required=True, choices=SPLITS)
    parser.add_argument('--episodes', action='store_true')
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    train, _, frame, _ = load()
    species = args.species
    extractor = PairEvidence(frame, species)
    np.random.seed(21214)
    if args.episodes:
        for seed in EPISODES:
            evaluation(train, frame, species, seed, extractor)
        return
    training_trials(train, frame, species, extractor)
    for seed in (*SPLITS[species], TEST_LIKE_SEED, SECONDARY[species], 'test'):
        evaluation(train, frame, species, seed, extractor)


if __name__ == '__main__':
    main()
