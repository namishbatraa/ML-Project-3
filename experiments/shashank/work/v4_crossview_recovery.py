"""Gallery-trained recovery of missing identities from other viewpoints.

Each gallery photograph is a simulated query. Its entire viewpoint is censored
for every candidate, including the target animal. A small boosted classifier
learns from these gallery-only trials. It can propose identities absent from
the original candidate table. The fixed action only changes the fifth rank.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.extmath import randomized_svd

from identity_likelihood import viewpoint_groups
from wildlife import ROOT, load, normalize

NOVEL = 'new_individual'


def feature_spaces(gallery, query):
    g = normalize(gallery)
    q = normalize(query)
    center = g.mean(axis=0)
    g = g - center
    q = q - center
    _, singular, axes = randomized_svd(g, n_components=min(256, min(g.shape) - 1),
                                      n_iter=4, random_state=86231)
    projected = g @ axes.T
    probe = q @ axes.T
    # Retain leading appearance directions separately from weak directions.
    # The third kernel measures cosine after removing the leading subspace.
    leading = min(48, len(singular) // 2)
    g_resid = g - projected[:, :leading] @ axes[:leading]
    q_resid = q - probe[:, :leading] @ axes[:leading]
    weighting = np.maximum(singular, np.median(singular) / 2) ** -.65
    return [(normalize(g), normalize(q)),
            (normalize(projected * weighting), normalize(probe * weighting)),
            (normalize(g_resid), normalize(q_resid))]


def reverse_threshold(g, codes, poses, view):
    # Every source-view animal contributes one centroid to the impostor null.
    # Exclude the exemplar's own identity to avoid penalizing well-observed IDs.
    source = np.flatnonzero(poses == view)
    if len(source) == 0:
        source = np.arange(len(g))
    animals, idx = np.unique(codes[source], return_inverse=True)
    sums = np.zeros((len(animals), g.shape[1]), np.float32)
    np.add.at(sums, idx, g[source])
    null = (normalize(sums) @ g.T)
    null[animals[:, None] == codes] = -1.
    if len(animals) < 6:
        return np.zeros(len(g), np.float32), np.full(len(g), .1, np.float32)
    k = min(12, len(animals) - 2)
    high = np.partition(null, (-k, -3), axis=0)
    return high[-k], np.maximum(high[-3] - high[-k], .045)


def build_features(spaces, codes, gallery_views, query_views):
    n_id = int(codes.max()) + 1
    n_query = len(query_views)
    # Three channels each emit a peak, reverse-impostor margin, and pooled
    # support; relative versions quantify ambiguity within the entire gallery.
    features = np.zeros((n_query, n_id, 19), np.float32)
    available = np.zeros((n_query, n_id), bool)
    for pose in np.unique(query_views):
        qr = np.flatnonzero(query_views == pose)
        take = np.flatnonzero(gallery_views != pose)
        if not len(take):
            continue
        count = np.bincount(codes[take], minlength=n_id)
        active = np.flatnonzero(count)
        take = take[np.argsort(codes[take], kind='stable')]
        starts = np.r_[0, count[active].cumsum()[:-1]]
        available[np.ix_(qr, active)] = True
        features[qr, :, -1] = np.log1p(count)
        for i, (g, q) in enumerate(spaces):
            shift, spread = reverse_threshold(g, codes, gallery_views, pose)
            for off in range(0, len(qr), 128):
                rows = qr[off:off + 128]
                similarity = q[rows] @ g[take].T
                peak = np.maximum.reduceat(similarity, starts, axis=1)
                reverse = np.maximum.reduceat((similarity - shift[take]) / spread[take], starts, axis=1)
                # Integrate multiple exemplars while accounting for their count.
                pooled = np.log(np.add.reduceat(np.exp(13 * similarity), starts, axis=1)
                                / count[active]) / 13
                for j, scores in enumerate((peak, reverse, pooled)):
                    col = 6 * i + 2 * j
                    features[rows[:, None], active[None, :], col] = scores
                    features[rows[:, None], active[None, :], col + 1] = scores - scores.max(axis=1, keepdims=True)
    return features, available


def rank_crossview(gallery_features, query_features, gallery_labels, gallery_view, query_view,
                   *, full_negatives=False, return_scores=False):
    names, codes, counts = np.unique(np.asarray(gallery_labels, dtype=str), return_inverse=True, return_counts=True)
    gv = viewpoint_groups(pd.Series(gallery_view).fillna('missing'))
    qv = viewpoint_groups(pd.Series(query_view).fillna('missing'))
    # Constrain training memory and identity frequency before fitting. All
    # gallery sightings remain eligible as reference exemplars.
    rng = np.random.default_rng(96713)
    training = np.sort(np.concatenate([rng.choice(np.flatnonzero(codes == i), min(n, 22), replace=False)
                                       for i, n in enumerate(counts)]))
    projections = feature_spaces(gallery_features, query_features)
    gspaces = [(g, g[training]) for g, _ in projections]
    X, available = build_features(gspaces, codes, gv, gv[training])
    training_target = codes[training, None] == np.arange(len(names))
    # Simulated pairs have no same-view candidate exemplars. Drop queries
    # without an eligible positive before constructing their hard negatives.
    positives = (training_target & available).any(axis=1)
    mask = available & positives[:, None]
    if not full_negatives:
        # Original ablation. Hard-negative-only calibration observes candidates
        # from a different support than the full-catalogue inference population.
        shortlist = np.zeros(available.shape, bool)
        k = min(14, len(names))
        for col in (0, 2, 6, 8, 12, 14):
            score = np.where(available, X[:, :, col], -np.inf)
            np.put_along_axis(shortlist, np.argpartition(-score, k - 1, axis=1)[:, :k], True, axis=1)
        mask &= shortlist | training_target
    query_idx, candidate = np.where(mask)
    if not len(query_idx) or len(np.unique(training_target[mask])) < 2:
        raise ValueError('Gallery contains too few cross-view positives or negatives for calibration')
    weight = np.float64(1.) / np.sqrt(np.maximum(np.bincount(codes[training])[codes[training[query_idx]]], 1))
    weight /= weight.mean()
    model = HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=9, min_samples_leaf=38,
                                            l2_regularization=6, learning_rate=.065, random_state=28911,
                                            early_stopping=False)
    model.fit(X[query_idx, candidate], training_target[mask], sample_weight=weight)
    del X
    fields, eligible = build_features(projections, codes, gv, qv)
    s = np.full(eligible.shape, -np.inf, dtype=np.float32)
    s[eligible] = model.decision_function(fields[eligible])
    ranking = np.argsort(-s, kind='stable')
    observed = np.stack([np.isin(qv, np.unique(gv[codes == i])) for i in range(len(names))], axis=1)
    if return_scores:
        return names, ranking, observed, s
    return names, ranking, observed


def expand(before, names, ranking, observed):
    revised = np.asarray(before, dtype=str).copy()
    for i, row in enumerate(before):
        if row[-1] == NOVEL:
            continue
        for c in ranking[i, :2]:
            if observed[i, c] or names[c] in row:
                continue
            # Admit one outsider once the incumbent is also outside the first
            # six cross-view identities. Preserve all higher ranks and novelty.
            if row[-1] not in names[ranking[i, :6]]:
                revised[i, -1] = names[c]
            break
    return revised


def grade(before, after, truth, shortlist, proposed, gallery, views, qv):
    base = (before == truth[:, None]) @ (1 / np.arange(1, 6))
    candidate = (after == truth[:, None]) @ (1 / np.arange(1, 6))
    known = truth != NOVEL
    cross = known & np.array([not np.any((gallery == y) & (views == v)) for y, v in zip(truth, qv)])
    in_pool = np.array([y in s for y, s in zip(truth, shortlist)])
    covered = np.array([y in s for y, s in zip(truth, proposed)]) & known
    old_covered = in_pool & known
    offer = np.array([[label not in included for label in added] for included, added in zip(shortlist, proposed)])
    return dict(n=len(truth), baseline_map5=float(base.mean()), revised_map5=float(candidate.mean()),
                changed=int((before != after).any(axis=1).sum()),
                recovered=int((candidate > base).sum()), displaced=int((candidate < base).sum()),
                known=int(known.sum()), no_shared_view=int(cross.sum()),
                crossview_baseline_map5=float(base[cross].mean()), crossview_revised_map5=float(candidate[cross].mean()),
                original_shortlist_recall=float(old_covered.sum()/known.sum()),
                expanded_shortlist_recall=float((old_covered | covered).sum()/known.sum()),
                original_shortlist_misses=int((known & ~in_pool).sum()),
                recovered_from_original_shortlist_misses=int((covered & ~old_covered).sum()),
                new_candidate_proposals=int(offer.sum()), rows_with_new_proposal=int(offer.any(axis=1).sum()))


def portfolio_shortlist(species, seed, query):
    with np.load(ROOT / 'portfolio_forecast_cache' / f'{species}_{seed}.npz') as pack:
        indices, span, names = pack['query'], pack['span'], pack['names']
    take = pd.Index(indices).get_indexer(query)
    if np.any(take < 0) or len(indices) != len(query):
        raise ValueError('Portfolio candidate table does not match the episode')
    return [set(names[span[i]:span[i + 1]]) - {NOVEL} for i in take]


def official_recovery(train, test, frame, features, species, full_negatives, output):
    from pose_rank_pipeline import verify_submission
    from sift_query_links import catalog_split
    if output.exists():
        raise FileExistsError(output)
    gallery, query = catalog_split(train, frame, species, 'test')
    submitted = pd.read_csv(ROOT / 'submission_v3_hyena_confidence.csv')
    verify_submission(submitted, test, train)
    view = frame.viewpoint.fillna('missing').to_numpy()
    names, rank, observed = rank_crossview(features[gallery], features[query],
                                          train.identity.to_numpy()[gallery], view[gallery], view[query],
                                          full_negatives=full_negatives)
    ids = frame.id.to_numpy()[query]
    before = np.array(submitted.set_index('id').loc[ids, 'predictions'].str.split().tolist(), dtype=str)
    after = expand(before, names, rank, observed)
    updates = pd.Series([' '.join(row) for row in after], index=ids)
    submitted['predictions'] = submitted.id.map(updates).fillna(submitted.predictions)
    verify_submission(submitted, test, train)
    assert np.array_equal(submitted.id, test.id)
    submitted.to_csv(output, index=False)


def main():
    from sift_query_links import catalog_split
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=ROOT / 'v4_baseline_oof.npz')
    parser.add_argument('--cache', type=Path, default=os.environ.get('WILDLIFE_WORK'))
    parser.add_argument('--species', choices=('leopard', 'hyena'), default='leopard')
    parser.add_argument('--official-output', type=Path, help='Write official predictions to a new CSV.')
    parser.add_argument('--full-negatives', action='store_true',
                        help='Fit on all available cross-view identities, matching full-catalogue inference.')
    args = parser.parse_args()
    species = args.species
    train, test, frame, features = load()
    if args.official_output is not None:
        official_recovery(train, test, frame, features, species, args.full_negatives, args.official_output)
        return
    with np.load(args.baseline) as stored:
        archive = dict(stored)
    if species == 'leopard':
        if args.cache is None:
            parser.error('--cache is required to evaluate leopard V3 candidate coverage')
        with (args.cache / 'dec_oof2.pkl').open('rb') as f:
            _, _, _, candidates = pd.read_pickle(f)
        pool = candidates.groupby('qi').cand.agg(set)
        del candidates
    pred = archive['predictions'].copy()
    metrics = {}
    viewpoint = frame.viewpoint.fillna('missing').to_numpy()
    for seed in sorted(np.unique(archive['split'][archive['sp'] == species])):
        selected = np.flatnonzero((archive['split'] == seed) & (archive['sp'] == species))
        query = archive['qidx'][selected]
        g, expected_query = catalog_split(train, frame, species, int(seed))
        assert len(np.intersect1d(g, query)) == 0 and np.array_equal(np.sort(query), np.sort(expected_query))
        shortlist = (pool.loc[archive['qi'][selected]].tolist() if species == 'leopard'
                     else portfolio_shortlist(species, int(seed), query))
        names, rank, observed = rank_crossview(features[g], features[query], train.identity.to_numpy()[g],
                                              viewpoint[g], viewpoint[query], full_negatives=args.full_negatives)
        pred[selected] = expand(pred[selected], names, rank, observed)
        metrics[str(seed)] = grade(archive['predictions'][selected], pred[selected], archive['truth'][selected],
                                   shortlist, names[rank[:, :2]],
                                   train.identity.to_numpy()[g], viewpoint_groups(viewpoint[g]),
                                   viewpoint_groups(viewpoint[query]))
        metrics[str(seed)]['gallery_photos'] = len(g)
        metrics[str(seed)]['shortlist_source'] = ('V3 decision candidate table' if species == 'leopard'
                                                  else 'V2 portfolio candidate table before hyena transport')
        print(seed, json.dumps(metrics[str(seed)]), flush=True)
    suffix = '_full' if args.full_negatives else ''
    if species != 'leopard':
        suffix += f'_{species}'
    np.savez_compressed(ROOT / f'v4_crossview{suffix}_predictions.npz', qi=archive['qi'], predictions=pred)
    (ROOT / f'v4_crossview_recovery{suffix}_results.json').write_text(json.dumps(metrics, indent=2) + '\n')


if __name__ == '__main__':
    main()
