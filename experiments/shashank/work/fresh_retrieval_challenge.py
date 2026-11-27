"""Fresh, gallery-only retrieval evaluation on labeled train photos.

This is a fifth-place and shortlist-recall diagnostic. It neither estimates
open-set end-to-end MAP nor uses the official test set. The split seed, promotion
rule, shortlist sizes and comparator were fixed before inspecting this catalog.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from activation_copula import empirical_ranks, residual_metric
from gallery_metric_modes import gallery_space
from identity_likelihood import viewpoint_groups
from wildlife import DATA, normalize


SEED = 20261124
CONFIRMATION_SEED = 20261125
SHORTLIST_DEPTH = (15, 10, 10, 10, 10)
ADDITIONAL_IDENTITIES = 2


def read_training(data_dir):
    frame = pd.read_csv(data_dir / 'train.csv')
    ids = pd.Index(pd.read_csv(data_dir / 'miewid_ids.csv')['id'])
    assert ids.is_unique and frame.id.is_unique
    indices = ids.get_indexer(frame.id)
    assert (indices >= 0).all()
    x = np.load(data_dir / 'miewid_features.npy', mmap_mode='r')[indices]
    return frame, x


def fresh_catalog(frame, species, seed=SEED):
    """Reserve 22% of animals as novel and challenge half of two-sided known animals."""
    rng = np.random.default_rng([seed, ('hyena', 'leopard').index(species)])
    part = frame[frame.species == species]
    labels = np.sort(part.identity.unique())
    novel = set(rng.choice(labels, round(.22 * len(labels)), replace=False))
    view = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    gallery, query = [], []
    for name, group in part.groupby('identity', sort=True):
        rows = rng.permutation(group.index.to_numpy())
        if name in novel:
            query.extend(rows[:max(1, round(.45 * len(rows)))])
        elif len(rows) == 1:
            gallery.extend(rows)
        else:
            sides = view[rows]
            if {'left', 'right'}.issubset(sides) and rng.random() < .5:
                withheld = rng.choice(['left', 'right'])
                held = rows[sides == withheld]
                query.extend(held[:min(10, len(held))])
                gallery.extend(rows[sides != withheld])
            else:
                count = min(len(rows) - 1, max(1, round(.30 * len(rows))))
                query.extend(rows[:count])
                gallery.extend(rows[count:])
    g, q = np.sort(gallery), np.sort(query)
    assert not np.intersect1d(g, q).size
    assert set(frame.identity.iloc[g]).isdisjoint(novel)
    return g, q


def five_spaces(x, gallery, query, labels):
    """Five V3-style retrieval spaces, gallery-only fits, no reranking or SIFT."""
    xg, xq = x[gallery], x[query]
    names, classes = np.unique(labels, return_inverse=True)
    order = np.argsort(classes, kind='stable')
    starts = np.r_[0, np.bincount(classes).cumsum()[:-1]]

    def scores(g, q):
        similarities = q @ g.T
        return np.maximum.reduceat(similarities[:, order], starts, axis=1)

    gp, qp = normalize(xg), normalize(xq)
    pca = PCA(n_components=min(1024, len(gp) - 1, gp.shape[1]), whiten=True, random_state=0)
    pca.fit(gp)
    channels = [scores(normalize(pca.transform(gp)), normalize(pca.transform(qp)))]
    gw, qw = gallery_space(x, gallery, query, classes)
    channels.append(scores(gw, qw))
    g_rank, q_rank = empirical_ranks(xg, xq)
    gc = ndtri(g_rank).astype(np.float32)
    qc = ndtri(q_rank).astype(np.float32)
    channels.append(scores(normalize(gc), normalize(qc)))
    # Empty pose values disable the optional view residual in this shared helper,
    # preserving the global filtered copula channel used in V3.
    gf, qf = residual_metric(gc, qc, classes, np.full(len(gallery), ''), np.full(len(query), ''))
    channels.append(scores(gf, qf))
    scaler = StandardScaler().fit(gp)
    mlp = MLPClassifier((512,), alpha=1e-3, max_iter=200, random_state=0, batch_size=128)
    mlp.fit(scaler.transform(gp), labels)
    assert np.array_equal(mlp.classes_, names)
    channels.append(mlp.predict_proba(scaler.transform(qp)))
    shortlist = np.zeros((len(query), len(names)), bool)
    fused = np.zeros(shortlist.shape, dtype=float)
    for score, depth in zip(channels, SHORTLIST_DEPTH):
        assert np.isfinite(score).all()
        ranks = np.argsort(np.argsort(-score, axis=1, kind='stable'), axis=1)
        shortlist |= ranks < depth
        fused += 1. / (10. + ranks)
    return names, shortlist, np.argsort(-fused, axis=1, kind='stable')


def add_outside(shortlist, order):
    """Give both methods the same opportunity to extend a shortlist."""
    ordered_old = np.take_along_axis(shortlist, order, axis=1)
    choose = ~ordered_old & (np.cumsum(~ordered_old, axis=1) <= ADDITIONAL_IDENTITIES)
    out = shortlist.copy()
    row, j = np.nonzero(choose)
    out[row, order[row, j]] = True
    return out


def score_slices(names, y, labels, view_q, view_g, base_top, new_top, pools):
    classes = pd.Index(names).get_indexer(y)
    known = classes >= 0
    covered = np.zeros(len(y), bool)
    opposite = np.zeros(len(y), bool)
    for i in np.flatnonzero(known):
        available = view_g[labels == y[i]]
        covered[i] = view_q[i] in available
        opposite[i] = (view_q[i] == 'left' and 'right' in available) or (view_q[i] == 'right' and 'left' in available)
    lateral = np.isin(view_q, ['left', 'right'])
    masks = {'all_known': known, 'known_same_side': known & lateral & covered,
             'known_cross_side': known & opposite & ~covered,
             'known_lateral_unrepresented': known & lateral & ~covered & ~opposite,
             'known_other_view': known & ~lateral}
    for view in np.unique(view_q):
        masks['known_view_' + str(view)] = known & (view_q == view)
    output = {}
    hits = [(top == y[:, None]) @ (1. / np.arange(1, 6)) for top in [base_top, new_top]]
    for key, mask in masks.items():
        rows = np.flatnonzero(mask)
        if not len(rows):
            output[key] = {'queries': 0}
            continue
        scores = [pool[rows, classes[rows]].astype(float) for pool in pools]
        output[key] = {'queries': len(rows), 'identities': len(np.unique(y[rows])),
                       'known_map5_reference': hits[0][rows].mean(), 'known_map5_candidate': hits[1][rows].mean(),
                       'shortlist_recall': scores[0].mean(), 'reference_plus_two_recall': scores[1].mean(),
                       'crossview_plus_two_recall': scores[2].mean(),
                       'extra_hits_vs_equal_budget': int((scores[2] - scores[1]).sum())}
        if key in ('all_known', 'known_cross_side'):
            output[key]['map5_delta_ci95'] = animal_interval(y[rows], (hits[1] - hits[0])[rows])
            output[key]['equal_budget_recall_delta_ci95'] = animal_interval(y[rows], scores[2] - scores[1])
    changed = np.any(base_top != new_top, axis=1)
    for view, mask in [('all', ~known)] + [(str(v), ~known & (view_q == v)) for v in np.unique(view_q)]:
        output['novel_' + view] = {'queries': int(mask.sum()), 'altered_known_rankings': int((changed & mask).sum())}
    return output


def animal_interval(labels, delta):
    _, group, n = np.unique(labels, return_inverse=True, return_counts=True)
    change = np.bincount(group, weights=delta)
    samples = np.random.default_rng(SEED + 1).integers(len(n), size=(2000, len(n)))
    return np.quantile(change[samples].sum(axis=1) / n[samples].sum(axis=1), [.025, .975]).tolist()


def evaluate_species(frame, x, species, seed=SEED, full_negatives=False):
    from v4_crossview_recovery import rank_crossview, expand

    gallery, query = fresh_catalog(frame, species, seed)
    labels = frame.identity.iloc[gallery].to_numpy()
    view = frame.viewpoint.fillna('missing').to_numpy()
    names, shortlist, baseline_order = five_spaces(x, gallery, query, labels)
    candidates, rank, observed = rank_crossview(x[gallery], x[query], labels, view[gallery], view[query],
                                               full_negatives=full_negatives)
    assert np.array_equal(candidates, names)
    baseline_top = names[baseline_order[:, :5]]
    candidate_top = expand(baseline_top.copy(), names, rank, observed)
    assert candidate_top.shape == baseline_top.shape
    assert all(len(set(row)) == 5 and set(row).issubset(names) for row in candidate_top)
    pools = [shortlist, add_outside(shortlist, baseline_order), add_outside(shortlist, rank)]
    assert np.array_equal(pools[1].sum(axis=1), pools[2].sum(axis=1))
    coarse = viewpoint_groups(view)
    return {'gallery_size': len(gallery), 'query_size': len(query), 'catalog_animals': len(names),
            'average_shortlist_size': shortlist.sum(axis=1).mean(),
            'slices': score_slices(names, frame.identity.iloc[query].to_numpy(), labels, coarse[query], coarse[gallery],
                                  baseline_top, candidate_top, pools)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATA / 'reid_student_data_main')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', type=int, choices=(SEED, CONFIRMATION_SEED), default=SEED)
    parser.add_argument('--full-negatives', action='store_true',
                        help='Train the cross-view model on the full set of eligible gallery identities.')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new report path to preserve the first measurement.')
    frame, features = read_training(args.data_dir)
    results = {sp: evaluate_species(frame, features, sp, args.seed, args.full_negatives)
               for sp in ('hyena', 'leopard')}
    report = {'seed': args.seed, 'scope': 'gallery-only known-identity retrieval', 'species': results}
    if args.full_negatives:
        report['crossview_training_negatives'] = 'all eligible gallery identities'
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
