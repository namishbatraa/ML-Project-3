"""Adapt pose prototypes from soft ensemble assignments with component exclusion."""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import softmax

from catalog_counterfactual import SECONDARY
from collaborative_ranker import evidence
from episodic_ranker import anchor_novelty, placement
from gallery_match_probability import CACHE as PHOTO
from gallery_metric_modes import TEST_LIKE_SEED, gallery_space
from identity_likelihood import viewpoint_groups
from known_identity_head import UNKNOWN
from latest_portfolio_forecasts import CACHE, REFERENCE, prepare
from multi_retrieval import CACHE as RETRIEVAL
from portfolio_ranker import evaluate, paired_interval
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import SPLITS, insert_novel
from sift_query_links import catalog_split
from sighting_consensus import graph_groups
from verify_query_rank import blocks
from wildlife import ROOT, load, normalize


def component_blocks(groups):
    order = np.argsort(groups, kind='stable')
    breaks = np.r_[0, np.flatnonzero(np.diff(groups[order])) + 1, len(order)]
    return [order[i:j] for i, j in zip(breaks[:-1], breaks[1:])]


def responsibilities(prior, novelty, groups, confidence):
    top = np.partition(prior, -3, axis=1)[:, -3:]
    # Suppress very diffuse decisions and preserve novel probability as
    # unassigned mass. A burst contributes no more than one observation.
    strength = np.clip((top.max(axis=1) - confidence) / (1. - confidence), 0., 1.)
    weights = np.where(prior >= np.maximum(top.min(axis=1, keepdims=True), .065), prior, 0.)
    weights *= (strength * np.maximum(1. - novelty, 0.)**2 / np.bincount(groups)[groups])[:, None]
    return weights.astype(np.float32)


def centers(g, label, count):
    sums = np.zeros((count, g.shape[1]), dtype=np.float32)
    np.add.at(sums, label, g)
    return sums


def update(q, initial, observations, weights, groups, owners, addition):
    # Matching a point to a centroid that includes that point produces
    # artificial evidence. Subtract its whole high-confidence burst first.
    base = q[owners] @ normalize(initial).T
    mean = initial + addition * (weights.T @ observations)
    adjusted = q[owners] @ normalize(mean).T
    owners_group = groups[owners]
    for rows in component_blocks(owners_group):
        sub = np.flatnonzero(groups == owners_group[rows[0]])
        own = weights[sub]
        occupied = np.flatnonzero(own.sum(axis=0) > 1e-7)
        if len(occupied):
            without = mean[occupied] - addition * (own[:, occupied].T @ observations[sub])
            adjusted[np.ix_(rows, occupied)] = q[owners[rows]] @ normalize(without).T
    return adjusted - base


def proposal(base, floor, addition):
    weights = responsibilities(base.prior, base.novelty, base.groups, floor)
    pooled = centers(base.gallery, base.labels, len(base.names))
    entire = update(base.query, pooled, base.query, weights, base.groups,
                    np.arange(len(base.query)), addition)
    by_pose = entire.copy()
    for pose in np.unique(base.qview):
        if pose == 'missing':
            continue
        gallery = base.gview == pose
        target = np.flatnonzero(base.qview == pose)
        prior_anchor = .96 * normalize(pooled)
        specific = centers(base.gallery[gallery], base.labels[gallery], len(base.names)) + prior_anchor
        voters = weights * (base.qview == pose)[:, None]
        by_pose[target] = update(base.query, specific, base.query, voters, base.groups, target, addition)
    return np.stack([entire, by_pose, .33 * entire + .67 * by_pose], axis=2)


def make(train, frame, features, species, seed):
    photo = read(PHOTO / f'{species}_{seed}.npz')
    fake_seen = np.zeros(photo['X'].shape[:2], dtype=bool)
    before, known, novelty, _, _, names = evidence(species, seed, {**photo, 'observed': fake_seen}, CACHE)
    g, q = catalog_split(train, frame, species, seed)
    assert np.array_equal(photo['query'], q)
    g_names, y = np.unique(frame.iloc[g].identity.to_numpy(), return_inverse=True)
    assert np.array_equal(g_names, names)
    a, b = gallery_space(features, g, q, y)
    viewpoints = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    links = read(RETRIEVAL / f'{species}_{seed}.npz')
    assert np.array_equal(q, links['query'][blocks(links)[:-1]])
    groups = graph_groups(links['neighbors'], links['links'], .974)
    placement_ = placement(before.before)
    mass = anchor_novelty(known, novelty, placement_)
    return SimpleNamespace(case=before, gallery=a, query=b, labels=y, names=names, ids=q, prior=known,
                           novelty=mass, groups=groups, gview=viewpoints[g], qview=viewpoints[q])


def revision(base, signal, channel, influence, mode, gate=0.):
    raw = base.prior * (1. - base.novelty[:, None])
    bonus = np.clip(influence * signal[:, :, channel], -.72, .72)
    score = raw * np.exp(bonus)
    order = np.argsort(-score, axis=1, kind='stable')[:, :5]
    original = placement(base.case.before)
    place = original
    if mode in ('joint', 'calibrated'):
        tops = np.take_along_axis(score, order, axis=1)
        if mode == 'calibrated':
            # Separate conditional identity preference from the total
            # known mass. Move novelty only when the leading identity has
            # stronger prototype evidence than its immediate competitor.
            density = score.sum(axis=1, keepdims=True)
            tops = tops / np.maximum(density, 1e-8) * (1. - base.novelty[:, None])
            change = np.take_along_axis(bonus, order[:, :2], axis=1)
            preference = np.clip(change[:, 0] - .65 * change[:, 1], -.26, .26)
            apply = np.abs(preference) >= gate
            multiplier = np.where(apply, np.exp(preference), 1.)
            tops = tops * multiplier[:, None]
        suggested = (tops > base.novelty[:, None]).sum(axis=1)
        place = np.clip(suggested, np.maximum(0, original - 1), np.minimum(5, original + 1))
        if mode == 'calibrated':
            place = np.where(apply, place, original)
    result = insert_novel(base.names[order].astype(base.case.before.dtype), place)
    active = (np.max(np.abs(bonus), axis=1) > .008) & (np.maximum(raw.max(axis=1), base.novelty) < .965)
    return np.where(active[:, None], result, base.case.before)


def run(train, test, frame, x, species, output, calibrated=False):
    development = SPLITS[species]
    checks = (*development, TEST_LIKE_SEED, SECONDARY[species])
    pool = {s: make(train, frame, x, species, s) for s in checks}
    floor_and_weight = [(.50, 2.0), (.50, 4.0), (.68, 2.0), (.68, 4.0)]
    signals = {(s, *settings): proposal(base, *settings) for s, base in pool.items() for settings in floor_and_weight}
    modes = ('calibrated',) if calibrated else ('known', 'joint')
    options = [(*key, channel, w, f, g) for key in floor_and_weight for channel in (0, 1, 2)
               for w in (2., 5., 8.) for f in modes for g in ((.045, .11, .18) if calibrated else (0.,))]

    def expected(s, config):
        floor, strength, *choice = config
        base = pool[s]
        return revision(base, signals[s, floor, strength], *choice)

    def grade(s, config):
        return evaluate(pool[s].case, expected(s, config))

    def merit(config):
        rows = [grade(s, config) for s in development]
        change = [m['candidate'] - m['baseline'] for m in rows]
        return .59 * np.mean([m['weighted_gain'] for m in rows]) + .41 * np.mean(change) + .68 * min(change)

    best = {mode: max([o for o in options if o[-2] == mode], key=merit) for mode in modes}
    audits = {mode: {s: grade(s, setting) for s in checks} for mode, setting in best.items()}
    eligible = [k for k, d in audits.items() if all(
        m['candidate'] >= m['baseline'] - .5 / m['queries'] for m in d.values()) and all(
        d[s]['candidate'] > d[s]['baseline'] and d[s]['weighted_gain'] > 0. for s in (TEST_LIKE_SEED, SECONDARY[species]))]
    selected = max(eligible, key=lambda m: merit(best[m])) if eligible else None
    report = {'selected': selected, 'settings': best, 'validation': audits}
    if selected:
        floor, strength, *choice = best[selected]
        base = make(train, frame, x, species, 'test')
        revised = revision(base, proposal(base, floor, strength), *choice)
        ids = frame.iloc[base.ids].id
        mask = test.species.eq(species)
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(pd.Series([' '.join(r) for r in revised], index=ids))
        report['test_first_changes'] = int((base.case.before[:, 0] != revised[:, 0]).sum())
        report['paired_95_percent_intervals'] = {
            s: paired_interval(pool[s].case, expected(s, best[selected])) for s in (TEST_LIKE_SEED, SECONDARY[species])}
    print(species, selected, best, flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPLITS)
    parser.add_argument('--calibrated', action='store_true')
    args = parser.parse_args()
    if args.calibrated and args.species != 'leopard':
        parser.error('The existing adaptation remains the hyena reference. Use --species leopard for this check.')
    train, test, frame, features = load()
    prepare(train, frame, features)
    reference = 'submission_soft_gallery_em.csv' if args.calibrated else REFERENCE
    previous = pd.read_csv(ROOT / reference)
    revised = previous.copy()
    report = {'reference': reference, 'species': {}, 'test_rows': len(test)}
    for s in ([args.species] if args.species else SPLITS):
        report['species'][s] = run(train, test, frame, features, s, revised, args.calibrated)
    verify_submission(revised, test, train)
    assert set(revised.id).isdisjoint(train.id)
    suffix = f'_{args.species}' if args.species else ''
    suffix += '_calibrated' if args.calibrated else ''
    if not revised.equals(previous):
        report['candidate'] = f'submission_soft_gallery_em{suffix}.csv'
        revised.to_csv(ROOT / report['candidate'], index=False)
    (ROOT / f'soft_gallery_em_results{suffix}.json').write_text(json.dumps(report, indent=2) + '\n')
