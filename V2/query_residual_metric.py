"""Adapt a linear metric to confident query-to-gallery residuals."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.linalg import eigh

from catalog_counterfactual import SECONDARY
from gallery_metric_modes import TEST_LIKE_SEED
from latest_portfolio_forecasts import prepare
from mixture_gallery_em import REFERENCE, previous_reference
from portfolio_ranker import evaluate, paired_interval
from pose_rank_pipeline import verify_submission
from retrieval_refinement import SPLITS
from soft_gallery_em import centers, make, revision
from wildlife import ROOT, load, normalize


def covariance(residual, weights):
    return (residual.T * weights) @ residual / np.maximum(weights.sum(), 1e-8)


def metric(cov, strength):
    variance, vectors = eigh(cov, check_finite=False)
    positive = np.maximum(variance, 0.)
    gain = 1. / np.sqrt(1. + strength * positive / np.maximum(np.mean(positive), 1e-7))
    return ((vectors * gain) @ vectors.T).astype(np.float32)


def folds(groups, count=4):
    rng = np.random.default_rng(53329)
    unique, code = np.unique(groups, return_inverse=True)
    assignment = np.empty(len(unique), dtype=np.int8)
    order = rng.permutation(len(unique))
    assignment[order] = np.arange(len(unique)) % count
    return assignment[code]


def scores(base, floor=.64):
    pos = np.argsort(base.labels, kind='stable')
    counts = np.bincount(base.labels)
    offsets = np.r_[0, counts.cumsum()[:-1]]
    raw = base.query @ base.gallery.T
    direct = np.maximum.reduceat(raw[:, pos], offsets, axis=1)
    lead = base.prior.argmax(axis=1)
    p = base.prior[np.arange(len(lead)), lead]
    # Learn from a matched gallery photo, using ensemble confidence as a
    # fractional assignment. Out-of-fold components cannot affect their
    # own metric, even indirectly through a near-duplicate.
    partners = np.where(lead[:, None] == base.labels, raw, -2.).argmax(axis=1)
    weight = np.maximum(p - floor, 0.) * (1. - base.novelty)**2
    weight /= np.bincount(base.groups)[base.groups]
    residual = base.query - base.gallery[partners]
    pooled = centers(base.gallery, base.labels, len(base.names)) / counts[:, None]
    known_scatter = covariance(
        base.gallery - pooled[base.labels], 1. / np.sqrt(counts[base.labels]))
    group = folds(base.groups)
    variants = np.zeros((*direct.shape, 4), dtype=np.float32)
    for f in np.unique(group):
        fit, apply = group != f, group == f
        if (weight[fit] > .004).sum() < 25:
            continue
        query_cov = covariance(residual[fit], weight[fit])
        transforms = [
            metric(query_cov, .28),
            metric(query_cov, .67),
            metric(query_cov - .58 * known_scatter, .23),
            metric(query_cov - .58 * known_scatter, .56),
        ]
        for k, transform in enumerate(transforms):
            gallery = normalize(base.gallery @ transform)
            queries = normalize(base.query[apply] @ transform)
            revised = np.maximum.reduceat((queries @ gallery.T)[:, pos], offsets, axis=1)
            variants[apply, :, k] = revised - direct[apply]
    return variants


def run(train, test, frame, features, species, output, initial):
    development = SPLITS[species]
    heldout = (TEST_LIKE_SEED, SECONDARY[species])
    checks = (*development, *heldout)
    case = {s: previous_reference(make(train, frame, features, species, s), s, initial) for s in checks}
    evidence = {(s, floor): scores(base, floor) for s, base in case.items() for floor in (.54, .70)}
    options = [(floor, kind, scale, mode) for floor in (.54, .70) for kind in range(4)
               for scale in (2.5, 5., 8.) for mode in ('known', 'joint')]

    def order(s, setting):
        floor, *rest = setting
        return revision(case[s], evidence[s, floor], *rest)

    def grade(s, setting):
        return evaluate(case[s].case, order(s, setting))

    def merit(setting):
        outcomes = [grade(s, setting) for s in development]
        change = [r['candidate'] - r['baseline'] for r in outcomes]
        return .59 * np.mean([r['weighted_gain'] for r in outcomes]) + .41 * np.mean(change) + .65 * min(change)

    settings = {mode: max([o for o in options if o[-1] == mode], key=merit) for mode in ('known', 'joint')}
    validation = {mode: {s: grade(s, setting) for s in checks} for mode, setting in settings.items()}
    acceptable = [mode for mode, v in validation.items() if all(
        r['candidate'] >= r['baseline'] - .5 / r['queries'] for r in v.values()) and all(
            v[s]['candidate'] > v[s]['baseline'] and v[s]['weighted_gain'] > 0. for s in heldout)]
    selected = max(acceptable, key=lambda m: merit(settings[m])) if acceptable else None
    report = {'selected': selected, 'settings': settings, 'validation': validation}
    if selected:
        floor, *rest = settings[selected]
        actual = previous_reference(make(train, frame, features, species, 'test'), 'test', initial)
        after = revision(actual, scores(actual, floor), *rest)
        ids = frame.iloc[actual.ids].id
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(row) for row in actual.case.before])
        mask = test.species.eq(species)
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(pd.Series([' '.join(row) for row in after], index=ids))
        report['first_changes'] = int((after[:, 0] != actual.case.before[:, 0]).sum())
        report['paired_95_percent_intervals'] = {
            s: paired_interval(case[s].case, order(s, settings[selected])) for s in heldout}
    print(species, selected, settings, flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPLITS)
    args = parser.parse_args()
    train, test, frame, x = load()
    prepare(train, frame, x)
    previous = pd.read_csv(ROOT / REFERENCE)
    output = previous.copy()
    original = json.loads((ROOT / 'soft_gallery_em_results.json').read_text())['species']
    record = {'reference': REFERENCE, 'test_rows': len(test), 'species': {}}
    for s in ([args.species] if args.species else SPLITS):
        record['species'][s] = run(train, test, frame, x, s, output, original[s])
    verify_submission(output, test, train)
    assert set(output.id).isdisjoint(train.id)
    suffix = f'_{args.species}' if args.species else ''
    if not output.equals(previous):
        record['candidate'] = f'submission_query_residual_metric{suffix}.csv'
        output.to_csv(ROOT / record['candidate'], index=False)
    (ROOT / f'query_residual_metric_results{suffix}.json').write_text(json.dumps(record, indent=2) + '\n')
