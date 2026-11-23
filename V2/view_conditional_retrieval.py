"""Use cross-view metric corrections where the gallery lacks a matching view."""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from catalog_counterfactual import SECONDARY
from collaborative_ranker import evidence
from current_portfolio_forecasts import CACHE, REFERENCE, prepare
from episodic_ranker import anchor_novelty, placement
from gallery_metric_modes import TEST_LIKE_SEED
from identity_likelihood import viewpoint_groups
from known_identity_head import UNKNOWN
from portfolio_ranker import evaluate, paired_interval
from pose_rank_pipeline import verify_submission
from retrieval_refinement import SPLITS, insert_novel
from view_stable_ensemble import grouped
from view_stable_subspaces import retrieve as view_metric
from wildlife import ROOT, load


def relative(matrix):
    return (matrix - matrix.mean(axis=1, keepdims=True)) / np.maximum(
        matrix.std(axis=1, keepdims=True), .025)


def load_case(train, frame, x, species, seed):
    metric = view_metric(train, frame, x, species, seed)
    candidates = grouped(train, frame, x, species, seed)
    case, prior, novelty, values, seen, names = evidence(species, seed, candidates, CACHE)
    pos = placement(case.before)
    novelty = anchor_novelty(prior, novelty, pos)
    direct = relative(metric['X'][:, :, 0])
    bands = np.stack([relative(metric['X'][:, :, k]) - direct for k in (1, 2, 3, 4)], axis=2)
    before = case.before[np.arange(len(pos)), np.where(pos == 0, 1, 0)]
    leader = np.searchsorted(names, before)
    known_view = viewpoint_groups(frame.iloc[metric['query']].viewpoint.fillna('missing').to_numpy()) != 'missing'
    # Independent local SIFT and robust rank evidence can support a
    # positive change without requiring two correlated global metrics
    # to agree with one another.
    non_global = values[:, :, [4, 7, 8]]
    peripheral = np.sort(non_global, axis=1)[:, -6, :]
    corroboration = (non_global >= peripheral[:, None, :]).any(axis=2)
    return SimpleNamespace(case=case, names=names, prior=prior, novelty=novelty, position=pos, delta=bands,
                           seen=seen, head=leader, view=known_view, agrees=corroboration, query=metric['query'])


def revise(base, settings):
    band, factor, scope, mode = settings
    old = base.prior * (1. - base.novelty[:, None])
    correction = np.clip(base.delta[:, :, band] * factor, -.64, .64)
    eligible = base.view & (np.maximum(old.max(axis=1), base.novelty) < .947)
    if scope == 'each_candidate':
        correction = np.where(base.seen, 0., correction)
    elif scope == 'incumbent_view':
        eligible &= ~base.seen[np.arange(len(base.head)), base.head]
    else:
        eligible &= ~base.seen[np.arange(len(base.head)), base.head]
        correction = np.where((~base.seen) & base.agrees, correction, 0.)
    combined = old * np.exp(correction)
    top = np.argsort(-combined, axis=1, kind='stable')[:, :5]
    pos = base.position
    if mode == 'joint':
        scores = np.take_along_axis(combined, top, axis=1)
        proposed = (scores > base.novelty[:, None]).sum(axis=1)
        pos = np.clip(proposed, np.maximum(0, pos - 1), np.minimum(5, pos + 1))
    revised = insert_novel(base.names[top].astype(base.case.before.dtype), pos)
    eligible &= np.abs(correction).max(axis=1) > .035
    return np.where(eligible[:, None], revised, base.case.before)


def run(train, test, frame, x, species, output):
    dev = SPLITS[species]
    held = (TEST_LIKE_SEED, SECONDARY[species])
    checks = (*dev, *held)
    cases = {s: load_case(train, frame, x, species, s) for s in checks}
    options = [(b, w, scope, mode) for b in range(4) for w in (.075, .16, .32, .54)
               for scope in ('each_candidate', 'incumbent_view', 'corroborated') for mode in ('known', 'joint')]

    def grade(s, setting):
        c = cases[s]
        return evaluate(c.case, revise(c, setting))

    def merit(setting):
        rows = [grade(s, setting) for s in dev]
        change = [r['candidate'] - r['baseline'] for r in rows]
        return .55 * np.mean([r['weighted_gain'] for r in rows]) + .45 * np.mean(change) + .6 * min(change)

    settings = {f: max([p for p in options if p[-1] == f], key=merit) for f in ('known', 'joint')}
    validation = {f: {s: grade(s, p) for s in checks} for f, p in settings.items()}
    accepted = [f for f, d in validation.items() if all(
        v['candidate'] >= v['baseline'] - .5 / v['queries'] for v in d.values()) and all(
        d[s]['candidate'] > d[s]['baseline'] and d[s]['weighted_gain'] > 0 for s in held)]
    selected = max(accepted, key=lambda f: merit(settings[f])) if accepted else None
    result = {'selected': selected, 'settings': settings, 'validation': validation}
    if selected:
        option = settings[selected]
        official = load_case(train, frame, x, species, 'test')
        predicted = revise(official, option)
        ids = frame.iloc[official.query].id
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(r) for r in official.case.before])
        mask = test.species.eq(species)
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(pd.Series([' '.join(r) for r in predicted], index=ids))
        result['first_changes'] = int((predicted[:, 0] != official.case.before[:, 0]).sum())
        result['paired_95_percent_intervals'] = {
            s: paired_interval(cases[s].case, revise(cases[s], option)) for s in held}
    print(species, selected, settings, flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPLITS)
    args = parser.parse_args()
    train, test, frame, x = load()
    prepare(train, frame, x)
    previous = pd.read_csv(ROOT / REFERENCE)
    revised = previous.copy()
    report = {'reference': REFERENCE, 'test_rows': len(test), 'species': {}}
    for sp in ([args.species] if args.species else SPLITS):
        report['species'][sp] = run(train, test, frame, x, sp, revised)
    verify_submission(revised, test, train)
    assert set(revised.id).isdisjoint(train.id)
    suffix = f'_{args.species}' if args.species else ''
    if not revised.equals(previous):
        report['candidate'] = f'submission_view_conditional_retrieval{suffix}.csv'
        revised.to_csv(ROOT / report['candidate'], index=False)
    (ROOT / f'view_conditional_retrieval_results{suffix}.json').write_text(json.dumps(report, indent=2) + '\n')
