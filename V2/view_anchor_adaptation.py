"""Extend a gallery only where independent confident sightings can supply a missing view."""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from catalog_counterfactual import SECONDARY
from current_portfolio_forecasts import REFERENCE, prepare
from gallery_metric_modes import TEST_LIKE_SEED
from identity_likelihood import viewpoint_groups
from multi_retrieval import CACHE as RETRIEVAL
from portfolio_ranker import evaluate, paired_interval
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import SPLITS
from sift_query_links import catalog_split
from sighting_consensus import graph_groups
from soft_gallery_em import centers, responsibilities, revision, update
from verify_query_rank import blocks
from view_conditional_retrieval import load_case
from view_stable_subspaces import view_embedding
from wildlife import ROOT, load, normalize


def make(train, frame, x, species, seed):
    baseline = load_case(train, frame, x, species, seed)
    g, q = catalog_split(train, frame, species, seed)
    assert np.array_equal(q, baseline.query)
    names, labels = np.unique(frame.iloc[g].identity.to_numpy(), return_inverse=True)
    assert np.array_equal(names, baseline.names)
    label_view = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    gv, qv = label_view[g], label_view[q]
    a, b = view_embedding(normalize(x[g]), normalize(x[q]), labels, gv, len(names))
    retrieval = read(RETRIEVAL / f'{species}_{seed}.npz')
    assert np.array_equal(q, retrieval['query'][blocks(retrieval)[:-1]])
    component = graph_groups(retrieval['neighbors'], retrieval['links'], .974)
    return SimpleNamespace(case=baseline.case, prior=baseline.prior, novelty=baseline.novelty,
                           names=names, gallery=a, q=b, ids=q, labels=labels, groups=component,
                           gview=gv, qview=qv, agrees=baseline.agrees)


def offer(base, minimum, amount):
    anchor = responsibilities(base.prior, base.novelty, base.groups, minimum)
    # Retain a small amount of independent posterior evidence even without
    # local corroboration, and give much more weight to agreed identities.
    anchor *= np.where(base.agrees, 1., .28)
    reference = centers(base.gallery, base.labels, len(base.names))
    pooled = update(base.q, reference, base.q, anchor, base.groups, np.arange(len(base.q)), amount)
    missing = np.zeros_like(pooled)
    modest = pooled.copy()
    for pose in np.unique(base.qview):
        if pose == 'missing':
            continue
        gallery = base.gview == pose
        query = np.flatnonzero(base.qview == pose)
        count = np.bincount(base.labels[gallery], minlength=len(base.names))
        absent = count == 0
        same_view = anchor * (base.qview == pose)[:, None]
        center = centers(base.gallery[gallery], base.labels[gallery], len(base.names))
        fallback = 1.12 * normalize(reference)
        improved = update(base.q, center + fallback, base.q, same_view, base.groups, query, amount)
        missing[query] = np.where(absent[None, :], improved, 0.)
        modest[query] = np.where(absent[None, :], improved, .30 * pooled[query])
    return np.stack([pooled, missing, modest], axis=2)


def run(train, test, frame, x, species, output):
    development = SPLITS[species]
    held = (TEST_LIKE_SEED, SECONDARY[species])
    checks = (*development, *held)
    cases = {s: make(train, frame, x, species, s) for s in checks}
    grid = [(f, p) for f in (.48, .62) for p in (2.4, 4.2)]
    evidence = {(s, *key): offer(case, *key) for s, case in cases.items() for key in grid}
    options = [(*key, style, w, mode) for key in grid for style in range(3)
               for w in (2.5, 5., 8.) for mode in ('known', 'joint')]

    def order(s, option):
        floor, amp, *kwargs = option
        return revision(cases[s], evidence[s, floor, amp], *kwargs)

    def score(s, option):
        return evaluate(cases[s].case, order(s, option))

    def prefer(option):
        a = [score(s, option) for s in development]
        diff = [v['candidate'] - v['baseline'] for v in a]
        return .56 * np.mean([m['weighted_gain'] for m in a]) + .44 * np.mean(diff) + .58 * min(diff)

    settings = {mode: max([o for o in options if o[-1] == mode], key=prefer) for mode in ('known', 'joint')}
    validation = {m: {s: score(s, config) for s in checks} for m, config in settings.items()}
    possible = [m for m, v in validation.items() if all(
        stat['candidate'] >= stat['baseline'] - .5 / stat['queries'] for stat in v.values()) and all(
        v[s]['candidate'] > v[s]['baseline'] and v[s]['weighted_gain'] > 0 for s in held)]
    selected = max(possible, key=lambda m: prefer(settings[m])) if possible else None
    report = {'selected': selected, 'settings': settings, 'validation': validation}
    if selected:
        base = make(train, frame, x, species, 'test')
        floor, amp, *args = settings[selected]
        revised = revision(base, offer(base, floor, amp), *args)
        ids = frame.iloc[base.ids].id
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(r) for r in base.case.before])
        mask = test.species.eq(species)
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(pd.Series([' '.join(r) for r in revised], index=ids))
        report['first_changes'] = int((revised[:, 0] != base.case.before[:, 0]).sum())
        report['paired_95_percent_intervals'] = {
            s: paired_interval(cases[s].case, order(s, settings[selected])) for s in held}
    print(species, selected, settings, flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPLITS)
    args = parser.parse_args()
    train, test, frame, x = load()
    prepare(train, frame, x)
    original = pd.read_csv(ROOT / REFERENCE)
    output = original.copy()
    report = {'reference': REFERENCE, 'test_rows': len(test), 'species': {}}
    for sp in ([args.species] if args.species else SPLITS):
        report['species'][sp] = run(train, test, frame, x, sp, output)
    verify_submission(output, test, train)
    assert set(output.id).isdisjoint(train.id)
    suffix = f'_{args.species}' if args.species else ''
    if not output.equals(original):
        report['candidate'] = f'submission_view_anchor_adaptation{suffix}.csv'
        output.to_csv(ROOT / report['candidate'], index=False)
    (ROOT / f'view_anchor_adaptation_results{suffix}.json').write_text(json.dumps(report, indent=2) + '\n')
