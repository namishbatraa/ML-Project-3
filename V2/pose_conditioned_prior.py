"""Smooth cross-fitted identity prevalence by viewpoint using unlabeled sightings."""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from catalog_counterfactual import SECONDARY
from current_portfolio_forecasts import REFERENCE, prepare
from gallery_metric_modes import TEST_LIKE_SEED
from identity_likelihood import viewpoint_groups
from multi_retrieval import CACHE
from portfolio_ranker import evaluate, paired_interval
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import SPLITS, insert_novel
from sift_query_links import catalog_split
from sighting_consensus import graph_groups
from verify_query_rank import blocks
from view_conditional_retrieval import load_case
from wildlife import ROOT, load


def table(train, frame, x, species, seed):
    before = load_case(train, frame, x, species, seed)
    gallery, query = catalog_split(train, frame, species, seed)
    assert np.array_equal(query, before.query)
    label = np.searchsorted(before.names, frame.iloc[gallery].identity.to_numpy())
    assert np.array_equal(before.names[label], frame.iloc[gallery].identity.to_numpy())
    v = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    vocab = np.unique(v[np.r_[gallery, query]])
    gav, qav = np.searchsorted(vocab, v[gallery]), np.searchsorted(vocab, v[query])
    count = np.zeros((len(vocab), len(before.names)), dtype=np.float32)
    np.add.at(count, (gav, label), 1.)
    source = read(CACHE / f'{species}_{seed}.npz')
    assert np.array_equal(query, source['query'][blocks(source)[:-1]])
    groups = graph_groups(source['neighbors'], source['links'], .974)
    independent = np.bincount(groups)[groups]
    trusted = np.clip((before.prior.max(axis=1) - .53) / .47, 0., 1.)
    weights = (trusted * (1. - before.novelty)**2 / independent)[:, None] * before.prior
    weights *= np.where(before.agrees, 1., .45)
    return SimpleNamespace(base=before, count=count, gview=gav, qview=qav, groups=groups,
                           weights=weights.astype(np.float32), values=vocab)


def factors(case, strength):
    # Expected capture distribution for each catalog identity, shrunk
    # toward the whole gallery when an identity has only a few photos.
    count = case.count
    size = count.sum(axis=0)
    typical = (count.sum(axis=1) + 2.) / (count.sum() + 2. * len(count))
    known_pose = (count + 2.7 * typical[:, None]) / (size + 2.7)[None, :]
    class_prior = np.sqrt(size)
    class_prior /= class_prior.sum()
    pseudo = case.weights
    group = case.groups
    current = np.zeros((len(count), len(size)), dtype=np.float32)
    np.add.at(current, case.qview, pseudo)
    excluded = np.zeros((int(group.max()) + 1, len(size)), dtype=np.float32)
    np.add.at(excluded, group, pseudo)
    pooled = np.maximum(current.sum(axis=0) - excluded[group], 0.)
    global_ratio = (pooled + strength * len(size) * class_prior) / (
        pooled.sum(axis=1, keepdims=True) + strength * len(size))
    global_ratio /= class_prior
    posterior = np.zeros_like(pseudo)
    class_strength = strength * (1.35 + np.sqrt(size))
    for v in np.unique(case.qview):
        own = np.flatnonzero(case.qview == v)
        if case.values[v] == 'missing':
            continue
        excluded_local = np.zeros_like(excluded)
        np.add.at(excluded_local, group[own], pseudo[own])
        seen = np.maximum(current[v] - excluded_local[group[own]], 0.)
        density = (seen + class_strength * known_pose[v]) / (pooled[own] + class_strength)
        posterior[own] = np.clip(np.log(np.maximum(density / known_pose[v], 1e-7)), -.64, .64)
    broad = np.clip(np.log(np.maximum(global_ratio, 1e-6)), -.64, .64)
    return np.stack([posterior, .68 * posterior + .32 * broad, .40 * posterior + .60 * broad], axis=2)


def revised(view, score, setting):
    kind, w, cutoff = setting
    base = view.base
    updated = base.prior * np.exp(w * score[:, :, kind])
    order = np.argsort(-updated, axis=1, kind='stable')[:, :5]
    names = base.names[order].astype(base.case.before.dtype)
    result = insert_novel(names, base.position)
    confident = np.maximum(base.prior.max(axis=1) * (1. - base.novelty), base.novelty)
    allowed = (confident < cutoff) & (view.values[view.qview] != 'missing')
    return np.where(allowed[:, None], result, base.case.before)


def run(train, test, frame, x, species, output):
    dev = SPLITS[species]
    held = (TEST_LIKE_SEED, SECONDARY[species])
    checks = (*dev, *held)
    cases = {s: table(train, frame, x, species, s) for s in checks}
    signals = {(s, z): factors(c, z) for s, c in cases.items() for z in (.75, 1.9, 4.3)}
    options = [(z, c, w, cut) for z in (.75, 1.9, 4.3) for c in range(3)
               for w in (.27, .56, .87) for cut in (.85, .94)]

    def order(s, setting):
        z, *config = setting
        return revised(cases[s], signals[s, z], config)

    def grade(s, setting):
        return evaluate(cases[s].base.case, order(s, setting))

    def merit(setting):
        v = [grade(s, setting) for s in dev]
        change = [m['candidate'] - m['baseline'] for m in v]
        return .57 * np.mean([m['weighted_gain'] for m in v]) + .43 * np.mean(change) + .62 * min(change)

    best = max(options, key=merit)
    values = {s: grade(s, best) for s in checks}
    selected = all(r['candidate'] >= r['baseline'] - .5 / r['queries'] for r in values.values()) and all(
        values[s]['candidate'] > values[s]['baseline'] and values[s]['weighted_gain'] > 0. for s in held)
    report = {'selected': selected, 'setting': best, 'validation': values}
    if selected:
        actual = table(train, frame, x, species, 'test')
        z, *config = best
        result = revised(actual, factors(actual, z), config)
        ids = frame.iloc[actual.base.query].id
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(row) for row in actual.base.case.before])
        mask = test.species.eq(species)
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(pd.Series([' '.join(row) for row in result], index=ids))
        report['first_changes'] = int((actual.base.case.before[:, 0] != result[:, 0]).sum())
        report['paired_95_percent_intervals'] = {
            s: paired_interval(cases[s].base.case, order(s, best)) for s in held}
    print(species, selected, best, flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPLITS)
    args = parser.parse_args()
    train, test, frame, x = load()
    prepare(train, frame, x)
    original = pd.read_csv(ROOT / REFERENCE)
    revised_csv = original.copy()
    record = {'reference': REFERENCE, 'test_rows': len(test), 'species': {}}
    for sp in ([args.species] if args.species else SPLITS):
        record['species'][sp] = run(train, test, frame, x, sp, revised_csv)
    verify_submission(revised_csv, test, train)
    assert set(revised_csv.id).isdisjoint(train.id)
    suffix = f'_{args.species}' if args.species else ''
    if not revised_csv.equals(original):
        record['candidate'] = f'submission_pose_conditioned_prior{suffix}.csv'
        revised_csv.to_csv(ROOT / record['candidate'], index=False)
    (ROOT / f'pose_conditioned_prior_results{suffix}.json').write_text(json.dumps(record, indent=2) + '\n')
