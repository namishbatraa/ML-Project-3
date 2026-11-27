"""Rebalance predictions across independent sighting groups with soft class priors."""
import json

import numpy as np
import pandas as pd
from scipy.special import softmax

from catalog_counterfactual import SECONDARY
from collaborative_ranker import evidence
from episodic_ranker import anchor_novelty, placement
from gallery_match_probability import CACHE as PHOTO
from gallery_metric_modes import TEST_LIKE_SEED
from latest_portfolio_forecasts import CACHE as BASE, REFERENCE, prepare
from multi_retrieval import CACHE as RETRIEVAL
from portfolio_ranker import evaluate, paired_interval
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import SPLITS, insert_novel
from sighting_consensus import graph_groups
from sift_query_links import catalog_split
from verify_query_rank import blocks
from view_kernel_evidence import retrieve
from wildlife import ROOT, load


def build(train, frame, x, species, seed):
    pack = retrieve(train, frame, x, species, seed)
    case, conditional, novelty, _, _, names = evidence(species, seed, pack, BASE)
    old_p = anchor_novelty(conditional, novelty, placement(case.before))
    mass = np.column_stack([conditional * (1. - old_p[:, None]), old_p])
    p = read(PHOTO / f'{species}_{seed}.npz')
    graph = read(RETRIEVAL / f'{species}_{seed}.npz')
    query = pack['query']
    assert np.array_equal(query, graph['query'][blocks(graph)[:-1]]) and np.array_equal(p['query'], query)
    assert np.array_equal(p['names'], names)
    cluster = graph_groups(graph['neighbors'], graph['links'], .974)
    _, group, count = np.unique(cluster, return_inverse=True, return_counts=True)
    photo = p['X'][:, :, 5]
    standardized = (photo - photo.mean(axis=1, keepdims=True)) / np.maximum(photo.std(axis=1, keepdims=True), .01)
    direct = softmax(1.6 * standardized, axis=1)
    gallery, _ = catalog_split(train, frame, species, seed)
    counts = np.bincount(np.searchsorted(names, frame.iloc[gallery].identity.to_numpy()), minlength=len(names))
    return case, names, query, mass, direct, group, count, counts


def estimate(case, mode, pull, confidence_weight=0.):
    _, _, _, mass, direct, group, count, gallery_count = case
    group_weight = (1. / count[group]) ** .7
    group_weight *= 1. - confidence_weight * (1. - mass.max(axis=1))
    mutual = np.sqrt(direct * mass[:, :-1])
    reliability = (mutual.max(axis=1) - .16).clip(0., .8)
    flat = np.sqrt(gallery_count)
    flat /= flat.sum()
    votes = np.bincount(mass[:, :-1].argmax(axis=1), weights=group_weight * reliability,
                        minlength=len(flat))
    priors = flat if mode == 'catalog' else (votes + 9. * flat) / (votes.sum() + 9.)
    # The unknown mass has no class frequency constraint. Known columns can
    # deviate from the prior because the competition can contain rare or
    # unusually common animals.
    marginal = priors * (group_weight @ (1. - mass[:, -1]))
    log_mass = np.log(np.maximum(mass, 1e-8))
    bias = np.zeros(len(priors))
    for _ in range(12):
        current = softmax(log_mass + np.r_[bias, 0.], axis=1)
        allocated = group_weight @ current[:, :-1]
        correction = np.log((marginal + .12) / (allocated + .12))
        bias = ((1. - pull) * bias + pull * correction).clip(-.85, .85)
    return softmax(log_mass + np.r_[bias, 0.], axis=1)


def revise(case, model, blend, gate, mode):
    c, names, _, mass, *_ = case
    p = (1 - blend) * mass + blend * model
    rank = np.argsort(-p[:, :-1], axis=1, kind='stable')[:, :5]
    previous = placement(c.before)
    pos = previous
    if mode == 'joint':
        within = np.take_along_axis(p[:, :-1], rank, axis=1)
        pos = np.clip((within > p[:, -1:]).sum(axis=1), np.maximum(0, previous - 1), np.minimum(5, previous + 1))
    order = insert_novel(names[rank].astype(c.before.dtype), pos)
    use = (np.abs(p - mass).max(axis=1) > gate) & (mass.max(axis=1) < .95)
    return np.where(use[:, None], order, c.before)


def run(train, test, frame, x, species, output):
    dev = SPLITS[species]
    checks = (TEST_LIKE_SEED, SECONDARY[species])
    cases = {s: build(train, frame, x, species, s) for s in (*dev, *checks)}
    keys = [(m, p) for m in ('catalog', 'trusted_votes') for p in (.22, .48, .80)]
    models = {(s, *k): estimate(c, *k) for s, c in cases.items() for k in keys}
    policies = [(k, b, g, mode) for k in keys for b in (.25, .5, .75)
                for g in (.014, .04, .065) for mode in ('known', 'joint')]

    def ordering(seed, choice):
        key, *p = choice
        return revise(cases[seed], models[seed, *key], *p)

    def merit(choice):
        m = [evaluate(cases[s][0], ordering(s, choice)) for s in dev]
        difference = [v['candidate'] - v['baseline'] for v in m]
        return np.mean(difference) + .55 * min(difference) + .4 * np.mean([v['weighted_gain'] for v in m])

    best = max(policies, key=merit)
    validation = {s: {**evaluate(c[0], ordering(s, best)),
                      'paired_interval': paired_interval(c[0], ordering(s, best))} for s, c in cases.items()}
    success = all(validation[s]['candidate'] > validation[s]['baseline'] and
                  validation[s]['weighted_gain'] > 0. for s in checks)
    report = {'setting': best, 'accepted': bool(success), 'validation': validation}
    if success:
        formal = build(train, frame, x, species, 'test')
        key, *options = best
        revised = revise(formal, estimate(formal, *key), *options)
        ids = frame.iloc[formal[2]].id
        assert output.set_index('id').loc[ids, 'predictions'].tolist() == [' '.join(r) for r in formal[0].before]
        use = test.species.eq(species)
        output.loc[use, 'predictions'] = output.loc[use, 'id'].map(
            pd.Series([' '.join(r) for r in revised], index=ids))
        report['official_changes'] = int(np.any(revised != formal[0].before, axis=1).sum())
    print(species, best, success, flush=True)
    return report


if __name__ == '__main__':
    train, test, frame, x = load()
    prepare(train, frame, x)
    base = pd.read_csv(ROOT / REFERENCE)
    output = base.copy()
    report = {'reference': REFERENCE, 'species': {s: run(train, test, frame, x, s, output) for s in SPLITS}}
    verify_submission(output, test, train)
    if not output.equals(base):
        report['candidate'] = 'submission_cohort_mass_transport.csv'
        output.to_csv(ROOT / report['candidate'], index=False)
    (ROOT / 'cohort_mass_transport_results.json').write_text(json.dumps(report, indent=2) + '\n')
