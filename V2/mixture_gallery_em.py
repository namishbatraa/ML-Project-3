"""Adapt several appearance prototypes per identity with leave-burst-out scoring."""
import argparse
from copy import copy
import json

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage

from catalog_counterfactual import SECONDARY
from episodic_ranker import anchor, anchor_novelty, placement
from gallery_metric_modes import TEST_LIKE_SEED
from latest_portfolio_forecasts import prepare
from portfolio_ranker import evaluate, paired_interval
from pose_rank_pipeline import verify_submission
from retrieval_refinement import SPLITS
from soft_gallery_em import make, proposal, responsibilities, revision, update
from wildlife import ROOT, load, normalize


REFERENCE = 'submission_soft_gallery_em.csv'


def previous_reference(base, seed, settings):
    if not settings['selected']:
        return base
    floor, strength, *choice = settings['settings'][settings['selected']]
    before = revision(base, proposal(base, floor, strength), *choice)
    if seed != 'test':
        checked = settings['validation'][settings['selected']][str(seed)]['candidate']
        assert np.isclose(evaluate(base.case, before)['candidate'], checked, atol=1e-10, rtol=0)
    result = copy(base)
    result.case = copy(base.case)
    result.case.before = before
    prior = anchor((None, None, None, None, None, None, base.prior, base.names), before)
    result.prior = prior
    result.novelty = anchor_novelty(prior, base.novelty, placement(before))
    return result


def groups_for(gallery, views, scheme):
    if scheme == 'view':
        _, codes = np.unique(views, return_inverse=True)
        return codes
    count = min(4, max(1, round(np.sqrt(len(gallery) / 1.55))))
    if count == 1:
        return np.zeros(len(gallery), dtype=np.int32)
    return cut_tree(linkage(gallery, method='ward'), n_clusters=[count]).ravel()


def components(base, scheme):
    all_centers, labels, view, size = [], [], [], []
    for identity in range(len(base.names)):
        active = base.labels == identity
        g, look = base.gallery[active], base.gview[active]
        family = groups_for(g, look, scheme)
        for k in np.unique(family):
            use = family == k
            h, n = np.unique(look[use], return_counts=True)
            all_centers.append(g[use].sum(axis=0))
            labels.append(identity)
            view.append(h[n.argmax()])
            size.append(int(use.sum()))
    class_code = np.array(labels, dtype=np.int32)
    breaks = np.r_[0, np.cumsum(np.bincount(class_code))[:-1]]
    return np.stack(all_centers), class_code, np.asarray(view), np.asarray(size), breaks


def allocate(score, weights, components, size, breaks, temperature):
    # A stable softmax inside each identity allocates one query assignment
    # across its appearance components. Different identities never share it.
    score = temperature * score + .30 * np.log1p(size)[None, :]
    maximum = np.maximum.reduceat(score, breaks, axis=1)
    relative = np.exp(score - maximum[:, components])
    total = np.add.reduceat(relative, breaks, axis=1)
    return weights[:, components] * relative / np.maximum(total[:, components], 1e-8)


def mixture_difference(base, raw, class_code, views, support, breaks, floor, amount):
    representative = normalize(raw)
    measure = base.query @ representative.T
    pose = (base.qview[:, None] == views) & (base.qview[:, None] != 'missing')
    # View labels can be missing or imperfect. They tilt allocation without
    # blocking an appearance match from a different viewpoint.
    affinity = measure + .048 * pose
    parent = responsibilities(base.prior, base.novelty, base.groups, floor)
    weights = allocate(affinity, parent, class_code, support, breaks, 9.)
    delta = update(base.query, raw, base.query, weights, base.groups, np.arange(len(base.query)), amount)
    adjusted = affinity + delta
    best = np.maximum.reduceat(adjusted, breaks, axis=1) - np.maximum.reduceat(affinity, breaks, axis=1)
    empty = np.exp(7. * affinity) * (support[None, :]**.30)
    new = empty * np.exp(7. * delta)
    marginal = np.log(np.maximum(np.add.reduceat(new, breaks, axis=1), 1e-7) /
                      np.maximum(np.add.reduceat(empty, breaks, axis=1), 1e-7)) / 7.
    return np.stack([best, marginal, .45 * best + .55 * marginal], axis=2)


def run(train, test, frame, x, species, out, initial):
    dev = SPLITS[species]
    hold = (TEST_LIKE_SEED, SECONDARY[species])
    checks = (*dev, *hold)
    cases = {s: previous_reference(make(train, frame, x, species, s), s, initial) for s in checks}
    groups = {(s, scheme): components(base, scheme) for s, base in cases.items() for scheme in ('view', 'appearance')}
    generation = [(group, f, a) for group in ('view', 'appearance')
                  for f in (.50, .64) for a in (2.4, 4.2)]
    signals = {(s, *settings): mixture_difference(base, *groups[s, settings[0]], *settings[1:])
               for s, base in cases.items() for settings in generation}
    options = [(*g, c, w, mode) for g in generation for c in (0, 1, 2) for w in (2.5, 5.5, 8.)
               for mode in ('known', 'joint')]

    def order(seed, opt):
        group, floor, amount, *setting = opt
        return revision(cases[seed], signals[seed, group, floor, amount], *setting)

    def evaluate_setting(seed, opt):
        return evaluate(cases[seed].case, order(seed, opt))

    def merit(setting):
        stats = [evaluate_setting(s, setting) for s in dev]
        change = [r['candidate'] - r['baseline'] for r in stats]
        return .58 * np.mean([r['weighted_gain'] for r in stats]) + .42 * np.mean(change) + .65 * min(change)

    settings = {mode: max([a for a in options if a[-1] == mode], key=merit) for mode in ('known', 'joint')}
    confirmed = {mode: {s: evaluate_setting(s, opt) for s in checks} for mode, opt in settings.items()}
    viable = [m for m, d in confirmed.items() if all(
        r['candidate'] >= r['baseline'] - .5 / r['queries'] for r in d.values()) and all(
        d[s]['candidate'] > d[s]['baseline'] and d[s]['weighted_gain'] > 0 for s in hold)]
    selected = max(viable, key=lambda m: merit(settings[m])) if viable else None
    result = {'selected': selected, 'settings': settings, 'validation': confirmed}
    if selected:
        base = previous_reference(make(train, frame, x, species, 'test'), 'test', initial)
        key, floor, amount, *setting = settings[selected]
        signal = mixture_difference(base, *components(base, key), floor, amount)
        final = revision(base, signal, *setting)
        ids = frame.iloc[base.ids].id
        truth = out.set_index('id').loc[ids, 'predictions']
        assert np.array_equal(truth.to_numpy(), [' '.join(pred) for pred in base.case.before])
        rows = test.species.eq(species)
        out.loc[rows, 'predictions'] = out.loc[rows, 'id'].map(pd.Series(
            [' '.join(pred) for pred in final], index=ids))
        result['test_first_changes'] = int((base.case.before[:, 0] != final[:, 0]).sum())
        result['paired_95_percent_intervals'] = {
            s: paired_interval(cases[s].case, order(s, settings[selected])) for s in hold}
    print(species, selected, settings, flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPLITS)
    args = parser.parse_args()
    train, test, frame, features = load()
    prepare(train, frame, features)
    prior = json.loads((ROOT / 'soft_gallery_em_results.json').read_text())['species']
    previous = pd.read_csv(ROOT / REFERENCE)
    output = previous.copy()
    report = {'reference': REFERENCE, 'test_rows': len(test), 'species': {}}
    for s in ([args.species] if args.species else SPLITS):
        report['species'][s] = run(train, test, frame, features, s, output, prior[s])
    verify_submission(output, test, train)
    assert set(output.id).isdisjoint(train.id)
    suffix = f'_{args.species}' if args.species else ''
    if not output.equals(previous):
        report['candidate'] = f'submission_mixture_gallery_em{suffix}.csv'
        output.to_csv(ROOT / report['candidate'], index=False)
    (ROOT / f'mixture_gallery_em_results{suffix}.json').write_text(json.dumps(report, indent=2) + '\n')
