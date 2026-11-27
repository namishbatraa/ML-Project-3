"""Test whether collaborative reconstruction improves the deployed ensemble."""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import softmax

from activation_copula import retrieve as retrieve_activation
from catalog_counterfactual import SECONDARY
from collaborative_gallery import retrieve
from episodic_gallery import EPISODES
from episodic_ranker import anchor, placement
from gallery_metric_modes import TEST_LIKE_SEED
from known_identity_head import UNKNOWN
from partial_sift_transport import retrieve as retrieve_transport
from portfolio_cases import OTHER, build_cases
from portfolio_ranker import (SOURCE, evaluate, fit_models, forecasts, joined, paired_interval,
                              rank, scores_by_identity)
from pose_rank_pipeline import read, verify_submission
from query_link_arbitration import Case, make_predictions, revise
from retrieval_refinement import SPLITS, insert_novel
from scene_context import retrieve as retrieve_scene
from sift_arbitration import move
from verify_query_rank import blocks
from wildlife import ROOT, load


REFERENCE = 'submission_portfolio_ranker.csv'
CACHE = ROOT / 'portfolio_forecast_cache'


def joint_retrieval(train, frame, features, species, seed):
    sources = [(retrieve_activation, (1, 3)), (retrieve, (2, 3)),
               (retrieve_scene, (1, 4)), (retrieve_transport, (0, 3, 4))]
    reference = None
    signals = []
    for loader, channels in sources:
        result = loader(train, frame, features, species, seed)
        if reference is None:
            reference = result
        else:
            assert np.array_equal(reference['query'], result['query'])
            assert np.array_equal(reference['names'], result['names'])
        signals.append(result['X'][:, :, channels])
    return {**reference, 'X': np.concatenate(signals, axis=2)}


SIGNALS = {
    'collaborative': (retrieve, (2, 3, 5, 8)),
    'activation': (retrieve_activation, (0, 1, 3, 4, 5)),
    'scene': (retrieve_scene, (0, 1, 2, 3, 4)),
    'transport': (retrieve_transport, (0, 1, 2, 3, 4)),
    'joint_specialists': (joint_retrieval, (0, 1, 2, 3, 4, 5, 6, 7, 8)),
}


def cache_forecast(species, seed, case, fitted, policy):
    path = CACHE / f'{species}_{seed}.npz'
    model, weight, _, _ = policy
    posterior = (1 - weight) * case.prior + weight * fitted[model]
    np.savez_compressed(path, posterior=posterior, names=case.data['names'], span=blocks(case.data),
                        before=rank(case, fitted, policy), query=case.queries, target=case.target,
                        groups=case.groups, known=case.known, weights=case.weights)


def produce_forecasts(train, test, frame, features, species, seeds):
    CACHE.mkdir(exist_ok=True)
    if all((CACHE / f'{species}_{s}.npz').exists() for s in (*seeds, 'test')):
        return
    report = json.loads((ROOT / 'portfolio_ranker_results.json').read_text())['species'][species]
    policy = report['settings'][report['selected']]
    original = pd.read_csv(ROOT / SOURCE)
    development = SPLITS[species]
    records = {s: build_cases(train, test, frame, features, species, s, original)
               for s in (*seeds, *EPISODES)}
    fitting = [(records[s], .6 if s in EPISODES else 1.) for s in (*development, *EPISODES)]
    groups = train.loc[train.species == species, 'identity'].to_numpy()
    scores = scores_by_identity(records, fitting, seeds, groups)
    for s, fit in scores.items():
        order = rank(records[s], fit, policy)
        measured = evaluate(records[s], order)
        prior = report['validation'][report['selected']][str(s)]
        assert np.isclose(measured['candidate'], prior['candidate'], atol=1e-8, rtol=0), (s, measured, prior)
        cache_forecast(species, s, records[s], fit, policy)
    print(species, 'reproduced the deployed rankings on every labeled split', flush=True)
    target = build_cases(train, test, frame, features, species, 'test', original)
    data, weights = joined(fitting)
    p = {name: np.zeros(len(target.prior), dtype=np.float32) for name in ('linear', 'trees', 'listwise')}
    forecasts(fit_models(data, weights, None), target, None, p)
    p['ensemble'] = .42 * p['linear'] + .31 * p['trees'] + .27 * p['listwise']
    order = rank(target, p, policy)
    reference = pd.read_csv(ROOT / REFERENCE).set_index('id')
    expected = reference.loc[frame.iloc[target.queries].id, 'predictions']
    assert np.array_equal(expected, [' '.join(row) for row in order])
    cache_forecast(species, 'test', target, p, policy)
    print(species, 'reproduced the official-test file exactly', flush=True)


def evidence(species, seed, gallery, forecasts=CACHE):
    previous = read(forecasts / f'{species}_{seed}.npz')
    cols, queries = gallery['names'], gallery['query']
    assert np.array_equal(previous['query'], queries)
    row = np.repeat(np.arange(len(queries)), np.diff(previous['span']))
    name = previous['names']
    keep = (name != UNKNOWN) & (name != OTHER)
    columns = np.searchsorted(cols, name[keep])
    assert np.array_equal(cols[columns], name[keep])
    probability = np.zeros((len(queries), len(cols)), dtype=np.float32)
    probability[row[keep], columns] = previous['posterior'][keep]
    absent = probability == 0
    outside = previous['posterior'][name == OTHER]
    probability += absent * (outside / np.maximum(absent.sum(axis=1), 1))[:, None]
    probability /= probability.sum(axis=1, keepdims=True)
    before = previous['before']
    anchored = anchor((None, None, None, None, None, None, probability, cols), before)
    x = gallery['X']
    scaled = (x - x.mean(axis=1, keepdims=True)) / np.maximum(x.std(axis=1, keepdims=True), 1e-7)
    c = SimpleNamespace(**{k: previous[k] for k in ('before', 'target', 'known', 'weights', 'groups')})
    return c, anchored, previous['posterior'][name == UNKNOWN], scaled, gallery['observed'], cols


def blend(inputs, option, channels):
    case, prior, n, profiles, seen, names = inputs
    expert, weight, gate = option
    scores = profiles[:, :, expert] if expert >= 0 else profiles[:, :, channels].mean(axis=2)
    opinion = softmax(1.75 * scores, axis=1)
    if gate == 'density':
        # Use scene evidence as a bounded likelihood correction. It should
        # decide a close contest without discarding the identity matcher.
        candidate = np.log(np.maximum(prior, 1e-9)) + weight * np.clip(scores, -2.5, 2.5)
    else:
        candidate = (1 - weight) * prior + weight * opinion
    ordering = names[np.argsort(-candidate, axis=1, kind='stable')[:, :5]].astype(case.before.dtype)
    output = insert_novel(ordering, placement(case.before))
    supported = (prior.max(axis=1) < .94) & (n < .94)
    supported &= np.any(profiles != 0., axis=(1, 2))
    if gate == 'cross_view':
        supported &= ~seen[np.arange(len(n)), opinion.argmax(axis=1)]
    return np.where(supported[:, None], output, case.before)


def actions(inputs, channels):
    case, prior, novelty, profiles, seen, names = inputs
    score_order = np.argsort(-profiles, axis=1, kind='stable')
    score_ranks = np.argsort(score_order, axis=1, kind='stable')
    credit = 1. / np.arange(1, 6)
    base = (case.before == case.target[:, None]) @ credit
    choices, features, receiver, gain = [], [], [], []
    for i, columns in enumerate(score_order):
        if prior[i].max() > .94 or novelty[i] > .94 or not np.any(profiles[i]):
            continue
        current = case.before[i]
        known = current[current != UNKNOWN]
        baseline = np.searchsorted(names, known)
        leader = baseline[0]
        nominees = np.unique(columns[:3, channels])
        for col in nominees:
            if col == leader:
                continue
            existing = np.flatnonzero(baseline == col)
            original = int(existing[0]) if len(existing) else 5
            row = np.r_[profiles[i, col], profiles[i, col] - profiles[i, leader],
                        np.log1p(score_ranks[i, col]), np.log1p(score_ranks[i, leader]),
                        prior[i, col], prior[i, leader], novelty[i],
                        np.log(max(prior[i, col], 1e-8) / max(prior[i, leader], 1e-8)),
                        seen[i, col], seen[i, leader], original, (score_ranks[i, col] < 3).sum()]
            for slot in range(min(original, len(known))):
                changed = move(current, names[col], slot)
                choices.append(changed)
                features.append(np.r_[row, slot, prior[i, baseline[slot]], 0.])
                receiver.append(i)
                gain.append(float((changed == case.target[i]) @ credit - base[i]))
    owner = np.array(receiver, dtype=np.int32)
    fold_data = {'X': prior[:, :1], 'groups': case.groups, 'y': case.known}
    return Case((fold_data, {'groups': case.groups}), case.before, case.target,
                np.array(choices), np.array(features, dtype=np.float32), owner, owner.copy(),
                np.array(gain), case.weights, {})


def run(train, test, frame, x, species, seeds, signal, archive=CACHE, reference=REFERENCE):
    loader, channels = SIGNALS[signal]
    inputs = {s: evidence(species, s, loader(train, frame, x, species, s), archive) for s in seeds}
    development = SPLITS[species]
    cases = {s: actions(v, channels) for s, v in inputs.items()}
    estimates = {s: make_predictions([cases[i] for i in development if i != s], cases[s], s, species)
                 for s in seeds}
    experts = (-1, *channels)
    options = {
        'all': [(e, w, 'all') for e in experts for w in (.035, .08, .16, .29)],
        'cross_view': [(e, w, 'cross_view') for e in experts for w in (.035, .08, .16, .29)],
        'learned': [(head, floor) for head in ('ridge', 'trees', 'ensemble')
                    for floor in (.005, .016, .034, .060)],
    }
    if signal == 'scene':
        options['density'] = [(e, w, 'density') for e in (2, 3, 4) for w in (.09, .18, .31, .51)]
    if signal == 'joint_specialists':
        options['consensus'] = [(-1, w, 'density') for w in (.035, .09, .18, .29)]

    def assess(s, family, policy):
        output = (revise(cases[s], estimates[s], policy, 'preserve_novelty') if family == 'learned'
                  else blend(inputs[s], policy, channels))
        return evaluate(inputs[s][0], output)

    def merit(family, policy):
        stats = [assess(s, family, policy) for s in development]
        delta = [d['candidate'] - d['baseline'] for d in stats]
        return np.mean([stat['weighted_gain'] for stat in stats]) + .5 * np.mean(delta) + .7 * min(delta)

    settings = {family: max(grid, key=lambda p: merit(family, p)) for family, grid in options.items()}
    audits = {family: {s: assess(s, family, policy) for s in seeds} for family, policy in settings.items()}
    accepted = [m for m, audit in audits.items() if all(r['candidate'] >= r['baseline'] - .5 / r['queries']
                                                        for r in audit.values())
                and all(audit[s]['candidate'] > audit[s]['baseline'] and audit[s]['weighted_gain'] > 0
                        for s in (TEST_LIKE_SEED, SECONDARY[species]))]
    selected = max(accepted, key=lambda f: merit(f, settings[f])) if accepted else None
    report = {'reference': reference, 'species': species, 'signal': signal, 'selected': selected, 'channels': channels,
              'settings': settings, 'validation': audits}
    if selected:
        policy = settings[selected]
        actual = evidence(species, 'test', loader(train, frame, x, species, 'test'), archive)
        if selected == 'learned':
            pending = actions(actual, channels)
            votes = make_predictions([cases[s] for s in development], pending, 'test', species)
            output = revise(pending, votes, policy, 'preserve_novelty')
        else:
            output = blend(actual, policy, channels)
        revised = pd.read_csv(ROOT / reference)
        rows = read(archive / f'{species}_test.npz')['query']
        ids = frame.iloc[rows].id
        mask = test.species.eq(species)
        revised.loc[mask, 'predictions'] = revised.loc[mask, 'id'].map(pd.Series([' '.join(r) for r in output], index=ids))
        verify_submission(revised, test, train)
        assert set(revised.id).isdisjoint(train.id)
        report['candidate'] = f'submission_{signal}_{species}.csv'
        report['first_changes'] = int((actual[0].before[:, 0] != output[:, 0]).sum())
        report['paired_95_percent_intervals'] = {
            s: paired_interval(inputs[s][0], revise(cases[s], estimates[s], policy, 'preserve_novelty')
                               if selected == 'learned' else blend(inputs[s], policy, channels))
            for s in (TEST_LIKE_SEED, SECONDARY[species])
        }
        revised.to_csv(ROOT / report['candidate'], index=False)
    (ROOT / f'{signal}_ranker_results_{species}.json').write_text(json.dumps(report, indent=2) + '\n')
    print(species, selected, settings, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', default='leopard', choices=SPLITS)
    parser.add_argument('--signal', default='collaborative', choices=SIGNALS)
    parser.add_argument('--forecasts-only', action='store_true')
    args = parser.parse_args()
    train, test, frame, x = load()
    seeds = (*SPLITS[args.species], TEST_LIKE_SEED, SECONDARY[args.species])
    produce_forecasts(train, test, frame, x, args.species, seeds)
    if not args.forecasts_only:
        run(train, test, frame, x, args.species, seeds, args.signal)
