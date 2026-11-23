"""Train a pooled novelty reranker and export an audited competition candidate."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from catalog_counterfactual import SECONDARY
from episodic_ranker import anchor_novelty
from gallery_metric_modes import TEST_LIKE_SEED
from known_identity_head import UNKNOWN
from latest_portfolio_forecasts import CACHE, REFERENCE, prepare
from novelty_support import features
from portfolio_ranker import evaluate, paired_interval
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import SPLITS, insert_novel
from transfer_audit import build as transfer_features, decision, learn_and_predict
from wildlife import ROOT, load


def build(train, frame, x, species, seed):
    case = features(train, frame, x, species, seed)
    cached = read(CACHE / f'{species}_{seed}.npz')
    assert np.array_equal(cached['query'], case.query)
    p = anchor_novelty(case.known, cached['posterior'][cached['names'] == UNKNOWN], case.pos)
    ordered = case.case.before.copy()
    rows = np.flatnonzero(case.pos < 5)
    extra = np.argsort(-case.known[rows], axis=1, kind='stable')[:, :6]
    for r, choices in zip(rows, extra):
        retained = case.case.before[r, case.case.before[r] != UNKNOWN]
        extra_name = next(k for k in case.names[choices] if k not in retained)
        ordered[r] = np.append(retained, extra_name)
    show = case.known[np.arange(len(p))[:, None], np.searchsorted(case.names, ordered)]
    prior = np.column_stack([p, (1 - p[:, None]) * show, (1 - p) * (1 - show.sum(axis=1))])
    target = case.case.target
    match = ordered == target[:, None]
    y = np.where(target == UNKNOWN, 0, np.where(match.any(axis=1), match.argmax(axis=1) + 1, 6))
    assert np.array_equal(insert_novel(ordered, case.pos), case.case.before)
    view = frame.iloc[case.query].viewpoint.fillna('missing').str.lower().to_numpy()
    context = np.column_stack([case.X, p, show, case.pos, case.observed,
                               *(view == label for label in ('left', 'right', 'front', 'back')),
                               np.full(len(p), species == 'leopard')])
    return SimpleNamespace(**vars(case), ordered=ordered, prior=prior.clip(1e-6, 1.), Xall=context,
                           y=y, species=species)


def fit(training, excluded, species, pooled):
    masks = [~np.isin(c.case.groups, excluded) if c.species == species else np.ones(len(c.query), bool)
             for c in training]
    X = np.concatenate([c.Xall[m] for c, m in zip(training, masks)])
    y = np.concatenate([c.y[m] for c, m in zip(training, masks)])
    weights = np.concatenate([c.case.weights[m] * (1. if c.species == species else (.70 if pooled else 0.))
                              for c, m in zip(training, masks)])
    # Both heads learn the probability of each known rank, novelty, or a
    # missing true label. Give repeated animals less influence.
    groups = np.concatenate([np.char.add(c.species + '/', c.case.groups[m].astype(str))
                             for c, m in zip(training, masks)])
    _, inv, size = np.unique(groups, return_inverse=True, return_counts=True)
    weights /= size[inv] ** .28
    weights /= weights.mean()
    scaler = StandardScaler().fit(X)
    linear = LogisticRegression(C=.025, max_iter=550, tol=.0003).fit(scaler.transform(X).clip(-6, 6), y,
                                                         sample_weight=weights)
    tree = HistGradientBoostingClassifier(max_iter=65, learning_rate=.080, max_leaf_nodes=9, max_bins=63,
                                          min_samples_leaf=55, l2_regularization=25., random_state=835)
    tree.fit(X, y, sample_weight=weights)
    assert np.array_equal(linear.classes_, np.arange(7)) and np.array_equal(tree.classes_, np.arange(7))
    return scaler, linear, tree


def forecast(model, inputs):
    scale, linear, tree = model
    return .54 * linear.predict_proba(scale.transform(inputs).clip(-6, 6)) + .46 * tree.predict_proba(inputs)


def rankings(data, forecast, policy):
    head, blend, smallest, radius, mode = policy
    chance = (1 - blend) * data.prior + blend * forecast[head]
    slots = np.arange(6)
    place = np.arange(5)
    ranks = place[None, :] + 1 + (place[None, :] >= slots[:, None])
    rr = np.where(ranks <= 5, 1. / ranks, 0.)
    value = chance[:, 1:6] @ rr.T + chance[:, :1] * np.r_[1. / np.arange(1, 6), 0.]
    choices = np.abs(slots - data.pos[:, None]) <= radius
    if mode == 'cross_view':
        choices &= (~data.observed)[:, None] | (slots > data.pos[:, None])
    if mode == 'demote':
        choices &= slots >= data.pos[:, None]
    if mode == 'promote':
        choices &= slots <= data.pos[:, None]
    row = np.arange(len(chance))
    better = np.where(choices, value, -np.inf).argmax(axis=1)
    best = np.where(value[row, better] - value[row, data.pos] > smallest, better, data.pos)
    return insert_novel(data.ordered, best)


def run(train, test, frame, x, species, cases, output):
    dev = SPLITS[species]
    checks = (TEST_LIKE_SEED, SECONDARY[species])
    other = next(s for s in SPLITS if s != species)
    groups = np.unique(train.loc[train.species.eq(species), 'identity'].to_numpy())
    estimates = {s: {k: np.full(cases[species][s].prior.shape, np.nan) for k in ('pooled', 'single')}
                 for s in (*dev, *checks)}
    for _, indices in GroupKFold(4).split(groups, groups=groups):
        excluded = groups[indices]
        models = {}
        pooled_source = [cases[other][k] for k in SPLITS[other]]
        for s, result in estimates.items():
            c = cases[species][s]
            hold = np.isin(c.case.groups, excluded)
            if hold.any():
                source_keys = tuple(k for k in dev if k != s)
                source = [cases[species][k] for k in source_keys]
                for head in result:
                    pooled = head == 'pooled'
                    key = (source_keys, head)
                    if key not in models:
                        models[key] = fit(source + (pooled_source if pooled else []), excluded, species, pooled)
                    model = models[key]
                    result[head][hold] = forecast(model, c.Xall[hold])
    assert all(np.isfinite(a).all() for scores in estimates.values() for a in scores.values())

    def evaluate_rank(s, setting):
        case = cases[species][s]
        return evaluate(case.case, rankings(case, estimates[s], setting))

    def merit(setting):
        result = [evaluate_rank(s, setting) for s in dev]
        gains = [m['candidate'] - m['baseline'] for m in result]
        return np.mean(gains) + .5 * np.mean([m['weighted_gain'] for m in result]) + .70 * min(gains)

    settings = {}
    for mode in ('both', 'cross_view', 'demote', 'promote'):
        grid = [(head, blend, gap, radius, mode) for head in ('pooled', 'single')
                for blend in (.22, .40, .65, .90) for gap in (.014, .027, .046, .071, .105)
                for radius in (1, 2, 4)]
        settings[mode] = max(grid, key=merit)
    validation = {key: {s: evaluate_rank(s, setting) for s in estimates}
                  for key, setting in settings.items()}
    # The deployment family is chosen on development episodes, before
    # applying the non-inferiority requirement on both confirmation episodes.
    family = max(settings, key=lambda k: merit(settings[k]))
    policy = settings[family]
    edge = validation[family]
    improves = any(edge[s]['candidate'] > edge[s]['baseline'] for s in checks)
    stable = all(edge[s]['candidate'] >= edge[s]['baseline'] and edge[s]['weighted_gain'] >= -1e-9 for s in checks)
    final = cases[species]['test']
    provenance = 'rank_calibration' if improves and stable else None
    ordering = final.case.before
    tuned = {s: rankings(cases[species][s], estimates[s], policy) for s in checks}
    if provenance:
        head = policy[0]
        source = [cases[species][k] for k in dev]
        if head == 'pooled':
            source += [cases[other][k] for k in SPLITS[other]]
        new_prob = forecast(fit(source, [], species, head == 'pooled'), final.Xall)
        ordering = rankings(final, {head: new_prob}, policy)
    if provenance is None and species == 'leopard':
        # The prior audit's leopard swap policy improved one check and tied
        # the other. Reuse its frozen settings and recreate its forecasts.
        with (ROOT / 'transfer_audit_results.json').open() as f:
            old = json.load(f)['species'][species]
        frozen = tuple(old['settings']['3'])
        old_check = old['validation']['3']
        if all(old_check[str(s)]['candidate'] >= old_check[str(s)]['baseline'] for s in checks):
            transfer = [transfer_features(train, frame, x, species, s) for s in dev]
            actual = transfer_features(train, frame, x, species, 'test')
            assert np.array_equal(actual.query, final.query)
            result = learn_and_predict(transfer, actual, np.ones(len(actual.query), bool), [])
            ordering = decision(actual, result, frozen)
            provenance = 'frozen_leopard_close_call_policy'
            edge = {s: old_check[str(s)] for s in checks}
            tuned = {}
    ids = frame.iloc[final.query].id
    assert output.set_index('id').loc[ids, 'predictions'].tolist() == [' '.join(r) for r in final.case.before]
    use = test.species.eq(species)
    output.loc[use, 'predictions'] = output.loc[use, 'id'].map(pd.Series([' '.join(r) for r in ordering], index=ids))
    changes = {'ranking': int((final.case.before != ordering).any(axis=1).sum()),
               'first': int((final.case.before[:, 0] != ordering[:, 0]).sum())}
    report = {'deployed': provenance, 'new_model_policy': policy, 'settings': settings,
              'inspected_validation': validation, 'deployed_check_results': {
                  s: (edge[s] if provenance else evaluate(cases[species][s].case, cases[species][s].case.before))
                  for s in checks},
              'test_changes': changes}
    if provenance == 'rank_calibration':
        report['paired_95_percent_intervals'] = {s: paired_interval(cases[species][s].case, order)
                                                  for s, order in tuned.items()}
    print(species, provenance, changes, flush=True)
    return report


if __name__ == '__main__':
    train, test, frame, x = load()
    prepare(train, frame, x)
    original = pd.read_csv(ROOT / REFERENCE)
    output = original.copy()
    cases = {sp: {seed: build(train, frame, x, sp, seed)
                  for seed in (*dev, TEST_LIKE_SEED, SECONDARY[sp], 'test')}
             for sp, dev in SPLITS.items()}
    report = {'reference': REFERENCE, 'official_test_scored': False, 'species': {}}
    for sp in SPLITS:
        report['species'][sp] = run(train, test, frame, x, sp, cases, output)
    verify_submission(output, test, train)
    assert output.id.equals(test.id) and set(output.id).isdisjoint(train.id)
    assert not output.equals(original)
    report['candidate'] = 'submission_audited_novelty.csv'
    output.to_csv(ROOT / report['candidate'], index=False)
    (ROOT / 'audited_novelty_reranker_results.json').write_text(json.dumps(report, indent=2) + '\n')
