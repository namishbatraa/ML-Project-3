"""Calibrate the incumbent probabilities of the labels competing for a rank."""
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp, softmax

from catalog_counterfactual import CACHE, SECONDARY, read_evidence
from catalog_novelty_actions import add_features
from catalog_novelty_ranker import SOURCE, fill_tail, fit_models, old_pack, predict, training
from episodic_ranker import anchor, anchor_novelty, placement, validate
from gallery_adaptation import domain_columns, sample_importance
from gallery_metric_modes import TEST_LIKE_SEED
from known_identity_head import UNKNOWN, novelty_fitting
from listwise_mlp import FeatureScale
from multi_retrieval import CACHE as RETRIEVAL
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import SPLITS, insert_novel, prepare
from run_listwise import matched_folds
from wildlife import ROOT, load


@dataclass
class Case:
    pack: tuple
    before: np.ndarray
    known: np.ndarray
    p_open: np.ndarray
    evidence: np.ndarray
    groups: np.ndarray
    is_novel: np.ndarray
    target_rank: np.ndarray
    rank_order: np.ndarray
    weights: np.ndarray


def build(train, frame, species, seed, pack, before, domain, alternative):
    known = anchor(pack, before)
    rank = np.sort(known, axis=1)[:, -5:][:, ::-1]
    rank = np.column_stack([rank, np.maximum(1 - rank.sum(axis=1), 1e-6)])
    rank /= rank.sum(axis=1, keepdims=True)
    p_open = anchor_novelty(known, pack[5], placement(before))
    catalog = read_evidence(CACHE / f'{species}_{seed}.npz')
    data = read(RETRIEVAL / f'{species}_{seed}.npz')
    context, novel_alternatives, same = add_features(train, frame, species, seed, pack, before, data, catalog, alternative)
    # A small calibrated residual can use disagreement and viewpoint context
    # without relearning the incumbent retrieval model.
    selected = np.r_[:8, 32:44, 49:context.shape[1]]
    x = np.column_stack([context[:, selected], rank[:, :3],
                         p_open, same, np.abs(novel_alternatives[:, 2] - p_open)])
    first = fill_tail(before, pack, known)
    known_label = pack[1]['groups']
    match = first == known_label[:, None]
    correct = np.where(match.any(axis=1), match.argmax(axis=1), 5)
    weights = sample_importance(domain_columns(data), domain)
    return Case(pack, before, rank, p_open, x, known_label, pack[1]['novel'], correct, first, weights)


def fit_open(context, p, truth, weight, regularization):
    log_odds = logit(np.clip(p, .002, .998))
    x = np.column_stack([np.ones(len(context)), log_odds.clip(-5., 5.), context])
    penalty = np.full(x.shape[1], regularization)
    penalty[:2] = (20., regularization * .65)

    def objective(beta):
        eta = log_odds + x @ beta
        loss = np.dot(weight, np.logaddexp(0., eta) - truth * eta) + .5 * np.dot(penalty, beta**2)
        gradient = x.T @ (weight * (expit(eta) - truth)) + penalty * beta
        return loss, gradient

    fitted = minimize(objective, np.zeros(x.shape[1]), method='L-BFGS-B', jac=True,
                      options={'maxiter': 140, 'ftol': 1e-9})
    return fitted.x


def fit_known(context, rank, truth, weight, regularization):
    log = np.log(np.maximum(rank, 1e-7))
    x = np.column_stack([np.ones(len(context)), context])
    expected = np.eye(rank.shape[1])[truth]
    count = x.shape[1]

    def objective(raw):
        coef = raw.reshape(count, -1)
        values = log + x @ coef
        selected = values[np.arange(len(x)), truth]
        loss = np.dot(weight, logsumexp(values, axis=1) - selected) + .5 * regularization * np.square(coef).sum()
        gradient = x.T @ ((softmax(values, axis=1) - expected) * weight[:, None]) + regularization * coef
        return loss, gradient.ravel()

    fitted = minimize(objective, np.zeros(x.shape[1] * rank.shape[1]), method='L-BFGS-B', jac=True,
                      options={'maxiter': 120, 'ftol': 1e-9})
    return fitted.x.reshape(count, -1)


def estimates(fitting, target, seed, species):
    groups, X, novelty, p_open, unique, rank, weights = (
        np.concatenate([getattr(case, key) for case in fitting])
        for key in ('groups', 'evidence', 'is_novel', 'p_open', 'target_rank', 'known', 'weights'))
    n = len(target.before)
    opened = np.zeros(n)
    ranked = np.zeros(target.known.shape)
    folds = (None,) if seed == 'test' else tuple(matched_folds(species, seed, target.pack[0]))
    for omit in folds:
        train = np.ones(len(X), bool) if omit is None else ~np.isin(groups, omit)
        test = np.ones(n, bool) if omit is None else np.isin(target.groups, omit)
        if not test.any():
            continue
        scale = FeatureScale().fit(X[train])
        x, y = scale.transform(X[train]), scale.transform(target.evidence[test])
        w = weights[train]
        # Keep both calibration heads near the incumbent unless a bias
        # is repeated in the identity-disjoint training observations.
        s = fit_open(x, p_open[train], novelty[train], w, 165.)
        log_odds = logit(np.clip(target.p_open[test], .002, .998))
        opened[test] = expit(log_odds + np.column_stack([np.ones(len(y)), log_odds.clip(-5., 5.), y]) @ s)
        known = ~novelty[train]
        k = fit_known(x[known], rank[train][known], unique[train][known], w[known], 155.)
        ranked[test] = softmax(np.log(np.maximum(target.known[test], 1e-7)) + np.column_stack(
            [np.ones(len(y)), y]) @ k, axis=1)
    assert np.allclose(ranked.sum(axis=1), 1.)
    return opened, ranked


def revise(case, predicted, setting):
    open_weight, known_weight, min_gain, direction = setting
    p_open, p_known = predicted
    q = (1 - open_weight) * case.p_open + open_weight * p_open
    known = (1 - known_weight) * case.known + known_weight * p_known
    positions = np.arange(6)
    rank = np.arange(5)
    result = case.before.copy()
    former = placement(result)
    # Compare reciprocal-rank utility for each possible novelty insertion,
    # retaining the five known identities in their established order.
    final_rank = rank[None, :] + 1 + (rank[None, :] >= positions[:, None])
    order_weight = np.where(final_rank <= 5, 1. / final_rank, 0.)
    proposal = (1 - q[:, None]) * (known[:, :5] @ order_weight.T) + q[:, None] * np.r_[1. / np.arange(1, 6), 0.]
    permitted = (np.abs(positions[None, :] - former[:, None]) <= 2)
    if direction == 'demote':
        permitted &= positions[None, :] >= former[:, None]
    elif direction == 'promote':
        permitted &= positions[None, :] <= former[:, None]
    proposal[~permitted] = -np.inf
    value = proposal[np.arange(len(result)), former]
    chosen = proposal.argmax(axis=1)
    improve = proposal.max(axis=1) - value
    confident = (case.p_open > .97) | ((1 - case.p_open) * case.known[:, 0] > .97)
    change = (improve >= min_gain) & (chosen != former) & ~confident
    result[change] = insert_novel(case.rank_order[change], chosen[change])
    return result


def run(train, test, frame, features, species, output):
    domain = domain_columns(read(RETRIEVAL / f'{species}_test.npz'))
    dev = SPLITS[species]
    splits = (*dev, TEST_LIKE_SEED) + ((SECONDARY[species],) if species == 'leopard' else ())
    cases = {}
    for s in splits:
        prior = read(CACHE / f'{species}_{s}_anchor.npz')
        pack = old_pack(prior)
        pack[0]['X'] = pack[0]['query'][:, None]
        forecasts = read(CACHE / f'{species}_{s}_novelty_predictions.npz')
        assert np.array_equal(prior['query'], forecasts['query'])
        cases[s] = build(train, frame, species, s, pack, prior['before'], domain, forecasts)
    fitted = {s: estimates([cases[seed] for seed in dev if seed != s], case, s, species) for s, case in cases.items()}
    grid = [(a, b, cap, policy) for a, b in ((0., .4), (.45, 0.), (.35, .4), (.65, .5), (.8, .8))
            for cap in (.012, .025, .06) for policy in ('both', 'demote', 'promote')]

    def measure(s, choice):
        case = cases[s]
        return validate(case.pack, case.before, revise(case, fitted[s], choice), case.weights)

    def compromise(choice):
        evals = [measure(s, choice) for s in dev]
        change = [r['candidate']['all'] - r['baseline']['all'] for r in evals]
        return .4 * np.mean(change) + .6 * np.mean([v['weighted_gain'] for v in evals]) + .6 * min(change)

    alternatives = {choice: max((cfg for cfg in grid if cfg[-1] == choice), key=compromise)
                    for choice in ('both', 'demote', 'promote')}
    validation = {name: {s: measure(s, setting) for s in splits} for name, setting in alternatives.items()}
    eligible = [name for name, trials in validation.items() if all(
        v['candidate']['all'] >= v['baseline']['all'] - .5 / v['baseline']['queries'] for v in trials.values())
        and trials[TEST_LIKE_SEED]['candidate']['all'] > trials[TEST_LIKE_SEED]['baseline']['all']
        and trials[TEST_LIKE_SEED]['weighted_gain'] > 0.]
    selected = max(eligible, key=lambda name: compromise(alternatives[name])) if eligible else None
    result = {'selected': selected, 'settings': alternatives, 'validation': validation}
    if selected is None:
        return result
    past = json.loads((ROOT / 'hard_examples_results.json').read_text())['species'][species]
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species'][species]['setting']
    novelty = novelty_fitting(train, frame, features) if species == 'hyena' else None
    final = prepare(train, frame, features, species, 'test', past, current, novelty)
    ids = frame.iloc[final[1]['query']].id
    before = np.asarray(output.set_index('id').loc[ids, 'predictions'].str.split().tolist())
    formal = read_evidence(CACHE / f'{species}_test.npz')
    alternative = predict(fit_models(*training(species), None), formal['X'])
    test_case = build(train, frame, species, 'test', final, before, domain, alternative)
    fitted_test = estimates([cases[s] for s in dev], test_case, 'test', species)
    revised = revise(test_case, fitted_test, alternatives[selected])
    mask = test.species == species
    output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(pd.Series([' '.join(row) for row in revised], index=ids))
    result['test_first_changes'] = int((before[:, 0] != revised[:, 0]).sum())
    return result


def main():
    np.random.seed(83265)
    train, test, frame, features = load()
    baseline = pd.read_csv(ROOT / SOURCE)
    output = baseline.copy()
    reports = {}
    for species in SPLITS:
        reports[species] = run(train, test, frame, features, species, output)
        print(species, reports[species]['selected'], json.dumps(reports[species]['settings']), flush=True)
    verify_submission(output, test, train)
    result = {'reference': SOURCE, 'species': reports}
    if not output.equals(baseline):
        result['candidate'] = 'submission_rank_probability_calibration.csv'
        output.to_csv(ROOT / result['candidate'], index=False)
    (ROOT / 'rank_probability_calibration_results.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
