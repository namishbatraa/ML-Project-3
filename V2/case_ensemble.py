"""Route difficult wildlife sightings between four independent rankers."""
import argparse
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from gallery_adaptation import domain_columns, sample_importance
from known_identity_head import UNKNOWN, novelty_fitting, score
from listwise_mlp import FeatureScale
from multi_retrieval import CACHE, DENSE_CANDIDATE_FEATURES, DENSE_CONTEXT_FEATURES
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import BASE, SPECIES, SPLITS, insert_novel, prepare
from run_listwise import CALIBRATION, CONFIRMATION, matched_folds
from tail_recovery import distributions
from verify_query_rank import blocks
from wildlife import ROOT, load


EXPERTS = ('reference', 'gallery', 'pairwise', 'viewpoint')
# Each recipe keeps strong parts of the published model and gives the
# corresponding specialist enough influence to affect its top five.
ACTIONS = ('reference', 'gallery', 'pairwise', 'viewpoint', 'equal')
RECIPES = np.array([[1., 0., 0., 0.], [.38, .62, 0., 0.], [.38, 0., .62, 0.],
                    [.55, 0., 0., .45], [.40, .20, .20, .20]])


@dataclass
class Case:
    original: dict
    query: np.ndarray
    groups: np.ndarray
    truth: np.ndarray
    before: np.ndarray
    names: np.ndarray
    experts: np.ndarray
    context: np.ndarray
    actions: np.ndarray
    density_weight: np.ndarray


def positions(before):
    matching = before == UNKNOWN
    return np.where(matching.any(axis=1), matching.argmax(axis=1), 5)


def ranking(before, names, scores):
    chosen = np.argsort(-scores, axis=1, kind='stable')[:, :5]
    return insert_novel(names[chosen].astype(before.dtype), positions(before))


def context_columns(frame, pack, data, names, values):
    rows = np.arange(len(pack[2]))
    top = np.argsort(-values, axis=1)[:, :2]
    strengths = np.take_along_axis(values, top, axis=1)
    leader = top[:, 0, 0]
    votes = (top[:, :1, :] == top[:, :, :1]).any(axis=1)
    support = values[rows, leader]
    peak = strengths[:, 0, :]
    margins = peak - strengths[:, 1, :]
    x = pack[1]['X']
    views = frame.iloc[pack[1]['query']].viewpoint.fillna('missing').to_numpy()
    start = data['X'].shape[1] - DENSE_CANDIDATE_FEATURES - DENSE_CONTEXT_FEATURES
    geometry = data['X'][:, start:start + DENSE_CANDIDATE_FEATURES]
    begin, ends = blocks(data)[:-1], blocks(data)[1:]
    actual = np.full((len(begin), 6), np.nan, dtype=np.float32)
    for i, (a, b) in enumerate(zip(begin, ends)):
        matches = np.flatnonzero(data['names'][a:b] == names[leader[i]])
        if len(matches):
            actual[i] = geometry[a + matches[0], [0, 1, 3, 4, 11, 13]]
    return np.column_stack([pack[5], pack[4][:, :2], x[:, :10], pack[1]['pair_peak'],
                            peak, margins, support, votes, actual,
                            data['links'].max(axis=1), (data['links'] > .94).sum(axis=1),
                            np.char.find(views.astype(str), 'left') >= 0,
                            np.char.find(views.astype(str), 'right') >= 0, views == 'missing']).astype(np.float32)


def prepare_case(train, frame, x, species, seed, prior, current, novelty, test_domain):
    pack = prepare(train, frame, x, species, seed, prior, current, novelty)
    data = read(CACHE / f'{species}_{seed}.npz')
    names, values = distributions(train, frame, x, species, seed, pack)
    values /= np.maximum(values.sum(axis=1, keepdims=True), 1e-12)
    columns = context_columns(frame, pack, data, names, values)
    baseline = pack[2]
    actions = np.stack([baseline, *(ranking(baseline, names, values @ r) for r in RECIPES[1:])], axis=1)
    case = pack[1]
    return Case(pack[0], case['query'], case['groups'], np.where(case['novel'], UNKNOWN, case['groups']),
                baseline, names, values, columns, actions, sample_importance(domain_columns(data), test_domain))


def ap(ranks, truth):
    return ((ranks == truth[:, None]) / np.arange(1, 6)).sum(axis=1)


def training_rows(cases, banned):
    for case in cases:
        yield case, np.ones(len(case.query), bool) if banned is None else ~np.isin(case.groups, banned)


def soft_router(training, target, active):
    selected = []
    for case, mask in training:
        location = np.searchsorted(case.names, case.truth).clip(0, len(case.names) - 1)
        named = mask & (case.names[location] == case.truth)
        correct = case.experts[np.arange(len(case.query)), location]
        named &= (correct.max(axis=1) > 1e-7)
        selected.append((case.context[named], correct[named], case.density_weight[named]))
    x, values, w = (np.concatenate(cols) for cols in zip(*selected))
    scale = FeatureScale().fit(x)
    x = np.column_stack([np.ones(len(x)), scale.transform(x)]).astype(np.float64)
    xt = np.column_stack([np.ones(int(active.sum())), scale.transform(target.context[active])])
    w = w / w.sum()
    prior = np.log(np.array([.66, .13, .13, .08]))
    fixed_base = .40

    def objective(flat):
        beta = flat.reshape(x.shape[1], len(EXPERTS))
        gate = softmax(x @ beta + prior, axis=1)
        proposed = (gate * values).sum(axis=1)
        selected_probability = fixed_base * values[:, 0] + (1 - fixed_base) * proposed
        selected_probability = np.maximum(selected_probability, 1e-12)
        # Strong shrinkage keeps the routing stable in sparse cases.
        reg = .036
        loss = -np.dot(w, np.log(selected_probability)) + .5 * reg * np.sum(beta * beta)
        error = -(1 - fixed_base) * (w / selected_probability)[:, None] * gate * (values - proposed[:, None])
        gradient = x.T @ error + reg * beta
        return loss, gradient.ravel()

    fit = minimize(objective, np.zeros(x.shape[1] * len(EXPERTS)), method='L-BFGS-B', jac=True,
                   options={'maxiter': 85})
    if not fit.success:
        raise RuntimeError(f'Known router did not converge: {fit.message}')
    gate = (1 - fixed_base) * softmax(xt @ fit.x.reshape(x.shape[1], len(EXPERTS)) + prior, axis=1)
    gate[:, 0] += fixed_base
    return gate


def action_table(case):
    n, models = case.actions.shape[:2]
    current = case.before[:, :1]
    d = case.actions != case.before[:, None, :]
    all_ap = ((case.actions == case.truth[:, None, None]) / np.arange(1, 6)).sum(axis=2)
    delta = all_ap[:, 1:] - all_ap[:, :1]
    cols = np.searchsorted(case.names, case.actions[:, 1:, 0]).clip(0, len(case.names) - 1)
    rows = np.arange(n)[:, None]
    is_known = case.names[cols] == case.actions[:, 1:, 0]
    top_support = case.experts[rows, cols] * is_known[..., None]
    weights = np.tile(np.eye(models - 1), (n, 1))
    changed = d[:, 1:].any(axis=2)
    x = np.column_stack([np.repeat(case.context, models - 1, axis=0), weights,
                         d[:, 1:, 0].ravel(), d[:, 1:].sum(axis=2).ravel(),
                         (case.actions[:, 1:, 0] == current).ravel(),
                         top_support.reshape(-1, len(EXPERTS)),
                         (top_support.max(axis=2) - top_support.min(axis=2)).ravel()])
    return x, delta, changed


def action_router(training, target, active, trees):
    samples = []
    for case, keep in training:
        x, delta, change = action_table(case)
        use = change & keep[:, None]
        weight = np.broadcast_to(case.density_weight[:, None], delta.shape)
        samples.append((x[use.ravel()], delta[use], weight[use]))
    x, y, weights = (np.concatenate(columns) for columns in zip(*samples))
    xt, _, eligible = action_table(target)
    forecast = np.zeros(eligible.shape, np.float32)
    use = eligible & active[:, None]
    if not use.any():
        return forecast
    if trees:
        model = HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=9, min_samples_leaf=38,
                                              l2_regularization=28., learning_rate=.06, random_state=1987)
        model.fit(x, y, sample_weight=weights)
        value = model.predict(xt[use.ravel()])
    else:
        scale = FeatureScale().fit(x)
        model = Ridge(alpha=65.).fit(scale.transform(x), y, sample_weight=weights)
        value = model.predict(scale.transform(xt[use.ravel()]))
    forecast[use] = value
    return forecast


def generate_predictions(cases, target, species, seed):
    folds = (None,) if seed == 'test' else tuple(matched_folds(species, seed, target.original))
    n = len(target.query)
    soft = np.zeros((n, len(EXPERTS)))
    gains = {name: np.zeros((n, len(ACTIONS) - 1)) for name in ('ridge', 'trees')}
    for excluded in folds:
        active = np.ones(n, dtype=bool) if excluded is None else np.isin(target.groups, excluded)
        train = list(training_rows(cases, excluded))
        soft[active] = soft_router(train, target, active)
        for name in gains:
            gains[name] += action_router(train, target, active, trees=name == 'trees')
    assert np.allclose(soft.sum(axis=1), 1.)
    return soft, gains


def evaluate(case, predictions, config):
    mode, value, limit = config
    if mode == 'reference':
        return case.before
    soft, gains = predictions
    if mode == 'mixture':
        learned = np.einsum('qce,qe->qc', case.experts, soft)
        scores = (1 - value) * case.experts[:, :, 0] + value * learned
        output = ranking(case.before, case.names, scores)
    elif mode == 'equal':
        fixed = np.einsum('qce,e->qc', case.experts, RECIPES[-1, :])
        output = ranking(case.before, case.names, (1 - value) * case.experts[:, :, 0] + value * fixed)
    else:
        offset = gains[mode].argmax(axis=1)
        chosen = np.where(gains[mode].max(axis=1) > value, offset + 1, 0)
        output = case.actions[np.arange(len(chosen)), chosen]
    already_strong = case.experts[:, :, 0].max(axis=1) >= limit
    output[already_strong] = case.before[already_strong]
    return output


def result_for(case, after):
    old_ap, new_ap = ap(case.before, case.truth), ap(after, case.truth)
    return {'baseline': score(case.original, case.before), 'candidate': score(case.original, after),
            'test_like_baseline': float(np.average(old_ap, weights=case.density_weight)),
            'test_like_candidate': float(np.average(new_ap, weights=case.density_weight)),
            'first_changes': int((after[:, 0] != case.before[:, 0]).sum()),
            'rankings_changed': int((after != case.before).any(axis=1).sum())}


def run_species(train, test, frame, x, species, prior, current, output):
    novelty = novelty_fitting(train, frame, x) if species == 'hyena' else None
    test_domain = domain_columns(read(CACHE / f'{species}_test.npz'))
    cases = {seed: prepare_case(train, frame, x, species, seed, prior, current, novelty, test_domain)
             for seed in SPLITS[species]}
    base = ('reference', 0., 1.01)
    families = {'learned_mixture': [('mixture', w, limit) for w in (.5, 1.) for limit in (.85, .94, 1.01)],
                'select_expert': [(mode, thr, limit) for mode in ('ridge', 'trees')
                                  for thr in (.0, .015, .035) for limit in (.88, 1.01)],
                'fixed_mixture': [('equal', w, limit) for w in (.5, 1.) for limit in (.85, .94, 1.01)]}
    audits = {key: {} for key in families}
    capacity = {}
    for seed, target in cases.items():
        fit = [case for other, case in cases.items() if other != seed]
        prediction = generate_predictions(fit, target, species, seed)
        if seed == CALIBRATION:
            chosen = {key: max(settings, key=lambda cfg: ap(evaluate(target, prediction, cfg), target.truth).mean())
                      for key, settings in families.items()}
        action_scores = ((target.actions == target.truth[:, None, None]) / np.arange(1, 6)).sum(axis=2)
        capacity[str(seed)] = {'oracle': float(action_scores.max(axis=1).mean()),
                               'actions': {key: float(action_scores[:, i].mean()) for i, key in enumerate(ACTIONS)}}
        print(species, seed, capacity[str(seed)], flush=True)
        for family, config in chosen.items():
            after = evaluate(target, prediction, config)
            item = result_for(target, after)
            audits[family][str(seed)] = item
            print(species, seed, family, config, item, flush=True)
    viable = [family for family, results in audits.items()
              if all(r['candidate']['all'] > r['baseline']['all'] + 1e-10 for r in results.values())
              and results[str(CONFIRMATION)]['test_like_candidate'] > results[str(CONFIRMATION)]['test_like_baseline']]
    selected = max(viable, key=lambda name: audits[name][str(CONFIRMATION)]['candidate']['all']) if viable else None
    result = {'selected': selected, 'settings': chosen, 'validation': audits, 'capacity': capacity,
              'experts': EXPERTS, 'fallback': base}
    if selected is not None:
        target = prepare_case(train, frame, x, species, 'test', prior, current, novelty, test_domain)
        prediction = generate_predictions(list(cases.values()), target, species, 'test')
        after = evaluate(target, prediction, chosen[selected])
        ids = frame.iloc[target.query].id
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(row) for row in target.before])
        assert np.array_equal(after == UNKNOWN, target.before == UNKNOWN)
        take = test.species == species
        output.loc[take, 'predictions'] = output.loc[take, 'id'].map(pd.Series([' '.join(row) for row in after], index=ids))
        result['test_first_changes'] = int((after[:, 0] != target.before[:, 0]).sum())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPECIES)
    args = parser.parse_args()
    train, test, frame, x = load()
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species']
    baseline = pd.read_csv(ROOT / BASE)
    output = baseline.copy()
    results = {sp: run_species(train, test, frame, x, sp, prior[sp], current[sp]['setting'], output)
               for sp in ((args.species,) if args.species else SPECIES)}
    verify_submission(output, test, train)
    assert set(train.id).isdisjoint(output.id)
    suffix = f'_{args.species}' if args.species else ''
    name = BASE if output.equals(baseline) else f'submission_case_ensemble{suffix}.csv'
    if name != BASE:
        output.to_csv(ROOT / name, index=False)
    (ROOT / f'case_ensemble_results{suffix}.json').write_text(json.dumps(
        {'recommendation': name, 'rows': len(output), 'species': results}, indent=2) + '\n')
    print(name, len(output), 'verified test IDs', flush=True)


if __name__ == '__main__':
    main()
