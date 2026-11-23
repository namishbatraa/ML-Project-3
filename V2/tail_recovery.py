"""Learn which alternative identities belong in the last MAP@5 slots."""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from candidate_tournament import fitting_data, predict
from gallery_adaptation import adapted_scores, domain_columns, training_data
from known_identity_head import UNKNOWN, novelty_fitting, score
from listwise_mlp import FeatureScale
from multi_retrieval import CACHE
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import BASE, SPECIES, SPLITS, prepare
from run_listwise import CALIBRATION, CONFIRMATION, matched_folds
from verify_query_rank import blocks, probability_consensus
from viewpoint_transfer import viewpoint_scores
from wildlife import ROOT, load


def align(matrix, original, names):
    known = original != UNKNOWN
    aligned = np.zeros((len(matrix), len(names)), np.float32)
    aligned[:, np.searchsorted(names, original[known])] = matrix[:, known]
    return aligned


def distributions(train, frame, x, species, seed, pack):
    data = read(CACHE / f'{species}_{seed}.npz')
    original = pack[0]
    assert np.array_equal(data['query'][blocks(data)[:-1]], pack[1]['query'])
    prior = pack[6]
    if seed == 'test':
        direct_train = training_data(species, domain_columns(data))
        local_train = fitting_data(species)
    else:
        # The validation fits and their identity-grouped predictions were
        # produced by the independent model experiments.
        direct_train = local_train = None
    direct = adapted_scores(direct_train, data, original, species, seed)
    pair = predict(local_train, data, original, species, seed)
    direct, ids = probability_consensus(data, direct, data['neighbors'], data['links'], 0.)
    pair, names = probability_consensus(data, pair, data['neighbors'], data['links'], .35)
    assert np.array_equal(ids, names)
    view = viewpoint_scores(train, frame, x, species, seed)
    assert np.array_equal(view['query'], pack[1]['query'])
    labels = np.union1d(pack[7], np.union1d(names[names != UNKNOWN], view['names']))
    # The alternate viewpoint model has its own continuous cosine scale.
    shifted = 18. * view['scores'][:, :, 2]
    shifted -= shifted.max(axis=1, keepdims=True)
    novel_view = np.exp(shifted)
    novel_view /= novel_view.sum(axis=1, keepdims=True)
    values = np.stack([align(prior, pack[7], labels), align(direct, ids, labels),
                       align(pair, names, labels), align(novel_view, view['names'], labels)], axis=2)
    return labels, values


def candidates(pack, labels, values):
    before = pack[2]
    rankings = np.argsort(-values, axis=1, kind='stable')
    ranks = np.argsort(rankings, axis=1, kind='stable')
    view = pack[1]['X']
    features, rows, cols = [], [], []
    for q in range(len(before)):
        locked = before[q, :3]
        inherited = before[q, 3:]
        inherited = inherited[inherited != UNKNOWN]
        bottom = np.searchsorted(labels, inherited)
        chosen = np.unique(np.r_[rankings[q, :8, 0], rankings[q, :5, 1:].ravel(), bottom])
        chosen = chosen[~np.isin(labels[chosen], locked)]
        own = values[q, chosen]
        rank = ranks[q, chosen]
        log_mass = np.log(np.maximum(own, 1e-8))
        peak = np.log(np.maximum(values[q].max(axis=0), 1e-8))
        support = (rank < 5).sum(axis=1)
        context = np.r_[peak, view[q, :10], pack[5][q]]
        new = np.column_stack([log_mass, log_mass - peak, np.log1p(rank), support,
                               np.isin(chosen, bottom), np.broadcast_to(context, (len(chosen), len(context)))])
        features.append(new)
        cols.append(chosen)
        rows.append(np.full(len(chosen), q))
    return np.concatenate(features).astype(np.float32), np.concatenate(rows), np.concatenate(cols)


def build(train, frame, x, species, seed, prior, current, novelty):
    case = prepare(train, frame, x, species, seed, prior, current, novelty)
    labels, values = distributions(train, frame, x, species, seed, case)
    x_matrix, row, col = candidates(case, labels, values)
    groups = case[1]['groups']
    novel = case[1]['novel']
    should_fit = ~novel & ~(case[2][:, :3] == groups[:, None]).any(axis=1)
    y = (labels[col] == groups[row]) & ~novel[row]
    represented = np.bincount(row, weights=y, minlength=len(novel)) > 0
    fitting = should_fit & represented
    return {'pack': case, 'labels': labels, 'values': values, 'X': x_matrix, 'row': row, 'col': col,
            'y': y, 'groups': groups[row], 'fitting': fitting[row]}


def predict_tails(cases, target, species, seed):
    training = {key: np.concatenate([case[key][case['fitting']] for case in cases])
                for key in ('X', 'y', 'groups')}
    x, y, groups = (training[k] for k in ('X', 'y', 'groups'))
    out = {method: np.full(len(target['row']), np.nan) for method in ('logistic', 'trees')}
    folds = (None,) if seed == 'test' else tuple(matched_folds(species, seed, target['pack'][0]))
    for excluded in folds:
        keep = np.ones(len(x), bool) if excluded is None else ~np.isin(groups, excluded)
        held = np.ones(len(target['row']), bool) if excluded is None else np.isin(target['groups'], excluded)
        scale = FeatureScale().fit(x[keep])
        classifier = LogisticRegression(C=.035, max_iter=250, class_weight='balanced')
        classifier.fit(scale.transform(x[keep]), y[keep])
        out['logistic'][held] = classifier.predict_proba(scale.transform(target['X'][held]))[:, 1]
        tree = HistGradientBoostingClassifier(max_iter=85, max_leaf_nodes=9, min_samples_leaf=45,
                                              learning_rate=.055, l2_regularization=20., random_state=211)
        tree.fit(x[keep], y[keep])
        out['trees'][held] = tree.predict_proba(target['X'][held])[:, 1]
    assert all(np.isfinite(prob).all() for prob in out.values())
    return out


def rerank(case, prediction, config):
    model, amount, scope = config
    original = case['pack'][2]
    if amount == 0.:
        return original
    labels, r, c = case['labels'], case['row'], case['col']
    raw = case['values'][r, c, 0]
    p = prediction[model]
    learned = (p / np.maximum(1. - p, .04))**.8
    base_sum = np.bincount(r, weights=raw, minlength=len(original))
    sum_p = np.bincount(r, weights=learned, minlength=len(original))
    value = (1 - amount) * raw / np.maximum(base_sum[r], 1e-12) + amount * learned / np.maximum(sum_p[r], 1e-12)
    proposed = original.copy()
    starts = np.r_[0, np.flatnonzero(np.diff(r)) + 1, len(r)]
    for q, (a, b) in enumerate(zip(starts[:-1], starts[1:])):
        after = np.flatnonzero(original[q] != UNKNOWN)
        after = after[after >= (4 if scope == 'last' else 3)]
        if len(after):
            order = labels[c[a:b][np.argsort(-value[a:b])]]
            order = order[~np.isin(order, original[q, :after[0]])]
            proposed[q, after] = order[:len(after)]
    return proposed


def run_species(train, test, frame, x, species, prior, previous, output):
    novelty = novelty_fitting(train, frame, x) if species == 'hyena' else None
    cases = {seed: build(train, frame, x, species, seed, prior, previous, novelty) for seed in SPLITS[species]}
    fallback = ('logistic', 0., 'last')
    options = [fallback, *((model, amount, scope) for model in ('logistic', 'trees')
                           for amount in (.2, .4, .65) for scope in ('last', 'both'))]
    audits = {}
    for seed, case in cases.items():
        p = predict_tails([other for key, other in cases.items() if key != seed], case, species, seed)
        original, _, old, *_ = case['pack']
        if seed == CALIBRATION:
            choice = max(options, key=lambda trial: score(original, rerank(case, p, trial))['all'])
        after = rerank(case, p, choice)
        result = {'baseline': score(original, old), 'candidate': score(original, after)}
        audits[str(seed)] = result
        print(species, seed, choice, result, flush=True)
    selected = choice != fallback and all(
        v['candidate']['all'] > v['baseline']['all'] + 1e-10 for v in audits.values())
    result = {'selected': selected, 'setting': choice, 'validation': audits}
    if selected:
        case = build(train, frame, x, species, 'test', prior, previous, novelty)
        p = predict_tails(list(cases.values()), case, species, 'test')
        old, after = case['pack'][2], rerank(case, p, choice)
        ids = frame.iloc[case['pack'][1]['query']].id
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(row) for row in old])
        mask = test.species == species
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(
            pd.Series([' '.join(row) for row in after], index=ids))
        result['changed_rankings'] = int((after != old).any(axis=1).sum())
    return result


def main():
    train, test, frame, x = load()
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species']
    old = pd.read_csv(ROOT / BASE)
    output = old.copy()
    reports = {sp: run_species(train, test, frame, x, sp, prior[sp], current[sp]['setting'], output)
               for sp in SPECIES}
    verify_submission(output, test, train)
    assert set(train.id).isdisjoint(output.id)
    filename = BASE if output.equals(old) else 'submission_tail_recovery.csv'
    if filename != BASE:
        assert output.predictions.str.split().str[:3].equals(old.predictions.str.split().str[:3])
        output.to_csv(ROOT / filename, index=False)
    (ROOT / 'tail_recovery_results.json').write_text(json.dumps(
        {'recommendation': filename, 'rows': len(output), 'species': reports}, indent=2) + '\n')
    print(filename, len(output), 'verified test IDs', flush=True)


if __name__ == '__main__':
    main()
