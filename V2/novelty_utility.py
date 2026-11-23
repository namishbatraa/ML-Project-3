"""Learn when an unseen label outranks each known candidate in MAP@5."""
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from known_identity_head import UNKNOWN, novelty_fitting, score
from listwise_mlp import FeatureScale
from pose_rank_pipeline import verify_submission
from retrieval_refinement import BASE, SPECIES, SPLITS, insert_novel, prepare
from run_listwise import CALIBRATION, CONFIRMATION, matched_folds
from wildlife import ROOT, load


def evidence(pack):
    _, case, _, _, old_known, novelty, new_known, _ = pack
    known = np.sort(new_known, axis=1)[:, -5:][:, ::-1]
    safe_novel = np.clip(novelty, 1e-6, 1 - 1e-6)
    old_margin = np.log(safe_novel[:, None]) - np.log(np.maximum(old_known, 1e-6))
    new_margin = logit(safe_novel[:, None]) - np.log(np.maximum(known, 1e-6))
    fields = np.column_stack([
        np.tile(np.arange(5), len(novelty)), old_margin.ravel(), new_margin.ravel(),
        np.log(np.maximum(old_known, 1e-6)).ravel(), np.log(np.maximum(known, 1e-6)).ravel(),
        np.repeat(novelty, 5), np.repeat(known[:, 0] - known[:, 1], 5),
        np.repeat(case['X'], 5, axis=0),
    ]).astype(np.float32)
    return fields, old_margin


def comparison_examples(pack):
    _, case, _, ordered, *_ = pack
    x, _ = evidence(pack)
    novel = case['novel']
    eligible = novel[:, None] | (ordered == case['groups'][:, None])
    keep = eligible.ravel()
    return {'X': x[keep], 'y': np.repeat(novel, 5)[keep],
            'groups': np.repeat(case['groups'], 5)[keep],
            'weight': np.tile(np.array([1., .62, .47, .38, .32]), len(novel))[keep]}


def forecast(packs, target, species, seed):
    sources = [comparison_examples(pack) for pack in packs]
    x, y, weights, groups = (np.concatenate([source[k] for source in sources])
                              for k in ('X', 'y', 'weight', 'groups'))
    target_x, base = evidence(target)
    n = len(base)
    result = {method: np.full(n * 5, np.nan) for method in ('logistic', 'boosted')}
    folds = (None,) if seed == 'test' else tuple(matched_folds(species, seed, target[0]))
    for excluded in folds:
        train = np.ones(len(x), dtype=bool) if excluded is None else ~np.isin(groups, excluded)
        predict = np.ones(n, dtype=bool) if excluded is None else np.isin(target[1]['groups'], excluded)
        predict = np.repeat(predict, 5)
        if not predict.any():
            continue
        use = x[train]
        scaler = FeatureScale().fit(use)
        fit = LogisticRegression(C=.025, max_iter=240)
        fit.fit(scaler.transform(use), y[train], sample_weight=weights[train])
        result['logistic'][predict] = fit.decision_function(scaler.transform(target_x[predict]))
        tree = HistGradientBoostingClassifier(max_iter=135, max_leaf_nodes=9, min_samples_leaf=50,
                                              l2_regularization=30., learning_rate=.053, random_state=713)
        tree.fit(use, y[train], sample_weight=weights[train])
        probability = tree.predict_proba(target_x[predict])[:, 1]
        result['boosted'][predict] = logit(np.clip(probability, .004, .996))
    assert all(np.isfinite(p).all() for p in result.values())
    return {key: value.reshape(n, 5) for key, value in result.items()}, base


def adjust_order(pack, heads, base, setting):
    method, weight, gate = setting
    before, known = pack[2:4]
    if weight == 0.:
        return before
    w = np.full(len(before), weight)
    if gate == 'close':
        w *= (pack[4][:, 0] < .90) & (pack[5] < .90)
    strength = (1 - w[:, None]) * base + w[:, None] * heads[method]
    # Once the unseen label beats a known candidate, it remains ahead of
    # all weaker candidates.
    order = np.maximum.accumulate(strength, axis=1)
    position = (order <= 0.).sum(axis=1)
    previous = np.where((before == UNKNOWN).any(axis=1), (before == UNKNOWN).argmax(axis=1), 5)
    if gate == 'earlier':
        position = np.minimum(previous, position)
    elif gate == 'later':
        position = np.maximum(previous, position)
    revised = insert_novel(known, position)
    unchanged = (w == 0.) | (position == previous)
    revised[unchanged] = before[unchanged]
    return revised


def run_species(train, test, frame, x, species, prior, current, output):
    novelty = novelty_fitting(train, frame, x) if species == 'hyena' else None
    cases = {seed: prepare(train, frame, x, species, seed, prior, current, novelty) for seed in SPLITS[species]}
    unchanged = ('logistic', 0., 'all')
    families = {name: [unchanged, *((method, w, gate) for method in ('logistic', 'boosted')
                                  for w in (.2, .4, .6, .8) for gate in gates)]
                for name, gates in (('standard', ('all', 'close')), ('one_direction', ('earlier', 'later')))}
    trials = {family: {} for family in families}
    for seed, target in cases.items():
        training = [case for name, case in cases.items() if name != seed]
        predictions, odds = forecast(training, target, species, seed)
        if seed == CALIBRATION:
            frozen = {family: max(choices, key=lambda setting: score(
                target[0], adjust_order(target, predictions, odds, setting))['all'])
                      for family, choices in families.items()}
        previous = target[2]
        for family, setting in frozen.items():
            proposed = adjust_order(target, predictions, odds, setting)
            result = {'baseline': score(target[0], previous), 'candidate': score(target[0], proposed),
                      'top1_changes': int((previous[:, 0] != proposed[:, 0]).sum())}
            trials[family][str(seed)] = result
            print(species, seed, family, setting, result, flush=True)
    accepted = [family for family, result in trials.items()
                if all(v['candidate']['all'] > v['baseline']['all'] for v in result.values())]
    selected = max(accepted, key=lambda family: trials[family][str(CONFIRMATION)]['candidate']['all']) if accepted else None
    report = {'selected': selected, 'settings': frozen, 'validation': trials}
    if selected is not None:
        target = prepare(train, frame, x, species, 'test', prior, current, novelty)
        predictions, odds = forecast(list(cases.values()), target, species, 'test')
        ids = frame.iloc[target[1]['query']].id
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(row) for row in target[2]])
        adjusted = adjust_order(target, predictions, odds, frozen[selected])
        mask = test.species == species
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(
            pd.Series([' '.join(row) for row in adjusted], index=ids))
        report['top1_changes'] = int((target[2][:, 0] != adjusted[:, 0]).sum())
    return report


def main():
    train, test, frame, x = load()
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species']
    baseline = pd.read_csv(ROOT / BASE)
    output = baseline.copy()
    reports = {sp: run_species(train, test, frame, x, sp, prior[sp], current[sp]['setting'], output)
               for sp in SPECIES}
    verify_submission(output, test, train)
    assert set(train.id).isdisjoint(output.id)
    filename = BASE if output.equals(baseline) else 'submission_novelty_utility.csv'
    if filename != BASE:
        output.to_csv(ROOT / filename, index=False)
    (ROOT / 'novelty_utility_results.json').write_text(json.dumps(
        {'recommendation': filename, 'rows': len(output), 'species': reports}, indent=2) + '\n')
    print(filename, len(output), 'verified test rows', flush=True)


if __name__ == '__main__':
    main()
