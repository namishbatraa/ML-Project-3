"""Learn which independently verified matches improve the published ranking."""
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from additional_ensemble_audit import SEED as EXTRA_SEED, reference as extra_reference
from corroborated_ensemble import fused, neighborhood, pack_cases
from descriptor_search import FOLDER as STANDARD_SIFT, index_data
from gallery_adaptation import domain_columns
from gallery_metric_modes import split_for
from gallery_sift_metric import FOLDER, PUBLISHED, geometry, metrics_retrieval
from known_identity_head import UNKNOWN, score
from listwise_mlp import FeatureScale
from multi_retrieval import CACHE
from pose_rank_pipeline import read, verify_submission
from run_listwise import CALIBRATION, CONFIRMATION, matched_folds
from verify_query_rank import PairEvidence
from wildlife import ROOT, load


SPECIES = 'leopard'
DEVELOPMENT = (CALIBRATION, CONFIRMATION, 44291)
AUDITS = (*DEVELOPMENT, EXTRA_SEED)


@dataclass
class Actions:
    case: tuple
    before: np.ndarray
    target: np.ndarray
    query_row: np.ndarray
    action_x: np.ndarray
    candidate_order: np.ndarray
    improvement: np.ndarray


def move(before, label, rank):
    known = before != UNKNOWN
    ordinary = before[known]
    rest = ordinary[ordinary != label]
    updated = np.concatenate([rest[:rank], [label], rest[rank:]])[:len(ordinary)]
    output = before.copy()
    output[known] = updated
    return output


def gain(before, after, target):
    value = 1. / np.arange(1, len(before) + 1)
    return value[after == target].sum() - value[before == target].sum()


def action_proposals(case, before, signals, learned, strength, standard_votes, learned_votes, extractor):
    pack, query, data, _, old_photos, labels, original, _ = case
    graph, linked, witness = signals[:3]
    targets = np.where(pack[1]['novel'], UNKNOWN, pack[1]['groups'])
    vote = pack[6]
    names = pack[7]
    features, owners, rankings, gains = [], [], [], []
    for i in range(len(query)):
        o = original[i]
        l = strength[i]
        identity = np.concatenate([labels[old_photos[i]], labels[learned[i, :9]]])
        seen = np.unique(np.r_[identity[:9][o >= 6.], identity[9:][l.max(axis=1) >= 6.]])
        if pack[5][i] > .90 or not len(seen):
            continue
        photo_rows = np.r_[old_photos[i], learned[i, :9]]
        expected = np.r_[o, l.max(axis=1)]
        raw = extractor.raw[query[i], photo_rows]
        views = extractor.views[photo_rows] == extractor.views[query[i]]
        current_known = before[i, before[i] != UNKNOWN]
        at_head = current_known[0]
        hard_rival = identity == at_head
        rival_geom = expected[hard_rival].max(initial=0.)
        max_probability = vote[i].max()
        for name in seen:
            column = np.searchsorted(names, name)
            if column >= len(names) or names[column] != name:
                continue
            evidence = identity == name
            old_match, new_match = evidence[:9], evidence[9:]
            global_strength = raw[evidence].max(initial=0.)
            old_peak = o[old_match].max(initial=0.)
            new_raw = l[new_match, 0].max(initial=0.)
            new_metric = l[new_match, 1].max(initial=0.)
            history = np.sort(expected[evidence])
            p = float(vote[i, column])
            second = float(history[-2]) if len(history) > 1 else 0.
            new_index = np.flatnonzero(current_known == name)
            previous_rank = int(new_index[0]) if len(new_index) else len(current_known)
            base_rank = int((vote[i] > p).sum())
            core = [p, max_probability, p - max_probability, np.log1p(base_rank), previous_rank,
                    np.log1p(old_peak), np.log1p(new_raw), np.log1p(new_metric), np.log1p(second),
                    np.log1p(rival_geom), np.log1p(history[-1]) - np.log1p(rival_geom),
                    global_strength, np.log1p(evidence.sum()), views[evidence].any(),
                    old_match.any(), new_match.any(), (current_known[0] == name),
                    standard_votes[i, :9][old_match].max(initial=0.),
                    learned_votes[i, :9][new_match].max(initial=0.),
                    pack[5][i], graph[i, column], graph[i, -1], linked[i], witness[i],
                    data['links'][i].max()]
            for rank in range(min(previous_rank, 5)):
                if rank >= len(current_known):
                    continue
                dst = current_known[rank]
                rival_index = np.searchsorted(names, dst)
                rival_mass = vote[i, rival_index] if rival_index < len(names) else 0.
                after = move(before[i], name, rank)
                features.append(np.r_[core, rank, rival_mass, p - rival_mass])
                owners.append(i)
                rankings.append(after)
                gains.append(gain(before[i], after, targets[i]))
    return Actions(case, before, targets, np.asarray(owners, dtype=np.int32),
                   np.asarray(features, dtype=np.float32), np.stack(rankings), np.asarray(gains))


def prepare_actions(train, frame, x, extractor, seed, reference_index, domain, cfg, prior, current, external=None):
    if external is None and seed == EXTRA_SEED:
        external = extra_reference(train, frame, x, extractor)
    case = pack_cases(train, frame, x, prior, current, seed, reference_index, domain, reference_case=external)
    signals = neighborhood(case, .92, .32)
    before = fused(case, signals, cfg)
    gallery, query = split_for(train, frame, SPECIES, seed)
    new, weights = metrics_retrieval(train, frame, extractor, gallery, query, seed)
    values = geometry(train, frame, gallery, query, new, case, extractor, seed)
    standard = read(STANDARD_SIFT / f'{SPECIES}_{seed}_retrieved.npz')
    assert np.array_equal(standard['query'], query)
    assert np.array_equal(case[4], standard['photos'][:, :9])
    return action_proposals(case, before, signals, new, values, standard['weights'], weights, extractor)


def predict(cases, target, seed):
    y = np.concatenate([case.improvement for case in cases])
    x = np.concatenate([case.action_x for case in cases])
    groups = np.concatenate([case.case[0][1]['groups'][case.query_row] for case in cases])
    weights = np.concatenate([case.case[-1][case.query_row] / np.sqrt(
        np.bincount(case.query_row, minlength=len(case.before))[case.query_row]) for case in cases])
    states = target.case[0][1]['groups'][target.query_row]
    prediction = {name: np.full(len(states), np.nan) for name in ('ridge', 'trees')}
    folds = (None,) if seed == 'test' else tuple(matched_folds(SPECIES, seed, target.case[0][0]))
    for excluded in folds:
        train = np.ones(len(y), bool) if excluded is None else ~np.isin(groups, excluded)
        held = np.ones(len(states), bool) if excluded is None else np.isin(states, excluded)
        if not held.any():
            continue
        transform = FeatureScale().fit(x[train])
        reg = Ridge(alpha=65.).fit(transform.transform(x[train]), y[train], sample_weight=weights[train])
        prediction['ridge'][held] = reg.predict(transform.transform(target.action_x[held]))
        tree = HistGradientBoostingRegressor(max_iter=105, max_leaf_nodes=13, min_samples_leaf=44,
                                               l2_regularization=25., learning_rate=.055, random_state=943)
        tree.fit(x[train], y[train], sample_weight=weights[train])
        prediction['trees'][held] = tree.predict(target.action_x[held])
    assert all(np.isfinite(values).all() for values in prediction.values())
    prediction['mixed'] = .48 * prediction['ridge'] + .52 * prediction['trees']
    return prediction


def choose(action, probability, setting):
    name, floor, allow_head = setting
    v = probability[name].copy()
    if not allow_head:
        first_known = np.argmax(action.before != UNKNOWN, axis=1)
        original_top = action.before[action.query_row, first_known[action.query_row]]
        better = action.candidate_order[np.arange(len(v)), first_known[action.query_row]]
        v[better != original_top] = -np.inf
    by_query = np.full(len(action.before), floor)
    np.maximum.at(by_query, action.query_row, v)
    selected = np.full(len(action.before), -1, dtype=int)
    matched = (v == by_query[action.query_row]) & (v > floor)
    np.maximum.at(selected, action.query_row[matched], np.flatnonzero(matched))
    result = action.before.copy()
    active = selected >= 0
    result[active] = action.candidate_order[selected[active]]
    return result


def inspect(case, next_order):
    old = ((case.before == case.target[:, None]) / np.arange(1, 6)).sum(axis=1)
    new = ((next_order == case.target[:, None]) / np.arange(1, 6)).sum(axis=1)
    upper = np.zeros(len(old))
    np.maximum.at(upper, case.query_row, case.improvement)
    weights = case.case[-1]
    return {'baseline': score(case.case[0][0], case.before), 'candidate': score(case.case[0][0], next_order),
            'oracle_delta': float(upper.mean()), 'moved_first': int((case.before[:, 0] != next_order[:, 0]).sum()),
            'top5_rescues': int(((old == 0) & (new > 0)).sum()),
            'test_like_baseline': float(np.average(old, weights=weights)),
            'test_like_candidate': float(np.average(new, weights=weights))}


def main():
    train, test, frame, x = load()
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species'][SPECIES]
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species'][SPECIES]['setting']
    published = json.loads((ROOT / 'corroborated_ensemble_results.json').read_text())
    cfg = published['settings'][published['selected']]
    ref = index_data(train, frame, SPECIES)
    domain = domain_columns(read(CACHE / f'{SPECIES}_test.npz'))
    extractor = PairEvidence(frame, SPECIES)
    FOLDER.mkdir(exist_ok=True)
    cases = {seed: prepare_actions(train, frame, x, extractor, seed, ref, domain, cfg, prior, current)
             for seed in AUDITS}
    families = {name: [(m, cut, head) for m in ('ridge', 'trees', 'mixed') for cut in (.007, .023, .047)]
                for name, head in (('all', True), ('keep_first_identity', False))}
    validation = {method: {} for method in families}
    for seed in AUDITS:
        data = cases[seed]
        p = predict([cases[i] for i in DEVELOPMENT if i != seed], data, seed)
        if seed == CALIBRATION:
            chosen = {family: max(options, key=lambda cfg: score(
                data.case[0][0], choose(data, p, cfg))['all']) for family, options in families.items()}
        for family, config in chosen.items():
            result = inspect(data, choose(data, p, config))
            validation[family][str(seed)] = result
            print(seed, family, config, len(data.action_x), result, flush=True)
    supported = [family for family, reports in validation.items() if all(
        o['candidate']['all'] > o['baseline']['all'] + 1e-10 and o['test_like_candidate'] >= o['test_like_baseline']
        for o in reports.values())]
    selected = max(supported, key=lambda key: validation[key][str(CONFIRMATION)]['candidate']['all']) if supported else None
    baseline = pd.read_csv(ROOT / PUBLISHED)
    output = baseline.copy()
    report = {'recommendation': PUBLISHED, 'reference': PUBLISHED, 'selected': selected,
              'settings': chosen, 'validation': validation,
              'development_splits': DEVELOPMENT, 'untuned_split': EXTRA_SEED}
    if selected is not None:
        case = prepare_actions(train, frame, x, extractor, 'test', ref, domain, cfg, prior, current)
        p = predict(list(cases.values()), case, 'test')
        ordered = choose(case, p, chosen[selected])
        ids = frame.iloc[case.case[1]].id
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(r) for r in case.before])
        assert np.array_equal(ordered == UNKNOWN, case.before == UNKNOWN)
        mask = test.species == SPECIES
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(
            pd.Series([' '.join(row) for row in ordered], index=ids))
        report['recommendation'] = 'submission_sift_arbitration.csv'
        report['test_first_changes'] = int((ordered[:, 0] != case.before[:, 0]).sum())
    verify_submission(output, test, train)
    assert set(train.id).isdisjoint(output.id)
    if report['recommendation'] != PUBLISHED:
        output.to_csv(ROOT / report['recommendation'], index=False)
    report['rows'] = len(output)
    (ROOT / 'sift_arbitration_results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(report['recommendation'], len(output), 'verified test IDs', flush=True)


if __name__ == '__main__':
    main()
