"""Blend an independently trained cross-view metric with an incumbent ranking."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import softmax

from catalog_counterfactual import CACHE as REFERENCE, SECONDARY
from catalog_novelty_ranker import SOURCE, old_pack
from episodic_ranker import anchor, placement
from full_gallery_reranker import consensus, scale, view_counts
from gallery_adaptation import domain_columns, sample_importance
from gallery_match_probability import CACHE as PHOTO
from gallery_view_classifier import CACHE as CLASSIFIER, score as train_view_classifier
from gallery_metric_modes import TEST_LIKE_SEED
from known_identity_head import UNKNOWN, novelty_fitting
from multi_retrieval import CACHE as RETRIEVAL
from pose_rank_pipeline import read, verify_submission
from query_link_arbitration import Case, make_predictions, metrics, paired_interval, revise
from retrieval_refinement import SPLITS, insert_novel, prepare
from shared_view_metric import RESIDUAL_CACHE as CACHE, SCENARIOS, benchmark_scenario
from sift_arbitration import move
from texture_fisher import CACHE as TEXTURE, retrieve as texture_retrieval
from wildlife import ROOT, load


SOURCES = ('shared_projection', 'cross_species', 'single_species', 'cross_species_with_projection', 'all_metrics')
CLASSIFIER_SOURCES = ('class_prototypes', 'gallery_logistic', 'gallery_mlp', 'gallery_classifier_ensemble', 'prototype_logistic')


def gather(train, frame, species, seed, pack, before, domain, metric_only):
    known = anchor(pack, before)
    table = read(CACHE / f'{species}_{seed}.npz')
    photo = read(PHOTO / f'{species}_{seed}.npz')
    classifier = None if metric_only else read(CLASSIFIER / f'{species}_{seed}.npz')
    data = read(RETRIEVAL / f'{species}_{seed}.npz')
    assert np.array_equal(pack[1]['query'], table['query'])
    assert np.array_equal(table['names'], pack[7]) and np.array_equal(photo['names'], pack[7])
    observed = view_counts(train, frame, species, seed, pack, table['names'])
    components = [softmax(1.48 * scale(table['X'][:, :, k]), axis=1) for k in range(len(SOURCES))]
    proposals = components + [consensus(.44 * components[3] + .56 * components[4], data)]
    if classifier is not None:
        assert np.array_equal(classifier['query'], table['query']) and np.array_equal(classifier['names'], table['names'])
        classifiers = [softmax(1.48 * scale(classifier['X'][:, :, k]), axis=1) for k in (2, 3, 4)]
        mixture = .26 * components[3] + .25 * components[4] + .17 * classifiers[1] + .32 * classifiers[2]
        proposals += classifiers + [consensus(mixture, data)]
        if species == 'leopard':
            texture = read(TEXTURE / f'{species}_{seed}.npz')
            assert np.array_equal(texture['query'], table['query']) and np.array_equal(texture['names'], table['names'])
            weighted = .58 * scale(texture['X'][:, :, 0]) + .42 * scale(texture['X'][:, :, 3])
            context = .80 * scale(photo['X'][:, :, 2]) + .20 * weighted
            proposals += [softmax(1.48 * context, axis=1), consensus(softmax(1.48 * context, axis=1), data)]
    weights = sample_importance(domain_columns(data), domain)
    return (pack, before, known, table, photo, proposals, observed, weights, classifier)


def actions(record):
    pack, before, known, table, photo, proposals, observed, weights, classifier = record
    names, values = table['names'], table['X']
    is_new = pack[1]['novel']
    truth = np.where(is_new, UNKNOWN, pack[1]['groups'])
    accuracy_weight = 1. / np.arange(1, 6)
    old = ((before == truth[:, None]) * accuracy_weight).sum(axis=1)
    features, choices, owners, gains = [], [], [], []
    for i in range(len(before)):
        if known[i].max() > .985:
            continue
        shortlist = np.unique(np.concatenate([np.argsort(-variant[i], kind='stable')[:3] for variant in proposals[1:]]))
        order = before[i]
        start = order[order != UNKNOWN]
        leader = np.searchsorted(names, start[0])
        ranking = np.argsort(-values[i], axis=0, kind='stable')
        assigned = np.argsort(ranking, axis=0, kind='stable')
        for c in shortlist:
            match = np.flatnonzero(start == names[c])
            position = match[0] if len(match) else 5
            may_open = order[0] == UNKNOWN and sum(p[i].argmax() == c for p in proposals) >= 2
            if position == 0 and not may_open:
                continue
            estimates = np.r_[classifier['X'][i, c], classifier['X'][i, leader]] if classifier is not None else []
            context = np.r_[values[i, c], values[i, c] - values[i, leader],
                            np.log1p(assigned[c]), np.log1p(assigned[leader]),
                            [p[i, c] for p in proposals], [p[i, leader] for p in proposals],
                            photo['X'][i, c, :3], photo['X'][i, leader, :3],
                            estimates, known[i, c], known[i, leader],
                            np.log1p(observed[i, c]), np.log1p(observed[i, leader]), pack[5][i], position]
            for slot in range(min(position, 2)):
                trial = move(order, names[c], slot)
                features.append(np.r_[context, slot, 0.])
                choices.append(trial)
                owners.append(i)
                gains.append(np.dot(trial == truth[i], accuracy_weight) - old[i])
            if may_open:
                trial = move(order, names[c], 0)
                trial[:2] = trial[:2][::-1]
                features.append(np.r_[context, 0, 1.])
                choices.append(trial)
                owners.append(i)
                gains.append(np.dot(trial == truth[i], accuracy_weight) - old[i])
    rows = np.asarray(owners, dtype=int)
    return Case(pack, before, truth, np.asarray(choices, dtype=before.dtype),
                np.asarray(features, dtype=np.float32), rows, rows.copy(), np.asarray(gains), weights, {})


def blend(record, configuration):
    pack, before, own, _, _, proposals, observed, _, _ = record
    source, weight, gate, aggregation = configuration
    if aggregation == 'posterior':
        combined = own * np.maximum(proposals[source], 5e-6)**weight
    else:
        combined = (1 - weight) * own + weight * proposals[source]
    names = pack[7]
    guide = np.argsort(-combined, axis=1, kind='stable')[:, :5]
    indexes = np.arange(len(before))
    use = own.max(axis=1) < .94
    if gate == 'different_view':
        lead = before[indexes, (before != UNKNOWN).argmax(axis=1)]
        incumbent = np.searchsorted(names, lead)
        use &= (observed[indexes, guide[:, 0]] == 0) | (observed[indexes, incumbent] == 0)
    after = insert_novel(names[guide].astype(before.dtype), placement(before))
    return np.where(use[:, None], after, before)


def standalone(record):
    pack, _, _, table, _, _, observed, _, classifier = record
    y = pack[1]['groups']
    present = ~pack[1]['novel']
    labels = table['names']
    match = labels[None, :] == y[:, None]
    different = present & ~(match & (observed > 0)).any(axis=1)
    result = {}
    channels = list(zip(SOURCES, table['X'].transpose(2, 0, 1)))
    if classifier is not None:
        channels += list(zip(CLASSIFIER_SOURCES, classifier['X'].transpose(2, 0, 1)))
    for name, values in channels:
        order = labels[np.argsort(-values, axis=1, kind='stable')[:, :20]]
        success = order == y[:, None]
        ap = (success[:, :5] / np.arange(1, 6)).sum(axis=1)
        result[name] = {'known_map5': float(ap[present].mean()), 'missing_view_map5': float(ap[different].mean()),
                        'true_id_in_top20': int(success[present].any(axis=1).sum()),
                        'missing_view_queries': int(different.sum())}
    return result


def run(train, test, frame, x, species, output, metric_only):
    domain = domain_columns(read(RETRIEVAL / f'{species}_test.npz'))
    dev = SPLITS[species]
    checks = (*dev, TEST_LIKE_SEED) + ((SECONDARY[species],) if species == 'leopard' else ())
    records = {}
    for seed in checks:
        anchor_file = read(REFERENCE / f'{species}_{seed}_anchor.npz')
        pack = old_pack(anchor_file)
        pack[0]['X'] = pack[0]['query'][:, None]
        records[seed] = gather(train, frame, species, seed, pack, anchor_file['before'], domain, metric_only)
    total = len(records[dev[0]][5])
    options = {'blend': [(j, w, gate, combine) for j in range(total) for w in (.09, .18, .34, .52)
                          for gate in ('all', 'different_view') for combine in ('posterior', 'linear')],
               'actions': [(model, value) for model in ('ridge', 'trees', 'ensemble') for value in (.014, .04, .075)],
               'joint_actions': [(model, value) for model in ('ridge', 'trees', 'ensemble') for value in (.035, .075, .12)]}
    candidates = {s: actions(record) for s, record in records.items()}
    predicted = {s: make_predictions([candidates[i] for i in dev if i != s], case, s, species)
                 for s, case in candidates.items()}

    def study(seed, method, conf):
        candidate = candidates[seed]
        mode = 'joint' if method == 'joint_actions' else 'preserve_novelty'
        after = blend(records[seed], conf) if method == 'blend' else revise(candidate, predicted[seed], conf, mode)
        return metrics(candidate, after)

    def merit(method, conf):
        checked = [study(seed, method, conf) for seed in dev]
        worst = min(r['candidate']['all'] - r['baseline']['all'] for r in checked)
        return .65 * np.mean([r['test_like_gain'] for r in checked]) + .35 * np.mean(
            [r['candidate']['all'] - r['baseline']['all'] for r in checked]) + .70 * worst

    settings = {method: max(configs, key=lambda c: merit(method, c)) for method, configs in options.items()}
    benchmarks = {method: {seed: study(seed, method, cfg) for seed in checks} for method, cfg in settings.items()}
    viable = [method for method, values in benchmarks.items() if all(
        item['candidate']['all'] >= item['baseline']['all'] - .5 / item['baseline']['queries'] for item in values.values())
        and values[TEST_LIKE_SEED]['candidate']['all'] > values[TEST_LIKE_SEED]['baseline']['all']
        and values[TEST_LIKE_SEED]['test_like_gain'] > 0.]
    selected = max(viable, key=lambda m: merit(m, settings[m])) if viable else None
    report = {'selected': selected, 'settings': settings, 'validation': benchmarks,
              'retrieval': {seed: standalone(item) for seed, item in records.items()}}
    if selected is None:
        return report
    if not (CACHE / f'{species}_test.npz').exists():
        benchmark_scenario(train, frame, x, SCENARIOS[-1])
    if not metric_only and not (CLASSIFIER / f'{species}_test.npz').exists():
        train_view_classifier(train, frame, x, SCENARIOS[-1])
    if not metric_only and species == 'leopard' and not (TEXTURE / 'leopard_test.npz').exists():
        texture_retrieval(train, frame, species, 'test')
    historical = json.loads((ROOT / 'hard_examples_results.json').read_text())['species'][species]
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species'][species]['setting']
    novelty = novelty_fitting(train, frame, x) if species == 'hyena' else None
    pack = prepare(train, frame, x, species, 'test', historical, current, novelty)
    ids = frame.iloc[pack[1]['query']].id
    before = np.asarray(output.set_index('id').loc[ids, 'predictions'].str.split().tolist())
    record = gather(train, frame, species, 'test', pack, before, domain, metric_only)
    conf = settings[selected]
    mode = 'joint' if selected == 'joint_actions' else 'preserve_novelty'
    if selected == 'blend':
        after = blend(record, conf)
    else:
        case = actions(record)
        estimated = make_predictions([candidates[s] for s in dev], case, 'test', species)
        after = revise(case, estimated, conf, mode)
    held = candidates[TEST_LIKE_SEED]
    evaluated = (blend(records[TEST_LIKE_SEED], conf) if selected == 'blend' else revise(
        held, predicted[TEST_LIKE_SEED], conf, mode))
    report['holdout_95_percent_interval'] = paired_interval(held, evaluated)
    report['test_first_changes'] = int((before[:, 0] != after[:, 0]).sum())
    mask = test.species == species
    output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(pd.Series([' '.join(r) for r in after], index=ids))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--metric-only', action='store_true')
    args = parser.parse_args()
    train, test, frame, x = load()
    np.random.seed(38621)
    incumbent = pd.read_csv(ROOT / SOURCE)
    output = incumbent.copy()
    report = {}
    for species in SPLITS:
        report[species] = run(train, test, frame, x, species, output, args.metric_only)
        print(species, report[species]['selected'], report[species]['settings'], flush=True)
    verify_submission(output, test, train)
    assert set(output.id).isdisjoint(train.id)
    result = {'reference': SOURCE, 'species': report}
    stem = 'shared_view_metric' if args.metric_only else 'shared_view_ensemble'
    if not output.equals(incumbent):
        result['candidate'] = f'submission_{stem}.csv'
        output.to_csv(ROOT / result['candidate'], index=False)
    (ROOT / f'{stem}_results.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
