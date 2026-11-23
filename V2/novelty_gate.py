"""Train an open-set gate from gallery evidence and linked query sightings."""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from appearance_stress import stress_split
from improve_v2 import simulated_split
from improve_v3 import SEEDS
from pose_rank_pipeline import read, verify_submission
from run_listwise import CALIBRATION, CONFIRMATION, matched_folds
from sighting_consensus import apply_configuration, graph_groups, test_scores, validation_data
from verify_query_rank import PairEvidence, blocks, split_indices, evaluate
from wildlife import ROOT, load


UNKNOWN = 'new_individual'
BASE = 'submission_linked_evidence.csv'
STRESS_TRAIN = (7811, 7192, 3421, 5841, 9381)
OPEN_SET_TRAIN = ((31029, .23), (19081, .28), (45811, .35))


def strongest(values, n):
    return np.sort(np.partition(values, -n, axis=1)[:, -n:], axis=1)[:, ::-1]


def pair_predictions(extractor, classifier, first, second):
    present = np.asarray(extractor.evidence_index[first, second]).ravel()
    evidence = extractor.values[present]
    values = extractor.describe(first, second, evidence)
    return classifier.predict_proba(values)[:, 1], evidence


def query_summary(extractor, gallery, queries, measures):
    classifier = extractor.fit_pair_classifier(gallery)
    a, b = extractor.local[queries], extractor.local[gallery]
    white = extractor.white[np.ix_(a, b)]
    raw = extractor.raw[np.ix_(queries, gallery)]
    indices = extractor.evidence_index[queries][:, gallery].tocsr()
    candidate = np.zeros(white.shape, dtype=bool)
    np.put_along_axis(candidate, np.argpartition(-white, 39, axis=1)[:, :40], True, axis=1)
    np.put_along_axis(candidate, np.argpartition(-raw, 19, axis=1)[:, :20], True, axis=1)
    candidate[indices.nonzero()] = True
    rows, columns = np.where(candidate)
    probs, geom = pair_predictions(extractor, classifier, queries[rows], gallery[columns])
    pair = np.zeros(white.shape, dtype=np.float32)
    pair[rows, columns] = probs
    inliers = np.zeros_like(pair)
    verified = np.maximum(geom[:, 4], geom[:, 5])
    inliers[rows, columns] = np.log1p(np.maximum(verified - 4, 0))

    labels = extractor.labels[gallery]
    ids = np.unique(labels)
    identity_pair, identity_white, identity_geom, second = [], [], [], []
    for identity in ids:
        mask = labels == identity
        result = strongest(pair[:, mask], min(mask.sum(), 2))
        identity_pair.append(result[:, 0])
        second.append(result[:, 1] if result.shape[1] == 2 else np.zeros(len(pair)))
        identity_white.append(white[:, mask].max(axis=1))
        identity_geom.append(inliers[:, mask].max(axis=1))
    identity_pair = np.stack(identity_pair, axis=1)
    identity_white = np.stack(identity_white, axis=1)
    identity_geom = np.stack(identity_geom, axis=1)
    identity_second = np.stack(second, axis=1)
    choice = identity_pair.argmax(axis=1)
    chooser = np.arange(len(queries))
    pair_top = strongest(identity_pair, 5)
    white_top = strongest(identity_white, 5)
    geom_top = strongest(identity_geom, 3)
    positive = pair_top[:, 0]
    global_peak = white_top[:, 0]
    features = [pair_top[:, [0, 1, 4]], pair_top[:, 0] - pair_top[:, 1],
                identity_second[chooser, choice], white_top[:, [0, 1, 4]],
                white_top[:, 0] - white_top[:, 1], geom_top,
                identity_geom[chooser, choice], identity_white[chooser, choice],
                strongest(raw, 5)[:, [0, 1, 4]],
                (identity_pair >= .75).sum(axis=1), (identity_pair >= .93).sum(axis=1),
                (pair >= .9).sum(axis=1), identity_white.argmax(axis=1) == choice]

    # Same-view and different-view support measured by the identical verifier.
    vq, vg = extractor.views[queries], extractor.views[gallery]
    same = vq[:, None] == vg
    features.extend([np.where(same, pair, 0).max(axis=1), np.where(~same, pair, 0).max(axis=1),
                     same[chooser, pair.argmax(axis=1)], np.log1p(same.sum(axis=1)),
                     measures[queries], *(vq == view for view in ('left', 'right', 'front', 'back', 'missing'))])
    # Adjust for gallery examples that have many convincing impostors.
    gallery_white = extractor.white[np.ix_(b, b)].copy()
    gallery_white[labels[:, None] == labels] = -1
    mean = np.partition(gallery_white, -20, axis=0)[-20:].mean(axis=0)
    features.append(strongest(white - mean, 5)[:, [0, 1, 4]])

    # An unseen individual can match other queries closely while showing no
    # solid match to any member of the labeled gallery.
    internal = extractor.white[np.ix_(a, a)].copy()
    np.fill_diagonal(internal, -1)
    neighbors = np.argpartition(-internal, 11, axis=1)[:, :12]
    left = np.repeat(np.arange(len(queries)), 12)
    edge, _ = pair_predictions(extractor, classifier, queries[left], queries[neighbors.ravel()])
    edge = edge.reshape(neighbors.shape)
    local_best = internal.max(axis=1)
    features.extend([local_best, local_best - global_peak, edge.max(axis=1), edge.max(axis=1) - positive,
                     (edge >= .94).sum(axis=1), (edge >= .985).sum(axis=1)])
    for threshold in (.94, .985):
        groups = graph_groups(neighbors, edge, threshold)
        size = np.bincount(groups)[groups]
        components = int(groups.max()) + 1
        best = np.zeros(components, dtype=np.float32)
        np.maximum.at(best, groups, positive)
        max_global = np.full(components, -1, dtype=np.float32)
        np.maximum.at(max_global, groups, global_peak)
        mean_support = np.bincount(groups, weights=positive)[groups] / size
        conflict_count = np.zeros(components)
        dominant = np.zeros(components)
        for group in np.flatnonzero(np.bincount(groups) > 1):
            members = np.flatnonzero(groups == group)
            strong_names = choice[members[positive[members] > .80]]
            if len(strong_names):
                _, support = np.unique(strong_names, return_counts=True)
                conflict_count[group] = len(support)
                dominant[group] = support.max() / len(members)
        features.extend([np.log1p(size), best[groups], mean_support, max_global[groups],
                         conflict_count[groups], dominant[groups], best[groups] - positive])
    return np.column_stack(features).astype(np.float32)


def gallery_cases(train, frame, extractor, species):
    selection = frame.species.to_numpy() == species
    for seed, fraction in SEEDS + list(OPEN_SET_TRAIN):
        gallery, queries = simulated_split(train, seed, fraction)
        yield seed, gallery[selection[gallery]], queries[selection[queries]]
    for seed in STRESS_TRAIN:
        yield seed, *stress_split(train, species, extractor.raw, seed)
    yield CALIBRATION, *split_indices(train, frame, species, CALIBRATION)
    yield CONFIRMATION, *stress_split(train, species, extractor.raw, CONFIRMATION)
    yield 'test', *split_indices(train, frame, species, 'test')


def build_cases(train, frame, global_features, species):
    folder = ROOT / 'novelty_cache'
    folder.mkdir(exist_ok=True)
    extractor = PairEvidence(frame, species)
    quality = np.stack([np.log1p(np.linalg.norm(global_features, axis=1)), global_features.mean(axis=1),
                        global_features.std(axis=1)], axis=1)
    data = {}
    for seed, gallery, queries in gallery_cases(train, frame, extractor, species):
        path = folder / f'{species}_{seed}.npz'
        if path.exists():
            data[seed] = read(path)
            assert np.array_equal(queries, data[seed]['queries'])
            continue
        values = query_summary(extractor, gallery, queries, quality)
        labels = extractor.labels[queries].astype(str)
        novel = ~np.isin(labels, extractor.labels[gallery])
        data[seed] = {'X': values, 'groups': labels, 'y': novel, 'queries': queries}
        np.savez_compressed(path, **data[seed])
        print(species, seed, 'gallery-only evidence ready', len(queries), flush=True)
    return data


def new_estimator():
    return HistGradientBoostingClassifier(max_iter=170, max_leaf_nodes=15, learning_rate=.055,
                                          l2_regularization=20, min_samples_leaf=75, random_state=83)


def predict_oof(species, seed, data, fitted_data, case):
    result = np.zeros(len(case['y']))
    for excluded in matched_folds(species, seed, data):
        keep = ~np.isin(fitted_data['groups'], excluded)
        target = np.isin(case['groups'], excluded)
        model = new_estimator().fit(fitted_data['X'][keep], fitted_data['y'][keep])
        result[target] = model.predict_proba(case['X'][target])[:, 1]
    return result


def new_posterior(mass, names, novelty, weight):
    if weight == 0.:
        return mass
    unknown = np.searchsorted(names, UNKNOWN)
    old = mass[:, unknown]
    p = (1. - weight) * old + weight * novelty
    known_total = mass[:, np.arange(len(names)) != unknown].sum(axis=1)
    res = mass * ((1. - p) / np.maximum(known_total, 1e-10))[:, None]
    res[:, unknown] = p
    return res


def compare_gate(train, frame, x, species, cases, weight, linked):
    source = [data for seed, data in cases.items() if seed not in (CALIBRATION, CONFIRMATION, 'test')]
    fitting = {key: np.concatenate([part[key] for part in source]) for key in ('X', 'y', 'groups')}
    report = {}
    blend = 0.
    for seed in (CALIBRATION, CONFIRMATION):
        old, mass, names, nn, cc = validation_data(train, frame, x, species, seed, weight)
        if linked['selected']:
            mass = apply_configuration(mass, names, nn, cc, linked['first_trial']['config'])
        analytical = cases[seed]
        assert np.array_equal(analytical['queries'], old['query'][blocks(old)[:-1]])
        assert np.array_equal(analytical['y'], old['y'][old['names'] == UNKNOWN].astype(bool))
        new = predict_oof(species, seed, old, fitting, analytical)
        actual = analytical['y']
        choices = (0., .25, .50, .75, 1.) if seed == CALIBRATION else (0., blend)
        metrics = {}
        for mix in choices:
            ap, _ = evaluate(old, new_posterior(mass, names, new, mix), names)
            metrics[mix] = {'all': float(ap.mean()), 'known': float(ap[~actual].mean()), 'unseen': float(ap[actual].mean())}
        if seed == CALIBRATION:
            blend = max(choices, key=lambda mix: metrics[mix]['all'])
        auc = [roc_auc_score(actual, mass[:, np.searchsorted(names, UNKNOWN)]), roc_auc_score(actual, new)]
        report[seed] = {'queries': len(actual), 'auc': auc, 'metrics': metrics}
        print(species, seed, 'novelty AUC', np.round(auc, 5).tolist(), 'MAP@5', metrics, flush=True)
    use_gate = (blend > 0 and all(report[seed]['metrics'][blend]['all'] >= report[seed]['metrics'][0.]['all'] + .001
                                  for seed in (CALIBRATION, CONFIRMATION)))
    return fitting, {'selected': use_gate, 'blend': blend, 'splits': report}


def run_species(train, test, frame, x, species, output, baseline, linked, weight):
    cases = build_cases(train, frame, x, species)
    fitting, result = compare_gate(train, frame, x, species, cases, weight, linked)
    if not result['selected']:
        return result
    test_data, mass, names, nn, cc = test_scores(species, frame, weight)
    if linked['selected']:
        mass = apply_configuration(mass, names, nn, cc, linked['first_trial']['config'])
    queries = test_data['query'][blocks(test_data)[:-1]]
    assert np.array_equal(queries, cases['test']['queries'])
    expected = baseline.set_index('id').loc[frame.iloc[queries].id, 'predictions'].to_numpy()
    _, before = evaluate(test_data, mass, names)
    assert np.array_equal(expected, np.array([' '.join(row) for row in before]))
    novelty = new_estimator().fit(fitting['X'], fitting['y']).predict_proba(cases['test']['X'])[:, 1]
    _, ranks = evaluate(test_data, new_posterior(mass, names, novelty, result['blend']), names)
    prediction = pd.Series([' '.join(row) for row in ranks], index=frame.iloc[queries].id)
    mask = test.species == species
    output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(prediction)
    result['rank_one_changes'] = int((ranks[:, 0] != before[:, 0]).sum())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=('hyena', 'leopard'))
    args = parser.parse_args()
    train, test, frame, x = load()
    baseline = pd.read_csv(ROOT / BASE)
    output = baseline.copy()
    linked = json.loads((ROOT / 'sighting_consensus_results.json').read_text())['species']
    rank = json.loads((ROOT / 'listwise_results.json').read_text())['species']
    report = {}
    for species in (args.species,) if args.species else ('hyena', 'leopard'):
        report[species] = run_species(train, test, frame, x, species, output, baseline, linked[species], rank[species]['weight'])
    verify_submission(output, test, train)
    suffix = f'_{args.species}' if args.species else ''
    path = f'submission_novelty_gate{suffix}.csv' if not output.equals(baseline) else BASE
    if path != BASE:
        output.to_csv(ROOT / path, index=False)
    result = {'recommendation': path, 'rows': len(output), 'species': report}
    (ROOT / f'novelty_gate_results{suffix}.json').write_text(json.dumps(result, indent=2) + '\n')
    print(path, 'verified', len(output), 'rows', flush=True)


if __name__ == '__main__':
    main()
