"""Fuse gallery retrieval with a graph of calibrated SIFT sighting links."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from additional_ensemble_audit import SEED as SEPARATE_LEOPARD
from background_sift import CACHE as PATCHES
from background_sift_ranker import SOURCE, load_baseline
from episodic_ranker import anchor, anchor_novelty, placement, validate
from gallery_adaptation import domain_columns, sample_importance
from gallery_metric_modes import TEST_LIKE_SEED
from known_identity_head import novelty_fitting
from multi_retrieval import CACHE as RETRIEVAL
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import SPLITS, insert_novel, prepare
from sift_query_links import CACHE as LINKS
from sift_spatial_context import CACHE as SPATIAL
from sighting_tree import build_forest, incoming_messages, independent_mass
from verify_query_rank import PairEvidence
from wildlife import ROOT, load


P_VALUES = (.94, .97)


def pairs(species, seed, extractor):
    local = read(PATCHES / f'{species}_{seed}_features.npz')
    standard = read(LINKS / f'{species}_{seed}.npz')
    spatial = read(SPATIAL / f'{species}_{seed}.npz')
    q = local['query']
    a, b = local['edge_a'], local['edge_b']
    assert np.array_equal(q, spatial['query']) and np.array_equal(q, standard['query'])
    i, j = q[a], q[b]
    features = np.column_stack([extractor.raw[i, j], extractor.white[extractor.local[i], extractor.local[j]],
                                extractor.views[i] == extractor.views[j], standard['shape'], standard['retrieval'],
                                local['edge'], spatial['edges']])
    left, right = extractor.labels[i], extractor.labels[j]
    return features, left, right, (a, b)


def estimate(fitting, target, seed):
    x, left, right = fitting
    values, own, _, _ = target
    output = np.zeros(len(values), dtype=np.float32)
    group = ((None, np.arange(len(values))),) if seed == 'test' else GroupKFold(4).split(values, groups=own)
    for _, selected in group:
        excluded = np.unique(own[selected])
        take = np.ones(len(left), bool) if seed == 'test' else ~(np.isin(left, excluded) | np.isin(right, excluded))
        classifier = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=12, learning_rate=.06,
                                                     min_samples_leaf=25, l2_regularization=18., random_state=791)
        classifier.fit(x[take], left[take] == right[take])
        output[selected] = classifier.predict_proba(values[selected])[:, 1]
    return output


def edge_matrix(data, endpoints, p, cutoff):
    count = len(data['links'])
    graph = np.zeros((count, count), dtype=np.float32)
    graph[np.arange(count)[:, None], data['neighbors']] = data['links']
    graph = np.maximum(graph, graph.T)
    a, b = endpoints
    before = graph[a, b].copy()
    add = np.where(p >= cutoff, p, 0.)
    modified = np.maximum(before, add)
    # A confidently rejected geometric edge earns less weight when the
    # existing edge classifier also had weak evidence.
    modified[(p < .16) & (before < .985)] *= .75
    graph[a, b] = graph[b, a] = modified
    affected = np.zeros(len(graph), dtype=bool)
    changed = (add >= cutoff) & (before < .94)
    affected[a[changed]] = affected[b[changed]] = True
    top = np.argsort(-graph, axis=1, kind='stable')[:, :24]
    return top, np.take_along_axis(graph, top, axis=1), affected


def probabilities(pack, before, independent):
    base = anchor(pack, before)
    p_open = anchor_novelty(base, pack[5], placement(before))
    joint = np.column_stack([base * (1. - p_open[:, None]), p_open])
    return joint, .82 * independent + .18 * joint


def rank(pack, before, p, posterior, active, mode):
    cond = posterior[:, :-1]
    order = np.argsort(-cond, axis=1, kind='stable')[:, :5]
    previous = placement(before)
    if mode == 'joint':
        rank = (np.take_along_axis(cond, order, axis=1) > posterior[:, -1:]).sum(axis=1)
        position = np.clip(rank, np.maximum(0, previous - 1), np.minimum(5, previous + 1))
    else:
        position = previous
    names = pack[7][order].astype(before.dtype)
    result = before.copy()
    change = active & (p.max(axis=1) < .92)
    result[change] = insert_novel(names[change], position[change])
    return result


def run(train, test, frame, features, species, output):
    extractor = PairEvidence(frame, species)
    dev = SPLITS[species]
    hold = (*dev, TEST_LIKE_SEED) + ((SEPARATE_LEOPARD,) if species == 'leopard' else ())
    cases = {s: pairs(species, s, extractor) for s in hold}
    domain = domain_columns(read(RETRIEVAL / f'{species}_test.npz'))
    fit = json.loads((ROOT / f'episodic_ranker_results_{species}.json').read_text())
    context = {}

    def attach(seed, pack, before, data, links):
        selected = [s for s in dev if s != seed]
        training = [np.concatenate([cases[s][f] for s in selected]) for f in range(3)]
        p_same = estimate(training, links, seed)
        predicted = read(RETRIEVAL / f'{species}_{seed}_predictions.npz')
        independent = independent_mass(data, predicted, species, pack[7], pack[5])
        joint, source = probabilities(pack, before, independent)
        graphs = {}
        for threshold in P_VALUES:
            nn, weight, active = edge_matrix(data, links[-1], p_same, threshold)
            forest = build_forest(nn, weight, source, .93)
            graphs[threshold] = (forest, active)
        return pack, before, joint, source, graphs, sample_importance(domain_columns(data), domain)

    for s in hold:
        data = read(RETRIEVAL / f'{species}_{s}.npz')
        pack, before = load_baseline(train, frame, species, s, fit, data)
        context[s] = attach(s, pack, before, data, cases[s])

    def trial(case, configuration, mode):
        pack, before, joint, source, graphs, _ = case
        thresh, power = configuration
        forest, active = graphs[thresh]
        shift = incoming_messages(forest, source, .93, power)
        p = softmax(np.log(np.maximum(joint, 1e-8)) + shift, axis=1)
        return rank(pack, before, joint, p, active, mode)

    def score_setting(configuration, mode, seeds):
        return {s: validate(context[s][0], context[s][1], trial(context[s], configuration, mode), context[s][-1])
                for s in seeds}

    options = [(threshold, power) for threshold in P_VALUES for power in (.25, .45, .65)]
    settings, validation = {}, {}
    for mode in ('joint', 'known'):
        def merit(key):
            result = score_setting(key, mode, dev).values()
            gain = [v['candidate']['all'] - v['baseline']['all'] for v in result]
            return np.mean([v['weighted_gain'] for v in result]) + .75 * min(gain)
        settings[mode] = max(options, key=merit)
        validation[mode] = score_setting(settings[mode], mode, hold)
    eligible = [mode for mode, audit in validation.items() if all(
        v['candidate']['all'] >= v['baseline']['all'] - .5 / v['baseline']['queries'] for v in audit.values())
        and audit[TEST_LIKE_SEED]['candidate']['all'] > audit[TEST_LIKE_SEED]['baseline']['all']
        and audit[TEST_LIKE_SEED]['weighted_gain'] > 0.]
    selected = max(eligible, key=lambda m: sum(validation[m][s]['weighted_gain'] for s in dev)) if eligible else None
    report = {'selected': selected, 'settings': settings, 'validation': validation}
    if selected is None:
        return report
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species'][species]
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species'][species]['setting']
    novelty = novelty_fitting(train, frame, features) if species == 'hyena' else None
    pack = prepare(train, frame, features, species, 'test', prior, current, novelty)
    ids = frame.iloc[pack[1]['query']].id
    old = np.asarray(output.set_index('id').loc[ids, 'predictions'].str.split().tolist())
    data = read(RETRIEVAL / f'{species}_test.npz')
    final = attach('test', pack, old, data, pairs(species, 'test', extractor))
    revised = trial(final, settings[selected], selected)
    mask = test.species == species
    output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(pd.Series([' '.join(r) for r in revised], index=ids))
    report['test_first_changes'] = int((old[:, 0] != revised[:, 0]).sum())
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPLITS)
    args = parser.parse_args()
    np.random.seed(35159)
    train, test, frame, features = load()
    baseline = pd.read_csv(ROOT / SOURCE)
    output = baseline.copy()
    report = {}
    for species in ([args.species] if args.species else SPLITS):
        report[species] = run(train, test, frame, features, species, output)
        print(species, json.dumps(report[species]), flush=True)
    verify_submission(output, test, train)
    outcome = {'species': report, 'reference': SOURCE}
    if not output.equals(baseline):
        outcome['candidate'] = 'submission_spatial_link_graph.csv'
        output.to_csv(ROOT / outcome['candidate'], index=False)
    (ROOT / 'spatial_link_graph_results.json').write_text(json.dumps(outcome, indent=2) + '\n')


if __name__ == '__main__':
    main()
