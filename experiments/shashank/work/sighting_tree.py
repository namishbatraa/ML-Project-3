"""Share independent identity evidence along a reliable sighting forest."""
import json

import numpy as np
import pandas as pd
from scipy.special import softmax

from known_identity_head import UNKNOWN, novelty_fitting, score
from multi_retrieval import CACHE
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import BASE, SPECIES, SPLITS, insert_novel, prepare
from run_listwise import CALIBRATION, CONFIRMATION
from verify_query_rank import probability_consensus
from wildlife import ROOT, load


def independent_mass(data, predictions, species, known_names, old_novelty):
    nn, links = data['neighbors'], data['links']
    tree, names = probability_consensus(data, predictions['hgb'], nn, links, 0.)
    net, _ = probability_consensus(data, predictions['mlp'], nn, links, 0.)
    mass = .65 * tree + .35 * net if species == 'hyena' else .45 * tree + .55 * net
    idx = int(np.searchsorted(names, UNKNOWN))
    assert names[idx] == UNKNOWN
    raw_novelty = .70 * mass[:, idx] + .30 * old_novelty
    known = np.arange(len(names)) != idx
    aligned = np.zeros((len(mass), len(known_names) + 1), dtype=np.float32)
    columns = np.searchsorted(known_names, names[known])
    assert np.array_equal(known_names[columns], names[known])
    aligned[:, columns] = (
        mass[:, known] / np.maximum(mass[:, known].sum(axis=1, keepdims=True), 1e-12)
        * (1. - raw_novelty[:, None]))
    aligned[:, -1] = raw_novelty
    return aligned


def build_forest(neighbors, links, mass, threshold):
    n = len(mass)
    strongest = mass.argmax(axis=1)
    certain = mass.max(axis=1) > .87
    unknown = mass.shape[1] - 1
    pairs = {}
    for i, (local, scores) in enumerate(zip(neighbors, links)):
        for j, length in zip(local[scores >= threshold], scores[scores >= threshold]):
            if i == j:
                continue
            conflict = certain[i] and certain[j] and strongest[i] != strongest[j]
            if conflict and (strongest[i] != unknown and strongest[j] != unknown or length < .99):
                continue
            k = (min(i, j), max(i, j))
            pairs[k] = max(pairs.get(k, 0.), length)
    order = sorted(pairs, key=pairs.get, reverse=True)
    parent = np.arange(n)
    sizes = np.ones(n, dtype=np.int32)
    component_identity = np.where(certain & (strongest != unknown), strongest, -1)
    graph = [[] for _ in range(n)]

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in order:
        a, b = root(i), root(j)
        if a == b:
            continue
        # Reject confident disagreements between whole components, including
        # conflicts that were invisible at the endpoints of a weak bridge.
        one, other = component_identity[a], component_identity[b]
        if one >= 0 and other >= 0 and one != other:
            continue
        if sizes[a] + sizes[b] > 28 and pairs[(i, j)] < .985:
            continue
        if sizes[a] < sizes[b]:
            a, b = b, a
        parent[b] = a
        sizes[a] += sizes[b]
        component_identity[a] = max(one, other)
        power = float(pairs[(i, j)])
        graph[i].append((j, power))
        graph[j].append((i, power))
    return graph


def incoming_messages(graph, source, cutoff, intensity):
    """Tree message passing with bounded, tempered same-animal evidence."""
    prior = source.mean(axis=0)
    # Flatten the known distribution enough that the same edge cannot give
    # an unbounded boost to a very rare identity.
    prior[:-1] = .45 * prior[:-1] + .55 * (1. - prior[-1]) / (len(prior) - 1)
    log_source = np.log(np.maximum(source, 1e-7))
    posterior = log_source.copy()
    links = np.zeros_like(posterior)
    upstream = np.full(len(source), -2, dtype=np.int32)
    quality = source.max(axis=1)

    def message(log_density, i, confidence):
        rel = (.20 + .80 * (confidence - cutoff) / (1. - cutoff)) * (.25 + .75 * quality[i])
        rel = np.clip(rel, 0., .93)
        belief = softmax(log_density)
        evidence = np.log((1. - rel) + rel * belief / np.maximum(prior, 1e-6))
        return intensity * np.clip(evidence, -2.3, 3.4)

    for start in range(len(graph)):
        if upstream[start] != -2 or not len(graph[start]):
            continue
        queue = [(start, 0.)]
        upstream[start] = -1
        for i, _ in queue:
            for neighbor, conf in graph[i]:
                if upstream[neighbor] == -2:
                    upstream[neighbor] = i
                    queue.append((neighbor, conf))
        for i, conf in reversed(queue[1:]):
            contribution = message(posterior[i], i, conf)
            links[i] = contribution  # child-to-parent, until downward pass
            posterior[upstream[i]] += contribution
        for i, conf in queue[1:]:
            parent = upstream[i]
            outside = posterior[parent] - links[i]
            posterior[i] += message(outside, parent, conf)
    return posterior - log_source


def case_scores(pack, source, data, cutoff, intensity):
    observed, names = pack[6:8]
    assert source.shape[1] == len(names) + 1
    p_novel = pack[5]
    joint = np.column_stack([observed * (1. - p_novel[:, None]), p_novel])
    graph = build_forest(data['neighbors'], data['links'], source, cutoff)
    bias = incoming_messages(graph, source, cutoff, intensity)
    p = softmax(np.log(np.maximum(joint, 1e-8)) + bias, axis=1)
    return p, np.any(np.abs(bias) > 1e-7, axis=1)


def using_messages(pack, proposal, mode):
    before = pack[2]
    p, present = proposal
    active = np.flatnonzero(present & (pack[4][:, 0] < .94) & (pack[5] < .94))
    result = before.copy()
    if len(active):
        names = pack[7]
        likely = names[np.argsort(-p[active, :-1], axis=1, kind='stable')[:, :5]].astype(before.dtype)
        if mode == 'joint':
            ordered = np.sort(p[active, :-1], axis=1)[:, -5:]
            position = (ordered > p[active, -1:]).sum(axis=1)
        else:
            old = before[active] == UNKNOWN
            position = np.where(old.any(axis=1), old.argmax(axis=1), 5)
        result[active] = insert_novel(likely, position)
    return result


def run_species(train, test, frame, x, species, prior, current, output):
    novelty = novelty_fitting(train, frame, x) if species == 'hyena' else None
    settings = [(edge, intensity) for edge in (.92, .955, .975) for intensity in (.22, .40, .65)]
    families = ('known', 'joint')
    audits = {key: {} for key in families}
    for seed in SPLITS[species]:
        pack = prepare(train, frame, x, species, seed, prior, current, novelty)
        data, predictions = [read(CACHE / f'{species}_{seed}{suffix}.npz') for suffix in ('', '_predictions')]
        assert np.array_equal(data['query'], predictions['query'])
        source = independent_mass(data, predictions, species, pack[7], pack[5])
        if seed == CALIBRATION:
            evidence = {trial: case_scores(pack, source, data, *trial) for trial in settings}
            frozen = {family: max(settings, key=lambda trial: score(pack[0], using_messages(
                pack, evidence[trial], family))['all']) for family in families}
        else:
            evidence = {trial: case_scores(pack, source, data, *trial) for trial in set(frozen.values())}
        for family, trial in frozen.items():
            after = using_messages(pack, evidence[trial], family)
            result = {'baseline': score(pack[0], pack[2]), 'candidate': score(pack[0], after),
                      'first_changes': int((after[:, 0] != pack[2][:, 0]).sum())}
            audits[family][str(seed)] = result
            print(species, seed, family, trial, result, flush=True)
    viable = [key for key, results in audits.items()
              if all(value['candidate']['all'] > value['baseline']['all'] + 1e-10 for value in results.values())]
    chosen = max(viable, key=lambda name: audits[name][str(CONFIRMATION)]['candidate']['all']) if viable else None
    result = {'selected': chosen, 'settings': frozen, 'validation': audits}
    if chosen:
        pack = prepare(train, frame, x, species, 'test', prior, current, novelty)
        data, predictions = [read(CACHE / f'{species}_test{suffix}.npz') for suffix in ('', '_predictions')]
        source = independent_mass(data, predictions, species, pack[7], pack[5])
        proposal = case_scores(pack, source, data, *frozen[chosen])
        ids = frame.iloc[pack[1]['query']].id
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(row) for row in pack[2]])
        new = using_messages(pack, proposal, chosen)
        mask = test.species == species
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(
            pd.Series([' '.join(row) for row in new], index=ids))
        result['test_first_changes'] = int((new[:, 0] != pack[2][:, 0]).sum())
    return result


def main():
    train, test, frame, x = load()
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species']
    base = pd.read_csv(ROOT / BASE)
    output = base.copy()
    reports = {sp: run_species(train, test, frame, x, sp, prior[sp], current[sp]['setting'], output)
               for sp in SPECIES}
    verify_submission(output, test, train)
    assert set(train.id).isdisjoint(output.id)
    name = BASE if output.equals(base) else 'submission_sighting_tree.csv'
    if name != BASE:
        output.to_csv(ROOT / name, index=False)
    (ROOT / 'sighting_tree_results.json').write_text(json.dumps(
        {'recommendation': name, 'rows': len(output), 'species': reports}, indent=2) + '\n')
    print(name, len(output), 'verified test IDs', flush=True)


if __name__ == '__main__':
    main()
