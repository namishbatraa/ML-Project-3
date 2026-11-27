"""Pool identity evidence over reliable groups of linked sightings."""
import argparse
import json
from itertools import product

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from compare_original_audit import training_cases
from listwise_mlp import CandidateMLP
from pose_rank_pipeline import learn, read, verify_submission
from run_listwise import (CALIBRATION, CONFIRMATION, audit_case, posterior,
                          sift_support)
from verify_query_rank import blocks, evaluate
from wildlife import ROOT, load


SUBMISSION = 'submission_listwise.csv'


def graph_groups(neighbors, confidence, cutoff):
    passed = confidence >= cutoff
    sources = np.broadcast_to(np.arange(len(neighbors))[:, None], neighbors.shape)[passed]
    destinations = neighbors[passed]
    edges = csr_matrix((np.ones(len(sources)), (sources, destinations)), shape=(len(neighbors), len(neighbors)))
    _, groups = connected_components(edges, directed=False)
    return groups


def pool_group(scores, names, groups, amount, strategy, penalty=.6):
    """Keep individual evidence and share support from clean linked groups."""
    output = scores.copy()
    unknown = np.searchsorted(names, 'new_individual')
    order = np.argsort(groups, kind='stable')
    breaks = np.r_[0, np.flatnonzero(np.diff(groups[order])) + 1, len(order)]
    for start, end in zip(breaks[:-1], breaks[1:]):
        ids = order[start:end]
        if len(ids) < 2:
            continue
        group = scores[ids]
        peaks = group.argmax(axis=1)
        confidence = group[np.arange(len(group)), peaks]
        # Conflicting confident known labels suggest a bad edge. Leave that
        # component's individual predictions in place.
        conflict = .85 if strategy == 'odds' else .80
        if len(np.unique(peaks[(peaks != unknown) & (confidence >= conflict)])) > 1:
            continue
        if strategy == 'odds':
            # One clear gallery match can identify the group. Correct for
            # the greater chance of a false match when examining more photos.
            relative = np.log(np.maximum(group, 1e-6)) - np.log(np.maximum(group[:, unknown:unknown + 1], .03))
            support = relative.max(axis=0) - penalty * np.log(len(ids))
            support[unknown] = 0.
            shared = softmax(support)
        elif strategy == 'mean':
            shared = group.mean(axis=0)
        elif strategy == 'anchor':
            # A strongly identified sighting can carry a poor-angle photo.
            reliability = .04 + confidence**3
            shared = .55 * np.average(group, weights=reliability, axis=0) + .45 * group.max(axis=0)
        else:
            shared = .65 * group.mean(axis=0) + .35 * group.max(axis=0)
            probable_known = peaks[(peaks != unknown) & (confidence >= .88)]
            if len(probable_known):
                shared[probable_known[0]] += .18
        shared = shared / shared.sum()
        output[ids] = (1 - amount) * group + amount * shared
    return output


def apply_configuration(mass, names, neighbors, confidence, config):
    cutoff, amount, strategy, *parameters = config
    return pool_group(mass, names, graph_groups(neighbors, confidence, cutoff), amount, strategy, *parameters)


def validation_data(train, frame, features, species, seed, weight):
    data = audit_case(species, seed, train, frame, features)
    old = read(ROOT / 'listwise_cache' / f'{species}_{seed}_paired.npz')
    assert np.array_equal(data['query'], old['query']) and np.array_equal(data['names'], old['names'])
    if seed == CALIBRATION:
        links = read(ROOT / 'query_rank_cache' / f'{species}_{seed}.npz')
        nn, cc = links['neighbors'], links['link_probability']
    else:
        nn, cc = data['neighbors'], data['links']
    mass, names = posterior(data, old['hgb'], old['mlp'], weight, nn, cc, sift_support(species, seed, frame, data))
    return data, mass, names, nn, cc


def score(data, mass, names):
    ap, _ = evaluate(data, mass, names)
    unseen = data['y'][data['names'] == 'new_individual'].astype(bool)
    return {'map5': float(ap.mean()), 'known': float(ap[~unseen].mean()), 'unseen': float(ap[unseen].mean()), 'queries': len(ap)}


def assess(train, frame, features, species, weight):
    a, base, names, nn, cc = validation_data(train, frame, features, species, CALIBRATION, weight)
    old = score(a, base, names)
    results = []
    for cutoff in (.94, .97, .985, .995):
        groups = graph_groups(nn, cc, cutoff)
        for amount, strategy in product((.35, .70, 1.), ('mean', 'anchor', 'known-anchor')):
            p = pool_group(base, names, groups, amount, strategy)
            results.append({'config': [cutoff, amount, strategy], **score(a, p, names)})
        for amount, penalty in product((.35, .65, .90), (.25, .60, 1.)):
            p = pool_group(base, names, groups, amount, 'odds', penalty)
            results.append({'config': [cutoff, amount, 'odds', penalty], **score(a, p, names)})
    winner = max(results, key=lambda entry: entry['map5'])
    b, confirm, labels, nn2, cc2 = validation_data(train, frame, features, species, CONFIRMATION, weight)
    proposal = apply_configuration(confirm, labels, nn2, cc2, winner['config'])
    other = score(b, confirm, labels)
    repeat = score(b, proposal, labels)
    selected = winner['map5'] >= old['map5'] + .0005 and repeat['map5'] >= other['map5'] + .001
    print(species, 'calibration', old, 'trial', winner, 'second baseline', other, 'second trial', repeat, 'selected', selected, flush=True)
    return {'first_base': old, 'first_trial': winner, 'second_base': other, 'second_trial': repeat, 'selected': selected}


def test_scores(species, frame, weight):
    target = read(ROOT / 'engineered_cache' / f'{species}_test_gallery.npz')
    cache = ROOT / 'listwise_cache' / f'{species}_test_posteriors.npz'
    link = read(ROOT / 'query_rank_cache' / f'{species}_test.npz')
    if cache.exists():
        saved = read(cache)
        assert np.array_equal(saved['query'], target['query']) and float(saved['blend']) == weight
        mass, names = saved['mass'], saved['names']
    else:
        _, training, _, sample_weight = training_cases(species)
        p = learn(training, target['X'], sample_weight, np.ones(len(training['y']), dtype=bool))
        q = CandidateMLP().fit(training, sample_weight=sample_weight).predict(target)
        mass, names = posterior(target, p, q, weight, link['neighbors'], link['link_probability'],
                                sift_support(species, 'test', frame, target))
        np.savez_compressed(cache, mass=mass, names=names, query=target['query'], blend=weight)
    return target, mass, names, link['neighbors'], link['link_probability']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    train, test, frame, features = load()
    original = pd.read_csv(ROOT / SUBMISSION)
    output = original.copy()
    config = json.loads((ROOT / 'listwise_results.json').read_text())['species']
    report = {}
    for species in ('hyena', 'leopard'):
        weight = config[species]['weight'] if config[species]['selected'] else 0.
        info = assess(train, frame, features, species, weight)
        report[species] = info
        if not info['selected'] or args.validate_only:
            continue
        target, mass, names, nn, confidence = test_scores(species, frame, weight)
        verified = read(ROOT / 'listwise_cache' / f'{species}_test_ranks.npz')
        queries = target['query'][blocks(target)[:-1]]
        _, before = evaluate(target, mass, names)
        assert np.array_equal(verified['queries'], queries) and np.array_equal(verified['ordered'], before)
        _, after = evaluate(target, apply_configuration(mass, names, nn, confidence, info['first_trial']['config']), names)
        pred = pd.Series([' '.join(row) for row in after], index=frame.iloc[queries].id)
        mask = test.species == species
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(pred)
        info['test_rank_one_changes'] = int((after[:, 0] != before[:, 0]).sum())
    selected = 'submission_linked_evidence.csv' if not output.equals(original) else SUBMISSION
    verify_submission(output, test, train)
    if selected != SUBMISSION:
        output.to_csv(ROOT / selected, index=False)
    result = {'recommendation': selected, 'rows': len(output), 'species': report}
    for fold in ('first', 'second'):
        sizes = [x[f'{fold}_base']['queries'] for x in report.values()]
        before = [x[f'{fold}_base']['map5'] for x in report.values()]
        after = [x[f'{fold}_trial' if x['selected'] else f'{fold}_base']['map5'] for x in report.values()]
        result[fold] = {'baseline': float(np.average(before, weights=sizes)),
                        'validation_candidate': float(np.average(after, weights=sizes)), 'queries': sum(sizes)}
    dest = 'sighting_consensus_validation.json' if args.validate_only else 'sighting_consensus_results.json'
    (ROOT / dest).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
