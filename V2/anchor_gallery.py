"""Test high-confidence pseudo-labeled references on the supplied descriptors."""
import argparse
import json
from itertools import product

import numpy as np
import pandas as pd

from cohort_ensemble import BASE, baseline_mass
from gallery_metric_modes import split_for
from hard_example_training import mix_order
from known_identity_head import UNKNOWN, novelty_fitting, score
from novelty_gate import pair_predictions
from pose_rank_pipeline import read, verify_submission
from run_listwise import CALIBRATION, CONFIRMATION
from sighting_consensus import graph_groups
from verify_query_rank import PairEvidence, blocks
from wildlife import ROOT, load


ANCHOR_CONFIDENCE = .93
TARGET_MAX = .82
CACHE = ROOT / 'anchor_gallery_cache'


def get_pairs(extractor, gallery, query, base, names, groups):
    """Locate independently matched anchors and score them via gallery labels."""
    top = base.argmax(axis=1)
    confidence = base.max(axis=1)
    anchor = np.flatnonzero((names[top] != UNKNOWN) & (confidence >= ANCHOR_CONFIDENCE))
    target = np.flatnonzero(confidence <= TARGET_MAX)
    score_matrix = np.zeros((len(query), len(names)), dtype=np.float32)
    if not len(anchor) or not len(target):
        return score_matrix, len(anchor)
    scoring = extractor.fit_pair_classifier(gallery)
    qids, aids = query[target], query[anchor]
    white = extractor.white[np.ix_(extractor.local[qids], extractor.local[aids])]
    raw = extractor.raw[np.ix_(qids, aids)]
    same_group = groups[target, None] == groups[anchor]
    chosen = np.zeros(white.shape, dtype=bool)
    for scores, count in ((white, 18), (raw, 10)):
        count = min(count, len(anchor))
        scores = np.where(same_group, -3., scores)
        nearest = np.argpartition(-scores, count - 1, axis=1)[:, :count]
        np.put_along_axis(chosen, nearest, True, axis=1)
    locally_matched = extractor.evidence_index[qids][:, aids].tocsr()
    chosen[locally_matched.nonzero()] = True
    chosen &= ~same_group
    rows, cols = np.where(chosen)
    if not len(rows):
        return score_matrix, len(anchor)
    first, second = target[rows], anchor[cols]
    pair, _ = pair_predictions(extractor, scoring, query[first], query[second])
    new_support = pair * confidence[second]
    np.maximum.at(score_matrix, (first, top[second]), new_support)
    return score_matrix, len(anchor)


def prepare(train, frame, features, species, seed, novelty, previous, extractor):
    data, mass, names, nn, cc = baseline_mass(train, frame, features, species, seed, novelty, previous)
    g, q = split_for(train, frame, species, seed)
    assert np.array_equal(q, data['query'][blocks(data)[:-1]])
    group = graph_groups(nn, cc, .985)
    path = CACHE / f'{species}_{seed}.npz'
    if path.exists():
        saved = read(path)
        assert np.array_equal(saved['query'], q) and np.array_equal(saved['names'], names)
        support, anchors = saved['support'], int(saved['anchors'])
    else:
        support, anchors = get_pairs(extractor, g, q, mass, names, group)
        np.savez_compressed(path, support=support, anchors=anchors, query=q, names=names)
    return data, mass, names, support, anchors, q


def rank_variant(prepared, setting):
    _, base, names, support, _, _ = prepared
    cutoff, weight, method = setting
    baseline = mix_order(base, names, base, names, (0., 'joint'))
    if weight == 0.:
        return baseline
    best = support.max(axis=1)
    second = np.partition(support, -2, axis=1)[:, -2]
    usable = (best >= cutoff) & (best - second >= .08)
    rows = np.flatnonzero(usable)
    if not len(rows):
        return baseline
    votes = np.zeros(support.shape, dtype=np.float32)
    votes[rows, support[rows].argmax(axis=1)] = 1.
    proposal = mix_order(base[rows], names, votes[rows], names, (weight, method))
    baseline[rows] = proposal
    return baseline


def recovery_stats(prepared, ranked_old, ranked_new):
    data, mass, names, support, anchor_count, _ = prepared
    truth = data['groups'][blocks(data)[:-1]]
    unseen = data['y'][data['names'] == UNKNOWN].astype(bool)
    correct = np.where(unseen, UNKNOWN, truth)
    before = ranked_old[:, 0] == correct
    after = ranked_new[:, 0] == correct
    known_labels = names[support.argmax(axis=1)]
    strongest = support.max(axis=1)
    anchored = strongest >= .85
    return {'anchors': anchor_count, 'strong_links': int(anchored.sum()),
            'strong_link_matches': int((anchored & (known_labels == correct)).sum()),
            'top1_recoveries': int((after & ~before).sum()), 'top1_regressions': int((before & ~after).sum())}


def run_species(train, test, frame, features, species, prior, output):
    novelty = novelty_fitting(train, frame, features) if species == 'hyena' else None
    extractor = PairEvidence(frame, species)
    none = (1., 0., 'joint')
    variants = [none, *product((.82, .88, .93), (.25, .45, .65), ('joint', 'known'))]
    results = {}
    chosen = none
    for seed in (CALIBRATION, CONFIRMATION):
        current = prepare(train, frame, features, species, seed, novelty, prior, extractor)
        trials = variants if seed == CALIBRATION else list(dict.fromkeys([none, chosen]))
        assessed = {v: score(current[0], rank_variant(current, v)) for v in trials}
        if seed == CALIBRATION:
            chosen = max(trials, key=lambda v: assessed[v]['all'])
        delta = recovery_stats(current, rank_variant(current, none), rank_variant(current, chosen))
        results[str(seed)] = {'baseline': assessed[none], 'trial': assessed[chosen], 'links': delta}
        print(species, seed, chosen, results[str(seed)], flush=True)
    accepted = chosen != none and all(v['trial']['all'] >= v['baseline']['all'] + .001 for v in results.values())
    report = {'selected': accepted, 'settings': chosen, 'validation': results}
    if not accepted:
        return report
    current = prepare(train, frame, features, species, 'test', novelty, prior, extractor)
    ids = frame.iloc[current[-1]].id
    before = rank_variant(current, none)
    expected = output.set_index('id').loc[ids, 'predictions'].to_numpy()
    assert np.array_equal(expected, [' '.join(row) for row in before])
    after = rank_variant(current, chosen)
    replacement = pd.Series([' '.join(row) for row in after], index=ids)
    mask = test.species == species
    output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(replacement)
    report['test_first_predictions_changed'] = int((before[:, 0] != after[:, 0]).sum())
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=('hyena', 'leopard'))
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    train, test, frame, features = load()
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    base = pd.read_csv(ROOT / BASE)
    output = base.copy()
    reports = {}
    for species in (args.species,) if args.species else ('hyena', 'leopard'):
        reports[species] = run_species(train, test, frame, features, species, prior[species], output)
    verify_submission(output, test, train)
    suffix = f'_{args.species}' if args.species else ''
    name = f'submission_anchor_gallery{suffix}.csv' if not output.equals(base) else BASE
    if name != BASE:
        output.to_csv(ROOT / name, index=False)
    result = {'recommendation': name, 'rows': len(output), 'species': reports}
    for seed in (CALIBRATION, CONFIRMATION):
        records = [(m['validation'][str(seed)], m['selected']) for m in reports.values()]
        sizes = [record['baseline']['queries'] for record, _ in records]
        result[str(seed)] = {'queries': sum(sizes), 'baseline': float(np.average([record['baseline']['all'] for record, _ in records], weights=sizes)),
                             'selected': float(np.average([record['trial' if yes else 'baseline']['all'] for record, yes in records], weights=sizes))}
    (ROOT / f'anchor_gallery_results{suffix}.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
