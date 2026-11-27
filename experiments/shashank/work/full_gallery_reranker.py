"""Fuse calibrated whole-gallery retrieval with the open-set incumbent."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import softmax

from catalog_counterfactual import CACHE as ANCHORS, SECONDARY
from catalog_novelty_ranker import SOURCE, old_pack
from episodic_ranker import anchor, placement, validate
from gallery_adaptation import domain_columns, sample_importance
from gallery_match_probability import CACHE, retrieve
from gallery_metric_modes import TEST_LIKE_SEED
from identity_likelihood import viewpoint_groups
from known_identity_head import UNKNOWN, novelty_fitting
from multi_retrieval import CACHE as RETRIEVAL
from pose_rank_pipeline import read, verify_submission
from query_link_arbitration import Case, make_predictions, metrics, paired_interval, revise
from retrieval_refinement import SPLITS, insert_novel, prepare
from sift_arbitration import move
from sift_query_links import catalog_split
from verify_query_rank import PairEvidence
from wildlife import ROOT, load


CHANNELS = {'raw': 0, 'white': 1, 'impostor_normalized': 2, 'linear': 3, 'trees': 4,
            'combined': 5, 'evidence_count': 6, 'same_view': 7, 'other_view': 8}


def scale(values):
    return (values - np.mean(values, axis=1, keepdims=True)) / np.maximum(values.std(axis=1, keepdims=True), .13)


def view_counts(train, frame, species, seed, pack, labels):
    gallery, query = catalog_split(train, frame, species, seed)
    assert np.array_equal(query, pack[1]['query'])
    y = frame.iloc[gallery].identity.to_numpy()
    views = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    gv, qv = views[gallery], views[query]
    counts = np.zeros((len(query), len(labels)), dtype=np.int32)
    for j, name in enumerate(labels):
        counts[:, j] = (qv[:, None] == gv[y == name]).sum(axis=1)
    return counts


def consensus(p, data):
    neighbors, links = data['neighbors'], data['links']
    best = np.maximum((links - .955) / .045, 0.)
    weight = best.sum(axis=1, keepdims=True)
    support = (p[neighbors] * best[:, :, None]).sum(axis=1) / np.maximum(weight, 1e-8)
    contribution = .30 * best.max(axis=1, keepdims=True)
    return (1 - contribution) * p + contribution * support


def action_case(pack, old, data, gallery, counts, weights):
    names = pack[7]
    assert np.array_equal(gallery['names'], names)
    row_index = np.arange(len(old))
    known = anchor(pack, old)
    known_head = old[row_index, (old != UNKNOWN).argmax(axis=1)]
    old_column = np.searchsorted(names, known_head)
    values = gallery['X']
    groups = pack[1]['groups']
    target = np.where(pack[1]['novel'], UNKNOWN, groups)
    credits = 1. / np.arange(1, 6)
    starting = ((old == target[:, None]) * credits).sum(axis=1)
    noise = scale(values[:, :, 2])
    linear = scale(values[:, :, 3])
    tree = scale(values[:, :, 4])
    genuine = scale(values[:, :, 6])
    raw = softmax(.54 * noise + .46 * genuine, axis=1)
    vote = consensus(softmax(.39 * linear + .61 * tree, axis=1), data)
    joint = .36 * raw + .64 * vote
    rarity = softmax(1.52 * noise, axis=1)
    channels = (raw, vote, joint, softmax(.52 * noise + .48 * scale(values[:, :, 8]), axis=1),
                rarity, consensus(rarity, data))
    leads = np.column_stack([matrix.argmax(axis=1) for matrix in channels])
    known_rank = np.argsort(-known, axis=1, kind='stable')[:, :5]
    initial_novel = placement(old)
    features, replacements, owners, changes = [], [], [], []
    for i in range(len(old)):
        if known[i].max() > .985:
            continue
        suggested = np.unique(np.r_[leads[i], np.argsort(-joint[i], kind='stable')[:3],
                                    np.argsort(-rarity[i], kind='stable')[:4]])
        old_j = old_column[i]
        for j in suggested:
            name = names[j]
            incumbent = old[i, old[i] != UNKNOWN]
            owned = np.flatnonzero(incumbent == name)
            if len(owned) and owned[0] == 0:
                continue
            slot = int(owned[0]) if len(owned) else 5
            pair = np.r_[values[i, j], values[i, old_j], values[i, j] - values[i, old_j]]
            impacts = [matrix[i, j] for matrix in channels] + [matrix[i, old_j] for matrix in channels]
            evidence = np.r_[pair, impacts, known[i, j], known[i, old_j], pack[5][i], initial_novel[i],
                             counts[i, j], counts[i, old_j], (leads[i] == j).sum(),
                             (data['links'][i] > .94).sum(), known[i, known_rank[i, 1]], slot]
            positions = (0,) if slot <= 1 else (0, 1)
            for place in positions:
                alt = move(old[i], name, place)
                if np.array_equal(alt, old[i]):
                    continue
                features.append(np.r_[evidence, place, 0.])
                replacements.append(alt)
                owners.append(i)
                changes.append(np.dot(alt == target[i], credits) - starting[i])
    row = np.asarray(owners, dtype=np.int32)
    case = Case(pack, old, target, np.asarray(replacements, dtype=old.dtype), np.asarray(features, dtype=np.float32),
                row, row.copy(), np.asarray(changes), weights, {})
    return case, (channels, known, counts, old_column)


def blend(case, signals, policy):
    number, weight, gate = policy
    channels, known, counts, incumbent = signals
    score = (1. - weight) * known + weight * channels[number]
    names = case.pack[7]
    alt = score.argmax(axis=1)
    base = np.arange(len(known))
    use = (known.max(axis=1) < .94)
    if gate == 'missing':
        use &= (counts[base, alt] == 0) | (counts[base, incumbent] == 0)
    out = insert_novel(names[np.argsort(-score, axis=1, kind='stable')[:, :5]].astype(case.before.dtype),
                       placement(case.before))
    return np.where(use[:, None], out, case.before)


def diagnose(case, gallery, counts):
    names = gallery['names']
    actual = case.target
    known = actual != UNKNOWN
    compare = names[None, :] == actual[:, None]
    supplied = (compare & (counts > 0)).any(axis=1)
    missing = known & ~supplied
    result = {'known_queries': int(known.sum()), 'missing_view_queries': int(missing.sum())}
    for label, channel in CHANNELS.items():
        scores = gallery['X'][:, :, channel]
        ordered = names[np.argsort(-scores, axis=1, kind='stable')[:, :20]]
        correct = ordered == actual[:, None]
        ap = ((correct[:, :5]) / np.arange(1, 6)).sum(axis=1)
        result[label] = {'known_map': float(ap[known].mean()), 'missing_view_map': float(ap[missing].mean()),
                         'known_found_at_20': int(correct[known].any(axis=1).sum())}
    return result


def run(train, test, frame, x, species, output):
    domain = domain_columns(read(RETRIEVAL / f'{species}_test.npz'))
    extractor = PairEvidence(frame, species)
    dev = SPLITS[species]
    validation = (*dev, TEST_LIKE_SEED) + ((SECONDARY[species],) if species == 'leopard' else ())
    cases, base, diagnostic = {}, {}, {}

    def build(seed, pack, before):
        gallery = retrieve(train, frame, species, seed, extractor)
        assert np.array_equal(gallery['query'], pack[1]['query'])
        data = read(RETRIEVAL / f'{species}_{seed}.npz')
        weights = sample_importance(domain_columns(data), domain)
        count = view_counts(train, frame, species, seed, pack, gallery['names'])
        case, helper = action_case(pack, before, data, gallery, count, weights)
        if seed != 'test':
            diagnostic[seed] = diagnose(case, gallery, count)
        return case, helper

    for seed in validation:
        old = read(ANCHORS / f'{species}_{seed}_anchor.npz')
        pack = old_pack(old)
        pack[0]['X'] = pack[0]['query'][:, None]
        cases[seed], base[seed] = build(seed, pack, old['before'])
    candidate = {s: make_predictions([cases[i] for i in dev if i != s], case, s, species) for s, case in cases.items()}
    grids = {'action': [(model, floor) for model in ('ridge', 'trees', 'ensemble') for floor in (.017, .045, .085)],
             'blend': [(method, weight, guard) for method in range(6) for weight in (.13, .25, .4)
                       for guard in ('all', 'missing')]}

    def proposal(family, case, signals, probabilities, setting):
        if family == 'action':
            return revise(case, probabilities, setting, 'preserve_novelty')
        return blend(case, signals, setting)

    def score(s, family, setting):
        case = cases[s]
        return metrics(case, proposal(family, case, base[s], candidate[s], setting))

    def merit(family, setting):
        entries = [score(s, family, setting) for s in dev]
        gain = [v['candidate']['all'] - v['baseline']['all'] for v in entries]
        return .63 * np.mean([v['test_like_gain'] for v in entries]) + .37 * np.mean(gain) + .65 * min(gain)

    chosen = {f: max(policies, key=lambda p: merit(f, p)) for f, policies in grids.items()}
    measured = {f: {s: score(s, f, choice) for s in validation} for f, choice in chosen.items()}
    viable = [f for f, obs in measured.items() if all(
        v['candidate']['all'] >= v['baseline']['all'] - .5 / v['baseline']['queries'] for v in obs.values())
        and obs[TEST_LIKE_SEED]['candidate']['all'] > obs[TEST_LIKE_SEED]['baseline']['all']
        and obs[TEST_LIKE_SEED]['test_like_gain'] > 0.]
    selected = max(viable, key=lambda f: merit(f, chosen[f])) if viable else None
    report = {'selected': selected, 'settings': chosen, 'validation': measured, 'retrieval': diagnostic}
    if selected is None:
        return report
    sample = cases[TEST_LIKE_SEED]
    revised = proposal(selected, sample, base[TEST_LIKE_SEED], candidate[TEST_LIKE_SEED], chosen[selected])
    report['holdout_95_percent_interval'] = paired_interval(sample, revised)
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species'][species]
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species'][species]['setting']
    novelty = novelty_fitting(train, frame, x) if species == 'hyena' else None
    pack = prepare(train, frame, x, species, 'test', prior, current, novelty)
    ids = frame.iloc[pack[1]['query']].id
    before = np.asarray(output.set_index('id').loc[ids, 'predictions'].str.split().tolist())
    site, data = build('test', pack, before)
    probabilities = make_predictions([cases[i] for i in dev], site, 'test', species)
    after = proposal(selected, site, data, probabilities, chosen[selected])
    take = test.species == species
    output.loc[take, 'predictions'] = output.loc[take, 'id'].map(pd.Series([' '.join(row) for row in after], index=ids))
    report['test_first_changes'] = int((before[:, 0] != after[:, 0]).sum())
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPLITS)
    args = parser.parse_args()
    np.random.seed(73021)
    train, test, frame, x = load()
    baseline = pd.read_csv(ROOT / SOURCE)
    output = baseline.copy()
    use = [args.species] if args.species else SPLITS
    report = {}
    for species in use:
        report[species] = run(train, test, frame, x, species, output)
        print(species, report[species]['selected'], report[species]['settings'], flush=True)
    verify_submission(output, test, train)
    assert set(output.id).isdisjoint(train.id)
    summary = {'reference': SOURCE, 'species': report}
    suffix = f'_{args.species}' if args.species else ''
    if not output.equals(baseline):
        summary['candidate'] = f'submission_full_gallery{suffix}.csv'
        output.to_csv(ROOT / summary['candidate'], index=False)
    (ROOT / f'full_gallery_results{suffix}.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
