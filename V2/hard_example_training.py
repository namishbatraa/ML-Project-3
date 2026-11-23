"""Train on withheld views and visually confusable unseen identities."""
import argparse
import json

import numpy as np
import pandas as pd

from appearance_stress import features_for_gallery
from compare_original_audit import training_cases
from identity_likelihood import viewpoint_groups
from known_identity_head import (SUBMISSION, baseline_case, current_reference, novelty_fitting,
                                 ranks_with_fixed_novelty, score)
from listwise_mlp import CandidateMLP
from novelty_gate import new_estimator, predict_oof
from pose_rank_pipeline import combine, density, read, verify_submission
from run_listwise import CALIBRATION, CONFIRMATION, matched_folds, sift_support
from select_pose_sift import apply_evidence
from sighting_consensus import apply_configuration
from uncertain_novelty import adjust
from verify_query_rank import blocks
from wildlife import ROOT, load


SCENARIOS = ((30037, 'view'), (36529, 'impostors'))
FOLDER = ROOT / 'hard_examples_cache'
TRIALS = [(0., 'joint')] + [(weight, method) for weight in (.25, .50, .75) for method in ('joint', 'known')]
UNKNOWN = 'new_individual'


def hard_split(train, frame, species, seed, scenario):
    rng = np.random.default_rng(seed)
    labels = frame.identity.to_numpy()
    views = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    part = train[train.species == species]
    raw = np.load(ROOT / 'cosine.npy', mmap_mode='r')
    split_ids = part.identity.unique()
    weights = None
    if scenario == 'impostors':
        # This is a simulated training gallery. Select unseen examples for
        # which the feature space contains likely impostors of other labels.
        white = np.load(ROOT / f'sim_{species}_0.5.npy', mmap_mode='r')
        n = len(part)
        reference = white[:n, :n].copy()
        label = part.identity.to_numpy()
        reference[label[:, None] == label] = -1
        rivals = reference.max(axis=1)
        strengths = np.array([np.quantile(rivals[label == name], .65) for name in split_ids])
        weights = np.maximum(strengths, .05)**2
        weights /= weights.sum()
    unknown_fraction = .19 if scenario == 'view' else .27
    unknown = set(rng.choice(split_ids, round(unknown_fraction * len(split_ids)), replace=False, p=weights))
    gallery, queries = [], []
    for label, group in part.groupby('identity'):
        rows = group.index.to_numpy()
        anchor = rng.choice(rows)
        similar = rows[np.argsort(-raw[anchor, rows])]
        if label in unknown:
            count = min(12, max(1, round(.40 * len(rows))))
            queries.extend(similar[:count])
            continue
        if len(rows) < 2:
            gallery.extend(rows)
            continue
        available, counts = np.unique(views[rows], return_counts=True)
        choices = available[(counts <= .58 * len(rows)) & (available != 'missing')]
        if scenario == 'view' and len(choices) and rng.random() < .62:
            side = rng.choice(choices)
            removed = rows[views[rows] == side]
            queries.extend(rng.choice(removed, min(7, len(removed)), replace=False))
            gallery.extend(rows[views[rows] != side])
        else:
            count = min(10, len(rows) - 1, max(1, round(.25 * len(rows))))
            queries.extend(similar[:count])
            gallery.extend(similar[count:])
    gallery, queries = np.asarray(gallery), np.asarray(queries)
    assert not np.intersect1d(gallery, queries).size
    known = np.isin(labels[queries], labels[gallery])
    same = ((labels[queries, None] == labels[gallery]) & (views[queries, None] == views[gallery])).any(axis=1)
    print(species, scenario, f'{len(queries)} queries, {(~known).sum()} unseen, {(known & ~same).sum()} no matching view', flush=True)
    return gallery, queries


def prepare_case(train, frame, features, species, seed, scenario):
    path = FOLDER / f'{species}_{scenario}_{seed}.npz'
    if path.exists():
        return read(path)
    gallery, queries = hard_split(train, frame, species, seed, scenario)
    _, _, data, neighbors, links = features_for_gallery(frame, features, species, gallery, queries)
    data = {**data, 'neighbors': neighbors, 'links': links}
    np.savez_compressed(path, **data)
    print(species, scenario, 'training features ready', flush=True)
    return data


def candidate_probabilities(training, weight, query, fold_case, species, seed):
    path = FOLDER / f'{species}_{seed}_probability.npz'
    if path.exists():
        existing = read(path)
        assert np.array_equal(existing['query'], query['query']) and np.array_equal(existing['names'], query['names'])
        return existing['p']
    p = np.zeros(len(query['y']), dtype=np.float32)
    if seed == 'test':
        p = CandidateMLP().fit(training, weight).predict(query)
    else:
        for fold, excluded in enumerate(matched_folds(species, seed, fold_case), 1):
            keep = ~np.isin(training['groups'], excluded)
            check = np.isin(query['groups'], excluded)
            fitting = {k: a[keep] for k, a in training.items()}
            scoring = {k: query[k][check] for k in fitting}
            p[check] = CandidateMLP(seed=110 + fold).fit(fitting, weight[keep]).predict(scoring)
            print(species, seed, 'hard-example fold', fold, 'ready', flush=True)
    np.savez_compressed(path, p=p, query=query['query'], names=query['names'])
    return p


def trial_mass(data, probability, neighbors, confidence, frame, species, seed, novelty):
    mass, names = density(data, probability, neighbors, confidence)
    local = sift_support(species, seed, frame, data)
    if local is not None:
        mass, names = apply_evidence({'probabilities': mass, 'names': names}, *local)
    linked = json.loads((ROOT / 'sighting_consensus_results.json').read_text())['species'][species]
    if linked['selected']:
        mass = apply_configuration(mass, names, neighbors, confidence, linked['first_trial']['config'])
    if novelty:
        per_split, training = novelty
        case = per_split[seed]
        if seed == 'test':
            p = new_estimator().fit(training['X'], training['y']).predict_proba(case['X'])[:, 1]
        else:
            p = predict_oof(species, seed, data, training, case)
        mass = adjust(mass, names, p, case['X'])
    return mass, names


def mix_order(old, old_names, new, new_names, trial):
    w, method = trial
    if method == 'known':
        known = new_names != UNKNOWN
        proposal = new[:, known]
        proposal = proposal / np.maximum(proposal.sum(axis=1, keepdims=True), 1e-12)
        return ranks_with_fixed_novelty(old, old_names, proposal, new_names[known], w)
    if w == 0.:
        return old_names[np.argsort(-old, axis=1)[:, :5]]
    labels = np.union1d(old_names, new_names)
    combined = np.zeros((len(old), len(labels)), dtype=np.float32)
    combined[:, np.searchsorted(labels, old_names)] = (1 - w) * old
    combined[:, np.searchsorted(labels, new_names)] += w * new
    return labels[np.argsort(-combined, axis=1)[:, :5]]


def run_species(train, test, frame, features, species, output, prepare_only):
    added = [prepare_case(train, frame, features, species, seed, design) for seed, design in SCENARIOS]
    if prepare_only:
        return {}
    _, prior_training, _, weights = training_cases(species)
    training = combine([prior_training, *added])
    weight = np.r_[weights, np.full(len(added[0]['y']), .80), np.full(len(added[1]['y']), .65)]
    novelty = novelty_fitting(train, frame, features) if species == 'hyena' else None
    checks, chosen = {}, TRIALS[0]
    for seed in (CALIBRATION, CONFIRMATION):
        data = baseline_case(train, frame, features, species, seed)
        base, names, nn, cc = current_reference(train, frame, features, species, seed, novelty)
        p = candidate_probabilities(training, weight, data, data, species, seed)
        proposed, proposed_names = trial_mass(data, p, nn, cc, frame, species, seed, novelty)
        trial_list = TRIALS if seed == CALIBRATION else list(dict.fromkeys([TRIALS[0], chosen]))
        scored = {trial: score(data, mix_order(base, names, proposed, proposed_names, trial)) for trial in trial_list}
        if seed == CALIBRATION:
            chosen = max(trial_list, key=lambda key: scored[key]['all'])
        checks[str(seed)] = {'baseline': scored[TRIALS[0]], 'trial': scored[chosen]}
        print(species, seed, 'MAP@5', {str(k): v['all'] for k, v in scored.items()}, flush=True)
    accepted = chosen[0] > 0 and all(v['trial']['all'] >= v['baseline']['all'] + .001 for v in checks.values())
    report = {'selected': accepted, 'mix': chosen, 'scores': checks}
    if not accepted:
        return report
    data = baseline_case(train, frame, features, species, 'test')
    base, names, nn, cc = current_reference(train, frame, features, species, 'test', novelty)
    p = candidate_probabilities(training, weight, data, data, species, 'test')
    proposed, labels = trial_mass(data, p, nn, cc, frame, species, 'test', novelty)
    before = mix_order(base, names, proposed, labels, TRIALS[0])
    ids = frame.iloc[data['query'][blocks(data)[:-1]]].id
    assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(row) for row in before])
    after = mix_order(base, names, proposed, labels, chosen)
    replacement = pd.Series([' '.join(row) for row in after], index=ids)
    mask = test.species == species
    output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(replacement)
    report['changed_test_first'] = int((before[:, 0] != after[:, 0]).sum())
    return report


def finalize(train, test, reference, prediction, reports, suffix):
    verify_submission(prediction, test, train)
    changed = not reference.equals(prediction)
    name = f'submission_hard_examples{suffix}.csv' if changed else SUBMISSION
    if changed:
        prediction.to_csv(ROOT / name, index=False)
    out = {'recommendation': name, 'rows': len(prediction), 'species': reports}
    for seed in (CALIBRATION, CONFIRMATION):
        cases = [report['scores'][str(seed)] for report in reports.values()]
        weights = [c['baseline']['queries'] for c in cases]
        before = [x['baseline']['all'] for x in cases]
        after = [c['trial']['all'] if item['selected'] else c['baseline']['all'] for c, item in zip(cases, reports.values())]
        out[str(seed)] = {'queries': sum(weights), 'baseline': float(np.average(before, weights=weights)),
                          'selected': float(np.average(after, weights=weights))}
    (ROOT / f'hard_examples_results{suffix}.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--species', choices=('hyena', 'leopard'))
    mode.add_argument('--finalize', action='store_true')
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    FOLDER.mkdir(exist_ok=True)
    train, test, frame, features = load()
    reference = pd.read_csv(ROOT / SUBMISSION)
    output = reference.copy()
    reports = {}
    for species in (args.species,) if args.species else ('hyena', 'leopard'):
        if args.finalize:
            saved = json.loads((ROOT / f'hard_examples_results_{species}.json').read_text())
            reports[species] = saved['species'][species]
            if species == 'hyena' and reports[species]['selected']:
                audit = json.loads((ROOT / 'hard_example_fresh_audit.json').read_text())
                assert audit['mix'] == reports[species]['mix']
                reports[species]['fresh_viewpoint_audit'] = audit
                reports[species]['selected'] = audit['passed']
            if reports[species]['selected']:
                latest = pd.read_csv(ROOT / saved['recommendation'])
                assert latest.id.equals(output.id)
                mask = test.species == species
                output.loc[mask, 'predictions'] = latest.loc[mask, 'predictions']
        else:
            reports[species] = run_species(train, test, frame, features, species, output, args.prepare)
    if not args.prepare:
        finalize(train, test, reference, output, reports, f'_{args.species}' if args.species else '')


if __name__ == '__main__':
    main()
