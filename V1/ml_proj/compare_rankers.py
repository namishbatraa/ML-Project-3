"""Evaluate GB and MLP separately; select a species-level blend on development only.

The identity rankers share the same gallery evidence and unseen-animal detector.
The old 50/50 result is a control, not the mandatory final configuration.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from generalized_features import SiftEvidence, split_pool
from generalized_reid import (CaseBuilder, RankSystem, check_submission, evaluate_case,
                              paired_interval, run_fingerprint, write_json)
from wildlife import ROOT, load

DEVELOPMENT = ((120067, 'random'), (120071, 'burst'))
# 120073 was already inspected. Do not use it as a fresh confirmation again.
CONFIRMATION = (120079, 'view')
# The 120079 results motivated the feature change and are no longer fresh.
VIEWPOINT_CONFIRMATION = (120083, 'view')
WEIGHTS = (0., .25, .5, .75, 1.)
SIMPLICITY_TOLERANCE = .001


def weight_name(weight):
    return f'mlp_{int(round(100 * weight)):03d}'


def mix_rankers(gb, mlp, weight):
    if not 0 <= weight <= 1:
        raise ValueError('MLP weight must be between zero and one')
    if gb.shape != mlp.shape or not np.allclose(gb[:, -1], mlp[:, -1], atol=1e-7):
        raise ValueError('Rankers must have aligned labels and identical novelty probabilities')
    result = (1 - weight) * gb + weight * mlp
    # It is a shared component, not an independently blended prediction.
    result[:, -1] = gb[:, -1]
    if not np.isfinite(result).all() or (result < 0).any() or not np.allclose(result.sum(axis=1), 1, atol=1e-5):
        raise ValueError('Invalid mixture probabilities')
    return result


def select_on_development(development):
    """Equal weight per challenge; a near-tied single ranker beats an ensemble."""
    means = {w: float(np.mean([record['metrics'][weight_name(w)]['map5'] for record in development])) for w in WEIGHTS}
    best = max(WEIGHTS, key=lambda w: means[w])
    single = max((0., 1.), key=lambda w: means[w])
    selected = single if means[best] - means[single] <= SIMPLICITY_TOLERANCE else best
    metric_mean = float(np.mean([r['metrics']['metric_reference']['map5'] for r in development]))
    return {'mlp_weight': selected, 'gb_weight': 1 - selected,
            'selected_method': 'GB only' if selected == 0 else ('MLP only' if selected == 1 else 'blend'),
            'development_mean_map5': {weight_name(w): value for w, value in means.items()},
            'metric_reference_mean_map5': metric_mean,
            'development_supported': means[selected] >= metric_mean - .001,
            'blend_gain_over_best_single': means[best] - means[single],
            'simplicity_tolerance': SIMPLICITY_TOLERANCE,
            'selection_uses_confirmation': False}


def evaluate_system(system, case, weights):
    probability, names, unseen = system.predict(case)
    gb, mlp = probability['hgb_reference'], probability['mlp_reference']
    metrics, ap = {}, {}
    for w in weights:
        key = weight_name(w)
        metrics[key], ap[key], _ = evaluate_case(case, mix_rankers(gb, mlp, w), names, unseen)
    metrics['metric_reference'], _, _ = evaluate_case(case, probability['metric_reference'], names, unseen)
    return metrics, ap, {'gb_probability': gb, 'mlp_probability': mlp,
                         'metric_probability': probability['metric_reference'],
                         'names': names, 'novelty_probability': unseen}


def evaluate_split(species, pool, seed, mode, builder, folder, weights):
    tag = f'{species}_{seed}_{mode}'
    path = folder / f'{tag}_comparison.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if str(saved['fingerprint']) == builder.fingerprint:
                record = json.loads(str(saved['report']))
                if all(weight_name(w) in record['metrics'] for w in weights):
                    print('resumed:', tag, flush=True)
                    return record
    gallery, queries = split_pool(builder.frame, builder.features, pool, seed, mode)
    print('\nPAIRED RANKER COMPARISON', tag, flush=True)
    cases = builder.training(gallery, tag)
    target = builder.case(gallery, queries, f'{tag}_outer')
    assert all(not np.intersect1d(np.r_[c.gallery, c.queries], queries).size for c in cases)
    system = RankSystem().fit(cases)
    metrics, ap, posterior = evaluate_system(system, target, weights)
    intervals = {weight_name(w): paired_interval(target.truth, ap[weight_name(w)] - ap[weight_name(0.)])
                 for w in weights if w != 0}
    # These are paired per-query wins/losses; they are not independent samples.
    wins = {}
    for w in weights:
        key = weight_name(w)
        wins[key] = {'wins_vs_gb': int((ap[key] > ap[weight_name(0.)]).sum()),
                     'losses_vs_gb': int((ap[key] < ap[weight_name(0.)]).sum())}
    record = {'seed': seed, 'mode': mode, 'metrics': metrics, 'mlp': system.diagnostics,
              'paired_identity_bootstrap_vs_gb_95': intervals, 'paired_query_comparison': wins,
              'novelty_detector': 'same HGB detector for every identity ranker'}
    np.savez_compressed(path, fingerprint=np.asarray(builder.fingerprint), report=np.asarray(json.dumps(record)),
                        queries=queries, groups=target.truth, known=target.known, target=target.target,
                        **posterior, **{f'ap_{key}': values for key, values in ap.items()})
    print('RESULT', tag, json.dumps(record), flush=True)
    return record


def confirmation_gate(selection, confirmation):
    chosen = confirmation['metrics'][weight_name(selection['mlp_weight'])]
    gb = confirmation['metrics'][weight_name(0.)]
    metric = confirmation['metrics']['metric_reference']
    checks = {'development_supported': bool(selection['development_supported']),
              'overall': chosen['map5'] >= max(gb['map5'], metric['map5']) - .001}
    for key in ('known_map5', 'unseen_map5'):
        checks[key] = (chosen[key] is None or gb[key] is None or chosen[key] >= gb[key] - .005)
    return {'confirmed': all(checks.values()), 'checks': checks,
            'selected_confirmation_metrics': chosen,
            'note': 'Failure rejects the locked choice; another weight is not selected on confirmation.'}


def compare_species(species, pool, builder, folder, confirmation_split=CONFIRMATION):
    development = [evaluate_split(species, pool, seed, mode, builder, folder, WEIGHTS)
                   for seed, mode in DEVELOPMENT]
    selection = select_on_development(development)
    # Write the immutable choice BEFORE fitting/reading the fresh confirmation.
    lock = folder / f'{species}_development_selection.json'
    lock_record = {'fingerprint': builder.fingerprint, 'development_seeds': [s for s, _ in DEVELOPMENT],
                   'confirmation_seed': confirmation_split[0], 'selection': selection}
    if lock.exists():
        old = json.loads(lock.read_text())
        if old['fingerprint'] == builder.fingerprint and old != lock_record:
            raise ValueError('A development choice changed after being locked')
    write_json(lock, lock_record)
    print(species, 'LOCKED DEVELOPMENT CHOICE:', json.dumps(selection), flush=True)
    # Pure rankers and the old fixed half blend remain diagnostic controls.
    confirmation_weights = tuple(sorted(set((0., .5, 1., selection['mlp_weight']))))
    confirmation = evaluate_split(species, pool, *confirmation_split, builder, folder, confirmation_weights)
    return {'development': {str(r['seed']): r for r in development}, 'selection': selection,
            'confirmation': confirmation, 'acceptance': confirmation_gate(selection, confirmation)}


def fingerprint_for_comparison(frame, features, sift_paths, viewpoint_features=False):
    base = run_fingerprint(frame, features, sift_paths)
    configuration = b'viewpoint-relations-v1' if viewpoint_features else b'base-features'
    return hashlib.sha256(base.encode() + Path(__file__).read_bytes() + configuration).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('compare', 'submit'), default='compare')
    parser.add_argument('--species', choices=('hyena', 'leopard'))
    parser.add_argument('--viewpoint-features', action='store_true',
                        help='Add metadata-only viewpoint evidence; use a separate output folder and confirmation split')
    args = parser.parse_args()
    train, test, frame, features = load()
    variant = 'ranker_comparison_viewpoint' if args.viewpoint_features else 'ranker_comparison'
    folder = ROOT / 'generalization_outputs' / variant
    folder.mkdir(parents=True, exist_ok=True)
    paths = sorted((ROOT / 'sift_cache').glob('*.npz'))
    fingerprint = fingerprint_for_comparison(frame, features, paths, args.viewpoint_features)
    print('Ranker comparison fingerprint:', fingerprint, flush=True)
    builder = CaseBuilder(frame, features, SiftEvidence(ROOT, len(frame)), folder, fingerprint,
                          viewpoint_features=args.viewpoint_features)
    confirmation_split = VIEWPOINT_CONFIRMATION if args.viewpoint_features else CONFIRMATION
    report_path = folder / 'ranker_comparison_results.json'
    if args.mode == 'compare':
        report = {'fingerprint': fingerprint, 'species': {}, 'weights': WEIGHTS,
                  'weight_meaning': 'P = (1-w)*GB + w*MLP; w=0 and w=1 are standalone identity rankers.',
                  'shared_component': 'The same HGB unseen-animal detector is used for all rankers, including MLP only.',
                  'confirmation_seed': confirmation_split[0],
                  'viewpoint_features': args.viewpoint_features,
                  'features': list(builder.feature_names),
                  'limits': ['Previously inspected splits are not treated as fresh confirmation for the viewpoint experiment.',
                             'Resplitting the same dataset does not create an independent external test set.',
                             'The confirmation gate compares identity rankers, not the old and new feature schemas.',
                             'No weight is selected per query using its true label.',
                             'Scores do not establish improvement over the legacy Kaggle 0.8 submission.']}
        if report_path.exists():
            previous = json.loads(report_path.read_text())
            if previous['fingerprint'] == fingerprint:
                report['species'] = previous['species']
        for species in ((args.species,) if args.species else ('hyena', 'leopard')):
            pool = np.flatnonzero(train.species.to_numpy() == species)
            report['species'][species] = compare_species(species, pool, builder, folder, confirmation_split)
            write_json(report_path, report)
        print('\nSHARE THIS FILE:', report_path, flush=True)
        return
    if not report_path.exists():
        raise ValueError('Run comparison first')
    report = json.loads(report_path.read_text())
    if report['fingerprint'] != fingerprint:
        raise ValueError('Code/data/environment changed after comparison; rerun comparison')
    if set(report['species']) != {'hyena', 'leopard'}:
        raise ValueError('Complete comparison for both species first')
    if not all(r['acceptance']['confirmed'] for r in report['species'].values()):
        print('No CSV: at least one locked choice failed confirmation. Share the report.', flush=True)
        return
    predictions = {}
    for species in ('hyena', 'leopard'):
        gallery = np.flatnonzero(train.species.to_numpy() == species)
        queries = len(train) + np.flatnonzero(test.species.to_numpy() == species)
        system = RankSystem().fit(builder.training(gallery, f'{species}_final'))
        case = builder.case(gallery, queries, f'{species}_test')
        posterior, names, _ = system.predict(case)
        w = report['species'][species]['selection']['mlp_weight']
        probability = mix_rankers(posterior['hgb_reference'], posterior['mlp_reference'], w)
        ranked = names[np.argsort(-probability, axis=1)[:, :5]]
        predictions.update(zip(frame.iloc[queries].id, [' '.join(row) for row in ranked]))
    output = test[['id']].copy()
    output['predictions'] = output.id.map(predictions)
    check_submission(output, train, test)
    destination = folder / 'submission_ranker_comparison_candidate.csv'
    output.to_csv(destination, index=False)
    print('Experimental candidate:', destination, flush=True)


if __name__ == '__main__':
    main()
