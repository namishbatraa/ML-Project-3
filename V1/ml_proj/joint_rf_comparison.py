"""Compare the previous MLP/RF against joint MLP/RF on paired splits."""
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

from generalized_features import SiftEvidence, split_pool
from generalized_reid import evaluate_case, paired_interval, run_fingerprint, write_json
from joint_mlp import JointMLP
from mlp_rf_experiment import MLPAndNovelty, fit_calibrator
from nested_reid_experiment import MemoryCaseBuilder, calibration_inputs, CALIBRATION_BLEND
from rf_identity_experiment import fit_forest, forest_conditional, model_probabilities
from wildlife import ROOT, load

DEVELOPMENT = ((120067, 'random'), (120071, 'burst'), (120111, 'view'))
CONFIRMATION = ((120163, 'random'), (120167, 'burst'), (120173, 'view'))
VARIANTS = ('old_mlp', 'old_rf25', 'old_rf50', 'joint_mlp',
            'joint_rf25', 'joint_rf50', 'joint_rf25_shared_novelty', 'joint_rf50_shared_novelty')


def run_split(species, pool, seed, mode, builder, folder):
    tag = f'{species}_{seed}_{mode}'
    path = folder / f'{tag}_result.json'
    if path.exists():
        saved = json.loads(path.read_text())
        if saved.get('fingerprint') == builder.fingerprint:
            print('Resumed:', tag, flush=True)
            return saved['result']
    print('\nJOINT + RF COMPARISON', tag, flush=True)
    gallery, queries = split_pool(builder.frame, builder.features, pool, seed, mode)
    if np.intersect1d(gallery, queries).size:
        raise ValueError('Outer gallery/query overlap')
    calibrator, sources = fit_calibrator(builder, gallery, tag)
    cases = builder.training(gallery, tag + '_full')
    if any(np.intersect1d(np.r_[c.gallery, c.queries], queries).size for c in cases):
        raise ValueError('Outer queries leaked into training')
    old = MLPAndNovelty().fit(cases)
    forest = fit_forest(cases)
    joint = JointMLP().fit(cases)
    del cases
    case = builder.case(gallery, queries, tag + '_outer')
    old_p = old.predict(case)
    old_novelty = ((1-CALIBRATION_BLEND)*old_p[:, -1] + CALIBRATION_BLEND*
                   calibrator.predict_proba(calibration_inputs(case, old_p))[:, 1])
    old_identity = old_p[:, :-1] / (1-old_p[:, -1, None])
    joint_p = joint.predict(case)
    joint_novelty = joint_p[:, -1]
    joint_identity = joint_p[:, :-1] / np.maximum(1-joint_novelty[:, None], 1e-12)
    joint_identity /= np.maximum(joint_identity.sum(axis=1, keepdims=True), 1e-12)
    forest_p = forest_conditional(forest, case)
    probabilities = {'old_mlp': model_probabilities(old_identity, old_novelty),
                     'joint_mlp': joint_p}
    for weight in (.25, .50):
        suffix = str(int(weight*100))
        probabilities['old_rf'+suffix] = model_probabilities((1-weight)*old_identity + weight*forest_p, old_novelty)
        combined = (1-weight)*joint_identity + weight*forest_p
        probabilities['joint_rf'+suffix] = model_probabilities(combined, joint_novelty)
        probabilities['joint_rf'+suffix+'_shared_novelty'] = model_probabilities(combined, old_novelty)
    names = np.concatenate([case.names, np.array(['new_individual'])])
    metrics, aps, ranks = {}, {}, {}
    output = {'id': builder.frame.iloc[queries].id.to_numpy(), 'identity': case.truth,
              'known': case.known, 'gallery_count': case.gallery_count, 'same_view': case.same_view}
    for name in VARIANTS:
        p = probabilities[name]
        metrics[name], aps[name], ranks[name] = evaluate_case(case, p, names, p[:, -1])
        output[name+'_ap'] = aps[name]
        output[name+'_top1'] = ranks[name][:, 0]
        output[name+'_novelty'] = p[:, -1]
    comparisons = {}
    for weight in (25, 50):
        base = f'old_rf{weight}'
        for suffix in ('', '_shared_novelty'):
            trial = f'joint_rf{weight}{suffix}'
            delta = aps[trial] - aps[base]
            comparisons[trial+'_vs_'+base] = {
                'delta_map5': float(delta.mean()),
                'paired_identity_bootstrap_delta_95': paired_interval(case.truth, delta),
                'wins': int((delta > 1e-12).sum()), 'losses': int((delta < -1e-12).sum())}
    delta = aps['joint_mlp'] - aps['old_mlp']
    comparisons['joint_mlp_vs_old_mlp'] = {'delta_map5': float(delta.mean()),
        'paired_identity_bootstrap_delta_95': paired_interval(case.truth, delta),
        'wins': int((delta > 1e-12).sum()), 'losses': int((delta < -1e-12).sum())}
    diagnostics = {name: {'known_top1_new': int((case.known & (ranks[name][:, 0] == 'new_individual')).sum()),
                         'unseen_top1_known': int((~case.known & (ranks[name][:, 0] != 'new_individual')).sum())}
                   for name in VARIANTS}
    result = {'seed': seed, 'mode': mode, 'metrics': metrics, 'comparisons': comparisons,
              'diagnostics': diagnostics, 'joint_training': joint.diagnostics,
              'baseline_calibration_sources': sources}
    pd.DataFrame(output).to_csv(folder / f'{tag}_queries.csv', index=False)
    write_json(path, {'fingerprint': builder.fingerprint, 'result': result})
    print('MAP@5:', {name: round(m['map5'], 5) for name, m in metrics.items()}, flush=True)
    return result


def select(records):
    # Fixed in advance: compare each new ensemble with the old ensemble at the
    # same RF weight; shared-novelty variants isolate identity ordering.
    candidates = {}
    for weight in (25, 50):
        base = f'old_rf{weight}'
        for suffix in ('', '_shared_novelty'):
            trial = f'joint_rf{weight}{suffix}'
            gain = float(np.mean([r['metrics'][trial]['map5']-r['metrics'][base]['map5'] for r in records]))
            failures = []
            for r in records:
                a, b = r['metrics'][trial], r['metrics'][base]
                for metric, tolerance in (('map5', .002), ('known_map5', .005), ('unseen_map5', .005),
                        ('rare_gallery_1_or_2_map5', .01), ('without_same_view_map5', .01)):
                    if a[metric] is not None and b[metric] is not None and a[metric] < b[metric]-tolerance:
                        failures.append(r['mode'] + ':' + metric)
            candidates[trial] = {'control': base, 'mean_gain': gain, 'guard_failures': failures,
                                 'eligible': gain >= .001 and not failures}
    eligible = [k for k, v in candidates.items() if v['eligible']]
    choice = max(eligible, key=lambda k: candidates[k]['mean_gain']) if eligible else None
    return {'variant': choice, 'candidates': candidates, 'uses_confirmation': False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=('hyena', 'leopard'))
    args = parser.parse_args()
    train, _, frame, features = load()
    folder = ROOT / 'generalization_outputs' / 'joint_rf_comparison'
    folder.mkdir(parents=True, exist_ok=True)
    fingerprint = run_fingerprint(frame, features, sorted((ROOT/'sift_cache').glob('*.npz')))
    for name in ('joint_rf_comparison.py', 'joint_mlp.py', 'mlp_rf_experiment.py',
                 'rf_identity_experiment.py', 'nested_reid_experiment.py'):
        fingerprint = hashlib.sha256(fingerprint.encode()+(ROOT/name).read_bytes()).hexdigest()
    builder = MemoryCaseBuilder(frame, features, SiftEvidence(ROOT, len(frame)), folder, fingerprint)
    report_path = folder / 'joint_rf_comparison_results.json'
    report = {'fingerprint': fingerprint, 'species': {}, 'development': DEVELOPMENT,
              'confirmation': CONFIRMATION, 'variants': VARIANTS, 'limits': [
        'Old ensembles reproduce the previous MLP+RF approach at fixed 25% and 50% RF weights.',
        'Shared-novelty variants use the previous model novelty probability and isolate the identity rankers.',
        'Other joint variants retain the joint model novelty probability; joint identities and novelty share training.',
        'Previously inspected development splits; confirmation resplits use the same training dataset.',
        'No team CSV or hidden test labels used. No Kaggle score or submission is produced.',
        'Uses supplied features and approved NumPy, pandas, SciPy and scikit-learn.']}
    if report_path.exists():
        old = json.loads(report_path.read_text())
        if old.get('fingerprint') == fingerprint:
            report['species'] = old['species']
    for species in ((args.species,) if args.species else ('hyena', 'leopard')):
        pool = np.flatnonzero(train.species.to_numpy() == species)
        dev = [run_split(species, pool, seed, mode, builder, folder) for seed, mode in DEVELOPMENT]
        selection = select(dev)
        lock = {'fingerprint': fingerprint, 'selection': selection}
        lock_path = folder / f'{species}_locked.json'
        if lock_path.exists():
            old = json.loads(lock_path.read_text())
            if old.get('fingerprint') == fingerprint and old != lock:
                raise ValueError('Locked selection changed')
        write_json(lock_path, lock)
        print('LOCKED:', species, selection, flush=True)
        report['species'][species] = {'development': dev, 'selection': selection, 'confirmation': []}
        write_json(report_path, report)
        confirm = []
        for seed, mode in CONFIRMATION:
            confirm.append(run_split(species, pool, seed, mode, builder, folder))
            report['species'][species]['confirmation'] = confirm
            write_json(report_path, report)
        chosen = selection['variant']
        if chosen:
            # Reuse the same fixed guard rules; do not reselect on confirmation.
            checked = select(confirm)['candidates'][chosen]
            report['species'][species].update(confirmation_mean_gain=checked['mean_gain'],
                confirmation_guard_failures=checked['guard_failures'], accepted=checked['eligible'])
        else:
            report['species'][species].update(confirmation_mean_gain=None,
                confirmation_guard_failures=[], accepted=False)
        write_json(report_path, report)
    print('SHARE THIS FILE:', report_path, flush=True)


if __name__ == '__main__':
    main()
