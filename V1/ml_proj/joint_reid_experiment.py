"""Paired separate-versus-joint known/new training; no automatic submission."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from generalized_features import SiftEvidence, split_pool
from generalized_reid import evaluate_case, paired_interval, run_fingerprint, write_json
from mlp_rf_experiment import MLPAndNovelty, fit_calibrator
from nested_reid_experiment import MemoryCaseBuilder, calibration_inputs, CALIBRATION_BLEND, adjust
from joint_mlp import JointMLP
from view_novelty_experiment import safeguards, mean_gain
from wildlife import ROOT, load

DEVELOPMENT = ((120067, 'random'), (120071, 'burst'), (120111, 'view'))
CONFIRMATION = ((120149, 'random'), (120151, 'burst'), (120157, 'view'))


def run_split(species, pool, seed, mode, builder, folder):
    tag = f'{species}_{seed}_{mode}'
    path = folder / f'{tag}_result.json'
    if path.exists():
        saved = json.loads(path.read_text())
        if saved.get('fingerprint') == builder.fingerprint:
            print('Resumed:', tag, flush=True)
            return saved['result']
    print('\nJOINT EXPERIMENT', tag, flush=True)
    gallery, queries = split_pool(builder.frame, builder.features, pool, seed, mode)
    calibrator, sources = fit_calibrator(builder, gallery, tag)
    cases = builder.training(gallery, tag + '_full')
    if any(np.intersect1d(np.r_[c.gallery, c.queries], queries).size for c in cases):
        raise ValueError('Outer queries leaked into training')
    baseline = MLPAndNovelty().fit(cases)
    joint = JointMLP().fit(cases)
    del cases
    case = builder.case(gallery, queries, tag + '_outer')
    base = baseline.predict(case)
    novelty = ((1-CALIBRATION_BLEND)*base[:, -1] +
        CALIBRATION_BLEND*calibrator.predict_proba(calibration_inputs(case, base))[:, 1])
    probabilities = {'baseline': adjust(base, novelty), 'joint': joint.predict(case)}
    names = np.concatenate([case.names, np.array(['new_individual'])])
    metrics, aps, ranks = {}, {}, {}
    output = {'id': builder.frame.iloc[queries].id.to_numpy(), 'identity': case.truth,
        'known': case.known, 'gallery_count': case.gallery_count, 'same_view': case.same_view}
    for name, p in probabilities.items():
        metrics[name], aps[name], ranks[name] = evaluate_case(case, p, names, p[:, -1])
        output[name+'_ap'] = aps[name]
        output[name+'_top1'] = ranks[name][:, 0]
        output[name+'_novelty'] = p[:, -1]
        known_order = np.argsort(-p[:, :-1], axis=1)[:, :5]
        output[name+'_identity_ap'] = ((case.names[known_order] == case.truth[:, None])/np.arange(1,6)).sum(1)
    delta = aps['joint'] - aps['baseline']
    # Report hypothetical mixtures of known and unseen queries; these reweight
    # existing errors and do not simulate different galleries or refit models.
    prevalence = {str(prior): {name: (1-prior)*m['known_map5'] + prior*m['unseen_map5']
        for name, m in metrics.items()} for prior in (.1, .3, .5)}
    result = {'seed': seed, 'mode': mode, 'metrics': metrics,
        'delta_map5': float(delta.mean()), 'paired_identity_bootstrap_delta_95': paired_interval(case.truth, delta),
        'wins': int((delta > 1e-12).sum()), 'losses': int((delta < -1e-12).sum()),
        'hypothetical_unseen_prevalence': prevalence,
        'diagnostics': {name: {'known_top1_new': int((case.known & (rank[:, 0] == 'new_individual')).sum()),
            'unseen_top1_known': int((~case.known & (rank[:, 0] != 'new_individual')).sum())}
            for name, rank in ranks.items()},
        'training': joint.diagnostics, 'baseline_calibration_sources': sources}
    pd.DataFrame(output).to_csv(folder / f'{tag}_queries.csv', index=False)
    write_json(path, {'fingerprint': builder.fingerprint, 'result': result})
    print('MAP@5:', {name: m['map5'] for name, m in metrics.items()}, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=('hyena', 'leopard'))
    args = parser.parse_args()
    train, _, frame, features = load()
    folder = ROOT / 'generalization_outputs' / 'joint_reid'
    folder.mkdir(parents=True, exist_ok=True)
    fingerprint = run_fingerprint(frame, features, sorted((ROOT / 'sift_cache').glob('*.npz')))
    for name in ('joint_reid_experiment.py', 'joint_mlp.py', 'mlp_rf_experiment.py',
                 'nested_reid_experiment.py', 'rf_identity_experiment.py', 'view_novelty_experiment.py'):
        fingerprint = hashlib.sha256(fingerprint.encode() + (ROOT/name).read_bytes()).hexdigest()
    builder = MemoryCaseBuilder(frame, features, SiftEvidence(ROOT, len(frame)), folder, fingerprint)
    path = folder / 'joint_reid_results.json'
    report = {'fingerprint': fingerprint, 'species': {}, 'development': DEVELOPMENT,
        'confirmation': CONFIRMATION, 'limits': [
            'Development splits have been inspected; confirmation reuses the same dataset with new splits.',
            'Joint training changes identity ranking and novelty together; it is not a pure calibrator ablation.',
            'Softmax uses a fixed log gallery-count correction for known logits.',
            'Early stopping groups query identities; gallery feature fitting still uses the available labelled gallery.',
            'Prevalence sensitivity reweights scores, not a simulation of gallery changes.',
            'No external data, uploaded CSV labels, hidden test labels or automatic submission.',
            'Validation cannot guarantee a Kaggle score.']}
    if path.exists():
        old = json.loads(path.read_text())
        if old.get('fingerprint') == fingerprint:
            report['species'] = old['species']
    for species in ((args.species,) if args.species else ('hyena', 'leopard')):
        pool = np.flatnonzero(train.species.to_numpy() == species)
        dev = [run_split(species, pool, seed, mode, builder, folder) for seed, mode in DEVELOPMENT]
        failures = safeguards(dev, 'joint')
        gain = mean_gain(dev, 'joint')
        selection = {'variant': 'joint' if gain >= .001 and not failures else 'baseline',
            'development_gain': gain, 'guard_failures': failures, 'uses_confirmation': False}
        lock = {'fingerprint': fingerprint, 'selection': selection}
        lock_path = folder / f'{species}_locked.json'
        if lock_path.exists():
            old = json.loads(lock_path.read_text())
            if old.get('fingerprint') == fingerprint and old != lock:
                raise ValueError('Locked selection changed')
        write_json(lock_path, lock)
        print('LOCKED:', species, selection, flush=True)
        report['species'][species] = {'development': dev, 'selection': selection, 'confirmation': []}
        write_json(path, report)
        confirmation = []
        for seed, mode in CONFIRMATION:
            confirmation.append(run_split(species, pool, seed, mode, builder, folder))
            report['species'][species]['confirmation'] = confirmation
            write_json(path, report)
        gain = mean_gain(confirmation, 'joint')
        failures = safeguards(confirmation, 'joint')
        report['species'][species].update(confirmation_mean_gain=gain,
            confirmation_guard_failures=failures,
            accepted=bool(selection['variant'] == 'joint' and gain >= .001 and not failures))
        write_json(path, report)
    print('SHARE THIS FILE:', path, flush=True)


if __name__ == '__main__':
    main()
