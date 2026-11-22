
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from generalized_features import SiftEvidence, split_pool
from generalized_reid import evaluate_case, paired_interval, run_fingerprint, write_json
from mlp_rf_experiment import MLPAndNovelty
from nested_reid_experiment import MemoryCaseBuilder, calibration_inputs, CALIBRATION, CALIBRATION_BLEND
from rf_identity_experiment import model_probabilities
from wildlife import ROOT, load

DEVELOPMENT = ((120067, 'random'), (120071, 'burst'), (120111, 'view'))
CONFIRMATION = ((120127, 'random'), (120131, 'burst'), (120137, 'view'))
SOURCES = (*CALIBRATION, (83509, 'view', .20))
VARIANTS = ('baseline', 'view_rf', 'view_logistic', 'view_hgb')


def forest():
    # Exact existing meta-calibrator settings: view_rf isolates the new episode.
    return RandomForestClassifier(n_estimators=80, max_depth=6,
        min_samples_leaf=40, max_features=.7, bootstrap=True, max_samples=.8,
        n_jobs=4, random_state=1941)


def fit_calibrators(builder, pool, tag):
    inputs, targets, details = [], [], []
    for seed, mode, unseen in SOURCES:
        gallery, queries = split_pool(builder.frame, builder.features, pool, seed, mode, unseen)
        if np.intersect1d(gallery, queries).size or not np.isin(np.r_[gallery, queries], pool).all():
            raise ValueError('Invalid nested calibration split')
        training = builder.training(gallery, f'{tag}_cal_{seed}')
        if any(np.intersect1d(np.r_[c.gallery, c.queries], queries).size for c in training):
            raise ValueError('Calibration query leaked into source training')
        source = MLPAndNovelty().fit(training)
        del training
        case = builder.case(gallery, queries, f'{tag}_cal_{seed}_query')
        inputs.append(calibration_inputs(case, source.predict(case)))
        targets.append((~case.known).astype(int))
        details.append({'mode': mode, 'queries': len(queries),
            'known': int(case.known.sum()), 'unseen': int((~case.known).sum()),
            'known_without_exact_view': int((case.known & ~case.same_view).sum())})
        del source, case
    models = {'baseline': forest(), 'view_rf': forest(),
        'view_logistic': make_pipeline(StandardScaler(),
            LogisticRegression(C=.05, max_iter=1000, random_state=1941)),
        'view_hgb': HistGradientBoostingClassifier(max_iter=100,
            max_leaf_nodes=7, min_samples_leaf=40, learning_rate=.045,
            l2_regularization=20, early_stopping=False, random_state=1941)}
    for name, model in models.items():
        count = 2 if name == 'baseline' else 3
        y = np.concatenate(targets[:count])
        if len(np.unique(y)) != 2:
            raise ValueError('Calibration needs known and unseen examples')
        model.fit(np.concatenate(inputs[:count]), y)
    return models, details


def run_split(species, pool, seed, mode, builder, folder):
    tag = f'{species}_{seed}_{mode}'
    path = folder / f'{tag}_result.json'
    if path.exists():
        saved = json.loads(path.read_text())
        if saved.get('fingerprint') == builder.fingerprint:
            print('Resumed:', tag, flush=True)
            return saved['result']
    print('\nVIEW NOVELTY EXPERIMENT', tag, flush=True)
    gallery, queries = split_pool(builder.frame, builder.features, pool, seed, mode)
    if np.intersect1d(gallery, queries).size:
        raise ValueError('Outer gallery/query overlap')
    calibrators, sources = fit_calibrators(builder, gallery, tag)
    training = builder.training(gallery, tag + '_full')
    if any(np.intersect1d(np.r_[c.gallery, c.queries], queries).size for c in training):
        raise ValueError('Outer query leaked into training')
    system = MLPAndNovelty().fit(training)
    del training
    case = builder.case(gallery, queries, tag + '_outer')
    original = system.predict(case)
    inputs = calibration_inputs(case, original)
    conditional = original[:, :-1] / (1 - original[:, -1, None])
    names = np.concatenate([case.names, np.array(['new_individual'])])
    order = np.argsort(-conditional, axis=1)[:, :5]
    identity_ap = ((case.names[order] == case.truth[:, None]) /
                   np.arange(1, order.shape[1] + 1)).sum(axis=1)
    metrics, aps, diagnostics, comparisons = {}, {}, {}, {}
    output = {'id': builder.frame.iloc[queries].id.to_numpy(), 'identity': case.truth,
        'known': case.known, 'same_view': case.same_view, 'gallery_count': case.gallery_count,
        'conditional_identity_ap': identity_ap}
    for name, model in calibrators.items():
        novelty = ((1 - CALIBRATION_BLEND) * original[:, -1] +
                   CALIBRATION_BLEND * model.predict_proba(inputs)[:, 1])
        probability = model_probabilities(conditional, novelty)
        metrics[name], aps[name], ranked = evaluate_case(case, probability, names, novelty)
        diagnostics[name] = {
            'known_top1_new': int((case.known & (ranked[:, 0] == 'new_individual')).sum()),
            'unseen_top1_known': int((~case.known & (ranked[:, 0] != 'new_individual')).sum()),
            'known_final_top5_miss': int((case.known & (aps[name] == 0)).sum()),
            'known_identity_top5_miss': int((case.known & (identity_ap == 0)).sum()),
            'known_mean_novelty_probability': float(novelty[case.known].mean()),
            'unseen_mean_novelty_probability': float(novelty[~case.known].mean())}
        output[name + '_ap'] = aps[name]
        output[name + '_top1'] = ranked[:, 0]
        output[name + '_novelty'] = novelty
        if name != 'baseline':
            delta = aps[name] - aps['baseline']
            comparisons[name] = {'delta_map5': float(delta.mean()),
                'paired_identity_bootstrap_delta_95': paired_interval(case.truth, delta),
                'wins': int((delta > 1e-12).sum()), 'losses': int((delta < -1e-12).sum())}
    result = {'seed': seed, 'mode': mode, 'metrics': metrics, 'comparisons': comparisons,
        'diagnostics': diagnostics, 'calibration_sources': sources,
        'mlp_diagnostics': system.mlp.diagnostics}
    pd.DataFrame(output).to_csv(folder / f'{tag}_query_diagnostics.csv', index=False)
    write_json(path, {'fingerprint': builder.fingerprint, 'result': result})
    print('MAP@5:', {k: v['map5'] for k, v in metrics.items()}, flush=True)
    return result


def safeguards(records, variant):
    failures = []
    for r in records:
        base, trial = r['metrics']['baseline'], r['metrics'][variant]
        for key, tolerance in (('map5', .002), ('known_map5', .005),
                ('unseen_map5', .005), ('rare_gallery_1_or_2_map5', .01),
                ('without_same_view_map5', .01)):
            if base[key] is not None and trial[key] is not None and trial[key] < base[key] - tolerance:
                failures.append(f'{r["mode"]}:{key}')
    return failures


def mean_gain(records, variant):
    return float(np.mean([r['metrics'][variant]['map5'] - r['metrics']['baseline']['map5'] for r in records]))


def select(records):
    candidates = {}
    for name in VARIANTS[1:]:
        gain = mean_gain(records, name)
        failures = safeguards(records, name)
        candidates[name] = {'mean_map5_gain': gain, 'guard_failures': failures,
                            'eligible': not failures and gain >= .001}
    eligible = [n for n in candidates if candidates[n]['eligible']]
    choice = max(eligible, key=lambda n: candidates[n]['mean_map5_gain']) if eligible else 'baseline'
    return {'variant': choice, 'candidates': candidates, 'uses_confirmation': False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=('hyena', 'leopard'))
    args = parser.parse_args()
    train, _, frame, features = load()
    folder = ROOT / 'generalization_outputs' / 'view_novelty'
    folder.mkdir(parents=True, exist_ok=True)
    fingerprint = run_fingerprint(frame, features, sorted((ROOT / 'sift_cache').glob('*.npz')))
    for path in (Path(__file__), ROOT / 'mlp_rf_experiment.py',
                 ROOT / 'nested_reid_experiment.py', ROOT / 'rf_identity_experiment.py'):
        fingerprint = hashlib.sha256(fingerprint.encode() + path.read_bytes()).hexdigest()
    builder = MemoryCaseBuilder(frame, features, SiftEvidence(ROOT, len(frame)), folder, fingerprint)
    report_path = folder / 'view_novelty_results.json'
    report = {'fingerprint': fingerprint, 'species': {}, 'development': DEVELOPMENT,
        'confirmation': CONFIRMATION, 'calibration_sources': SOURCES,
        'calibration_blend': CALIBRATION_BLEND,
        'limits': ['Identity ranking and base RF novelty are identical across variants.',
            'Only RF baseline versus view_rf isolates episode coverage; other variants also change calibrator algorithm.',
            'Calibration uses predicted evidence only, never true query identity, same_view or gallery_count.',
            'Known-identity-only MAP is an oracle diagnostic, not an achievable overall score.',
            'Development has been inspected before; fresh confirmation resplits reuse the same dataset.',
            'No uploaded CSV predictions, Kaggle labels or external data are used.',
            'Fixed hyperparameters and blend; unseen prevalence in simulated episodes may differ from Kaggle.',
            'This evaluates a hypothesis and does not guarantee a Kaggle improvement.']}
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
        print(species, 'LOCKED:', selection['variant'], flush=True)
        report['species'][species] = {'development': dev, 'selection': selection, 'confirmation': []}
        write_json(report_path, report)
        confirm = []
        for seed, mode in CONFIRMATION:
            confirm.append(run_split(species, pool, seed, mode, builder, folder))
            report['species'][species]['confirmation'] = confirm
            write_json(report_path, report)
        choice = selection['variant']
        failures = safeguards(confirm, choice)
        gain = mean_gain(confirm, choice)
        report['species'][species].update(confirmation_mean_gain=gain,
            confirmation_guard_failures=failures,
            accepted=bool(choice != 'baseline' and gain >= .001 and not failures))
        write_json(report_path, report)
    print('SHARE THIS FILE:', report_path, flush=True)


if __name__ == '__main__':
    main()
