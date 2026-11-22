"""Paired regularized random-forest identity-ranker experiment; no test labels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from generalized_features import SiftEvidence, split_pool
from generalized_mlp import identity_weights
from generalized_reid import evaluate_case, paired_interval, run_fingerprint, write_json
from nested_reid_experiment import MemoryCaseBuilder, calibration_inputs, fit_nested, adjust, CALIBRATION_BLEND
from wildlife import ROOT, load

OUTER = ((120067, 'random'), (120071, 'burst'), (120103, 'view'))
RF_BLEND = .25


def fit_forest(cases):
    """Same known-query positive/hard-negative sampling as existing HGB."""
    groups = np.concatenate([case.truth[case.known] for case in cases])
    weights = identity_weights(groups)
    rng, offset = np.random.default_rng(31027), 0
    inputs, labels, sample_weights = [], [], []
    for case in cases:
        for row in np.flatnonzero(case.known):
            target = case.target[row]
            hard = np.argsort(-case.X[row, :, 2])[:16]
            alternatives = np.delete(np.arange(len(case.names)), target)
            random = rng.choice(alternatives, min(8, len(alternatives)), replace=False)
            negatives = np.setdiff1d(np.union1d(hard, random), [target])
            selected = np.r_[target, negatives]
            inputs.append(case.X[row, selected])
            labels.extend([1] + [0] * len(negatives))
            sample_weights.extend([weights[offset] * .5] + [weights[offset] * .5 / len(negatives)] * len(negatives))
            offset += 1
    sample_weights = np.asarray(sample_weights)
    sample_weights /= sample_weights.mean()
    model = RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=25,
                                   max_features=.7, bootstrap=True, max_samples=.8,
                                   n_jobs=4, random_state=38491)
    model.fit(np.concatenate(inputs), np.asarray(labels), sample_weight=sample_weights)
    return model


def forest_conditional(model, case):
    probabilities = []
    for start in range(0, len(case.queries), 64):
        x = case.X[start:start + 64]
        p = model.predict_proba(x.reshape(-1, x.shape[-1]))[:, 1].reshape(x.shape[:2])
        p = np.clip(p, 1e-6, 1 - 1e-6)
        odds = p / (1 - p)
        probabilities.append(odds / odds.sum(axis=1, keepdims=True))
    return np.concatenate(probabilities)


def model_probabilities(conditional, novelty):
    result = np.column_stack([conditional * (1 - novelty[:, None]), novelty])
    if not np.isfinite(result).all() or not np.allclose(result.sum(axis=1), 1, atol=1e-5):
        raise ValueError('Invalid probabilities')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=('hyena', 'leopard'))
    args = parser.parse_args()
    train, _, frame, features = load()
    folder = ROOT / 'generalization_outputs' / 'rf_identity'
    folder.mkdir(parents=True, exist_ok=True)
    paths = sorted((ROOT / 'sift_cache').glob('*.npz'))
    signature = run_fingerprint(frame, features, paths)
    for path in (Path(__file__), ROOT / 'nested_reid_experiment.py'):
        signature = hashlib.sha256(signature.encode() + path.read_bytes()).hexdigest()
    builder = MemoryCaseBuilder(frame, features, SiftEvidence(ROOT, len(frame)), folder, signature)
    report_path = folder / 'rf_identity_results.json'
    report = {'fingerprint': signature, 'species': {}, 'splits': OUTER,
              'rf_blend': RF_BLEND,
              'rf_parameters': {'n_estimators': 100, 'max_depth': 12, 'min_samples_leaf': 25,
                                'max_features': .7, 'max_samples': .8, 'random_state': 38491},
              'limitations': ['The first two splits have been inspected repeatedly.',
                              'Seed 120103 is another split of the same training dataset, not an external test.',
                              'Fixed RF blend was chosen before evaluation; RF-only is diagnostic.',
                              'All methods share the same fitted novelty detector and calibration.',
                              'This does not evaluate the 0.84751 team CSV or guarantee a Kaggle gain.']}
    if report_path.exists():
        old = json.loads(report_path.read_text())
        if old.get('fingerprint') == signature:
            report['species'] = old['species']
    for species in ((args.species,) if args.species else ('hyena', 'leopard')):
        pool = np.flatnonzero(train.species.to_numpy() == species)
        records = {}
        for seed, mode in OUTER:
            tag = f'{species}_{seed}_{mode}'
            result_path = folder / f'{tag}_result.json'
            if result_path.exists():
                saved = json.loads(result_path.read_text())
                if saved.get('fingerprint') == signature:
                    records[mode] = saved['result']
                    report['species'][species] = records
                    write_json(report_path, report)
                    print('Resumed:', tag, flush=True)
                    continue
            gallery, queries = split_pool(frame, features, pool, seed, mode)
            if np.intersect1d(gallery, queries).size:
                raise ValueError('Outer gallery/query overlap')
            print('\nRF EXPERIMENT', tag, flush=True)
            system, calibrator, sources = fit_nested(builder, gallery, tag)
            # RF uses only inner simulations from the outer gallery.
            training = builder.training(gallery, tag + '_rf')
            if any(np.intersect1d(np.r_[c.gallery, c.queries], queries).size for c in training):
                raise ValueError('Outer query leaked into RF training')
            print('  fitting regularized random forest', flush=True)
            forest = fit_forest(training)
            del training
            case = builder.case(gallery, queries, tag + '_outer')
            posterior, names, _ = system.predict(case)
            original = posterior['hybrid']
            predicted = calibrator.predict_proba(calibration_inputs(case, original))[:, 1]
            novelty = (1 - CALIBRATION_BLEND) * original[:, -1] + CALIBRATION_BLEND * predicted
            base = adjust(original, novelty)
            baseline_conditional = original[:, :-1] / (1 - original[:, -1, None])
            rf = forest_conditional(forest, case)
            outputs = {'original': base,
                       'rf_blend': model_probabilities((1 - RF_BLEND) * baseline_conditional + RF_BLEND * rf, novelty),
                       'rf_only': model_probabilities(rf, novelty)}
            results, aps, ranks = {}, {}, {}
            for method, probability in outputs.items():
                results[method], aps[method], ranks[method] = evaluate_case(case, probability, names, novelty)
            comparisons = {}
            for method in ('rf_blend', 'rf_only'):
                delta = aps[method] - aps['original']
                comparisons[method] = {'delta_map5': results[method]['map5'] - results['original']['map5'],
                    'paired_identity_bootstrap_delta_95': paired_interval(case.truth, delta),
                    'wins': int((delta > 1e-12).sum()), 'losses': int((delta < -1e-12).sum())}
            records[mode] = {'seed': seed, 'metrics': results, 'comparisons': comparisons,
                             'queries': len(queries), 'calibration_sources': sources}
            pd.DataFrame({'id': frame.iloc[queries].id.to_numpy(), 'identity': case.truth,
                'known': case.known, 'gallery_count': case.gallery_count, 'same_view': case.same_view,
                'original_top1': ranks['original'][:, 0], 'rf_blend_top1': ranks['rf_blend'][:, 0],
                'rf_only_top1': ranks['rf_only'][:, 0], 'original_ap': aps['original'],
                'rf_blend_ap': aps['rf_blend'], 'rf_only_ap': aps['rf_only']}).to_csv(
                    folder / f'{tag}_query_diagnostics.csv', index=False)
            write_json(result_path, {'fingerprint': signature, 'result': records[mode]})
            report['species'][species] = records
            write_json(report_path, report)
            print('RESULT', tag, json.dumps(records[mode]), flush=True)
    print('SHARE THIS FILE:', report_path, flush=True)


if __name__ == '__main__':
    main()
