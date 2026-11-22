"""MLP + RF identity ranking with a separate RF novelty detector.

Development chooses one fixed mixture per species; a later viewpoint split is
evaluation only. No Kaggle labels, uploaded CSVs or large feature caches are used.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from generalized_features import SiftEvidence, split_pool
from generalized_mlp import GeneralizedMLP, identity_weights
from generalized_reid import evaluate_case, paired_interval, run_fingerprint, write_json
from nested_reid_experiment import MemoryCaseBuilder, calibration_inputs, CALIBRATION, CALIBRATION_BLEND
from rf_identity_experiment import fit_forest, forest_conditional, model_probabilities
from wildlife import ROOT, load

DEVELOPMENT = ((120067, 'random'), (120071, 'burst'))
CONFIRMATION = (120107, 'view')
WEIGHTS = (0., .25, .5, 1.)  # fraction of conditional identity mass from RF


class MLPAndNovelty:
    def fit(self, cases):
        print('  fitting MLP identity ranker', flush=True)
        self.mlp = GeneralizedMLP().fit(cases)
        x = np.concatenate([case.summary for case in cases])
        y = np.concatenate([~case.known for case in cases]).astype(int)
        groups = np.concatenate([case.truth for case in cases])
        self.novelty = RandomForestClassifier(n_estimators=100, max_depth=10,
            min_samples_leaf=40, max_features=.7, bootstrap=True, max_samples=.8,
            n_jobs=4, random_state=31031)
        print('  fitting separate RF unseen-animal detector', flush=True)
        self.novelty.fit(x, y, sample_weight=identity_weights(groups, y.astype(bool)))
        return self

    def predict(self, case):
        conditional = self.mlp.predict(case)
        novelty = np.clip(self.novelty.predict_proba(case.summary)[:, 1], 1e-7, 1 - 1e-7)
        return model_probabilities(conditional, novelty)


def fit_calibrator(builder, pool, tag):
    inputs, targets, details = [], [], []
    for seed, mode, unseen in CALIBRATION:
        gallery, queries = split_pool(builder.frame, builder.features, pool, seed, mode, unseen)
        training = builder.training(gallery, f'{tag}_cal_{seed}')
        if any(np.intersect1d(np.r_[case.gallery, case.queries], queries).size for case in training):
            raise ValueError('Calibration query leaked into source training')
        source = MLPAndNovelty().fit(training)
        del training
        case = builder.case(gallery, queries, f'{tag}_cal_{seed}_query')
        inputs.append(calibration_inputs(case, source.predict(case)))
        targets.append((~case.known).astype(int))
        details.append({'mode': mode, 'gallery': len(gallery), 'queries': len(queries),
                        'known': int(case.known.sum()), 'unseen': int((~case.known).sum())})
        del source, case
    y = np.concatenate(targets)
    if len(np.unique(y)) != 2:
        raise ValueError('Calibration requires known and unseen queries')
    classifier = RandomForestClassifier(n_estimators=80, max_depth=6, min_samples_leaf=40,
                                        max_features=.7, bootstrap=True, max_samples=.8,
                                        n_jobs=4, random_state=1941)
    classifier.fit(np.concatenate(inputs), y)
    return classifier, details


def weight_name(w):
    return f'rf_{round(100 * w):03d}'


def run_split(species, pool, seed, mode, builder, folder):
    tag = f'{species}_{seed}_{mode}'
    path = folder / f'{tag}_result.json'
    if path.exists():
        saved = json.loads(path.read_text())
        if saved.get('fingerprint') == builder.fingerprint:
            print('Resumed:', tag, flush=True)
            return saved['result']
    gallery, queries = split_pool(builder.frame, builder.features, pool, seed, mode)
    if np.intersect1d(gallery, queries).size:
        raise ValueError('Outer gallery and queries overlap')
    print('\nMLP + RF EXPERIMENT', tag, flush=True)
    calibrator, sources = fit_calibrator(builder, gallery, tag)
    cases = builder.training(gallery, tag + '_full')
    if any(np.intersect1d(np.r_[case.gallery, case.queries], queries).size for case in cases):
        raise ValueError('Outer query leaked into model training')
    system = MLPAndNovelty().fit(cases)
    print('  fitting RF identity ranker', flush=True)
    forest = fit_forest(cases)
    del cases
    case = builder.case(gallery, queries, tag + '_outer')
    mlp_probability = system.predict(case)
    prediction = calibrator.predict_proba(calibration_inputs(case, mlp_probability))[:, 1]
    novelty = (1 - CALIBRATION_BLEND) * mlp_probability[:, -1] + CALIBRATION_BLEND * prediction
    mlp = mlp_probability[:, :-1] / (1 - mlp_probability[:, -1, None])
    forest_p = forest_conditional(forest, case)
    names = np.concatenate([case.names, np.array(['new_individual'])])
    metrics, aps, ranks, conditional_hits = {}, {}, {}, {}
    for w in WEIGHTS:
        key = weight_name(w)
        conditional = (1 - w) * mlp + w * forest_p
        probability = model_probabilities(conditional, novelty)
        metrics[key], aps[key], ranks[key] = evaluate_case(case, probability, names, novelty)
        conditional_hits[key] = (case.names[np.argsort(-conditional, axis=1)[:, :5]] == case.truth[:, None]).any(axis=1)
    comparisons = {}
    for w in WEIGHTS[1:]:
        key = weight_name(w)
        delta = aps[key] - aps['rf_000']
        comparisons[key] = {'delta_map5': metrics[key]['map5'] - metrics['rf_000']['map5'],
                            'paired_identity_bootstrap_delta_95': paired_interval(case.truth, delta),
                            'wins': int((delta > 1e-12).sum()), 'losses': int((delta < -1e-12).sum())}
    # Counts are restricted to known queries; top-five omission can be due to
    # novelty insertion, so separately record conditional identity omissions.
    known = case.known
    diagnostics = {}
    for w in WEIGHTS:
        key = weight_name(w)
        diagnostics[key] = {'known_queries': int(known.sum()),
            'known_top1_new': int((known & (ranks[key][:, 0] == 'new_individual')).sum()),
            'known_final_top5_miss': int((known & (aps[key] == 0)).sum()),
            'known_conditional_top5_miss': int((known & ~conditional_hits[key]).sum()),
            'rare_known_queries': int((known & (case.gallery_count <= 2)).sum()),
            'no_exact_view_known_queries': int((known & ~case.same_view).sum())}
    result = {'seed': seed, 'mode': mode, 'metrics': metrics, 'comparisons_vs_mlp': comparisons,
              'diagnostics': diagnostics, 'calibration_sources': sources,
              'mlp_diagnostics': system.mlp.diagnostics}
    query = {'id': builder.frame.iloc[queries].id.to_numpy(), 'identity': case.truth,
             'known': known, 'gallery_count': case.gallery_count, 'same_view': case.same_view,
             'novelty_probability': novelty}
    for w in WEIGHTS:
        key = weight_name(w)
        query[key + '_top1'] = ranks[key][:, 0]
        query[key + '_ap'] = aps[key]
        query[key + '_conditional_top5_hit'] = conditional_hits[key] & known
    pd.DataFrame(query).to_csv(folder / f'{tag}_query_diagnostics.csv', index=False)
    write_json(path, {'fingerprint': builder.fingerprint, 'result': result})
    print('RESULT', tag, json.dumps(result), flush=True)
    return result


def select_weight(records):
    means = {str(w): float(np.mean([r['metrics'][weight_name(w)]['map5'] for r in records])) for w in WEIGHTS}
    # Reject mixtures that substantially reduce known/unseen/rare performance
    # on either development split. RF-only remains a control, not a candidate.
    eligible = [0.]
    for w in (.25, .5):
        good = True
        for record in records:
            base, trial = record['metrics']['rf_000'], record['metrics'][weight_name(w)]
            for key, tolerance in (('known_map5', .005), ('unseen_map5', .005), ('rare_gallery_1_or_2_map5', .01)):
                if base[key] is not None and trial[key] is not None and trial[key] < base[key] - tolerance:
                    good = False
        if good:
            eligible.append(w)
    chosen = max(eligible, key=lambda w: means[str(w)])
    if means[str(chosen)] < means['0.0'] + .001:
        chosen = 0.
    return {'rf_weight': chosen, 'mlp_weight': 1 - chosen, 'development_mean_map5': means,
            'eligible_weights': eligible, 'minimum_development_gain': .001,
            'selection_uses_confirmation': False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=('hyena', 'leopard'))
    args = parser.parse_args()
    train, _, frame, features = load()
    folder = ROOT / 'generalization_outputs' / 'mlp_rf'
    folder.mkdir(parents=True, exist_ok=True)
    paths = sorted((ROOT / 'sift_cache').glob('*.npz'))
    fingerprint = run_fingerprint(frame, features, paths)
    for path in (Path(__file__), ROOT / 'nested_reid_experiment.py', ROOT / 'rf_identity_experiment.py'):
        fingerprint = hashlib.sha256(fingerprint.encode() + path.read_bytes()).hexdigest()
    builder = MemoryCaseBuilder(frame, features, SiftEvidence(ROOT, len(frame)), folder, fingerprint)
    report_path = folder / 'mlp_rf_results.json'
    report = {'fingerprint': fingerprint, 'species': {}, 'development': DEVELOPMENT,
              'confirmation': CONFIRMATION, 'rf_weights': WEIGHTS,
              'meaning': 'Identity ranker is MLP and RF only; separate RF models estimate new_individual.',
              'limits': ['Development splits have been inspected previously.',
                         'Confirmation is a new split of the same training dataset, not an external test.',
                         'The team CSV and hidden test labels do not enter training or evaluation.',
                         'A validation gain does not guarantee a higher Kaggle score.']}
    if report_path.exists():
        previous = json.loads(report_path.read_text())
        if previous.get('fingerprint') == fingerprint:
            report['species'] = previous['species']
    for species in ((args.species,) if args.species else ('hyena', 'leopard')):
        pool = np.flatnonzero(train.species.to_numpy() == species)
        development = [run_split(species, pool, seed, mode, builder, folder) for seed, mode in DEVELOPMENT]
        selection = select_weight(development)
        lock = {'fingerprint': fingerprint, 'development': DEVELOPMENT, 'selection': selection}
        lock_path = folder / f'{species}_locked.json'
        if lock_path.exists():
            previous = json.loads(lock_path.read_text())
            if previous.get('fingerprint') == fingerprint and previous != json.loads(json.dumps(lock)):
                raise ValueError('Locked development choice changed')
        write_json(lock_path, lock)
        print(species, 'LOCKED RF WEIGHT:', selection['rf_weight'], flush=True)
        confirmation = run_split(species, pool, *CONFIRMATION, builder, folder)
        chosen = confirmation['metrics'][weight_name(selection['rf_weight'])]
        base = confirmation['metrics']['rf_000']
        accepted = bool(selection['rf_weight'] > 0 and chosen['map5'] >= base['map5'] and
                        chosen['known_map5'] >= base['known_map5'] - .005 and
                        chosen['unseen_map5'] >= base['unseen_map5'] - .005 and
                        (chosen['rare_gallery_1_or_2_map5'] is None or base['rare_gallery_1_or_2_map5'] is None or
                         chosen['rare_gallery_1_or_2_map5'] >= base['rare_gallery_1_or_2_map5'] - .01))
        report['species'][species] = {'development': {str(r['seed']): r for r in development},
                                      'selection': selection, 'confirmation': confirmation,
                                      'accepted': accepted}
        write_json(report_path, report)
    print('SHARE THIS FILE:', report_path, flush=True)


if __name__ == '__main__':
    main()
