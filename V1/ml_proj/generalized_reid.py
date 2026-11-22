"""Nested gallery-only wildlife re-identification experiment.

No legacy learned predictions are used. Every gallery identity is scored.
Run --mode validate first; --mode submit requires the matching validation report.
"""
import argparse
from dataclasses import fields
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier

from generalized_features import (ALL_FEATURE_NAMES, VIEWPOINT_ALL_FEATURE_NAMES,
                                  Case, GalleryFeatures, SiftEvidence, split_pool)
from generalized_mlp import GeneralizedMLP, identity_weights
from wildlife import ROOT, load

UNKNOWN = 'new_individual'
# New outer splits. The third is a single locked confirmation, not a tuning grid.
OUTER = ((120067, 'random'), (120071, 'burst'), (120073, 'view'))
INNER = ((230021, 'random', .15), (230027, 'burst', .25), (230029, 'view', .35))
SCHEMA = 'gallery-only-all-identities-v1'


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def run_fingerprint(frame, features, sift_paths):
    h = hashlib.sha256(SCHEMA.encode())
    h.update(f'{np.__version__}/{pd.__version__}/{scipy.__version__}/{sklearn.__version__}'.encode())
    for path in (Path(__file__), ROOT / 'generalized_features.py', ROOT / 'generalized_mlp.py', ROOT / 'wildlife.py'):
        h.update(path.read_bytes())
    h.update(frame.fillna('').to_csv(index=False).encode())
    h.update(np.ascontiguousarray(features).tobytes())
    for path in sift_paths:
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()


class CaseBuilder:
    def __init__(self, frame, features, sift, folder, fingerprint, viewpoint_features=False):
        self.frame, self.features, self.sift = frame, features, sift
        self.folder, self.fingerprint = folder, fingerprint
        self.labels = frame.identity.to_numpy()
        self.views = frame.viewpoint.fillna('missing').to_numpy()
        self.viewpoint_features = viewpoint_features
        self.feature_names = VIEWPOINT_ALL_FEATURE_NAMES if viewpoint_features else ALL_FEATURE_NAMES

    def case(self, gallery, queries, tag):
        path = self.folder / f'{tag}.npz'
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                saved_viewpoint = bool(saved['viewpoint_features']) if 'viewpoint_features' in saved else False
                if str(saved['fingerprint']) == self.fingerprint and saved_viewpoint == self.viewpoint_features:
                    if np.array_equal(saved['gallery'], gallery) and np.array_equal(saved['queries'], queries):
                        print('  feature cache:', tag, flush=True)
                        return Case(**{field.name: saved[field.name] for field in fields(Case)})
        print(f'  preparing {tag}: {len(gallery)} gallery / {len(queries)} queries', flush=True)
        representation = GalleryFeatures(self.viewpoint_features).fit(self.features, self.labels, self.views, gallery)
        case = representation.transform(self.features, self.labels, self.views, queries, self.sift)
        if case.X.shape[1] != len(np.unique(self.labels[gallery])):
            raise AssertionError('Some gallery identities are missing from the candidate matrix')
        if case.X.shape[2] != len(self.feature_names):
            raise AssertionError('Unexpected gallery feature schema')
        np.savez_compressed(path, fingerprint=np.asarray(self.fingerprint),
                            viewpoint_features=np.asarray(self.viewpoint_features),
                            **{field.name: getattr(case, field.name) for field in fields(Case)})
        return case

    def training(self, pool, tag):
        cases = []
        for seed, mode, unseen in INNER:
            gallery, queries = split_pool(self.frame, self.features, pool, seed, mode, unseen)
            # All inner supervision and fitting is confined to the outer gallery.
            if not np.isin(np.r_[gallery, queries], pool).all():
                raise AssertionError('Outer query leaked into inner training')
            cases.append(self.case(gallery, queries, f'{tag}_inner_{seed}'))
        return cases


class RankSystem:
    def fit(self, cases, mlp_epochs=32):
        print('  fitting conditional identity rankers', flush=True)
        groups = np.concatenate([case.truth[case.known] for case in cases])
        weights = identity_weights(groups)
        rng, offset = np.random.default_rng(31027), 0
        X, y, pair_weights = [], [], []
        for case in cases:
            for row in np.flatnonzero(case.known):
                target = case.target[row]
                # Train against hard and random impostors, but score ALL identities
                # at inference. Ground-truth insertion is training-only supervision.
                hard = np.argsort(-case.X[row, :, 2])[:16]
                alternatives = np.delete(np.arange(len(case.names)), target)
                random = rng.choice(alternatives, min(8, len(alternatives)), replace=False)
                negatives = np.setdiff1d(np.union1d(hard, random), [target])
                chosen = np.r_[target, negatives]
                X.append(case.X[row, chosen])
                y.extend([1] + [0] * len(negatives))
                pair_weights.extend([weights[offset] * .5] + [weights[offset] * .5 / len(negatives)] * len(negatives))
                offset += 1
        pair_weights = np.asarray(pair_weights)
        pair_weights /= pair_weights.mean()
        self.hgb = HistGradientBoostingClassifier(max_iter=140, max_leaf_nodes=15,
                    min_samples_leaf=50, learning_rate=.05, l2_regularization=15,
                    early_stopping=False, random_state=31027)
        self.hgb.fit(np.concatenate(X), np.asarray(y), sample_weight=pair_weights)
        del X, y, pair_weights
        self.mlp = GeneralizedMLP(epochs=mlp_epochs).fit(cases)
        print('  fitting independent unseen-animal detector', flush=True)
        summary = np.concatenate([case.summary for case in cases])
        unseen = np.concatenate([~case.known for case in cases]).astype(int)
        groups = np.concatenate([case.truth for case in cases])
        self.novelty = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=7,
                    min_samples_leaf=40, learning_rate=.045, l2_regularization=20,
                    early_stopping=False, random_state=31031)
        self.novelty.fit(summary, unseen, sample_weight=identity_weights(groups, unseen.astype(bool)))
        self.diagnostics = self.mlp.diagnostics
        return self

    def predict(self, case):
        mlp = self.mlp.predict(case)
        hgb_parts = []
        for start in range(0, len(case.queries), 64):
            x = case.X[start:start + 64]
            p = self.hgb.predict_proba(x.reshape(-1, x.shape[-1]))[:, 1].reshape(x.shape[:2])
            # Binary pair probabilities are not a categorical distribution.
            # Normalize odds, not probabilities, before mixing with the MLP's
            # conditional softmax. This limits mass from many weak impostors.
            p = np.clip(p, 1e-6, 1 - 1e-6)
            odds = p / (1 - p)
            hgb_parts.append(odds / odds.sum(axis=1, keepdims=True))
        hgb = np.concatenate(hgb_parts)
        metric = case.X[:, :, 2] * 20
        metric -= metric.max(axis=1, keepdims=True)
        metric = np.exp(metric)
        metric /= metric.sum(axis=1, keepdims=True)
        unseen = np.clip(self.novelty.predict_proba(case.summary)[:, 1], 1e-7, 1 - 1e-7)
        result = {}
        for name, conditional in (('metric_reference', metric), ('hgb_reference', hgb),
                                  ('mlp_reference', mlp), ('hybrid', .5 * mlp + .5 * hgb)):
            result[name] = np.column_stack([conditional * (1 - unseen[:, None]), unseen])
            if not np.isfinite(result[name]).all() or not np.allclose(result[name].sum(axis=1), 1, atol=1e-5):
                raise ValueError('Invalid probabilities')
        return result, np.concatenate([case.names, np.asarray([UNKNOWN])]), unseen


def evaluate_case(case, probability, names, unseen_probability):
    order = np.argsort(-probability, axis=1)[:, :5]
    ranked = names[order]
    truth = np.where(case.known, case.truth, UNKNOWN)
    ap = ((ranked == truth[:, None]) / np.arange(1, ranked.shape[1] + 1)).sum(axis=1)
    def mean(mask):
        return float(ap[mask].mean()) if mask.any() else None
    macro = pd.DataFrame({'animal': case.truth, 'ap': ap}).groupby('animal').ap.mean().mean()
    metrics = {'map5': float(ap.mean()), 'known_map5': mean(case.known), 'unseen_map5': mean(~case.known),
               'identity_macro_map5': float(macro), 'rare_gallery_1_or_2_map5': mean(case.known & (case.gallery_count <= 2)),
               'without_same_view_map5': mean(case.known & ~case.same_view),
               'queries': len(ap), 'known_queries': int(case.known.sum()),
               'unseen_queries': int((~case.known).sum()), 'gallery_identities': len(case.names),
               'candidate_coverage_known': 1.,
               'novelty_brier': float(np.mean((unseen_probability - (~case.known)) ** 2))}
    # Separate identity ordering from insertion of the shared novelty class.
    known_order = np.argsort(-probability[:, :len(case.names)], axis=1)[:, :5]
    known_ap = ((case.names[known_order] == case.truth[:, None]) /
                np.arange(1, known_order.shape[1] + 1)).sum(axis=1)
    metrics['conditional_known_map5'] = float(known_ap[case.known].mean()) if case.known.any() else None
    return metrics, ap, ranked


def paired_interval(groups, delta):
    totals = pd.DataFrame({'group': groups, 'delta': delta}).groupby('group').delta.agg(['sum', 'size']).to_numpy()
    rng = np.random.default_rng(78031)
    draw = rng.integers(0, len(totals), size=(1000, len(totals)))
    bootstrap = totals[draw].sum(axis=1)
    return np.quantile(bootstrap[:, 0] / bootstrap[:, 1], [.025, .975]).tolist()


def validate_species(species, pool, builder, folder):
    result = {}
    for seed, mode in OUTER:
        name = f'{species}_{seed}_{mode}'
        path = folder / f'{name}_evaluation.npz'
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                if str(saved['fingerprint']) == builder.fingerprint:
                    result[str(seed)] = json.loads(str(saved['report']))
                    print('resumed validation:', name, result[str(seed)]['metrics'], flush=True)
                    continue
        gallery, queries = split_pool(builder.frame, builder.features, pool, seed, mode)
        print('\nOUTER', name, flush=True)
        training = builder.training(gallery, name)
        target = builder.case(gallery, queries, f'{name}_outer')
        # The actual fitted gallery sets in all inner simulations must exclude
        # every outer query, not just its ranking target or its group label.
        assert all(not np.intersect1d(np.r_[case.gallery, case.queries], queries).size for case in training)
        system = RankSystem().fit(training)
        probabilities, names, unseen = system.predict(target)
        metrics, ap = {}, {}
        for method, probability in probabilities.items():
            metrics[method], ap[method], _ = evaluate_case(target, probability, names, unseen)
        record = {'mode': mode, 'seed': seed, 'metrics': metrics, 'mlp': system.diagnostics,
                  'hybrid_minus_hgb_identity_bootstrap_95': paired_interval(target.truth, ap['hybrid'] - ap['hgb_reference'])}
        result[str(seed)] = record
        np.savez_compressed(path, fingerprint=np.asarray(builder.fingerprint), report=np.asarray(json.dumps(record)),
                            query=queries, groups=target.truth, hybrid_ap=ap['hybrid'], hgb_ap=ap['hgb_reference'])
        print('RESULT', name, json.dumps(record), flush=True)
    # One predeclared method, no activation/width/threshold search on these scores.
    development = [result[str(seed)] for seed, _ in OUTER[:2]]
    sealed = result[str(OUTER[2][0])]['metrics']
    gain = np.mean([r['metrics']['hybrid']['map5'] - max(r['metrics'][ref]['map5'] for ref in ('hgb_reference', 'metric_reference'))
                    for r in development])
    accepted = (gain >= .001 and sealed['hybrid']['map5'] >= max(sealed[ref]['map5'] for ref in ('hgb_reference', 'metric_reference')) - .001)
    for key in ('known_map5', 'unseen_map5'):
        if sealed['hybrid'][key] is not None and sealed['hgb_reference'][key] is not None:
            accepted &= sealed['hybrid'][key] >= sealed['hgb_reference'][key] - .005
    return {'outer': result, 'development_mean_gain': float(gain), 'hybrid_supported': bool(accepted)}


def check_submission(output, train, test):
    if list(output.columns) != ['id', 'predictions'] or not output.id.equals(test.id) or not output.id.is_unique:
        raise ValueError('Invalid submission IDs/schema')
    identities = train.set_index('identity').species.to_dict()
    for text, species in zip(output.predictions, test.species):
        tokens = text.split()
        if len(tokens) != 5 or len(set(tokens)) != 5:
            raise ValueError('Expected five unique labels')
        if any(token != UNKNOWN and identities.get(token) != species for token in tokens):
            raise ValueError('Invalid species/identity')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('inspect', 'validate', 'submit'), default='validate')
    parser.add_argument('--species', choices=('hyena', 'leopard'))
    args = parser.parse_args()
    train, test, frame, features = load()
    folder = ROOT / 'generalization_outputs'
    folder.mkdir(exist_ok=True)
    sift_paths = sorted((ROOT / 'sift_cache').glob('*.npz'))
    fingerprint = run_fingerprint(frame, features, sift_paths)
    report_path = folder / 'generalization_results.json'
    print('Experiment:', fingerprint, '\nApproved inputs: global descriptors, SIFT measurements, train identities, species, viewpoints.', flush=True)
    if args.mode == 'inspect':
        counts = train.groupby(['species', 'identity']).size()
        report = {'fingerprint': fingerprint, 'training_images': len(train), 'test_images': len(test),
                  'features': list(ALL_FEATURE_NAMES), 'sift_cache_files': len(sift_paths),
                  'species': {sp: {'images': int((train.species == sp).sum()), 'identities': int(len(counts.loc[sp])),
                                   'singleton_identities': int((counts.loc[sp] == 1).sum())} for sp in train.species.unique()},
                  'outer_splits': OUTER, 'inner_splits': INNER, 'training_run': False}
        write_json(folder / 'preflight.json', report)
        print(json.dumps(report, indent=2), flush=True)
        return
    species_list = (args.species,) if args.species else ('hyena', 'leopard')
    sift = SiftEvidence(ROOT, len(frame))
    builder = CaseBuilder(frame, features, sift, folder, fingerprint)
    if args.mode == 'validate':
        report = {'fingerprint': fingerprint, 'schema': SCHEMA, 'species': {},
                  'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
                                  'scipy': scipy.__version__, 'sklearn': sklearn.__version__},
                  'limits': ['These are new training-data simulations, not a prediction of Kaggle private MAP@5.',
                             'The final split is spent once inspected; do not tune repeatedly against it.',
                             'References use this same new feature system, not the legacy 0.8 submission.']}
        if report_path.exists():
            previous = json.loads(report_path.read_text())
            if previous['fingerprint'] == fingerprint:
                report['species'] = previous['species']
        for species in species_list:
            pool = np.flatnonzero(train.species.to_numpy() == species)
            report['species'][species] = validate_species(species, pool, builder, folder)
            write_json(report_path, report)
        print('\nSHARE THIS FILE:', report_path, flush=True)
        return
    if not report_path.exists():
        raise ValueError('Run --mode validate first and inspect its results')
    report = json.loads(report_path.read_text())
    if report['fingerprint'] != fingerprint:
        raise ValueError('Code/data changed after validation; revalidate before submitting')
    if set(report['species']) != {'hyena', 'leopard'}:
        raise ValueError('Validate both species before making a submission')
    if not all(r['hybrid_supported'] for r in report['species'].values()):
        print('No new submission: the fixed hybrid did not pass validation for both species. Share the report.', flush=True)
        return
    predictions = {}
    for species in ('hyena', 'leopard'):
        gallery = np.flatnonzero(train.species.to_numpy() == species)
        queries = len(train) + np.flatnonzero(test.species.to_numpy() == species)
        system = RankSystem().fit(builder.training(gallery, f'{species}_final'))
        case = builder.case(gallery, queries, f'{species}_test')
        probabilities, names, unseen = system.predict(case)
        # Ranking does not inspect test targets (which are absent).
        ranked = names[np.argsort(-probabilities['hybrid'], axis=1)[:, :5]]
        predictions.update(zip(frame.iloc[queries].id, [' '.join(row) for row in ranked]))
    output = test[['id']].copy()
    output['predictions'] = output.id.map(predictions)
    check_submission(output, train, test)
    destination = folder / 'submission_generalized_candidate.csv'
    output.to_csv(destination, index=False)
    print('Validated experimental candidate:', destination, '\nNo Kaggle score is claimed.', flush=True)


if __name__ == '__main__':
    main()
