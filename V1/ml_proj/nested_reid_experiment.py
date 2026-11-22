"""Nested novelty calibration with no large intermediate feature caches."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from generalized_features import GalleryFeatures, SiftEvidence, split_pool
from generalized_reid import CaseBuilder, RankSystem, evaluate_case, paired_interval, run_fingerprint, write_json
from wildlife import ROOT, load

OUTER = ((120067, 'random'), (120071, 'burst'), (120101, 'view'))
CALIBRATION = ((83501, 'random', .20), (83507, 'burst', .25))
CALIBRATION_BLEND = .25


class MemoryCaseBuilder(CaseBuilder):
    """Keep cases in memory; do not write hundreds of MB of feature caches."""
    def case(self, gallery, queries, tag):
        print(f'  preparing {tag}: {len(gallery)} gallery / {len(queries)} queries (memory only)', flush=True)
        case = GalleryFeatures().fit(self.features, self.labels, self.views, gallery).transform(
            self.features, self.labels, self.views, queries, self.sift)
        if case.X.shape[1] != len(np.unique(self.labels[gallery])) or case.X.shape[2] != len(self.feature_names):
            raise ValueError('Unexpected candidate feature dimensions')
        return case


def calibration_inputs(case, probability):
    novelty = np.clip(probability[:, -1], 1e-7, 1 - 1e-7)
    conditional = probability[:, :-1] / (1 - novelty[:, None])
    top = np.sort(conditional, axis=1)[:, -2:]
    entropy = -(conditional * np.log(np.maximum(conditional, 1e-12))).sum(axis=1)
    # Drop absolute gallery and identity counts, which differed substantially in
    # the earlier calibration experiment. Retain the missing-view indicator.
    inputs = np.column_stack([case.summary[:, :-3], case.summary[:, -1],
                              np.log(novelty / (1 - novelty)), top[:, -1], top[:, -2],
                              top[:, -1] - top[:, -2], entropy])
    if not np.isfinite(inputs).all():
        raise ValueError('Nonfinite calibration features')
    return inputs


def adjust(probability, novelty):
    old = probability[:, -1]
    new = np.clip(novelty, 1e-7, 1 - 1e-7)
    result = probability.copy()
    result[:, :-1] *= ((1 - new) / (1 - old))[:, None]
    result[:, -1] = new
    if not np.allclose(result.sum(axis=1), 1, atol=1e-5):
        raise ValueError('Invalid adjusted probabilities')
    return result


def fit_nested(builder, pool, tag):
    inputs, targets, galleries = [], [], []
    for seed, mode, unseen in CALIBRATION:
        gallery, queries = split_pool(builder.frame, builder.features, pool, seed, mode, unseen)
        if np.intersect1d(gallery, queries).size:
            raise ValueError('Calibration gallery and queries overlap')
        training = builder.training(gallery, f'{tag}_cal_{seed}')
        if any(np.intersect1d(np.r_[case.gallery, case.queries], queries).size for case in training):
            raise ValueError('Calibration queries leaked into source training')
        print('  fitting source rankers for', mode, flush=True)
        source = RankSystem().fit(training)
        del training
        case = builder.case(gallery, queries, f'{tag}_cal_{seed}_query')
        posterior, _, _ = source.predict(case)
        inputs.append(calibration_inputs(case, posterior['hybrid']))
        targets.append((~case.known).astype(int))
        galleries.append({'mode': mode, 'gallery_images': len(gallery), 'query_images': len(queries),
                          'known_queries': int(case.known.sum()), 'unseen_queries': int((~case.known).sum())})
        del source, case, posterior
    y = np.concatenate(targets)
    if len(np.unique(y)) != 2:
        raise ValueError('Calibration requires both known and unseen queries')
    # Regularized, fixed in advance. The small blend limits an unvalidated shift.
    calibrator = make_pipeline(StandardScaler(), LogisticRegression(C=.05, max_iter=1000, random_state=1941))
    calibrator.fit(np.concatenate(inputs), y)
    print('  fitting final rankers on the full outer gallery', flush=True)
    system = RankSystem().fit(builder.training(pool, tag + '_full'))
    return system, calibrator, galleries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=('hyena', 'leopard'))
    args = parser.parse_args()
    train, _, frame, features = load()
    folder = ROOT / 'generalization_outputs' / 'nested_reid'
    folder.mkdir(parents=True, exist_ok=True)
    paths = sorted((ROOT / 'sift_cache').glob('*.npz'))
    fingerprint = hashlib.sha256((run_fingerprint(frame, features, paths) +
                                  hashlib.sha256(Path(__file__).read_bytes()).hexdigest()).encode()).hexdigest()
    builder = MemoryCaseBuilder(frame, features, SiftEvidence(ROOT, len(frame)), folder, fingerprint)
    report_path = folder / 'nested_reid_results.json'
    report = {'fingerprint': fingerprint, 'species': {}, 'splits': OUTER,
              'calibration_splits': CALIBRATION, 'calibration_blend': CALIBRATION_BLEND,
              'limitations': ['No test labels or prior submission predictions are used.',
                              'Source calibration galleries are closer in size but still smaller than the final gallery.',
                              'Repeated query identities across calibration splits may reduce effective sample size.',
                              'Same dataset across splits; 120101 is a new resplit, not an independent external test.',
                              'Calibration blend is predeclared and not selected on confirmation.',
                              'A better validation score does not guarantee a better Kaggle score.']}
    if report_path.exists():
        previous = json.loads(report_path.read_text())
        if previous.get('fingerprint') == fingerprint:
            report['species'] = previous['species']
    for species in ((args.species,) if args.species else ('hyena', 'leopard')):
        pool = np.flatnonzero(train.species.to_numpy() == species)
        records = {}
        for seed, mode in OUTER:
            tag = f'{species}_{seed}_{mode}'
            result_path = folder / f'{tag}_result.json'
            if result_path.exists():
                saved = json.loads(result_path.read_text())
                if saved.get('fingerprint') == fingerprint:
                    records[mode] = saved['result']
                    report['species'][species] = records
                    write_json(report_path, report)
                    print('Resumed:', tag, flush=True)
                    continue
            gallery, queries = split_pool(frame, features, pool, seed, mode)
            if np.intersect1d(gallery, queries).size:
                raise ValueError('Outer gallery and queries overlap')
            print('\nNESTED EXPERIMENT', tag, flush=True)
            system, calibrator, sources = fit_nested(builder, gallery, tag)
            case = builder.case(gallery, queries, tag + '_outer')
            posterior, names, _ = system.predict(case)
            original = posterior['hybrid']
            predicted = calibrator.predict_proba(calibration_inputs(case, original))[:, 1]
            novelty = (1 - CALIBRATION_BLEND) * original[:, -1] + CALIBRATION_BLEND * predicted
            changed = adjust(original, novelty)
            old_metrics, old_ap, old_rank = evaluate_case(case, original, names, original[:, -1])
            new_metrics, new_ap, new_rank = evaluate_case(case, changed, names, novelty)
            delta = new_ap - old_ap
            known = case.known
            diagnostics = {'known_original_top1_new': int(((old_rank[:, 0] == 'new_individual') & known).sum()),
                           'known_adjusted_top1_new': int(((new_rank[:, 0] == 'new_individual') & known).sum()),
                           'unseen_original_top1_new': int(((old_rank[:, 0] == 'new_individual') & ~known).sum()),
                           'unseen_adjusted_top1_new': int(((new_rank[:, 0] == 'new_individual') & ~known).sum())}
            records[mode] = {'seed': seed, 'original_novelty': old_metrics, 'adjusted_novelty': new_metrics,
                             'delta_map5': new_metrics['map5'] - old_metrics['map5'],
                             'paired_identity_bootstrap_delta_95': paired_interval(case.truth, delta),
                             'wins': int((delta > 1e-12).sum()), 'losses': int((delta < -1e-12).sum()),
                             'diagnostics': diagnostics, 'calibration_sources': sources,
                             'outer_gallery_images': len(gallery)}
            per_query = pd.DataFrame({'id': frame.iloc[queries].id.to_numpy(), 'identity': case.truth,
                'known': known, 'gallery_count': case.gallery_count, 'same_view': case.same_view,
                'original_top1': old_rank[:, 0], 'adjusted_top1': new_rank[:, 0],
                'original_ap': old_ap, 'adjusted_ap': new_ap,
                'original_novelty': original[:, -1], 'adjusted_novelty': novelty})
            per_query.to_csv(folder / f'{tag}_query_diagnostics.csv', index=False)
            write_json(result_path, {'fingerprint': fingerprint, 'result': records[mode]})
            report['species'][species] = records
            write_json(report_path, report)
            print('RESULT', tag, json.dumps(records[mode]), flush=True)
    print('SHARE THIS FILE:', report_path, flush=True)


if __name__ == '__main__':
    main()
