"""Paired 33/53-feature evaluation of old and joint MLP + RF."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from generalized_features import GalleryFeatures, SiftEvidence
from generalized_reid import paired_interval, run_fingerprint, write_json
from joint_rf_comparison import run_split
from nested_reid_experiment import MemoryCaseBuilder
from wildlife import ROOT, load

DEVELOPMENT = ((120067, 'random'), (120071, 'burst'), (120111, 'view'))
CONFIRMATION = ((120181, 'random'), (120191, 'burst'), (120193, 'view'))
MODELS = ('old_rf25', 'old_rf50', 'joint_rf25', 'joint_rf50',
          'joint_rf25_shared_novelty', 'joint_rf50_shared_novelty')


class ViewMemoryBuilder(MemoryCaseBuilder):
    def case(self, gallery, queries, tag):
        print(f'  preparing {tag}: {len(gallery)} gallery / {len(queries)} queries, '
              f'{len(self.feature_names)} features (memory only)', flush=True)
        case = GalleryFeatures(self.viewpoint_features).fit(
            self.features, self.labels, self.views, gallery).transform(
            self.features, self.labels, self.views, queries, self.sift)
        if case.X.shape[1] != len(np.unique(self.labels[gallery])) or case.X.shape[2] != len(self.feature_names):
            raise ValueError('Unexpected feature dimensions')
        return case


def paired(species, pool, seed, mode, builders, folders):
    results = {key: run_split(species, pool, seed, mode, builders[key], folders[key])
               for key in ('33', '53')}
    tag = f'{species}_{seed}_{mode}'
    frames = {key: pd.read_csv(folders[key] / f'{tag}_queries.csv', dtype={'id': str, 'identity': str})
              for key in ('33', '53')}
    left, right = frames['33'], frames['53']
    if not left.id.is_unique or not right.id.is_unique:
        raise ValueError('Duplicate query IDs')
    joined = left.merge(right, on=['id', 'identity'], suffixes=('_33', '_53'), validate='one_to_one')
    if len(joined) != len(left) or len(joined) != len(right):
        raise ValueError('Feature variants use different query IDs or labels')
    for col in ('known', 'gallery_count', 'same_view'):
        if not np.array_equal(joined[col+'_33'].to_numpy(), joined[col+'_53'].to_numpy()):
            raise ValueError('Feature variants use different gallery/query information: '+col)
    comparisons = {}
    for model in MODELS:
        delta = joined[model+'_ap_53'].to_numpy() - joined[model+'_ap_33'].to_numpy()
        comparisons[model] = {'delta_map5': float(delta.mean()),
            'paired_identity_bootstrap_delta_95': paired_interval(joined.identity.to_numpy(), delta),
            'wins': int((delta > 1e-12).sum()), 'losses': int((delta < -1e-12).sum())}
    return {'seed': seed, 'mode': mode, 'metrics_33': results['33']['metrics'],
            'metrics_53': results['53']['metrics'], 'paired_53_vs_33': comparisons}


def check(records, model):
    gains, failures = [], []
    for r in records:
        base, trial = r['metrics_33'][model], r['metrics_53'][model]
        gains.append(trial['map5']-base['map5'])
        for key, tolerance in (('map5', .002), ('known_map5', .005), ('unseen_map5', .005),
                               ('rare_gallery_1_or_2_map5', .01), ('without_same_view_map5', .01)):
            if base[key] is not None and trial[key] is not None and trial[key] < base[key]-tolerance:
                failures.append(r['mode']+':'+key)
    mean = float(np.mean(gains))
    return {'mean_gain': mean, 'guard_failures': failures,
            'eligible': bool(mean >= .001 and not failures)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=('hyena', 'leopard'))
    args = parser.parse_args()
    train, _, frame, features = load()
    folder = ROOT / 'generalization_outputs' / 'viewpoint_joint_rf'
    folder.mkdir(parents=True, exist_ok=True)
    fingerprint = run_fingerprint(frame, features, sorted((ROOT/'sift_cache').glob('*.npz')))
    for name in ('viewpoint_joint_rf_comparison.py', 'joint_rf_comparison.py', 'joint_mlp.py',
                 'mlp_rf_experiment.py', 'rf_identity_experiment.py', 'nested_reid_experiment.py'):
        fingerprint = hashlib.sha256(fingerprint.encode() + (ROOT/name).read_bytes()).hexdigest()
    sift = SiftEvidence(ROOT, len(frame))
    folders = {key: folder/key for key in ('33', '53')}
    for path in folders.values():
        path.mkdir(parents=True, exist_ok=True)
    builders = {key: ViewMemoryBuilder(frame, features, sift, folders[key], fingerprint+'_'+key,
                                      viewpoint_features=(key == '53')) for key in folders}
    report_path = folder / 'viewpoint_joint_rf_results.json'
    report = {'fingerprint': fingerprint, 'species': {}, 'development': DEVELOPMENT,
              'confirmation': CONFIRMATION, 'models': MODELS, 'limits': [
        '33 and 53 feature variants are separately trained on identical gallery/query splits.',
        'Each feature variant has its own fitted novelty model and calibration; the full-pipeline comparison is not an identity-only ablation.',
        'Shared novelty means shared within each schema between old and joint identity rankers, not shared between 33 and 53 schemas.',
        'Previously inspected development splits; new confirmation resplits use the same dataset.',
        'No hidden labels, uploaded submission labels, or Kaggle score used; no submission produced.',
        'No exact view can include missing viewpoint metadata.',
        'Uses supplied features and approved NumPy, pandas, SciPy and scikit-learn.']}
    if report_path.exists():
        old = json.loads(report_path.read_text())
        if old.get('fingerprint') == fingerprint:
            report['species'] = old['species']
    for species in ((args.species,) if args.species else ('hyena', 'leopard')):
        pool = np.flatnonzero(train.species.to_numpy() == species)
        dev = [paired(species, pool, seed, mode, builders, folders) for seed, mode in DEVELOPMENT]
        candidates = {model: check(dev, model) for model in MODELS}
        eligible = [model for model in MODELS if candidates[model]['eligible']]
        choice = max(eligible, key=lambda model: candidates[model]['mean_gain']) if eligible else None
        selection = {'variant': choice, 'candidates': candidates, 'uses_confirmation': False}
        lock = {'fingerprint': fingerprint, 'selection': selection}
        lock_path = folder / f'{species}_locked.json'
        if lock_path.exists():
            previous = json.loads(lock_path.read_text())
            if previous.get('fingerprint') == fingerprint and previous != lock:
                raise ValueError('Locked selection changed')
        write_json(lock_path, lock)
        print('LOCKED:', species, selection['variant'], flush=True)
        report['species'][species] = {'development': dev, 'selection': selection, 'confirmation': []}
        write_json(report_path, report)
        confirmation = []
        for seed, mode in CONFIRMATION:
            confirmation.append(paired(species, pool, seed, mode, builders, folders))
            report['species'][species]['confirmation'] = confirmation
            write_json(report_path, report)
        checked = check(confirmation, choice) if choice else None
        report['species'][species].update(confirmation_check=checked,
                                         accepted=bool(checked and checked['eligible']))
        write_json(report_path, report)
    print('SHARE THIS FILE:', report_path, flush=True)


if __name__ == '__main__':
    main()
