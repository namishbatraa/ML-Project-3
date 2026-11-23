"""Apply novelty recalibration only when a hyena lacks a strong gallery match."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from appearance_stress import stress_features, stress_split
from compare_original_audit import training_cases
from listwise_mlp import CandidateMLP
from novelty_gate import (BASE, build_cases, new_estimator, new_posterior, predict_oof,
                          query_summary)
from pose_rank_pipeline import density, read, verify_submission
from run_listwise import CALIBRATION, CONFIRMATION
from sighting_consensus import test_scores, validation_data
from verify_query_rank import PairEvidence, blocks, evaluate
from wildlife import ROOT, load


SPECIES = 'hyena'
# Use half of the auxiliary correction and leave stronger gallery matches
# intact. These settings are frozen before checking the fresh split.
BLEND = .50
GALLERY_CONFIDENCE = .65
FRESH = 69761


def adjust(mass, names, novelty, measurements):
    weight = measurements[:, 0] < GALLERY_CONFIDENCE
    unknown = np.searchsorted(names, 'new_individual')
    support = np.where(weight, novelty, mass[:, unknown])
    return new_posterior(mass, names, support, BLEND)


def metrics(data, mass, revised, names, query_info):
    old, _ = evaluate(data, mass, names)
    new, _ = evaluate(data, revised, names)
    novel = query_info['y']
    return {'queries': len(old), 'baseline': float(old.mean()), 'new': float(new.mean()),
            'baseline_known': float(old[~novel].mean()), 'new_known': float(new[~novel].mean()),
            'baseline_unseen': float(old[novel].mean()), 'new_unseen': float(new[novel].mean()),
            'improved_queries': int((new > old).sum()), 'worsened_queries': int((new < old).sum())}


def fresh_audit(train, frame, x, fitting):
    folder = ROOT / 'novelty_cache'
    audit_file = folder / f'hyena_fresh_{FRESH}.npz'
    info_file = folder / f'hyena_fresh_{FRESH}_info.npz'
    predictions = folder / f'hyena_fresh_{FRESH}_oof.npz'
    raw = np.load(ROOT / 'cosine.npy', mmap_mode='r')
    gallery, queries = stress_split(train, SPECIES, raw, seed=FRESH)
    if audit_file.exists() and info_file.exists():
        data, info = read(audit_file), read(info_file)
    else:
        _, _, data, neighbors, links = stress_features(train, frame, x, SPECIES, seed=FRESH)
        data = {**data, 'neighbors': neighbors, 'links': links}
        extractor = PairEvidence(frame, SPECIES)
        quality = np.stack([np.log1p(np.linalg.norm(x, axis=1)), x.mean(axis=1), x.std(axis=1)], axis=1)
        values = query_summary(extractor, gallery, queries, quality)
        groups = frame.identity.to_numpy()[queries].astype(str)
        actual = ~np.isin(groups, frame.identity.to_numpy()[gallery])
        info = {'X': values, 'y': actual, 'groups': groups, 'queries': queries}
        np.savez_compressed(audit_file, **data)
        np.savez_compressed(info_file, **info)
        print('Fresh appearance split', FRESH, len(queries), 'queries ready', flush=True)
    assert np.array_equal(info['queries'], data['query'][blocks(data)[:-1]])
    if predictions.exists():
        saved = read(predictions)
        return data, info, saved['baseline'], saved['novelty']
    _, development, _, weight = training_cases(SPECIES)
    baseline, novelty = np.zeros(len(data['y'])), np.zeros(len(info['X']))
    for fold, (_, validation) in enumerate(GroupKFold(4).split(data['X'], data['y'], data['groups']), 1):
        excluded = np.unique(data['groups'][validation])
        keep = ~np.isin(development['groups'], excluded)
        train_rows = {key: value[keep] for key, value in development.items()}
        test_rows = {key: data[key][validation] for key in ('X', 'query', 'names', 'y', 'groups')}
        baseline[validation] = CandidateMLP(seed=110 + fold).fit(train_rows, weight[keep]).predict(test_rows)
        keep_novelty = ~np.isin(fitting['groups'], excluded)
        heldout = np.isin(info['groups'], excluded)
        learner = new_estimator().fit(fitting['X'][keep_novelty], fitting['y'][keep_novelty])
        novelty[heldout] = learner.predict_proba(info['X'][heldout])[:, 1]
        print('Fresh holdout paired fold', fold, '/4', flush=True)
    np.savez_compressed(predictions, baseline=baseline, novelty=novelty)
    return data, info, baseline, novelty


def main():
    train, test, frame, x = load()
    cases = build_cases(train, frame, x, SPECIES)
    parts = [m for seed, m in cases.items() if seed not in (CALIBRATION, CONFIRMATION, 'test')]
    fitting = {key: np.concatenate([part[key] for part in parts]) for key in ('X', 'y', 'groups')}
    summary = {}
    for seed in (CALIBRATION, CONFIRMATION):
        data, mass, names, _, _ = validation_data(train, frame, x, SPECIES, seed, 1.)
        current = cases[seed]
        assert np.array_equal(current['queries'], data['query'][blocks(data)[:-1]])
        novelty = predict_oof(SPECIES, seed, data, fitting, current)
        summary[seed] = metrics(data, mass, adjust(mass, names, novelty, current['X']), names, current)
        print(seed, summary[seed], flush=True)

    data, info, baseline, novelty = fresh_audit(train, frame, x, fitting)
    mass, names = density(data, baseline, data['neighbors'], data['links'])
    summary[FRESH] = metrics(data, mass, adjust(mass, names, novelty, info['X']), names, info)
    print(FRESH, summary[FRESH], flush=True)
    accepted = all(value['new'] > value['baseline'] + .001 for value in summary.values())
    output = pd.read_csv(ROOT / BASE)
    path = BASE
    changed = 0
    if accepted:
        target, mass, names, _, _ = test_scores(SPECIES, frame, 1.)
        queries = target['query'][blocks(target)[:-1]]
        assert np.array_equal(queries, cases['test']['queries'])
        novelty = new_estimator().fit(fitting['X'], fitting['y']).predict_proba(cases['test']['X'])[:, 1]
        _, before = evaluate(target, mass, names)
        expected = output.set_index('id').loc[frame.iloc[queries].id, 'predictions'].to_numpy()
        assert np.array_equal(expected, np.array([' '.join(row) for row in before]))
        _, ranks = evaluate(target, adjust(mass, names, novelty, cases['test']['X']), names)
        replacements = pd.Series([' '.join(row) for row in ranks], index=frame.iloc[queries].id)
        mask = test.species == SPECIES
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(replacements)
        path = 'submission_uncertain_novelty.csv'
        changed = int((ranks[:, 0] != before[:, 0]).sum())
    verify_submission(output, test, train)
    if accepted:
        output.to_csv(ROOT / path, index=False)
    result = {'recommendation': path, 'gate_selected': accepted, 'test_rows': len(output),
              'hyena_first_predictions_changed': changed, 'hyena_splits': summary}
    leopard = json.loads((ROOT / 'sighting_consensus_results.json').read_text())['species']['leopard']
    for seed, key in [(CALIBRATION, 'first_trial'), (CONFIRMATION, 'second_trial')]:
        a = summary[seed]
        b = leopard[key]
        count = a['queries'] + b['queries']
        result[f'combined_{seed}'] = {'queries': count,
            'baseline': (a['baseline'] * a['queries'] + b['map5'] * b['queries']) / count,
            'selected': ((a['new'] if accepted else a['baseline']) * a['queries'] + b['map5'] * b['queries']) / count}
    (ROOT / 'uncertain_novelty_results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
