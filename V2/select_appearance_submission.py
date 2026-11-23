"""Choose one competition CSV using the grouped development and appearance checks."""
import json

import numpy as np
import pandas as pd

from wildlife import DATA, ROOT, load


def main():
    train, test, _, _ = load()
    previous = pd.read_csv(ROOT / 'submission_private_candidate.csv')
    predictions = previous.copy()
    baseline = json.loads((ROOT / 'private_candidate_results.json').read_text())
    audit = json.loads((ROOT / 'appearance_stress_results.json').read_text())
    candidates = {
        'appearance': json.loads((ROOT / 'engineered_results.json').read_text()),
        'gallery': json.loads((ROOT / 'engineered_results_gallery.json').read_text()),
    }
    domain = json.loads((ROOT / 'appearance_training_results.json').read_text())
    selections = {}
    for species, stress in audit.items():
        candidate = candidates[stress['variant']]
        use_new = (stress['development_gate_passed']
                   and stress['engineered_map'] >= stress['previous_map'] - .002)
        reference = baseline['selected'][species]
        scores = candidate['species'][species]['selected'] if use_new else reference
        source = stress['variant'] if use_new else 'previous'
        holdout = stress['engineered_map'] if use_new else stress['previous_map']
        submission = candidate['recommendation'] if use_new else baseline.get('recommendation', 'submission_private_candidate.csv')
        if (species == 'leopard' and domain['appearance_holdout'] > holdout + .002
                and domain['audit_6300'] >= reference['audit_6300'] - .005
                and domain['audit_8881'] >= reference['audit_8881'] - .004
                and domain['grouped_map'] >= reference['grouped_map'] - .004):
            source = 'grouped appearance training'
            holdout = domain['appearance_holdout']
            scores = domain
            submission = 'submission_appearance_training_trial.csv'
        if source != 'previous':
            trial_predictions = pd.read_csv(ROOT / submission)
            assert trial_predictions.id.equals(test.id)
            mask = test.species == species
            predictions.loc[mask, 'predictions'] = trial_predictions.loc[mask, 'predictions']
        selections[species] = {'source': source, 'scores': scores, 'appearance_holdout': holdout}

    sample = pd.read_csv(DATA / 'reid_student_data_main/sample_submission.csv')
    assert predictions.id.equals(test.id) and predictions.columns.equals(sample.columns)
    assert predictions.id.is_unique and predictions.predictions.notna().all()
    species_map = train.set_index('identity').species.to_dict()
    for labels, species in zip(predictions.predictions.str.split(), test.species):
        assert len(labels) == len(set(labels)) == 5
        assert all(label == 'new_individual' or species_map.get(label) == species for label in labels)
    changed = not predictions.equals(previous)
    name = 'submission_feature_pipeline.csv' if changed else 'submission_private_candidate.csv'
    if changed:
        predictions.to_csv(ROOT / name, index=False)

    report = {'recommendation': name, 'test_rows': len(predictions), 'species': selections,
              'rank_one_changes': int((predictions.predictions.str.split().str[0] != previous.predictions.str.split().str[0]).sum())}
    for score, count in [('grouped_map', 'grouped_queries'), ('audit_6300', 'audit_6300_queries'),
                         ('audit_8881', 'audit_8881_queries')]:
        report[score] = float(np.average([item['scores'][score] for item in selections.values()],
                                         weights=[item['scores'][count] for item in selections.values()]))
    stress_sizes = [audit[species]['queries'] for species in selections]
    report['appearance_holdout'] = float(np.average([s['appearance_holdout'] for s in selections.values()], weights=stress_sizes))
    report['previous_appearance_holdout'] = float(np.average([audit[s]['previous_map'] for s in selections], weights=stress_sizes))
    (ROOT / 'feature_pipeline_results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
