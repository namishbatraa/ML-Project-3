"""Select a single tested candidate and check the competition CSV format."""
import json

import numpy as np
import pandas as pd

from wildlife import DATA, ROOT, load


def main():
    train, test, _, _ = load()
    variants = {'verified': '', 'descriptor pooling': '_vlad', 'test weighted': '_weighted'}
    candidates = {}
    for name, suffix in variants.items():
        scores = json.loads((ROOT / f'verified_results{suffix}.json').read_text())
        predictions = pd.read_csv(ROOT / f'submission_verified{suffix}.csv')
        assert predictions.id.equals(test.id)
        candidates[name] = scores, predictions

    chosen = {}
    labels = np.empty(len(test), dtype=object)
    for species in test.species.unique():
        reference = candidates['verified'][0][species]['selected']
        scores = {name: result[species]['selected'] for name, (result, _) in candidates.items()
                  if result[species]['use_verified']}
        eligible = {name: score for name, score in scores.items()
                    if score['grouped_map'] >= reference['grouped_map'] - .002
                    and score['audit_6300'] >= reference['audit_6300'] - .001
                    and score['audit_8881'] >= reference['audit_8881'] - .002}
        choice = max(eligible, key=lambda name: (eligible[name]['audit_6300'] + eligible[name]['audit_8881']) / 2)
        chosen[species] = {'model': choice, **scores[choice]}
        mask = test.species == species
        labels[mask] = candidates[choice][1].loc[mask, 'predictions']

    submission = test[['id']].assign(predictions=labels)
    sample = pd.read_csv(DATA / 'reid_student_data_main/sample_submission.csv')
    assert submission.columns.equals(sample.columns)
    assert submission.id.equals(sample.id) and submission.id.is_unique
    species_map = train.set_index('identity').species.to_dict()
    for prediction, species in zip(submission.predictions, test.species):
        names = prediction.split()
        assert len(names) == len(set(names)) == 5
        assert all(name == 'new_individual' or species_map.get(name) == species for name in names)

    old = pd.read_csv(ROOT / 'submission_best.csv')
    report = {'selected': chosen, 'rows': len(submission), 'hidden_map': None,
              'rank_one_changes': int((old.predictions.str.split().str[0] != submission.predictions.str.split().str[0]).sum())}
    for metric, count in [('grouped_map', 'grouped_queries'), ('audit_6300', 'audit_6300_queries'),
                          ('audit_8881', 'audit_8881_queries')]:
        report[metric] = float(np.average([value[metric] for value in chosen.values()],
                                         weights=[value[count] for value in chosen.values()]))
    submission.to_csv(ROOT / 'submission_private_candidate.csv', index=False)
    (ROOT / 'private_candidate_results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
