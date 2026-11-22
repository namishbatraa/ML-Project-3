"""Generate a candidate using the previous 33-feature MLP + RF pipeline.

This is an experimental candidate explicitly requested by the user; prior
validation did not establish that it beats MLP-only or the team submission.
"""
import hashlib
import json
import numpy as np

from generalized_features import SiftEvidence
from generalized_reid import check_submission, run_fingerprint, write_json
from mlp_rf_experiment import MLPAndNovelty, fit_calibrator
from nested_reid_experiment import MemoryCaseBuilder, calibration_inputs, CALIBRATION_BLEND
from rf_identity_experiment import fit_forest, forest_conditional, model_probabilities
from wildlife import ROOT, load

# Hyena 25% is an explicitly fixed mixture, not the development-selected 0%.
# Leopard 50% was development-selected but failed viewpoint confirmation.
RF_WEIGHTS = {'hyena': .25, 'leopard': .50}


def main():
    train, test, frame, features = load()
    folder = ROOT / 'generalization_outputs' / 'previous_mlp_rf_submission'
    folder.mkdir(parents=True, exist_ok=True)
    signature = run_fingerprint(frame, features, sorted((ROOT/'sift_cache').glob('*.npz')))
    for name in ('submit_previous_mlp_rf.py', 'mlp_rf_experiment.py',
                 'rf_identity_experiment.py', 'nested_reid_experiment.py'):
        signature = hashlib.sha256(signature.encode()+(ROOT/name).read_bytes()).hexdigest()
    builder = MemoryCaseBuilder(frame, features, SiftEvidence(ROOT, len(frame)), folder, signature)
    predictions = {}
    info = {'fingerprint': signature, 'rf_identity_weights': RF_WEIGHTS,
            'features': '33 original identity features',
            'novelty': 'separate RF novelty detector and 25% RF calibration blend',
            'limits': ['Hyena 25% RF is a fixed mixture; earlier development selected 0% RF.',
                       'Leopard 50% RF was selected in development but failed viewpoint confirmation.',
                       'No verified Kaggle score for this candidate.',
                       'No test labels or existing team CSV predictions used.'], 'species': {}}
    for species in ('hyena', 'leopard'):
        gallery = np.flatnonzero(train.species.to_numpy() == species)
        queries = len(train) + np.flatnonzero(test.species.to_numpy() == species)
        print('\nFINAL PREVIOUS MLP + RF:', species, 'RF weight', RF_WEIGHTS[species], flush=True)
        calibrator, sources = fit_calibrator(builder, gallery, species+'_final')
        cases = builder.training(gallery, species+'_final_full')
        if any(np.intersect1d(np.r_[c.gallery, c.queries], queries).size for c in cases):
            raise ValueError('Test rows entered supervised training episodes')
        model = MLPAndNovelty().fit(cases)
        forest = fit_forest(cases)
        del cases
        case = builder.case(gallery, queries, species+'_test')
        base = model.predict(case)
        calibrated = calibrator.predict_proba(calibration_inputs(case, base))[:, 1]
        novelty = (1-CALIBRATION_BLEND)*base[:, -1] + CALIBRATION_BLEND*calibrated
        conditional = base[:, :-1]/(1-base[:, -1, None])
        fraction = RF_WEIGHTS[species]
        conditional = (1-fraction)*conditional + fraction*forest_conditional(forest, case)
        probability = model_probabilities(conditional, novelty)
        names = np.concatenate([case.names, np.array(['new_individual'])])
        ranks = names[np.argsort(-probability, axis=1)[:, :5]]
        predictions.update(zip(frame.iloc[queries].id, [' '.join(row) for row in ranks]))
        info['species'][species] = {'gallery': len(gallery), 'queries': len(queries),
                                   'calibration_sources': sources,
                                   'mlp_diagnostics': model.mlp.diagnostics}
    output = test[['id']].copy()
    output['predictions'] = output.id.map(predictions)
    check_submission(output, train, test)
    destination = folder / 'submission_previous_mlp_rf.csv'
    temporary = destination.with_suffix('.csv.tmp')
    output.to_csv(temporary, index=False)
    temporary.replace(destination)
    info['submission_sha256'] = hashlib.sha256(destination.read_bytes()).hexdigest()
    write_json(folder / 'submission_metadata.json', info)
    print('SUBMISSION FILE:', destination, flush=True)
    print('METADATA FILE:', folder / 'submission_metadata.json', flush=True)


if __name__ == '__main__':
    main()
