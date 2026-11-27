"""Confirm hard-example training on a fresh hyena viewpoint holdout."""
import json

import numpy as np
from sklearn.model_selection import GroupKFold

from compare_original_audit import training_cases
from hard_example_training import FOLDER, SCENARIOS, hard_split, mix_order, prepare_case
from known_identity_head import novelty_fitting, score
from listwise_mlp import CandidateMLP
from novelty_gate import new_estimator, query_summary
from pose_rank_pipeline import combine, density, read
from uncertain_novelty import adjust
from verify_query_rank import PairEvidence, blocks
from wildlife import ROOT, load


SPECIES = 'hyena'
FRESH_SEED = 90131


def held_out_models(train, frame, features, gallery, queries, data, path):
    assert np.array_equal(queries, data['query'][blocks(data)[:-1]])
    if path.exists():
        saved = read(path)
        old, new, unseen, measurements = [saved[key] for key in ('old', 'new', 'unseen', 'measurements')]
    else:
        view_quality = np.stack([np.log1p(np.linalg.norm(features, axis=1)), features.mean(axis=1),
                                 features.std(axis=1)], axis=1)
        measurements = query_summary(PairEvidence(frame, SPECIES), gallery, queries, view_quality)
        _, fit_novelty = novelty_fitting(train, frame, features)
        _, base, _, weights = training_cases(SPECIES)
        scenarios = [prepare_case(train, frame, features, SPECIES, seed, scenario) for seed, scenario in SCENARIOS]
        expanded = combine([base, *scenarios])
        expanded_weights = np.r_[weights, np.full(len(scenarios[0]['y']), .80), np.full(len(scenarios[1]['y']), .65)]
        old = np.zeros(len(data['y']))
        new = np.zeros_like(old)
        unseen = np.zeros(len(queries))
        groups = data['groups'][blocks(data)[:-1]]
        for fold, (_, validation) in enumerate(GroupKFold(4).split(data['X'], data['y'], data['groups']), 1):
            excluded = np.unique(data['groups'][validation])
            target = {key: data[key][validation] for key in ('X', 'query', 'names', 'groups', 'y')}
            for p, training, source_weights in [(old, base, weights), (new, expanded, expanded_weights)]:
                keep = ~np.isin(training['groups'], excluded)
                fit = {key: array[keep] for key, array in training.items()}
                net = CandidateMLP(seed=110 + fold).fit(fit, source_weights[keep])
                p[validation] = net.predict(target)
            keep = ~np.isin(fit_novelty['groups'], excluded)
            checking = np.isin(groups, excluded)
            detector = new_estimator().fit(fit_novelty['X'][keep], fit_novelty['y'][keep])
            unseen[checking] = detector.predict_proba(measurements[checking])[:, 1]
            print('Fresh viewpoint holdout fold', fold, '/4 verified', flush=True)
        np.savez_compressed(path, old=old, new=new, unseen=unseen, measurements=measurements)
    return old, new, unseen, measurements


def main():
    FOLDER.mkdir(exist_ok=True)
    train, _, frame, features = load()
    trial = json.loads((ROOT / 'hard_examples_results_hyena.json').read_text())['species'][SPECIES]
    if not trial['selected']:
        return
    data = prepare_case(train, frame, features, SPECIES, FRESH_SEED, 'view')
    gallery, queries = hard_split(train, frame, SPECIES, FRESH_SEED, 'view')
    path = FOLDER / f'hyena_fresh_{FRESH_SEED}_probabilities.npz'
    old, new, unseen, measurements = held_out_models(train, frame, features, gallery, queries, data, path)
    a, a_names = density(data, old, data['neighbors'], data['links'])
    b, b_names = density(data, new, data['neighbors'], data['links'])
    a = adjust(a, a_names, unseen, measurements)
    b = adjust(b, b_names, unseen, measurements)
    prev = mix_order(a, a_names, b, b_names, (0., 'joint'))
    current = mix_order(a, a_names, b, b_names, trial['mix'])
    report = {'seed': FRESH_SEED, 'mix': trial['mix'], 'baseline': score(data, prev), 'new': score(data, current)}
    report['passed'] = report['new']['all'] >= report['baseline']['all'] - .001
    (ROOT / 'hard_example_fresh_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
