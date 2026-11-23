"""Check a frozen ensemble on a holdout selected only by feature profiles."""
import argparse
import json

import numpy as np

from additional_ensemble_audit import dataset, multiretrieval, reference
from descriptor_search import index_data
from gallery_adaptation import domain_columns
from gallery_metric_modes import TEST_LIKE_SEED
from known_identity_head import score
from multi_retrieval import CACHE
from open_set_arbitration import apply as apply_novelty, build_options, evaluate_models, metrics as novelty_metrics
from pose_rank_pipeline import read
from sift_arbitration import AUDITS, SPECIES, choose, inspect, predict, prepare_actions
from verify_query_rank import PairEvidence
from wildlife import ROOT, load


def paired_interval(case, before, after):
    r = 1. / np.arange(1, 6)
    scores = ((after == case.target[:, None]) * r).sum(axis=1) - ((before == case.target[:, None]) * r).sum(axis=1)
    _, labels = np.unique(case.case[0][1]['groups'], return_inverse=True)
    errors = np.bincount(labels, weights=scores)
    observations = np.bincount(labels)
    rng = np.random.default_rng(95272)
    selection = rng.integers(len(errors), size=(3000, len(errors)))
    draws = errors[selection].sum(axis=1) / observations[selection].sum(axis=1)
    return np.quantile(draws, [.025, .975]).tolist()


def audit(train, frame, x, extractor):
    source = reference(train, frame, x, extractor, TEST_LIKE_SEED)
    multiretrieval(train, frame, x, extractor, TEST_LIKE_SEED)
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species'][SPECIES]
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species'][SPECIES]['setting']
    fusion = json.loads((ROOT / 'corroborated_ensemble_results.json').read_text())
    cfg = fusion['settings'][fusion['selected']]
    ref = index_data(train, frame, SPECIES)
    domain = domain_columns(read(CACHE / f'{SPECIES}_test.npz'))
    fitted_cases = [prepare_actions(train, frame, x, extractor, seed, ref, domain, cfg, prior, current)
                    for seed in AUDITS]
    target = prepare_actions(train, frame, x, extractor, TEST_LIKE_SEED, ref, domain, cfg,
                             prior, current, external=source)
    prediction = predict(fitted_cases, target, TEST_LIKE_SEED)
    model = json.loads((ROOT / 'sift_arbitration_results.json').read_text())
    configs = model['settings']
    settings = configs[model['selected']]
    candidate = choose(target, prediction, settings)
    result = inspect(target, candidate)
    result['paired_95_percent_interval'] = paired_interval(target, target.before, candidate)
    result['public_reference_model'] = score(target.case[0][0], target.case[0][2])
    result['split'] = TEST_LIKE_SEED
    result['rows'] = len(target.before)
    (ROOT / 'test_like_ensemble_audit_results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
    novel_settings = json.loads((ROOT / 'open_set_arbitration_results_leopard.json').read_text())['species'][SPECIES]
    examples = [build_options(train, frame, x, SPECIES, seed, prior, current, None, extractor,
                              domain, ref, cfg) for seed in AUDITS]
    novel_target = build_options(train, frame, x, SPECIES, TEST_LIKE_SEED, prior, current,
                                 None, extractor, domain, ref, cfg, external_reference=source)
    outcomes = evaluate_models(examples, novel_target, SPECIES, TEST_LIKE_SEED)
    result['novelty_reordering_trials'] = {
        name: novelty_metrics(novel_target, apply_novelty(novel_target, outcomes, option))
        for name, option in novel_settings['settings'].items()}
    (ROOT / 'test_like_ensemble_audit_results.json').write_text(json.dumps(result, indent=2) + '\n')
    print('Novelty trials', json.dumps(result['novelty_reordering_trials']), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('dataset', 'reference', 'multiretrieval', 'audit'), default='audit')
    args = parser.parse_args()
    train, _, frame, x = load()
    extractor = PairEvidence(frame, SPECIES)
    if args.stage == 'audit':
        audit(train, frame, x, extractor)
        return
    stage = {'dataset': dataset, 'reference': reference, 'multiretrieval': multiretrieval}[args.stage]
    stage(train, frame, x, extractor, TEST_LIKE_SEED)
    print(args.stage, 'ready', flush=True)


if __name__ == '__main__':
    main()
