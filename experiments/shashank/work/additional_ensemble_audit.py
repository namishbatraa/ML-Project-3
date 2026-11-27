"""Evaluate the frozen corroboration rules on a separate catalog split."""
import argparse
import json

import cv2
import numpy as np
from scipy.sparse import load_npz

from anchor_gallery import get_pairs
from appearance_stress import features_for_gallery
from compare_original_audit import training_cases as legacy_training
from corroborated_ensemble import SPECIES, fused, neighborhood, pack_cases, receipt
from descriptor_search import FOLDER as DESCRIPTOR_CACHE, index_data
from distinct_sift import features_for_split
from gallery_adaptation import domain_columns
from gallery_metric_modes import split_for
from multi_retrieval import CACHE, build, original_case, predictions, training_cases
from pose_rank_pipeline import read
from preference_ranker import keep_anchor_order
from run_listwise import fit_scores, posterior, sift_support
from sighting_consensus import apply_configuration, graph_groups
from verify_query_rank import PairEvidence, blocks
from wildlife import ROOT, load


SEED = 8881
CHECKPOINT = ROOT / 'additional_ensemble_audit_cache.npz'


def dataset(train, frame, x, extractor, seed=SEED):
    gallery, query = split_for(train, frame, SPECIES, seed)
    if seed != SEED:
        path = ROOT / f'test_like_{SPECIES}_{seed}_gallery.npz'
        if path.exists():
            original = read(path)
        else:
            _, _, records, nearest, confidence = features_for_gallery(frame, x, SPECIES, gallery, query, extractor)
            original = dict(records, neighbors=nearest, links=confidence)
            np.savez_compressed(path, **original)
        assert np.array_equal(query, original['query'][blocks(original)[:-1]])
        return original, gallery, query, (original['neighbors'], original['links'])
    original = original_case(train, frame, x, SPECIES, seed)
    cached = read(ROOT / f'query_rank_cache/{SPECIES}_{seed}.npz')
    assert np.array_equal(query, original['query'][blocks(original)[:-1]])
    assert np.array_equal(query, cached['query'][blocks(cached)[:-1]])
    links = cached['neighbors'], cached['link_probability']
    return original, gallery, query, links


def reference(train, frame, x, extractor, seed=SEED):
    original, gallery, query, links = dataset(train, frame, x, extractor, seed)
    checkpoint = CHECKPOINT if seed == SEED else ROOT / f'test_like_{SPECIES}_{seed}_reference.npz'
    if checkpoint.exists():
        data = read(checkpoint)
        assert np.array_equal(data['query'], query)
        return original, data['mass'], data['names'], links
    local = ROOT / f'distinct_sift_{SPECIES}_{seed}.npz'
    if not local.exists():
        cv2.setNumThreads(1)
        index = load_npz(ROOT / f'sift_inverted_{SPECIES}.npz')
        pool = np.flatnonzero(frame.species.to_numpy() == SPECIES)
        evidence = features_for_split(train, frame, gallery, query, index, pool, extractor.raw)
        np.savez_compressed(local, **evidence)
    _, training, _, weight = legacy_training(SPECIES)
    trees, nn = fit_scores(original, training, weight, SPECIES, seed)
    setting = json.loads((ROOT / 'listwise_results.json').read_text())['species'][SPECIES]
    choice = setting['weight'] if setting['selected'] else 0.
    mass, names = posterior(original, trees, nn, choice, *links, sift_support(SPECIES, seed, frame, original))
    hard = json.loads((ROOT / 'hard_examples_results.json').read_text())['species'][SPECIES]
    assert not hard['selected']
    link_model = json.loads((ROOT / 'sighting_consensus_results.json').read_text())['species'][SPECIES]
    if link_model['selected']:
        mass = apply_configuration(mass, names, *links, link_model['first_trial']['config'])
    anchor = json.loads((ROOT / 'confirmed_anchor_results.json').read_text())
    if anchor['selected']:
        support, _ = get_pairs(extractor, gallery, query, mass, names, graph_groups(*links, .985))
        mass = keep_anchor_order(mass, names, support, anchor['parameters'])
    np.savez_compressed(checkpoint, mass=mass, names=names, query=query)
    return original, mass, names, links


def multiretrieval(train, frame, x, extractor, seed=SEED):
    original, _, _, links = dataset(train, frame, x, extractor, seed)
    vlad = np.load(ROOT / f'sift_vlad_{SPECIES}.npy', mmap_mode='r')
    training, weights = training_cases(train, frame, x, SPECIES, extractor, vlad)
    expanded = build(train, frame, x, SPECIES, seed, extractor, vlad, original, links)
    predictions(training, weights, expanded, original, SPECIES, seed)


def audit(train, frame, x, extractor):
    source = reference(train, frame, x, extractor)
    multiretrieval(train, frame, x, extractor)
    stored = json.loads((ROOT / 'corroborated_ensemble_results.json').read_text())
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species'][SPECIES]['setting']
    hard = json.loads((ROOT / 'hard_examples_results.json').read_text())['species'][SPECIES]
    DESCRIPTOR_CACHE.mkdir(exist_ok=True)
    vocab = index_data(train, frame, SPECIES)
    test_domain = domain_columns(read(CACHE / f'{SPECIES}_test.npz'))
    case = pack_cases(train, frame, x, hard, current, SEED, vocab, test_domain, reference_case=source)
    signals = neighborhood(case, .92, .32)
    results = {name: receipt(case, fused(case, signals, setting)) for name, setting in stored['settings'].items()}
    result = {'split': SEED, 'species': SPECIES, 'independent_of_current_setting_selection': True,
              'strong_link_fraction': float((case[2]['links'].max(axis=1) > .94).mean()),
              'validation': results}
    (ROOT / 'additional_ensemble_audit_results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('reference', 'multiretrieval', 'audit'), default='audit')
    args = parser.parse_args()
    train, _, frame, x = load()
    extractor = PairEvidence(frame, SPECIES)
    globals()[args.stage](train, frame, x, extractor)


if __name__ == '__main__':
    main()
