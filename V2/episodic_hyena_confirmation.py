"""Audit the frozen cross-view policy on a separate hyena gallery."""
import json

import numpy as np
from sklearn.model_selection import GroupKFold

from descriptor_search import candidates, exact_geometry, index_data
from episodic_ranker import (anchor, assemble, empty, ensemble, fit_heads, forecast,
                             move_rank, validate, view_availability)
from gallery_adaptation import domain_columns, sample_importance
from known_identity_head import novelty_fitting
from multi_retrieval import CACHE, build, predictions, training_cases
from open_set_arbitration import apply, build_options, evaluate_models
from pose_rank_pipeline import read
from retrieval_refinement import SPLITS, novelty_features, prepare
from sift_query_links import catalog_split
from test_like_hyena_audit import POLICY, reference
from uncertain_novelty import FRESH
from verify_query_rank import PairEvidence
from wildlife import ROOT, load


SPECIES = 'hyena'


def main():
    train, _, frame, features = load()
    np.random.seed(82565)
    seed = FRESH
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species'][SPECIES]
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species'][SPECIES]['setting']
    settings = json.loads((ROOT / 'open_set_arbitration_results_hyena.json').read_text())['species'][SPECIES]['settings'][POLICY]
    selected = json.loads((ROOT / 'episodic_ranker_results_hyena.json').read_text())
    if selected['selected'] != 'cross_view':
        return
    extractor = PairEvidence(frame, SPECIES)
    source = reference(train, frame, features, extractor, prior, seed)
    original, _, _, links = source
    vlad = np.load(ROOT / f'sift_vlad_{SPECIES}.npy', mmap_mode='r')
    data = build(train, frame, features, SPECIES, seed, extractor, vlad, original, links)
    legacy, weight = training_cases(train, frame, features, SPECIES, extractor, vlad)
    predictions(legacy, weight, data, original, SPECIES, seed)
    novelty = novelty_fitting(train, frame, features)
    pack = prepare(train, frame, features, SPECIES, seed, prior, current, novelty, reference_case=source)
    gallery, query = catalog_split(train, frame, SPECIES, seed)
    local, _ = candidates(index_data(train, frame, SPECIES), gallery, query, SPECIES, seed)
    exact_geometry(train, frame, query, local, pack, SPECIES, seed)
    domain = domain_columns(read(CACHE / f'{SPECIES}_test.npz'))
    options = [build_options(train, frame, features, SPECIES, s, prior, current, novelty, extractor, domain, None, None)
               for s in SPLITS[SPECIES]]
    target = build_options(train, frame, features, SPECIES, seed, prior, current, novelty, extractor,
                           domain, None, None, external_reference=source)
    before = apply(target, evaluate_models(options, target, SPECIES, seed), settings)
    training = assemble(SPECIES, domain)
    details = novelty_features(data)
    inferred = empty(data, details)
    groups = train.loc[train.species == SPECIES, 'identity'].to_numpy()
    for number, (_, selection) in enumerate(GroupKFold(4).split(groups, groups=groups), 1):
        excluded = np.unique(groups[selection])
        forecast(data, details, fit_heads(training, excluded), excluded, inferred)
        print('independent hyena fold', number, 'ready', flush=True)
    proposal = ensemble(data, inferred)
    gate = selected['cross_view_gate']
    mask = view_availability(train, frame, SPECIES, seed, pack, before, proposal)[gate]
    policy = selected['settings'][selected['selected']]
    revised = move_rank(pack, before, proposal, policy, anchor(pack, before), mask)
    report = {'split': seed, 'settings': policy, 'gate': gate,
              **validate(pack, before, revised, sample_importance(domain_columns(data), domain))}
    (ROOT / 'episodic_hyena_confirmation_results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
