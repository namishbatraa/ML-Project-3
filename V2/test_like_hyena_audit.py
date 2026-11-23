"""Check fixed geometry-supported novelty swaps on a separate hyena holdout."""
import json

import numpy as np
import pandas as pd

from appearance_stress import features_for_gallery
from gallery_adaptation import domain_columns
from gallery_metric_modes import TEST_LIKE_SEED, split_for
from hard_example_audit import held_out_models
from known_identity_head import novelty_fitting
from multi_retrieval import CACHE, build, predictions, training_cases
from open_set_arbitration import apply, build_options, evaluate_models, metrics
from pose_rank_pipeline import density, read, verify_submission
from retrieval_refinement import SPLITS
from uncertain_novelty import adjust
from verify_query_rank import PairEvidence, blocks
from wildlife import ROOT, load


SPECIES = 'hyena'
POLICY = 'confirmed_known_swap'
SOURCE = 'submission_sift_arbitration.csv'


def reference(train, frame, features, extractor, prior, seed=TEST_LIKE_SEED):
    gallery, query = split_for(train, frame, SPECIES, seed)
    path = ROOT / f'test_like_{SPECIES}_{seed}_gallery.npz'
    if path.exists():
        data = read(path)
    else:
        _, _, rows, neighbors, links = features_for_gallery(frame, features, SPECIES, gallery, query, extractor)
        data = dict(rows, neighbors=neighbors, links=links)
        np.savez_compressed(path, **data)
    assert np.array_equal(query, data['query'][blocks(data)[:-1]])
    model_path = ROOT / f'test_like_{SPECIES}_{seed}_probabilities.npz'
    old, new, unseen, measurements = held_out_models(train, frame, features, gallery, query, data, model_path)
    links = data['neighbors'], data['links']
    a, names = density(data, old, *links)
    b, new_names = density(data, new, *links)
    assert np.array_equal(names, new_names)
    weight, mode = prior['mix']
    assert mode == 'joint'
    mass = (1 - weight) * adjust(a, names, unseen, measurements) + weight * adjust(b, names, unseen, measurements)
    return data, mass, names, links


def main():
    train, test, frame, features = load()
    seed = TEST_LIKE_SEED
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species'][SPECIES]
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species'][SPECIES]['setting']
    saved = json.loads((ROOT / 'open_set_arbitration_results_hyena.json').read_text())['species'][SPECIES]
    settings = saved['settings'][POLICY]
    extractor = PairEvidence(frame, SPECIES)
    original, mass, names, links = reference(train, frame, features, extractor, prior)
    vlad = np.load(ROOT / f'sift_vlad_{SPECIES}.npy', mmap_mode='r')
    fitting, weights = training_cases(train, frame, features, SPECIES, extractor, vlad)
    data = build(train, frame, features, SPECIES, seed, extractor, vlad, original, links)
    predictions(fitting, weights, data, original, SPECIES, seed)
    legacy = novelty_fitting(train, frame, features)
    domain = domain_columns(read(CACHE / f'{SPECIES}_test.npz'))

    def options(split, source=None):
        return build_options(train, frame, features, SPECIES, split, prior, current, legacy, extractor,
                             domain, None, None, external_reference=source)

    development = [options(split) for split in SPLITS[SPECIES]]
    target = options(seed, (original, mass, names, links))
    result = metrics(target, apply(target, evaluate_models(development, target, SPECIES, seed), settings))
    earlier = saved['validation'][POLICY].values()
    passed = (result['candidate']['all'] > result['baseline']['all']
              and result['test_like_candidate'] > result['test_like_baseline']
              and all(row['candidate']['all'] >= row['baseline']['all'] for row in earlier))
    report = {'split': seed, 'species': SPECIES, 'policy': settings, 'validation': result, 'promoted': passed}
    if passed:
        site = options('test')
        revised = apply(site, evaluate_models(development, site, SPECIES, 'test'), settings)
        output = pd.read_csv(ROOT / SOURCE)
        rows = frame.iloc[site.pack[1]['query']].id
        assert np.array_equal(output.set_index('id').loc[rows, 'predictions'], [' '.join(row) for row in site.baseline])
        values = pd.Series([' '.join(row) for row in revised], index=rows)
        hyena = test.species == SPECIES
        output.loc[hyena, 'predictions'] = output.loc[hyena, 'id'].map(values)
        verify_submission(output, test, train)
        path = ROOT / 'submission_species_arbitration.csv'
        output.to_csv(path, index=False)
        report['filename'] = path.name
        report['first_changes'] = int((site.baseline[:, 0] != revised[:, 0]).sum())
    (ROOT / 'test_like_hyena_audit_results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
