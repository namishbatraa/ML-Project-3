"""Evaluate geometry-confirmed discoveries from ranks beyond the incumbent."""
import json

import numpy as np
import pandas as pd

from catalog_counterfactual import CACHE as ANCHORS, SECONDARY
from catalog_novelty_ranker import SOURCE, old_pack
from gallery_adaptation import domain_columns, sample_importance
from gallery_match_probability import CACHE as GLOBAL
from gallery_metric_modes import TEST_LIKE_SEED
from known_identity_head import UNKNOWN
from multi_retrieval import CACHE
from pose_rank_pipeline import read, verify_submission
from query_link_arbitration import Case, make_predictions, metrics, paired_interval, revise
from retrieval_refinement import SPLITS, prepare
from sift_arbitration import move
from targeted_gallery_geometry import verify
from verify_query_rank import PairEvidence, blocks
from wildlife import ROOT, load


SPECIES = 'leopard'


def create(pack, old, local, whole, data, ext, weights):
    q = local['query']
    rows, photos = local['pairs'].T
    labels = ext.labels[photos]
    truth = np.where(pack[1]['novel'], UNKNOWN, pack[1]['groups'])
    known_names = pack[7]
    assert np.array_equal(whole['names'], known_names)
    credits = 1. / np.arange(1, 6)
    starting = ((old == truth[:, None]) * credits).sum(axis=1)
    image_features = local['geometry'].reshape(-1, 12)
    geometric = local['geometry'].reshape(-1, 4, 3)
    qualified = ((geometric[:, :, 0] >= 8) & (geometric[:, :, 1] >= 10) & (geometric[:, :, 2] >= .085)).any(axis=1)
    galleries = [np.flatnonzero((rows == i) & qualified) for i in range(len(q))]
    starts = blocks(data)
    features, outcomes, ownership, gain = [], [], [], []
    stats = {'pairs': len(rows), 'passed_pairs': int(qualified.sum()), 'correct_pairs': 0,
             'correct_new_to_previous_top5': 0, 'correct_new_to_previous_shortlist': 0}
    for i, gallery in enumerate(galleries):
        if not len(gallery):
            continue
        present = old[i, old[i] != UNKNOWN]
        primary = np.searchsorted(known_names, present[0])
        previous = data['names'][starts[i]:starts[i + 1]]
        for name in np.unique(labels[gallery]):
            chosen = gallery[labels[gallery] == name]
            column = np.searchsorted(known_names, name)
            if name == truth[i]:
                stats['correct_pairs'] += len(chosen)
                stats['correct_new_to_previous_top5'] += int(name not in old[i])
                stats['correct_new_to_previous_shortlist'] += int(name not in previous)
            where = np.flatnonzero(present == name)
            if len(where) and where[0] == 0:
                continue
            old_slot = int(where[0]) if len(where) else 5
            quality = whole['X'][i]
            s = q[i]
            g = photos[chosen]
            raw = np.max(ext.raw[s, g])
            white = np.max(ext.white[ext.local[s], ext.local[g]])
            base = np.r_[np.max(image_features[chosen], axis=0), len(chosen), raw, white,
                         quality[column], quality[primary], quality[column] - quality[primary],
                         pack[5][i], pack[6][i, column], pack[6][i, primary], old_slot,
                         name in previous, np.log1p(np.count_nonzero(data['links'][i] > .94))]
            for j in range(min(old_slot, 3)):
                changed = move(old[i], name, j)
                features.append(np.r_[base, j, 0.])
                outcomes.append(changed)
                ownership.append(i)
                gain.append(np.dot(changed == truth[i], credits) - starting[i])
    owner = np.asarray(ownership, dtype=np.int32)
    return Case(pack, old, truth, np.asarray(outcomes, dtype=old.dtype), np.asarray(features, dtype=np.float32),
                owner, owner.copy(), np.asarray(gain), weights, stats)


def main():
    train, test, frame, x = load()
    np.random.seed(61992)
    ext = PairEvidence(frame, SPECIES)
    baseline = pd.read_csv(ROOT / SOURCE)
    domain = sample_domain(SPECIES)
    dev = SPLITS[SPECIES]
    all_splits = (*dev, TEST_LIKE_SEED, SECONDARY[SPECIES])
    cases = {}

    def assemble(seed, pack, old, incumbent=None):
        local = verify(train, frame, SPECIES, seed, ext, incumbent)
        whole = read(GLOBAL / f'{SPECIES}_{seed}.npz')
        data = read(CACHE / f'{SPECIES}_{seed}.npz')
        weights = sample_importance(domain_columns(data), domain)
        assert np.array_equal(local['query'], pack[1]['query'])
        return create(pack, old, local, whole, data, ext, weights)

    for seed in all_splits:
        stored = read(ANCHORS / f'{SPECIES}_{seed}_anchor.npz')
        pack = old_pack(stored)
        pack[0]['X'] = pack[0]['query'][:, None]
        cases[seed] = assemble(seed, pack, stored['before'])
    estimates = {s: make_predictions([cases[i] for i in dev if i != s], case, s, SPECIES)
                 for s, case in cases.items()}
    options = [(head, cut) for head in ('ridge', 'trees', 'ensemble') for cut in (.008, .022, .055, .090)]

    def evaluate(seed, setting):
        case = cases[seed]
        return metrics(case, revise(case, estimates[seed], setting, 'preserve_novelty'))

    def merit(setting):
        entries = [evaluate(seed, setting) for seed in dev]
        return np.mean([item['test_like_gain'] for item in entries]) + .5 * min(
            entry['candidate']['all'] - entry['baseline']['all'] for entry in entries)

    choice = max(options, key=merit)
    validation = {seed: evaluate(seed, choice) for seed in all_splits}
    held = TEST_LIKE_SEED
    use = (all(item['candidate']['all'] >= item['baseline']['all'] - .5 / item['baseline']['queries']
               for item in validation.values()) and validation[held]['test_like_gain'] > 0.
           and validation[held]['candidate']['all'] > validation[held]['baseline']['all'])
    report = {'previous': SOURCE, 'validation': validation, 'settings': choice, 'selected': use,
              'retrieval': {s: case.edges for s, case in cases.items()}}
    if use:
        compared = revise(cases[held], estimates[held], choice, 'preserve_novelty')
        report['holdout_95_percent_interval'] = paired_interval(cases[held], compared)
        prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species'][SPECIES]
        current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species'][SPECIES]['setting']
        pack = prepare(train, frame, x, SPECIES, 'test', prior, current, None)
        ids = frame.iloc[pack[1]['query']].id
        old = np.asarray(baseline.set_index('id').loc[ids, 'predictions'].str.split().tolist())
        actual = assemble('test', pack, old, {'before': old, 'p_known': pack[6], 'p_open': pack[5]})
        gains = make_predictions([cases[i] for i in dev], actual, 'test', SPECIES)
        output = revise(actual, gains, choice, 'preserve_novelty')
        mask = test.species == SPECIES
        baseline.loc[mask, 'predictions'] = baseline.loc[mask, 'id'].map(pd.Series([' '.join(r) for r in output], index=ids))
        verify_submission(baseline, test, train)
        assert set(train.id).isdisjoint(baseline.id)
        report['candidate'] = 'submission_targeted_gallery.csv'
        report['test_first_changes'] = int((old[:, 0] != output[:, 0]).sum())
        baseline.to_csv(ROOT / report['candidate'], index=False)
    (ROOT / 'targeted_gallery_results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


def sample_domain(species):
    return domain_columns(read(CACHE / f'{species}_test.npz'))


if __name__ == '__main__':
    main()
