"""Audit an independent geometry-verified SIFT gallery for hyenas."""
import json
from itertools import product

import cv2
import numpy as np
import pandas as pd

from cohort_ensemble import baseline_mass
from distinct_sift import features_for_split
from gallery_metric_modes import split_for
from hard_example_audit import FRESH_SEED
from hard_example_training import hard_split, mix_order
from known_identity_head import UNKNOWN, novelty_fitting, score
from pose_rank_pipeline import density, read, verify_submission
from run_listwise import CALIBRATION, CONFIRMATION
from sift_inverted import build_index
from uncertain_novelty import adjust
from verify_query_rank import blocks
from wildlife import ROOT, load


SPECIES = 'hyena'
BASE = 'submission_confirmed_anchors.csv'
CACHE = ROOT / 'hyena_local_gallery_cache'


def get_data(train, frame, x, seed, index, pool, raw, novelty, hard):
    if seed == FRESH_SEED:
        gallery, queries = hard_split(train, frame, SPECIES, seed, 'view')
        data = read(ROOT / f'hard_examples_cache/hyena_view_{seed}.npz')
        p = read(ROOT / f'hard_examples_cache/hyena_fresh_{seed}_probabilities.npz')
        a, names = density(data, p['old'], data['neighbors'], data['links'])
        b, labels = density(data, p['new'], data['neighbors'], data['links'])
        assert np.array_equal(names, labels)
        a = adjust(a, names, p['unseen'], p['measurements'])
        b = adjust(b, names, p['unseen'], p['measurements'])
        mass = .5 * a + .5 * b
    else:
        gallery, queries = split_for(train, frame, SPECIES, seed)
        data, mass, names, _, _ = baseline_mass(train, frame, x, SPECIES, seed, novelty, hard)
    assert np.array_equal(queries, data['query'][blocks(data)[:-1]])
    path = CACHE / f'{seed}.npz'
    if path.exists():
        local = read(path)
        assert np.array_equal(local['queries'], queries)
    else:
        local = features_for_split(train, frame, gallery, queries, index, pool, raw)
        np.savez_compressed(path, **local)
    labels = frame.identity.to_numpy()
    values = local['features'][:, :, 3]
    matrix = np.zeros((len(queries), len(names)), dtype=np.float32)
    mapping = {name: i for i, name in enumerate(names)}
    for row, candidates in enumerate(local['candidates']):
        for c, strength in zip(candidates, values[row]):
            if c >= 0 and labels[c] in mapping:
                i = mapping[labels[c]]
                matrix[row, i] = max(matrix[row, i], strength)
    return data, mass, names, matrix, queries


def apply(pack, params):
    _, base, names, local, _ = pack
    threshold, margin, weight, mode = params
    before = mix_order(base, names, base, names, (0., 'joint'))
    if weight == 0.:
        return before
    maxima = np.partition(local, -2, axis=1)[:, -2:]
    strongest = maxima[:, 1]
    second = maxima[:, 0]
    usable = np.flatnonzero((strongest >= threshold) & (strongest >= second + margin) & (base.max(axis=1) < .91))
    if len(usable):
        votes = np.zeros_like(base[usable])
        votes[np.arange(len(usable)), local[usable].argmax(axis=1)] = 1.
        before[usable] = mix_order(base[usable], names, votes, names, (weight, mode))
    return before


def corrections(pack, before, after):
    d = pack[0]
    expected = np.where(d['y'][d['names'] == UNKNOWN].astype(bool), UNKNOWN, d['groups'][blocks(d)[:-1]])
    a, b = before[:, 0] == expected, after[:, 0] == expected
    return {'recovered': int((~a & b).sum()), 'regressions': int((a & ~b).sum())}


def main():
    cv2.setNumThreads(1)
    CACHE.mkdir(exist_ok=True)
    train, test, frame, x = load()
    index = build_index(train, frame, SPECIES)
    pool = np.flatnonzero(frame.species.to_numpy() == SPECIES)
    raw = np.load(ROOT / 'cosine.npy', mmap_mode='r')
    novelty = novelty_fitting(train, frame, x)
    hard = json.loads((ROOT / 'hard_examples_results.json').read_text())['species'][SPECIES]
    fallback = (0., 0., 0., 'joint')
    choice = fallback
    results = {}
    candidates = [fallback, *product((18, 28, 40), (2, 8), (.15, .35, .55), ('joint', 'known'))]
    for seed in (CALIBRATION, CONFIRMATION):
        block = get_data(train, frame, x, seed, index, pool, raw, novelty, hard)
        order = apply(block, fallback)
        if seed == CALIBRATION:
            choice = max(candidates, key=lambda p: score(block[0], apply(block, p))['all'])
        rank = apply(block, choice)
        results[seed] = {'baseline': score(block[0], order), 'trial': score(block[0], rank), **corrections(block, order, rank)}
        print(seed, choice, results[seed], flush=True)

    selected = choice != fallback and all(r['trial']['all'] >= r['baseline']['all'] + .001 for r in results.values())
    if selected:
        block = get_data(train, frame, x, FRESH_SEED, index, pool, raw, novelty, hard)
        before, after = apply(block, fallback), apply(block, choice)
        a, b = score(block[0], before), score(block[0], after)
        results[FRESH_SEED] = {'baseline': a, 'trial': b, **corrections(block, before, after)}
        selected = b['all'] >= a['all']
        print(FRESH_SEED, results[FRESH_SEED], flush=True)

    output = pd.read_csv(ROOT / BASE)
    file = BASE
    changes = 0
    if selected:
        block = get_data(train, frame, x, 'test', index, pool, raw, novelty, hard)
        before, after = apply(block, fallback), apply(block, choice)
        ids = frame.iloc[block[-1]].id
        expected = output.set_index('id').loc[ids, 'predictions'].to_numpy()
        assert np.array_equal(expected, [' '.join(row) for row in before])
        values = pd.Series([' '.join(row) for row in after], index=ids)
        mask = test.species == SPECIES
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(values)
        file = 'submission_hyena_local_gallery.csv'
        changes = int((before[:, 0] != after[:, 0]).sum())
    verify_submission(output, test, train)
    if selected:
        output.to_csv(ROOT / file, index=False)
    report = {'recommended': file, 'selected': selected, 'settings': choice,
              'test_rows': len(output), 'first_predictions_changed': changes, 'validation': results}
    (ROOT / 'hyena_local_gallery_results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
