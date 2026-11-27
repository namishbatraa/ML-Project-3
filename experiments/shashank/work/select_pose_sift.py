"""Validate distinct SIFT support on top of the selected pose ranker."""
import json

import numpy as np
import pandas as pd

from appearance_stress import stress_split
from pose_rank_pipeline import (AUDITS, read, update_leopards, verify_submission)
from verify_query_rank import blocks, evaluate
from wildlife import ROOT, load


def evidence(data, labels):
    strength = data['features'][:, :, 3]
    row = np.arange(len(strength))
    top = np.argmax(strength, axis=1)
    return strength[row, top], labels[data['candidates'][row, top]]


def apply_evidence(posterior, confidence, match, threshold, mix):
    p, known_names = posterior['probabilities'], posterior['names']
    active = confidence >= threshold
    names = np.union1d(known_names, match[active].astype(str))
    votes = np.zeros((len(p), len(names)), dtype=p.dtype)
    votes[:, np.searchsorted(names, known_names)] = p
    votes[active] *= 1 - mix
    votes[np.flatnonzero(active), np.searchsorted(names, match[active])] += mix
    return votes, names


def summarize(case, posterior, confidence, match, threshold, mix, frame, train, seed):
    ap, _ = evaluate(case, *apply_evidence(posterior, confidence, match, threshold, mix))
    labels = frame.identity.to_numpy()
    views = frame.viewpoint.fillna('missing').to_numpy()
    raw = np.load(ROOT / 'cosine.npy', mmap_mode='r')
    gallery, queries = stress_split(train, 'leopard', raw, seed=seed)
    assert np.array_equal(queries, case['query'][blocks(case)[:-1]])
    correct_gallery = labels[queries, None] == labels[gallery]
    known = correct_gallery.any(axis=1)
    different_view = known & ~(correct_gallery & (views[queries, None] == views[gallery])).any(axis=1)
    return {'all': float(ap.mean()), 'different_view': float(ap[different_view].mean()),
            'known': float(ap[known].mean()), 'unseen': float(ap[~known].mean())}


def main():
    train, test, frame, _ = load()
    labels = frame.identity.to_numpy()
    folder = ROOT / 'engineered_cache'
    sets = {seed: read(ROOT / f'distinct_sift_leopard_{seed}.npz') for seed in AUDITS}
    candidate_records = {seed: read(folder / f'leopard_pose_net_{seed}.npz') for seed in AUDITS}
    scores = {seed: read(ROOT / f'pose_rank_audit_{seed}.npz') for seed in AUDITS}
    local = {seed: evidence(sets[seed], labels) for seed in AUDITS}
    threshold = float(np.quantile(local[AUDITS[0]][0], .8))
    for seed in AUDITS:
        indices = candidate_records[seed]['query'][blocks(candidate_records[seed])[:-1]]
        assert np.array_equal(indices, sets[seed]['queries'])

    choices = (0., .12, .24, .40, .55)
    metrics = {seed: {mix: summarize(candidate_records[seed], scores[seed], *local[seed], threshold,
                                     mix, frame, train, seed) for mix in choices} for seed in AUDITS}
    first, second = AUDITS
    mix = max(choices, key=lambda value: metrics[first][value]['all'])
    supported = mix > 0 and metrics[second][mix]['all'] > metrics[second][0.]['all'] + .0003
    mlp = json.loads((ROOT / 'pose_rank_results.json').read_text())
    output_path = mlp['recommended']
    output = pd.read_csv(ROOT / output_path)
    original = pd.read_csv(ROOT / 'submission_feature_pipeline.csv')
    if supported:
        records = read(folder / 'leopard_pose_net_test.npz')
        geometry = read(ROOT / 'distinct_sift_leopard_test.npz')
        assert np.array_equal(geometry['queries'], records['query'][blocks(records)[:-1]])
        test_score = read(ROOT / 'pose_rank_test.npz')
        _, predictions = evaluate(records, *apply_evidence(test_score, *evidence(geometry, labels), threshold, mix))
        update_leopards(output, test, frame, records, predictions)
        output_path = 'submission_pose_sift.csv'
    verify_submission(output, test, train)
    if supported:
        output.to_csv(ROOT / output_path, index=False)

    report = {'recommended': output_path, 'test_rows': len(output), 'pose_selected': mlp['selected'],
              'sift_selected': supported, 'chosen_sift_weight': mix, 'sift_threshold': threshold,
              'rank_one_changes': int((output.predictions.str.split().str[0] != original.predictions.str.split().str[0]).sum()),
              'audits': {seed: {'previous_pipeline': mlp['audits'][str(seed)]['metrics'][0],
                                'selected': metrics[seed][mix if supported else 0.],
                                'sift_checks': metrics[seed]} for seed in AUDITS}}
    (ROOT / 'pose_sift_results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
