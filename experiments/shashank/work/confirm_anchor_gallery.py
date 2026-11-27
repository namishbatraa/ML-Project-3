"""Confirm the frozen leopard anchor rule on a separate appearance split."""
import json

import numpy as np
import pandas as pd

from anchor_gallery import prepare, rank_variant, recovery_stats, get_pairs
from cohort_ensemble import BASE
from compare_original_audit import training_cases
from gallery_metric_modes import split_for
from known_identity_head import score
from pose_rank_pipeline import read, verify_submission
from run_listwise import fit_scores, posterior, sift_support
from sighting_consensus import apply_configuration, graph_groups
from verify_query_rank import PairEvidence, blocks
from wildlife import ROOT, load


SPECIES = 'leopard'
SEED = 44291
UNCHANGED = (1., 0., 'joint')


def extra_audit(train, frame, features, extractor):
    data = read(ROOT / 'engineered_cache/leopard_stress_gallery.npz')
    _, fitting, _, weights = training_cases(SPECIES)
    hgb, mlp = fit_scores(data, fitting, weights, SPECIES, SEED)
    model = json.loads((ROOT / 'listwise_results.json').read_text())['species'][SPECIES]
    linked = json.loads((ROOT / 'sighting_consensus_results.json').read_text())['species'][SPECIES]
    nn, cc = data['neighbors'], data['links']
    base, names = posterior(data, hgb, mlp, model['weight'], nn, cc, sift_support(SPECIES, SEED, frame, data))
    if linked['selected']:
        base = apply_configuration(base, names, nn, cc, linked['first_trial']['config'])
    gallery, queries = split_for(train, frame, SPECIES, SEED)
    assert np.array_equal(queries, data['query'][blocks(data)[:-1]])
    scores, count = get_pairs(extractor, gallery, queries, base, names, graph_groups(nn, cc, .985))
    return data, base, names, scores, count, queries


def same_novelty_slots(old, new):
    assert np.array_equal(old == 'new_individual', new == 'new_individual')


def main():
    train, test, frame, features = load()
    previous = json.loads((ROOT / 'hard_examples_results.json').read_text())['species'][SPECIES]
    first = json.loads((ROOT / 'anchor_gallery_results.json').read_text())['species'][SPECIES]
    chosen = tuple(first['settings'])
    assert chosen[2] == 'known' and chosen[1] > 0
    extractor = PairEvidence(frame, SPECIES)
    prepared = extra_audit(train, frame, features, extractor)
    old, new = rank_variant(prepared, UNCHANGED), rank_variant(prepared, chosen)
    same_novelty_slots(old, new)
    a, b = score(prepared[0], old), score(prepared[0], new)
    repetitions = all(item['trial']['all'] > item['baseline']['all'] for item in first['validation'].values())
    accepted = repetitions and b['all'] > a['all'] and b['known'] > a['known']
    info = {'baseline': a, 'candidate': b, 'links': recovery_stats(prepared, old, new)}
    print('Additional appearance split', SEED, info, flush=True)
    original = pd.read_csv(ROOT / BASE)
    output = original.copy()
    test_top1_changes = test_ranking_changes = 0
    if accepted:
        evaluation = prepare(train, frame, features, SPECIES, 'test', None, previous, extractor)
        ids = frame.iloc[evaluation[-1]].id
        before = rank_variant(evaluation, UNCHANGED)
        expected = original.set_index('id').loc[ids, 'predictions'].to_numpy()
        assert np.array_equal(expected, [' '.join(row) for row in before])
        after = rank_variant(evaluation, chosen)
        same_novelty_slots(before, after)
        test_top1_changes = int((before[:, 0] != after[:, 0]).sum())
        test_ranking_changes = int((before != after).any(axis=1).sum())
        values = pd.Series([' '.join(row) for row in after], index=ids)
        mask = test.species == SPECIES
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(values)
    verify_submission(output, test, train)
    path = 'submission_confirmed_anchors.csv' if not output.equals(original) else BASE
    if path != BASE:
        output.to_csv(ROOT / path, index=False)
    report = {'recommendation': path, 'selected': path != BASE, 'parameters': chosen,
              'first_two': first['validation'], 'additional_holdout': info,
              'first_predictions_changed': test_top1_changes, 'rankings_changed': test_ranking_changes,
              'test_rows': len(output)}
    (ROOT / 'confirmed_anchor_results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
