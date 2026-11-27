"""Combine geometry, independent gallery scores, and linked-sighting evidence."""
import json

import numpy as np
import pandas as pd

from descriptor_search import (candidates, exact_geometry, index_data, ranking as geometry_rank,
                               FOLDER as DESCRIPTOR_CACHE)
from gallery_adaptation import domain_columns, sample_importance
from gallery_metric_modes import split_for
from known_identity_head import UNKNOWN, score
from multi_retrieval import CACHE
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import BASE, SPLITS, insert_novel, prepare
from run_listwise import CALIBRATION, CONFIRMATION
from sighting_tree import case_scores, independent_mass
from wildlife import ROOT, load


SPECIES = 'leopard'


def pack_cases(train, frame, x, prior, current, seed, index, test_domain, reference_case=None):
    pack = prepare(train, frame, x, SPECIES, seed, prior, current, None, reference_case=reference_case)
    gallery, query = split_for(train, frame, SPECIES, seed)
    assert np.array_equal(query, pack[1]['query'])
    data = read(CACHE / f'{SPECIES}_{seed}.npz')
    forecasts = read(CACHE / f'{SPECIES}_{seed}_predictions.npz')
    assert np.array_equal(data['names'], forecasts['names'])
    ids = frame.identity.to_numpy()
    retrieved, _ = candidates(index, gallery, query, SPECIES, seed)
    local = exact_geometry(train, frame, query, retrieved, pack, SPECIES, seed)
    source = independent_mass(data, forecasts, SPECIES, pack[7], pack[5])
    density = sample_importance(domain_columns(data), test_domain)
    return pack, query, data, source, retrieved[:, :9], ids, local, density


def novelty_position(before):
    has = before == UNKNOWN
    return np.where(has.any(axis=1), has.argmax(axis=1), 5)


def neighborhood(case, cutoff, intensity):
    pack, _, data, source, retrieved, identity, evidence, _ = case
    graph, active = case_scores(pack, source, data, cutoff, intensity)
    neighbors, links = data['neighbors'], data['links']
    leader = graph[:, :-1].argmax(axis=1)
    witness_score = source[neighbors, leader[:, None]]
    witness = (links * witness_score).max(axis=1)
    determined = source[:, :-1].argmax(axis=1)
    direct = source[np.arange(len(leader)), leader]
    consistent = (determined == leader) | (direct >= .28)
    best = evidence.argmax(axis=1)
    local = evidence[np.arange(len(best)), best]
    chosen = identity[retrieved[np.arange(len(best)), best]]
    exact_agrees = (chosen == pack[7][leader]) & (local >= 11.)
    exact_conflicts = (chosen != pack[7][leader]) & (local >= 16.)
    return graph, active, witness, consistent, local, exact_agrees, exact_conflicts


def fused(case, signals, setting):
    pack, _, _, _, photos, identity, evidence, _ = case
    old = pack[2]
    graph, usable, witness, direct_support, _, sift_agrees, sift_conflicts = signals
    marginal, strength, need_agreement, novelty_gate = setting
    output = geometry_rank(pack, photos, identity, evidence, (11., marginal))
    if strength == 0:
        return output
    names, starting = pack[7], pack[6]
    combined = starting * (1. - strength)
    graph_known = graph[:, :-1]
    combined += strength * graph_known / np.maximum(graph_known.sum(axis=1, keepdims=True), 1e-10)
    # Use the geometry vote over the joint known ordering when independent
    # SIFT evidence and the message-passing hypothesis agree.
    winner = graph_known.argmax(axis=1)
    combined[np.arange(len(old)), winner] += .16 * sift_agrees
    active = usable & ~sift_conflicts & (pack[5] < .88) & (pack[4][:, 0] < .93)
    active &= (witness >= need_agreement) | sift_agrees
    old_pos = novelty_position(old)
    pos = old_pos.copy()
    if novelty_gate:
        p_unknown = graph[:, -1]
        sorted_known = np.sort(graph[:, :-1], axis=1)[:, -5:]
        nominated = (sorted_known > p_unknown[:, None]).sum(axis=1)
        # Remove the unseen label from an early slot only when another
        # sighting supports the same known identity as the direct gallery.
        corroborated = active & (direct_support | sift_agrees) & (witness >= .72)
        corroborated &= nominated > old_pos
        pos[corroborated] = nominated[corroborated]
    known = names[np.argsort(-combined[active], axis=1, kind='stable')[:, :5]].astype(old.dtype)
    output[active] = insert_novel(known, pos[active])
    return output


def receipt(case, result):
    pack, _, _, _, _, _, _, density = case
    original = pack[2]
    groups, novel = pack[1]['groups'], pack[1]['novel']
    truth = np.where(novel, UNKNOWN, groups)
    old = ((original == truth[:, None]) / np.arange(1, 6)).sum(axis=1)
    new = ((result == truth[:, None]) / np.arange(1, 6)).sum(axis=1)
    return {'baseline': score(pack[0], original), 'candidate': score(pack[0], result),
            'test_like_baseline': float(np.average(old, weights=density)),
            'test_like_candidate': float(np.average(new, weights=density)),
            'top1_changes': int((original[:, 0] != result[:, 0]).sum()),
            'new_top5_hits': int(((old == 0) & (new > 0)).sum())}


def main():
    train, test, frame, x = load()
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species'][SPECIES]
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species'][SPECIES]['setting']
    DESCRIPTOR_CACHE.mkdir(exist_ok=True)
    index = index_data(train, frame, SPECIES)
    domain = domain_columns(read(CACHE / f'{SPECIES}_test.npz'))
    checks = {}
    families = {
        'keep_novelty': [(.18, w, agree, False) for w in (.20, .38, .55) for agree in (.60, .74, .87)],
        'require_evidence_for_novelty_move': [(.18, w, agree, True) for w in (.25, .45, .65) for agree in (.60, .74, .87)],
    }
    for seed in SPLITS[SPECIES]:
        case = pack_cases(train, frame, x, prior, current, seed, index, domain)
        signals = neighborhood(case, .92, .32)
        if seed == CALIBRATION:
            chosen = {name: max(options, key=lambda cfg: score(
                case[0][0], fused(case, signals, cfg))['all']) for name, options in families.items()}
        checks[str(seed)] = {}
        for name, cfg in chosen.items():
            metrics = receipt(case, fused(case, signals, cfg))
            checks[str(seed)][name] = metrics
            print(seed, name, cfg, metrics, flush=True)
    viable = [name for name in families if all(
        result[name]['candidate']['all'] > result[name]['baseline']['all'] + 1e-10 for result in checks.values())
        and checks[str(CONFIRMATION)][name]['test_like_candidate'] > checks[str(CONFIRMATION)][name]['test_like_baseline']]
    selected = max(viable, key=lambda name: checks[str(CONFIRMATION)][name]['candidate']['all']) if viable else None
    output = pd.read_csv(ROOT / BASE)
    report = {'recommendation': BASE, 'selected': selected, 'settings': chosen, 'validation': checks}
    if selected is not None:
        case = pack_cases(train, frame, x, prior, current, 'test', index, domain)
        new = fused(case, neighborhood(case, .92, .32), chosen[selected])
        ids = frame.iloc[case[1]].id
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(row) for row in case[0][2]])
        mask = test.species == SPECIES
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(
            pd.Series([' '.join(row) for row in new], index=ids))
        report['recommendation'] = 'submission_corroborated_ensemble.csv'
        report['test_first_changes'] = int((new[:, 0] != case[0][2][:, 0]).sum())
    verify_submission(output, test, train)
    assert set(train.id).isdisjoint(output.id)
    if report['recommendation'] != BASE:
        output.to_csv(ROOT / report['recommendation'], index=False)
    report['rows'] = len(output)
    (ROOT / 'corroborated_ensemble_results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(report['recommendation'], len(output), 'verified test IDs', flush=True)


if __name__ == '__main__':
    main()
