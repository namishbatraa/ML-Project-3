"""Rerank wildlife identities with supervised appearance likelihoods."""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from identity_likelihood import appearance_channels
from improve_v2 import model
from improve_v3 import SEEDS
from verify_query_rank import (PairEvidence, blocks, concatenate, estimate_query_weights, evaluate,
                               probability_consensus, split_indices)
from wildlife import DATA, ROOT, load


UNKNOWN = 'new_individual'
AUDITS = (6300, 8881)


def add_appearance(data, identities, likelihood, gallery_labels):
    lookup = {label: index for index, label in enumerate(identities)}
    counts = pd.Series(gallery_labels).value_counts().to_dict()
    order = np.argsort(-np.nan_to_num(likelihood, nan=-1e9), axis=1)
    first = np.take_along_axis(likelihood, order[:, :1], axis=1)[:, 0]
    second = np.take_along_axis(likelihood, order[:, 1:2], axis=1)[:, 0]
    gaps = first - second
    span = blocks(data)
    assembled = {key: [] for key in data}
    for row, (lo, hi) in enumerate(zip(span[:-1], span[1:])):
        names = list(data['names'][lo:hi])
        old = data['X'][lo:hi].copy()
        unknown_pos = names.index(UNKNOWN)
        template = old[unknown_pos].copy()
        template[:14] = np.nan
        template[14] = 0
        template[39:41] = np.nan
        template[41:86:5] = np.nan
        template[45:86:5] = np.nan
        template[92:94] = np.nan
        # Introduce identities supported by appearance even if they missed
        # the previous nearest-neighbour candidate list.
        for column in (0, 3, 4):
            label = identities[order[row, 0, column]]
            if label not in names:
                new_row = template.copy()
                new_row[10] = np.log1p(counts[label])
                names.append(label)
                old = np.vstack([old, new_row])

        idx = np.array([lookup.get(label, -1) for label in names])
        score = likelihood[row, np.maximum(0, idx)].copy()
        score[idx < 0] = 0
        best = np.broadcast_to(first[row], score.shape)
        margin = np.broadcast_to(gaps[row], score.shape)
        added = np.stack([score, best, margin, score - best], axis=2).reshape(len(names), -1)
        assembled['X'].append(np.column_stack([old, added]))
        assembled['names'].append(np.asarray(names))
        assembled['query'].append(np.repeat(data['query'][lo], len(names)))
        truth = data['groups'][lo]
        assembled['groups'].append(np.repeat(truth, len(names)))
        target = UNKNOWN if data['y'][lo + unknown_pos] else truth
        assembled['y'].append(np.asarray(names) == target)
    return {key: np.concatenate(value) for key, value in assembled.items()}


def get_split(train, frame, features, species, seed, folder):
    original_path = ROOT / f'query_rank_cache/{species}_{seed}.npz'
    with np.load(original_path) as saved:
        baseline = {key: saved[key] for key in ('X', 'query', 'names', 'groups', 'y')}
        neighbors, links = saved['neighbors'], saved['link_probability']
    path = folder / f'{species}_{seed}.npz'
    if path.exists():
        with np.load(path) as saved:
            return dict(saved), neighbors, links

    gallery, queries = split_indices(train, frame, species, seed)
    assert np.array_equal(queries, baseline['query'][blocks(baseline)[:-1]])
    views = frame.viewpoint.fillna('missing').to_numpy()
    identities = frame.identity.to_numpy()
    names, channels = appearance_channels(features, identities, views[gallery], views[queries], gallery, queries)
    augmented = add_appearance(baseline, names, channels, identities[gallery])
    np.savez_compressed(path, **augmented)
    print(f'{species} {seed}: {len(queries)} queries, {len(augmented["y"]) - len(baseline["y"])} new candidates', flush=True)
    return augmented, neighbors, links


def predict(train, target, sample_weight=None, grouped=True):
    """Return retrieval ranking scores and a query-level novelty probability."""
    query_train = train['names'] == UNKNOWN
    query_target = target['names'] == UNKNOWN
    out = np.zeros(len(target['y']))
    unseen = np.zeros_like(out)
    if grouped:
        split = GroupKFold(4).split(target['X'], target['y'], target['groups'])
    else:
        split = [(None, np.arange(len(out)))]
    for fold, (_, held_out) in enumerate(split, 1):
        keep = np.ones(len(train['y']), dtype=bool)
        if grouped:
            keep &= ~np.isin(train['groups'], np.unique(target['groups'][held_out]))
        weights = None if sample_weight is None else sample_weight[keep]
        classifier = model().fit(train['X'][keep], train['y'][keep], sample_weight=weights)
        out[held_out] = classifier.predict_proba(target['X'][held_out])[:, 1]

        known_queries = query_train & keep
        unknown_rows = held_out[query_target[held_out]]
        novelty_model = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=9, learning_rate=.055,
                                                       l2_regularization=12, min_samples_leaf=55,
                                                       random_state=761)
        novelty_weights = None if sample_weight is None else sample_weight[known_queries]
        novelty_model.fit(train['X'][known_queries], train['y'][known_queries], sample_weight=novelty_weights)
        unseen[unknown_rows] = novelty_model.predict_proba(target['X'][unknown_rows])[:, 1]
        print(f'  fold {fold} complete', flush=True)
    return out, unseen[query_target]


def rerank(data, scores, neighbors, links, novelty_mix):
    dense, names = probability_consensus(data, scores[0], neighbors, links, .6)
    if novelty_mix:
        new_column = np.searchsorted(names, UNKNOWN)
        new_p = (1 - novelty_mix) * dense[:, new_column] + novelty_mix * scores[1]
        dense[:, new_column] = 0
        dense *= (1 - new_p[:, None]) / np.maximum(dense.sum(axis=1, keepdims=True), 1e-9)
        dense[:, new_column] = new_p
    return evaluate(data, dense, names)


def main():
    import argparse
    from gallery_evidence import append_gallery_channels, gallery_channels

    parser = argparse.ArgumentParser()
    parser.add_argument('--gallery-evidence', action='store_true')
    args = parser.parse_args()
    train, test, frame, features = load()
    cache = ROOT / 'engineered_cache'
    cache.mkdir(exist_ok=True)
    previous = pd.read_csv(ROOT / 'submission_private_candidate.csv')
    baseline = json.loads((ROOT / 'private_candidate_results.json').read_text())
    output = previous.copy()
    report = {}
    for species in ('hyena', 'leopard'):
        evidence = PairEvidence(frame, species) if args.gallery_evidence else None

        def get(seed):
            data, neighbors, links = get_split(train, frame, features, species, seed, cache)
            if evidence is not None:
                path = cache / f'{species}_{seed}_gallery.npz'
                if path.exists():
                    with np.load(path) as saved:
                        data = dict(saved)
                else:
                    gallery, queries = split_indices(train, frame, species, seed)
                    data = append_gallery_channels(data, *gallery_channels(evidence, gallery, queries))
                    np.savez_compressed(path, **data)
                print(species, seed, 'gallery likelihood features ready', flush=True)
            return data, neighbors, links

        development, dev_neighbors, dev_links = concatenate([get(seed) for seed, _ in SEEDS])
        audits = {seed: get(seed) for seed in AUDITS}
        test_data, test_neighbors, test_links = get('test')
        weight = None
        reference = baseline['selected'][species]
        if reference['model'] == 'test weighted':
            weight = estimate_query_weights(development, test_data)(development)
            weight = np.repeat(weight, np.diff(blocks(development)))

        print(species, 'grouped development', flush=True)
        scores = predict(development, development, weight)
        audit_scores = {}
        for seed, (data, _, _) in audits.items():
            print(species, 'audit', seed, flush=True)
            audit_scores[seed] = predict(development, data, weight)
        configurations = []
        for novelty_mix in (0., .2, .4, .6):
            ap, _ = rerank(development, scores, dev_neighbors, dev_links, novelty_mix)
            measures = {'novelty_mix': novelty_mix, 'grouped_map': float(ap.mean()), 'grouped_queries': len(ap)}
            for seed, (data, neighbors, links) in audits.items():
                audit_ap, _ = rerank(data, audit_scores[seed], neighbors, links, novelty_mix)
                measures[f'audit_{seed}'] = float(audit_ap.mean())
                measures[f'audit_{seed}_queries'] = len(audit_ap)
            configurations.append(measures)

        winner = max(configurations, key=lambda row: (row['audit_6300'] + row['audit_8881']) / 2)
        improved = (winner['audit_6300'] >= reference['audit_6300'] - .001
                    and winner['grouped_map'] >= reference['grouped_map'] - .002
                    and winner['audit_6300'] + winner['audit_8881'] > reference['audit_6300'] + reference['audit_8881'])
        report[species] = {'selected': winner if improved else reference, 'appearance_selected': improved,
                           'baseline': reference, 'configurations': configurations}
        print(species, json.dumps(report[species]), flush=True)
        if improved:
            test_scores = predict(development, test_data, weight, grouped=False)
            _, names = rerank(test_data, test_scores, test_neighbors, test_links, winner['novelty_mix'])
            query_ids = frame.iloc[test_data['query'][blocks(test_data)[:-1]]].id
            replacements = pd.Series([' '.join(row) for row in names], index=query_ids)
            mask = test.species == species
            output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(replacements)

    sample = pd.read_csv(DATA / 'reid_student_data_main/sample_submission.csv')
    assert output.columns.equals(sample.columns) and output.id.equals(test.id) and output.id.is_unique
    species_by_id = train.set_index('identity').species.to_dict()
    for row, species in zip(output.predictions.str.split(), test.species):
        assert len(row) == len(set(row)) == 5
        assert all(label == UNKNOWN or species_by_id.get(label) == species for label in row)

    changed = not output.equals(previous)
    suffix = '_gallery' if args.gallery_evidence else ''
    destination = f'submission_engineered{suffix}.csv' if changed else 'submission_private_candidate.csv'
    if changed:
        output.to_csv(ROOT / destination, index=False)
    summary = {'recommendation': destination, 'test_rows': len(output), 'species': report,
               'rank_one_changes': int((output.predictions.str.split().str[0] != previous.predictions.str.split().str[0]).sum())}
    (ROOT / f'engineered_results{suffix}.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('Verified', len(output), 'rows in', destination, flush=True)


if __name__ == '__main__':
    main()
