"""Add scratch-trained pose features to the existing leopard ranker."""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from appearance_stress import stress_features, stress_split
from appearance_training import TRAINING_SEEDS
from improve_v2 import model
from improve_v3 import SEEDS
from pose_mlp import pose_mlp
from verify_query_rank import blocks, evaluate, probability_consensus, split_indices
from wildlife import DATA, ROOT, load


AUDITS = (44291, 51901)
UNKNOWN = 'new_individual'
FIELDS = ('X', 'query', 'names', 'groups', 'y')


def read(path):
    with np.load(path) as saved:
        return dict(saved)


def combine(parts):
    return {name: np.concatenate([part[name] for part in parts]) for name in FIELDS}


def scale_rows(values):
    return (values - values.mean(axis=1, keepdims=True)) / np.maximum(values.std(axis=1, keepdims=True), 1e-7)


def append_pose(data, gallery_labels, identities, channels, linear):
    combined = scale_rows(linear) + .35 * scale_rows(channels[:, :, 0]) + .15 * scale_rows(channels[:, :, 1])
    all_scores = np.dstack([channels, combined])
    order = np.argsort(-all_scores, axis=1)
    sorted_scores = np.take_along_axis(all_scores, order[:, :2], axis=1)
    best = sorted_scores[:, 0]
    margin = best - sorted_scores[:, 1]
    class_index = {label: i for i, label in enumerate(identities)}
    _, label_count = np.unique(gallery_labels, return_counts=True)
    spans = blocks(data)
    records = {name: [] for name in FIELDS}
    for row, (lo, hi) in enumerate(zip(spans[:-1], spans[1:])):
        tokens = list(data['names'][lo:hi])
        features = data['X'][lo:hi]
        unseen_row = tokens.index(UNKNOWN)
        template = features[unseen_row].copy()
        # Leave unavailable retrieval fields missing for a new candidate.
        template[:14] = np.nan
        template[14] = 0
        template[39:41] = np.nan
        template[41:86:5] = np.nan
        template[45:86:5] = np.nan
        template[92:94] = np.nan
        template[94::4] = np.nan
        template[97::4] = np.nan
        for j in np.unique(order[row, 0]):
            name = identities[j]
            if name in tokens:
                continue
            row_features = template.copy()
            row_features[10] = np.log1p(label_count[j])
            features = np.vstack([features, row_features])
            tokens.append(name)
        candidate = np.array([class_index.get(name, -1) for name in tokens])
        scores = all_scores[row, np.maximum(candidate, 0)].copy()
        scores[candidate < 0] = 0
        repeated_best = np.broadcast_to(best[row], scores.shape)
        repeated_gap = np.broadcast_to(margin[row], scores.shape)
        extra = np.column_stack([scores, repeated_best, repeated_gap, scores - repeated_best])
        records['X'].append(np.column_stack([features, extra]).astype(np.float32))
        records['names'].append(np.asarray(tokens))
        records['query'].append(np.repeat(data['query'][lo], len(tokens)))
        truth = data['groups'][lo]
        records['groups'].append(np.repeat(truth, len(tokens)))
        expected = UNKNOWN if data['y'][lo + unseen_row] else truth
        records['y'].append(np.asarray(tokens) == expected)
    return {name: np.concatenate(items) for name, items in records.items()}


def load_cases(train, frame, features):
    raw = np.load(ROOT / 'cosine.npy', mmap_mode='r')
    label = frame.identity.to_numpy()
    viewpoints = frame.viewpoint.fillna('missing').to_numpy()
    folder = ROOT / 'engineered_cache'
    seed_list = [seed for seed, _ in SEEDS] + list(TRAINING_SEEDS) + list(AUDITS) + ['test']
    base, new = {}, {}
    for seed in seed_list:
        if seed in TRAINING_SEEDS + AUDITS:
            gallery, queries = stress_split(train, 'leopard', raw, seed=seed)
        else:
            gallery, queries = split_indices(train, frame, 'leopard', seed)
        if seed in TRAINING_SEEDS:
            source = folder / f'leopard_appearance_training_{seed}.npz'
        elif seed == 44291:
            source = folder / 'leopard_stress_gallery.npz'
        elif seed == 51901:
            source = folder / 'leopard_audit_51901_gallery.npz'
            if not source.exists():
                _, _, case, neighbors, links = stress_features(train, frame, features, 'leopard', seed=seed)
                np.savez_compressed(source, **case, neighbors=neighbors, links=links)
        else:
            source = folder / f'leopard_{seed}_gallery.npz'
        base[seed] = read(source)
        assert np.array_equal(queries, base[seed]['query'][blocks(base[seed])[:-1]])
        output = folder / f'leopard_pose_net_{seed}.npz'
        if output.exists():
            new[seed] = read(output)
            continue
        probe = ROOT / f'pose_mlp_probe_{seed}.npz'
        try:
            preview = read(probe)
            identities, scores, linear = preview['identities'], preview['scores'], preview['baseline']
        except (FileNotFoundError, ValueError):
            # Earlier probe files used NumPy object labels; regenerate
            # those signals without enabling pickled arrays.
            identities, scores, linear = pose_mlp(features, gallery, queries, label, viewpoints)
            if seed in AUDITS:
                np.savez_compressed(probe, identities=identities, scores=scores, baseline=linear)
        new[seed] = append_pose(base[seed], label[gallery], identities, scores, linear)
        np.savez_compressed(output, **new[seed])
        print('MLP gallery features ready', seed, len(queries), flush=True)
    return base, new


def learn(training, target, weight, train_mask):
    ranker = model().fit(training['X'][train_mask], training['y'][train_mask], sample_weight=weight[train_mask])
    return ranker.predict_proba(target)[:, 1]


def grouped_predictions(base, new, seeds):
    a, b = [combine([data[seed] for seed in seeds]) for data in (base, new)]
    u, v = [combine([data[seed] for seed in AUDITS]) for data in (base, new)]
    p, q = np.zeros(len(u['y'])), np.zeros(len(v['y']))
    positional_weights = []
    for data in (base, new):
        positional_weights.append(np.concatenate([np.full(len(data[s]['y']), 1.5 if s in TRAINING_SEEDS else 1.)
                                                   for s in seeds]))
    for fold, (_, test_rows) in enumerate(GroupKFold(4).split(u['X'], u['y'], u['groups']), 1):
        excluded = np.unique(u['groups'][test_rows])
        new_rows = np.isin(v['groups'], excluded)
        p[test_rows] = learn(a, u['X'][test_rows], positional_weights[0], ~np.isin(a['groups'], excluded))
        q[new_rows] = learn(b, v['X'][new_rows], positional_weights[1], ~np.isin(b['groups'], excluded))
        print('Paired validation fold', fold, 'complete', flush=True)
    return p, q, positional_weights


def density(data, prediction, neighbors, links):
    return probability_consensus(data, prediction, neighbors, links, .6)


def mix_density(old, new, weight):
    a, old_names = old
    b, new_names = new
    out = b * weight
    out[:, np.searchsorted(new_names, old_names)] += (1 - weight) * a
    return out, new_names


def validation_report(base, new, predictions, frame, train):
    prev, trial = predictions
    reports = {}
    scores = {}
    old_start, new_start = 0, 0
    labels = frame.identity.to_numpy()
    views = frame.viewpoint.fillna('missing').to_numpy()
    raw = np.load(ROOT / 'cosine.npy', mmap_mode='r')
    for seed in AUDITS:
        a, b = base[seed], new[seed]
        old_end, new_end = old_start + len(a['y']), new_start + len(b['y'])
        da = density(a, prev[old_start:old_end], a['neighbors'], a['links'])
        db = density(b, trial[new_start:new_end], a['neighbors'], a['links'])
        old_start, new_start = old_end, new_end
        scores[seed] = (da, db)
        gallery, queries = stress_split(train, 'leopard', raw, seed=seed)
        known = np.isin(labels[queries], labels[gallery])
        same_view = (labels[queries, None] == labels[gallery]) & (views[queries, None] == views[gallery])
        cross_view = known & ~same_view.any(axis=1)
        metrics = []
        for weight in (0., .35, .65, 1.):
            ap, _ = evaluate(b, *mix_density(da, db, weight))
            metrics.append(dict(weight=weight, all=float(ap.mean()), known=float(ap[known].mean()),
                                different_view=float(ap[cross_view].mean()), unseen=float(ap[~known].mean())))
        reports[seed] = dict(queries=len(queries), different_view_queries=int(cross_view.sum()), metrics=metrics)
        print(seed, reports[seed], flush=True)
    return reports, scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    train, test, frame, features = load()
    base, new = load_cases(train, frame, features)
    if args.prepare:
        return
    seeds = [seed for seed, _ in SEEDS] + list(TRAINING_SEEDS)
    old_p, new_p, weights = grouped_predictions(base, new, seeds)
    reports, densities = validation_report(base, new, (old_p, new_p), frame, train)
    # Choose the mixture on the first split and carry it unchanged to the second.
    first = reports[AUDITS[0]]['metrics']
    chosen = max(first, key=lambda item: item['all'])
    weight = chosen['weight']
    second = reports[AUDITS[1]]['metrics']
    confirmed = next(item for item in second if item['weight'] == weight)
    supported = (weight > 0 and confirmed['all'] > second[0]['all'] + .001)
    for seed, (a, b) in densities.items():
        probabilities, names = mix_density(a, b, weight if supported else 0.)
        np.savez_compressed(ROOT / f'pose_rank_audit_{seed}.npz', probabilities=probabilities, names=names)

    output = pd.read_csv(ROOT / 'submission_feature_pipeline.csv')
    a, b = base['test'], new['test']
    lhs, rhs = [combine([cases[s] for s in seeds]) for cases in (base, new)]
    old_prob = learn(lhs, a['X'], weights[0], np.ones(len(lhs['y']), bool))
    reference = density(a, old_prob, *test_links())
    if supported:
        new_prob = learn(rhs, b['X'], weights[1], np.ones(len(rhs['y']), bool))
        candidate = density(b, new_prob, *test_links())
        probabilities, names = mix_density(reference, candidate, weight)
        _, ranked = evaluate(b, probabilities, names)
        update_leopards(output, test, frame, b, ranked)
    else:
        probabilities, names = reference
    np.savez_compressed(ROOT / 'pose_rank_test.npz', probabilities=probabilities, names=names)
    verify_submission(output, test, train)
    if supported:
        output.to_csv(ROOT / 'submission_pose_rank.csv', index=False)
    result = {'recommended': 'submission_pose_rank.csv' if supported else 'submission_feature_pipeline.csv',
              'selected': supported, 'validation_weight': weight, 'audits': reports}
    (ROOT / 'pose_rank_results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(result['recommended'], 'validated', len(output), 'rows', flush=True)


def test_links():
    related = read(ROOT / 'query_rank_cache/leopard_test.npz')
    return related['neighbors'], related['link_probability']


def update_leopards(output, test, frame, case, ranks):
    queries = case['query'][blocks(case)[:-1]]
    replacements = pd.Series([' '.join(row) for row in ranks], index=frame.iloc[queries].id)
    mask = test.species == 'leopard'
    output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(replacements)


def verify_submission(output, test, train):
    sample = pd.read_csv(DATA / 'reid_student_data_main/sample_submission.csv')
    assert output.id.equals(test.id) and output.id.is_unique and output.columns.equals(sample.columns)
    known = train.set_index('identity').species.to_dict()
    for row, species in zip(output.predictions.str.split(), test.species):
        assert len(row) == len(set(row)) == 5
        assert all(name == UNKNOWN or known.get(name) == species for name in row)


if __name__ == '__main__':
    main()
