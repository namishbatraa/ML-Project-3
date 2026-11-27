"""Normalize candidate matches against gallery impostor similarities."""
import json

import numpy as np
import pandas as pd

from appearance_stress import stress_split
from compare_original_audit import training_cases
from improve_v3 import SEEDS
from listwise_mlp import CandidateMLP
from pose_rank_pipeline import combine, density, read, verify_submission
from run_listwise import CALIBRATION, CONFIRMATION, audit_case, matched_folds
from verify_query_rank import blocks, evaluate, split_indices
from wildlife import ROOT, load


SPECIES = 'hyena'
UNKNOWN = 'new_individual'


def impostor_channels(white, local, g, q, target_identity, viewpoints):
    a, b = local[g], local[q]
    gallery_labels = target_identity[g]
    reference = white[np.ix_(a, a)].copy()
    reference[gallery_labels[:, None] == gallery_labels] = -1
    tail = np.partition(reference, -20, axis=0)[-20:]
    normalizer = tail.mean(axis=0)
    spread = (tail.std(axis=0) + .065)**.65
    direct = white[np.ix_(b, a)]
    weak = direct - .5 * normalizer
    strong = (direct - normalizer) / spread
    pose = strong.copy()
    for view in np.unique(viewpoints[q]):
        comparable = viewpoints[g] == view
        if comparable.sum() < 60:
            continue
        negatives = reference[comparable]
        group_tail = np.partition(negatives, -12, axis=0)[-12:]
        enough = (group_tail > -1).all(axis=0)
        center = np.where(enough, group_tail.mean(axis=0), normalizer)
        scale = np.where(enough, (group_tail.std(axis=0) + .065)**.65, spread)
        rows = viewpoints[q] == view
        pose[rows] = .5 * strong[rows] + .5 * ((direct[rows] - center) / scale)
    names = np.unique(gallery_labels)
    channels = []
    for name in names:
        mask = gallery_labels == name
        robust = strong[:, mask]
        top = np.sort(robust, axis=1)[:, -2:]
        channels.append(np.column_stack([weak[:, mask].max(axis=1), top[:, -1], top.mean(axis=1), pose[:, mask].max(axis=1)]))
    return names, np.stack(channels, axis=1)


def append_features(data, names, values, gallery_labels):
    bounds = blocks(data)
    lookup = {name: idx for idx, name in enumerate(names)}
    counts = dict(pd.Series(gallery_labels).value_counts())
    top = np.argmax(values, axis=1)
    best = values.max(axis=1)
    margin = best - np.partition(values, -2, axis=1)[:, -2]
    parts = {key: [] for key in ('X', 'query', 'names', 'groups', 'y')}
    for r, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
        original = data['X'][lo:hi]
        labels = list(data['names'][lo:hi])
        unseen = labels.index(UNKNOWN)
        template = original[unseen].copy()
        template[:14] = np.nan
        template[14] = 0
        template[39:41] = np.nan
        template[41:86:5] = np.nan
        template[45:86:5] = np.nan
        template[92:94] = np.nan
        template[94::4] = np.nan
        template[97::4] = np.nan
        for idx in np.unique(top[r, [0, 1, 3]]):
            label = names[idx]
            if label not in labels:
                new = template.copy()
                new[10] = np.log1p(counts[label])
                original = np.vstack([original, new])
                labels.append(label)
        idx = np.array([lookup.get(name, -1) for name in labels])
        own = values[r, np.maximum(idx, 0)].copy()
        own[idx < 0] = 0
        extra = np.stack([own, np.broadcast_to(best[r], own.shape), np.broadcast_to(margin[r], own.shape), own - best[r]], axis=-1)
        truth = data['groups'][lo]
        target = UNKNOWN if data['y'][lo + unseen] else truth
        parts['X'].append(np.column_stack([original, extra.reshape(len(labels), -1)]).astype(np.float32))
        parts['query'].append(np.repeat(data['query'][lo], len(labels)))
        parts['groups'].append(np.repeat(truth, len(labels)))
        parts['names'].append(np.asarray(labels))
        parts['y'].append(np.asarray(labels) == target)
    return {key: np.concatenate(value) for key, value in parts.items()}


def prepare(train, frame, features):
    root = ROOT / 'impostor_cache'
    root.mkdir(exist_ok=True)
    raw = np.load(ROOT / 'cosine.npy', mmap_mode='r')
    white = np.load(ROOT / 'sim_hyena_0.5.npy', mmap_mode='r')
    local = np.full(len(frame), -1)
    local[frame.species.to_numpy() == SPECIES] = np.arange(len(white))
    labels = frame.identity.to_numpy()
    view = frame.viewpoint.fillna('missing').to_numpy()
    cases = {}
    for seed in [s for s, _ in SEEDS] + [CALIBRATION, CONFIRMATION, 'test']:
        target = root / f'hyena_{seed}.npz'
        if target.exists():
            cases[seed] = read(target)
            continue
        if seed == CONFIRMATION:
            baseline = audit_case(SPECIES, seed, train, frame, features)
            g, q = stress_split(train, SPECIES, raw, seed=seed)
        else:
            baseline = read(ROOT / f'engineered_cache/hyena_{seed}_gallery.npz')
            g, q = split_indices(train, frame, SPECIES, seed)
        assert np.array_equal(q, baseline['query'][blocks(baseline)[:-1]])
        names, scores = impostor_channels(white, local, g, q, labels, view)
        cases[seed] = append_features(baseline, names, scores, labels[g])
        np.savez_compressed(target, **cases[seed])
        print('Hyena gallery calibration ready', seed, len(q), flush=True)
    return cases


def training_weights(cases):
    _, ordinary, _, old_weight = training_cases(SPECIES)
    train = combine([cases[seed] for seed, _ in SEEDS])
    starts = blocks(ordinary)[:-1]
    assert np.array_equal(ordinary['query'][starts], train['query'][blocks(train)[:-1]])
    return train, np.repeat(old_weight[starts], np.diff(blocks(train)))


def update_mass(old, new, choice):
    a, a_names = old
    b, b_names = new
    if choice == 0.:
        return old
    labels = np.union1d(a_names, b_names)
    together = np.zeros((len(a), len(labels)), dtype=np.float32)
    together[:, np.searchsorted(labels, a_names)] = (1 - choice) * a
    together[:, np.searchsorted(labels, b_names)] += choice * b
    return together, labels


def validated(train, frame, features, cases, new_train, weights, seed, choices):
    baseline = audit_case(SPECIES, seed, train, frame, features)
    actual = cases[seed]
    nn = read(ROOT / f'query_rank_cache/hyena_{seed}.npz') if seed == CALIBRATION else baseline
    links = (nn['neighbors'], nn['link_probability'] if seed == CALIBRATION else nn['links'])
    saved = read(ROOT / f'listwise_cache/hyena_{seed}_paired.npz')
    assert np.array_equal(saved['query'], baseline['query']) and np.array_equal(saved['names'], baseline['names'])
    old_mass = density(baseline, saved['mlp'], *links)
    scores = np.zeros(len(actual['y']))
    for number, exclude in enumerate(matched_folds(SPECIES, seed, baseline), 1):
        keep = ~np.isin(new_train['groups'], exclude)
        holdout = np.isin(actual['groups'], exclude)
        train_rows = {key: val[keep] for key, val in new_train.items()}
        test_rows = {key: val[holdout] for key, val in actual.items()}
        scores[holdout] = CandidateMLP(seed=110 + number).fit(train_rows, weights[keep]).predict(test_rows)
        print(f'Hyena {seed}: gallery calibration fold {number}/4', flush=True)
    new_mass = density(actual, scores, *links)
    report = {choice: float(evaluate(actual, *update_mass(old_mass, new_mass, choice))[0].mean()) for choice in choices}
    print('Hyena', seed, report, flush=True)
    return report


def main():
    train, test, frame, features = load()
    cases = prepare(train, frame, features)
    new_train, weights = training_weights(cases)
    first = validated(train, frame, features, cases, new_train, weights, CALIBRATION, (0., .25, .5, .75, 1.))
    mix = max(first, key=first.get)
    second = validated(train, frame, features, cases, new_train, weights, CONFIRMATION, (0., mix))
    use_new = mix > 0 and first[mix] >= first[0.] + .001 and second[mix] >= second[0.] + .001
    result = {'accepted': use_new, 'mixture': mix, 'original_harder': first, 'appearance_holdout': second}
    if use_new:
        linked = read(ROOT / 'query_rank_cache/hyena_test.npz')
        links = (linked['neighbors'], linked['link_probability'])
        data = cases['test']
        _, ordinary, _, original_weights = training_cases(SPECIES)
        original = read(ROOT / 'engineered_cache/hyena_test_gallery.npz')
        original_scores = CandidateMLP().fit(ordinary, original_weights).predict(original)
        old_mass = density(original, original_scores, *links)
        _, old_order = evaluate(original, *old_mass)
        existing = read(ROOT / 'listwise_cache/hyena_test_ranks.npz')
        assert np.array_equal(old_order, existing['ordered'])
        new_scores = CandidateMLP().fit(new_train, weights).predict(data)
        combined = update_mass(old_mass, density(data, new_scores, *links), mix)
        _, ranks = evaluate(data, *combined)
        queries = data['query'][blocks(data)[:-1]]
        assert np.array_equal(queries, existing['queries'])
        original_file = ROOT / 'submission_sighting_consensus.csv'
        file = original_file if original_file.exists() else ROOT / 'submission_listwise.csv'
        output = pd.read_csv(file)
        mask = test.species == SPECIES
        replacements = pd.Series([' '.join(row) for row in ranks], index=frame.iloc[queries].id)
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(replacements)
        verify_submission(output, test, train)
        output.to_csv(ROOT / 'submission_gallery_consensus.csv', index=False)
        result['recommendation'] = 'submission_gallery_consensus.csv'
        result['test_first_predictions_changed'] = int((ranks[:, 0] != old_order[:, 0]).sum())
    (ROOT / 'hyena_impostor_results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
