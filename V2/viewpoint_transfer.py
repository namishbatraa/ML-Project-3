"""Estimate a missing gallery viewpoint from an animal's other sightings."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.utils.extmath import randomized_svd

from gallery_metric_modes import gallery_space, split_for
from hard_example_training import hard_split
from identity_likelihood import viewpoint_groups
from known_identity_head import UNKNOWN, novelty_fitting, score
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import BASE, SPECIES, SPLITS, insert_novel, prepare
from run_listwise import CALIBRATION, CONFIRMATION
from wildlife import ROOT, load, normalize


CACHE = ROOT / 'viewpoint_transfer_cache'


def view_means(g, classes, views, pose, count):
    indexes = np.flatnonzero(views == pose)
    n = np.bincount(classes[indexes], minlength=count)
    total = np.zeros((count, g.shape[1]), dtype=np.float32)
    np.add.at(total, classes[indexes], g[indexes])
    return total / np.maximum(n[:, None], 1), n


def estimate(source, target, a, b):
    overlap = (a > 0) & (b > 0)
    if overlap.sum() < 20:
        return source, False
    x, y = source[overlap], target[overlap] - source[overlap]
    weight = np.sqrt(a[overlap] * b[overlap] / (a[overlap] + b[overlap]))
    weight = np.minimum(weight, 2.5)
    center = np.average(x, axis=0, weights=weight)
    offset = np.average(y, axis=0, weights=weight)
    x = x - center
    cov = (x.T * weight) @ x / weight.sum()
    cross = (x.T * weight) @ (y - offset) / weight.sum()
    # Pooled shrinkage keeps directional estimates near the real descriptors
    # when only a few matched identities have the two views.
    reg = np.trace(cov) / len(cov) * (2.5 + 180. / overlap.sum())
    coefficients = np.linalg.solve(cov + max(reg, 1e-5) * np.eye(len(cov)), cross)
    translated = source + .75 * ((source - center) @ coefficients + offset)
    return translated.astype(np.float32), True


def channels(g, q, classes, v_gallery, v_query, count):
    max_direct = np.stack([(q @ g[classes == c].T).max(axis=1) for c in range(count)], axis=1)
    ordinary = np.zeros_like(max_direct)
    transferred = np.zeros_like(max_direct)
    combined = np.zeros_like(max_direct)
    observed = np.zeros(max_direct.shape, dtype=bool)
    total, gallery_size = view_means(g, classes, np.zeros(len(g), dtype=int), 0, count)
    centroids = {pose: view_means(g, classes, v_gallery, pose, count) for pose in np.unique(v_gallery)}
    for pose in np.unique(v_query):
        rows = np.flatnonzero(v_query == pose)
        query = q[rows]
        typical = query @ normalize(total).T
        ordinary[rows] = .65 * max_direct[rows] + .35 * typical
        transferred[rows] = ordinary[rows]
        combined[rows] = ordinary[rows]
        if pose not in centroids or pose == 'missing':
            observed[rows] = True
            continue
        actual, size = centroids[pose]
        observed[rows] = size > 0
        sources = (total * gallery_size[:, None] - actual * size[:, None]) / np.maximum(
            gallery_size[:, None] - size[:, None], 1)
        pooled, use = estimate(sources, actual, gallery_size - size, size)
        pool = query @ normalize(pooled).T if use else typical
        highest = np.full(pool.shape, -.50, dtype=np.float32)
        for direction, (src, n) in centroids.items():
            if direction in (pose, 'missing'):
                continue
            prediction, use = estimate(src, actual, n, size)
            if not use:
                continue
            sims = query @ normalize(prediction).T
            np.maximum(highest, np.where(n[None, :] > 0, sims, -.50), out=highest)
        new = .55 * pool + .45 * np.maximum(highest, pool - .10)
        actual_score = query @ normalize(actual).T
        view_score = np.where(size[None, :] > 0, .70 * actual_score + .30 * ordinary[rows], new)
        transferred[rows] = view_score
        combined[rows] = .55 * ordinary[rows] + .45 * view_score
    return np.stack([ordinary, transferred, combined], axis=2), observed


def viewpoint_scores(train, frame, x, species, seed):
    target = CACHE / f'{species}_{seed}.npz'
    if target.exists():
        return read(target)
    if seed == SPLITS['hyena'][-1]:
        gallery, query = hard_split(train, frame, species, seed, 'view')
    else:
        gallery, query = split_for(train, frame, species, seed)
    truth = frame.identity.to_numpy()
    names, labels = np.unique(truth[gallery], return_inverse=True)
    g, q = gallery_space(x, gallery, query, labels)
    # Train the side-to-side regression in a low-rank space that retains
    # between-identity variation. All projection and transfer fits use gallery.
    class_means, _ = view_means(g, labels, np.zeros(len(g), dtype=int), 0, len(names))
    center = class_means.mean(axis=0)
    _, _, basis = randomized_svd(class_means - center, n_components=min(160, len(names) - 1),
                                 n_iter=5, random_state=6395)
    g, q = normalize((g - center) @ basis.T), normalize((q - center) @ basis.T)
    views = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    scores, observed = channels(g, q, labels, views[gallery], views[query], len(names))
    result = {'names': names.astype(str), 'scores': scores, 'observed': observed, 'query': query}
    np.savez_compressed(target, **result)
    return result


def order(pack, source, setting):
    _, _, before, _, _, _, known, names = pack
    channel, w, gate = setting
    if w == 0:
        return before
    union = np.union1d(names, source['names'])
    score_value = source['scores'][:, :, channel]
    best = score_value.argmax(axis=1)
    rank_rows = np.arange(len(known))
    active = np.ones(len(known), dtype=bool)
    matrix = np.zeros((len(before), len(union)), dtype=np.float32)
    current_cols = np.searchsorted(union, names)
    alternate_cols = np.searchsorted(union, source['names'])
    matrix[:, current_cols] = (1 - w) * known
    matrix[:, alternate_cols] += w * softmax(22. * score_value, axis=1)
    if gate != 'all':
        active &= (known.max(axis=1) < .85) & ~source['observed'][rank_rows, best]
    ranked = union[np.argsort(-matrix, axis=1, kind='stable')[:, :5]]
    novelty = np.where((before == UNKNOWN).any(axis=1), (before == UNKNOWN).argmax(axis=1), 5)
    result = before.copy()
    result[active] = insert_novel(ranked[active], novelty[active])
    return result


def compare(source, original, labels):
    actual = original['y'][original['names'] == UNKNOWN].astype(bool)
    true_col = np.searchsorted(source['names'], labels).clip(0, len(source['names']) - 1)
    cross = ~actual & ~source['observed'][np.arange(len(labels)), true_col]
    report = {}
    for column, key in enumerate(('centroids', 'transferred', 'combined')):
        rankings = source['names'][np.argsort(-source['scores'][:, :, column], axis=1)[:, :5]]
        ap = ((rankings == labels[:, None]) / np.arange(1, 6)).sum(axis=1)
        report[key] = {'known': float(ap[~actual].mean()), 'cross_view': float(ap[cross].mean())}
    report['cross_view_queries'] = int(cross.sum())
    return report


def run_species(train, test, frame, x, species, prior, current, output):
    novelty = novelty_fitting(train, frame, x) if species == 'hyena' else None
    prior_setting = (0, 0., 'all')
    families = {'direct_blend': [prior_setting], 'missing_view': [prior_setting]}
    for name, gate in (('direct_blend', 'all'), ('missing_view', 'missing')):
        families[name].extend((channel, w, gate) for channel in (1, 2) for w in (.15, .30, .5))
    audits = {key: {} for key in families}
    for seed in SPLITS[species]:
        pack = prepare(train, frame, x, species, seed, prior, current, novelty)
        original, case, previous, *_ = pack
        source = viewpoint_scores(train, frame, x, species, seed)
        assert np.array_equal(source['query'], case['query'])
        retrieval = compare(source, original, frame.iloc[case['query']].identity.to_numpy())
        before = score(original, previous)
        if seed == CALIBRATION:
            frozen = {key: max(values, key=lambda p: score(original, order(pack, source, p))['all'])
                      for key, values in families.items()}
        for key, params in frozen.items():
            ranks = order(pack, source, params)
            result = {'baseline': before, 'candidate': score(original, ranks), 'retrieval': retrieval}
            audits[key][str(seed)] = result
            print(species, seed, key, params, result, flush=True)
    good = [key for key, results in audits.items()
            if all(r['candidate']['all'] > r['baseline']['all'] for r in results.values())]
    selected = max(good, key=lambda key: audits[key][str(CONFIRMATION)]['candidate']['all']) if good else None
    report = {'selected': selected, 'settings': frozen, 'validation': audits}
    if selected is not None:
        pack = prepare(train, frame, x, species, 'test', prior, current, novelty)
        source = viewpoint_scores(train, frame, x, species, 'test')
        _, case, before, *_ = pack
        assert np.array_equal(case['query'], source['query'])
        ids = frame.iloc[source['query']].id
        expected = output.set_index('id').loc[ids, 'predictions']
        assert np.array_equal(expected, [' '.join(row) for row in before])
        after = order(pack, source, frozen[selected])
        values = pd.Series([' '.join(row) for row in after], index=ids)
        mask = test.species == species
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(values)
        report['top1_changes'] = int((before[:, 0] != after[:, 0]).sum())
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPECIES)
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    train, test, frame, x = load()
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species']
    before = pd.read_csv(ROOT / BASE)
    output = before.copy()
    species = (args.species,) if args.species else SPECIES
    reports = {sp: run_species(train, test, frame, x, sp, prior[sp], current[sp]['setting'], output) for sp in species}
    suffix = f'_{args.species}' if args.species else ''
    verify_submission(output, test, train)
    name = f'submission_viewpoint_transfer{suffix}.csv' if not output.equals(before) else BASE
    if name != BASE:
        output.to_csv(ROOT / name, index=False)
    (ROOT / f'viewpoint_transfer_results{suffix}.json').write_text(json.dumps(
        {'recommendation': name, 'rows': len(output), 'species': reports}, indent=2) + '\n')
    print(name, len(output), 'verified test IDs', flush=True)


if __name__ == '__main__':
    main()
