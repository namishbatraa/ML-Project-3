"""Learn linear retrieval geometry from hard gallery triplets."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.special import expit
from sklearn.utils.extmath import randomized_svd

from gallery_metric_modes import gallery_space, split_for
from hard_example_training import hard_split
from identity_likelihood import viewpoint_groups
from known_identity_head import UNKNOWN, novelty_fitting, score
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import BASE, SPECIES, SPLITS, prepare
from run_listwise import CALIBRATION, CONFIRMATION
from viewpoint_transfer import order
from wildlife import ROOT, load, normalize


METRIC_CACHE = ROOT / 'large_margin_metric_cache'


def triplets(sim, classes, poses, seed=1570):
    """Compare the same animal across views with its closest impostors."""
    rng = np.random.default_rng(seed)
    other = classes[:, None] != classes[None, :]
    near = np.argpartition(-np.where(other, sim, -2.), 23, axis=1)[:, :24]
    sim_local = np.take_along_axis(sim, near, axis=1)
    near = np.take_along_axis(near, np.argsort(-sim_local, axis=1), axis=1)
    first, match, distractor, cross = [], [], [], []
    for label in np.unique(classes):
        members = np.flatnonzero(classes == label)
        if len(members) < 2:
            continue
        for a in members:
            positive = members[members != a]
            different_view = positive[poses[positive] != poses[a]]
            same_view = positive[poses[positive] == poses[a]]
            for view_group, is_cross in ((different_view, True), (same_view, False)):
                if not len(view_group):
                    continue
                ordered = view_group[np.argsort(-sim[a, view_group])]
                # The strongest available exemplar represents hard retrieval
                # better than arbitrary distant photos of the same animal.
                positives = np.unique(np.r_[ordered[0], rng.choice(ordered[:5], min(3, len(ordered)), replace=False)])
                impostor = near[a]
                same_pose = impostor[poses[impostor] == poses[a]]
                hard = np.r_[impostor[0], impostor[3], rng.choice(impostor[4:16])]
                if len(same_pose):
                    hard[-1] = same_pose[0]
                first.extend([a] * 3)
                match.extend(rng.choice(positives, 3, replace=True).tolist())
                distractor.extend(hard.tolist())
                cross.extend([is_cross] * 3)
    return tuple(map(np.asarray, (first, match, distractor, cross)))


def fitted_metric(g, examples, seed, specialize):
    rng = np.random.default_rng(seed)
    a, p, n, cross = examples
    d = g.shape[1]
    prior = np.eye(d, dtype=np.float32)
    metric = prior.copy()
    momentum = np.zeros_like(metric)
    probability = np.where(cross, 2.0 if specialize else 1.15, .25 if specialize else 1.)
    probability = probability / probability.sum()
    for step in range(150):
        take = rng.choice(len(a), 512, p=probability)
        positive = g[a[take]] - g[p[take]]
        negative = g[a[take]] - g[n[take]]
        dp = np.einsum('ij,ij->i', positive @ metric, positive)
        dn = np.einsum('ij,ij->i', negative @ metric, negative)
        hard = expit((dp - dn + .10) / .23)
        # Downweight virtually indistinguishable far positives, which can
        # otherwise dominate supervised estimates of camera-view variance.
        hard *= np.minimum(1., 1.35 / np.maximum(dp, 1e-3))
        grad = (positive.T @ (hard[:, None] * positive) -
                negative.T @ (hard[:, None] * negative)) / len(take)
        grad += .048 * (metric - prior)
        momentum = .84 * momentum + .16 * grad
        metric -= (.80 if step < 100 else .35) * momentum
        if step in (39, 79, 119, 149):
            spectrum, axes = eigh((metric + metric.T) * .5, check_finite=False)
            constrained = np.clip(spectrum, .52, 1.65)
            metric = (axes * constrained) @ axes.T
    eigenvalues, axes = eigh(metric, check_finite=False)
    return (axes * np.sqrt(np.maximum(eigenvalues, .05))).astype(np.float32)


def source_scores(train, frame, features, species, seed):
    path = METRIC_CACHE / f'{species}_{seed}.npz'
    if path.exists():
        return read(path)
    gallery, query = (hard_split(train, frame, species, seed, 'view')
                      if species == 'hyena' and seed == SPLITS['hyena'][-1] else split_for(train, frame, species, seed))
    labels = frame.identity.to_numpy()
    names, y = np.unique(labels[gallery], return_inverse=True)
    views = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    vg, vq = views[gallery], views[query]
    g0, q0 = gallery_space(features, gallery, query, y)
    center = g0.mean(axis=0)
    _, _, basis = randomized_svd(g0 - center, n_components=192, n_iter=4, random_state=621)
    g, q = normalize((g0 - center) @ basis.T), normalize((q0 - center) @ basis.T)
    models = triplets(g @ g.T, y, vg)
    transforms = (fitted_metric(g, models, 915, False), fitted_metric(g, models, 618, True))
    qg = q @ g.T
    all_view, cross_view = (normalize(q @ t) @ normalize(g @ t).T for t in transforms)
    share = (vq[:, None] == vg) & (vq[:, None] != 'missing')
    specialist = np.where(share, all_view, cross_view)
    original = q0 @ g0.T
    alternatives = (qg, .40 * original + .60 * all_view,
                    .35 * original + .20 * all_view + .45 * specialist)
    observed = np.stack([share[:, y == c].any(axis=1) for c in range(len(names))], axis=1)
    scores = [np.stack([sim[:, y == c].max(axis=1) for c in range(len(names))], axis=1)
              for sim in alternatives]
    result = {'names': names.astype(str), 'scores': np.stack(scores, axis=2), 'observed': observed, 'query': query}
    np.savez_compressed(path, **result)
    print(species, seed, len(models[0]), 'gallery triplets', int(models[3].sum()), 'cross-view', flush=True)
    return result


def run_species(train, test, frame, x, species, prior, current, output):
    novelty = novelty_fitting(train, frame, x) if species == 'hyena' else None
    choices = [(c, w, support) for c in (1, 2) for w in (.16, .30, .48) for support in ('all', 'missing')]
    report = {}
    for seed in SPLITS[species]:
        pack = prepare(train, frame, x, species, seed, prior, current, novelty)
        source = source_scores(train, frame, x, species, seed)
        assert np.array_equal(source['query'], pack[1]['query'])
        if seed == CALIBRATION:
            choice = max(choices, key=lambda p: score(pack[0], order(pack, source, p))['all'])
        target = pack[1]['groups']
        known = ~pack[1]['novel']
        true_index = np.searchsorted(source['names'], target).clip(0, len(source['names']) - 1)
        cross = known & ~source['observed'][np.arange(len(target)), true_index]
        channels = []
        for i in range(source['scores'].shape[2]):
            retrieved = source['names'][np.argsort(-source['scores'][:, :, i], axis=1)[:, :5]]
            hit = ((retrieved == target[:, None]) / np.arange(1, 6)).sum(axis=1)
            channels.append({'known': float(hit[known].mean()), 'without_view': float(hit[cross].mean())})
        metrics = {'baseline': score(pack[0], pack[2]), 'candidate': score(pack[0], order(pack, source, choice)),
                   'standalone': channels, 'no_matching_view_queries': int(cross.sum())}
        print(species, seed, choice, metrics, flush=True)
        report[str(seed)] = metrics
    selected = all(r['candidate']['all'] > r['baseline']['all'] + 1e-10 for r in report.values())
    result = {'selected': selected, 'settings': choice, 'validation': report}
    if selected:
        pack = prepare(train, frame, x, species, 'test', prior, current, novelty)
        source = source_scores(train, frame, x, species, 'test')
        assert np.array_equal(source['query'], pack[1]['query'])
        ids = frame.iloc[source['query']].id
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(row) for row in pack[2]])
        new = order(pack, source, choice)
        assert np.array_equal(new == UNKNOWN, pack[2] == UNKNOWN)
        mask = test.species == species
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(pd.Series([' '.join(row) for row in new], index=ids))
        result['test_first_changes'] = int((new[:, 0] != pack[2][:, 0]).sum())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPECIES)
    args = parser.parse_args()
    METRIC_CACHE.mkdir(exist_ok=True)
    train, test, frame, x = load()
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species']
    baseline = pd.read_csv(ROOT / BASE)
    output = baseline.copy()
    reports = {sp: run_species(train, test, frame, x, sp, prior[sp], current[sp]['setting'], output)
               for sp in ((args.species,) if args.species else SPECIES)}
    verify_submission(output, test, train)
    suffix = f'_{args.species}' if args.species else ''
    filename = BASE if output.equals(baseline) else f'submission_large_margin{suffix}.csv'
    if filename != BASE:
        output.to_csv(ROOT / filename, index=False)
    (ROOT / f'large_margin_results{suffix}.json').write_text(json.dumps(
        {'recommendation': filename, 'rows': len(output), 'species': reports}, indent=2) + '\n')
    print(filename, len(output), 'verified test IDs', flush=True)


if __name__ == '__main__':
    main()
