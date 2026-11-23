"""Test a gallery-fitted metric that discounts viewpoint-dependent directions."""
import json

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.special import softmax

from gallery_metric_modes import gallery_space, split_for
from hard_example_training import mix_order
from identity_likelihood import viewpoint_groups
from known_identity_head import novelty_fitting, score
from pose_rank_pipeline import verify_submission
from preference_ranker import BASE, LEOPARD_EXTRA, reference
from run_listwise import CALIBRATION, CONFIRMATION
from verify_query_rank import blocks
from wildlife import ROOT, load, normalize


def view_scatter(vectors, classes, views):
    within = np.zeros((vectors.shape[1], vectors.shape[1]), dtype=np.float64)
    across = within.copy()
    for c in np.unique(classes):
        members = classes == c
        cohorts = np.unique(views[members & (views != 'missing')])
        if len(cohorts) < 2:
            continue
        means = np.stack([vectors[members & (views == pose)].mean(axis=0) for pose in cohorts])
        centered = means - means.mean(axis=0)
        across += centered.T @ centered / (len(cohorts) - 1)
        for pose, center in zip(cohorts, means):
            group = vectors[members & (views == pose)]
            if len(group) > 1:
                residual = group - center
                within += residual.T @ residual / ((len(group) - 1) * len(cohorts))
    return within, across


def fit_scores(features, gallery, queries, identities, views):
    labels, classes = np.unique(identities[gallery], return_inverse=True)
    g, q = gallery_space(features, gallery, queries, classes)
    gv = viewpoint_groups(views[gallery])
    within, across = view_scatter(g, classes, gv)
    # Ratio eigenvectors separate view-associated variance from ordinary
    # variation among sightings of the same individual and view.
    pooled = within + across
    vals, axes = eigh(pooled, check_finite=False)
    stabilized = axes / np.sqrt(np.maximum(vals, 0.) + 1.1 * vals.mean())
    view_ratio, direction = eigh(stabilized.T @ across @ stabilized, check_finite=False)
    stable = stabilized @ (direction * (1. + 5. * np.maximum(view_ratio, 0.))**-.5)
    original = q @ g.T
    projected = normalize(q @ stable) @ normalize(g @ stable).T
    combined = .45 * original + .55 * projected
    return labels.astype(str), np.stack([
        np.stack([values[:, classes == i].max(axis=1) for i in range(len(labels))], axis=1)
        for values in (original, combined, projected)
    ], axis=2)


def case_for(train, frame, features, species, seed, prior, novelty):
    data, mass, names, _ = reference(train, frame, features, species, seed, prior, novelty)
    gallery, query = split_for(train, frame, species, seed)
    assert np.array_equal(query, data['query'][blocks(data)[:-1]])
    identity = frame.identity.to_numpy()
    viewpoint = frame.viewpoint.fillna('missing').to_numpy()
    labels, values = fit_scores(features, gallery, query, identity, viewpoint)
    metrics = {}
    if seed != 'test':
        known = np.isin(identity[query], labels)
        has_view = ((identity[query, None] == identity[gallery]) &
                    (viewpoint[query, None] == viewpoint[gallery])).any(axis=1)
        for channel, title in enumerate(('whitened', 'combined', 'view_invariant')):
            ranked = labels[np.argsort(-values[:, :, channel], axis=1)[:, :5]]
            correct_rank = ((identity[query, None] == ranked) / np.arange(1, 6)).sum(axis=1)
            metrics[title] = {'known': float(correct_rank[known].mean()),
                              'cross_view': float(correct_rank[known & ~has_view].mean())}
    observed = np.zeros((len(query), len(labels)), dtype=bool)
    query_views = viewpoint_groups(viewpoint[query])
    gallery_views = viewpoint_groups(viewpoint[gallery])
    for pose in np.unique(query_views):
        if pose == 'missing':
            observed[query_views == pose] = True
            continue
        pose_ids = np.unique(identity[gallery[gallery_views == pose]])
        observed[query_views == pose] = np.isin(labels, pose_ids)
    known = names != 'new_individual'
    primary = names[known][mass[:, known].argmax(axis=1)]
    primary_visible = observed[np.arange(len(query)), np.searchsorted(labels, primary)]
    return query, data, mass, names, labels, values, metrics, (observed, primary_visible)


def order(mass, names, labels, scores, visibility, option):
    weight, channel, gate = option
    unchanged = mix_order(mass, names, mass, names, (0., 'joint'))
    if weight == 0.:
        return unchanged
    proposal = scores[:, :, channel]
    observed, primary_visible = visibility
    alternate_visible = observed[np.arange(len(mass)), proposal.argmax(axis=1)]
    active = np.ones(len(mass), dtype=bool)
    if gate == 'primary':
        active = ~primary_visible
    elif gate == 'alternate':
        active = ~alternate_visible
    if gate != 'all':
        active &= mass.max(axis=1) < .9
    if active.any():
        unchanged[active] = mix_order(mass[active], names, softmax(27. * proposal[active], axis=1),
                                     labels, (weight, 'known'))
    return unchanged


def run_species(train, test, frame, features, species, prior, output):
    novelty = novelty_fitting(train, frame, features) if species == 'hyena' else None
    baseline = (0., 0, 'all')
    choices = [baseline, *((w, c, gate) for w in (.12, .25, .45)
                           for c in (1, 2) for gate in ('all', 'primary', 'alternate'))]
    checks = {}
    for seed in (CALIBRATION, CONFIRMATION):
        _, data, mass, names, labels, values, metrics, visibility = case_for(
            train, frame, features, species, seed, prior, novelty)
        scores = {choice: score(data, order(mass, names, labels, values, visibility, choice)) for choice in choices}
        if seed == CALIBRATION:
            frozen = max(choices, key=lambda choice: scores[choice]['all'])
            choices = list(dict.fromkeys([baseline, frozen]))
        entry = {'retrieval': metrics, 'baseline': scores[baseline], 'candidate': scores[frozen]}
        checks[str(seed)] = entry
        print(species, seed, frozen, entry, flush=True)
    selected = frozen != baseline and all(v['candidate']['all'] > v['baseline']['all'] + .001 for v in checks.values())
    if selected and species == 'leopard':
        _, data, mass, names, labels, values, metrics, visibility = case_for(
            train, frame, features, species, LEOPARD_EXTRA, prior, novelty)
        entry = {'retrieval': metrics,
                 'baseline': score(data, order(mass, names, labels, values, visibility, baseline)),
                 'candidate': score(data, order(mass, names, labels, values, visibility, frozen))}
        checks[str(LEOPARD_EXTRA)] = entry
        selected = entry['candidate']['all'] >= entry['baseline']['all']
    result = {'selected': selected, 'blend': frozen, 'splits': checks}
    if selected:
        idx, _, mass, names, labels, values, _, visibility = case_for(
            train, frame, features, species, 'test', prior, novelty)
        previous = order(mass, names, labels, values, visibility, baseline)
        candidate = order(mass, names, labels, values, visibility, frozen)
        ids = frame.iloc[idx].id
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(row) for row in previous])
        pred = pd.Series([' '.join(row) for row in candidate], index=ids)
        mask = test.species == species
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(pred)
        result['test_top1_changes'] = int((previous[:, 0] != candidate[:, 0]).sum())
    return result


def main():
    train, test, frame, features = load()
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    baseline = pd.read_csv(ROOT / BASE)
    output = baseline.copy()
    report = {sp: run_species(train, test, frame, features, sp, prior[sp], output) for sp in ('hyena', 'leopard')}
    verify_submission(output, test, train)
    name = BASE if output.equals(baseline) else 'submission_view_invariant.csv'
    if name != BASE:
        output.to_csv(ROOT / name, index=False)
    (ROOT / 'view_invariant_results.json').write_text(json.dumps(
        {'recommendation': name, 'rows': len(output), 'species': report}, indent=2) + '\n')


if __name__ == '__main__':
    main()
