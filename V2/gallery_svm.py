"""Evaluate a gallery-trained multiview SVM alongside the open-set ranker."""
import json

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.svm import SVC

from gallery_metric_modes import gallery_space, split_for
from hard_example_training import mix_order
from identity_likelihood import viewpoint_groups
from known_identity_head import novelty_fitting, score
from pose_rank_pipeline import verify_submission
from preference_ranker import BASE, LEOPARD_EXTRA, reference
from run_listwise import CALIBRATION, CONFIRMATION
from verify_query_rank import blocks
from wildlife import ROOT, load, normalize


def kernel(a, b, aw, bw, va, vb):
    raw, white = a @ b.T, aw @ bw.T
    local = .45 * np.exp(4. * (raw - 1.)) + .55 * np.exp(5. * (white - 1.))
    view = .85 + .15 * (va[:, None] == vb)
    return .25 * (.5 + .25 * (raw + white)) + .75 * local * view


def fit_scores(features, gallery, queries, identities, views):
    names, labels, counts = np.unique(identities[gallery], return_inverse=True, return_counts=True)
    a, b = normalize(features[gallery]), normalize(features[queries])
    aw, bw = gallery_space(features, gallery, queries, labels)
    vg, vq = viewpoint_groups(views[gallery]), viewpoint_groups(views[queries])
    weight = np.clip((np.median(counts) / counts)**.30, .5, 3.)
    train_kernel = np.ascontiguousarray(kernel(a, a, aw, aw, vg, vg))
    query_kernel = np.ascontiguousarray(kernel(b, a, bw, aw, vq, vg))
    svm = SVC(kernel='precomputed', C=8., decision_function_shape='ovr',
              class_weight=dict(enumerate(weight)))
    svm.fit(train_kernel, labels)
    return names.astype(str), svm.decision_function(query_kernel)


def recommendation(train, frame, features, species, seed, prior, novelty):
    data, mass, names, _ = reference(train, frame, features, species, seed, prior, novelty)
    gallery, queries = split_for(train, frame, species, seed)
    assert np.array_equal(queries, data['query'][blocks(data)[:-1]])
    views = frame.viewpoint.fillna('missing').to_numpy()
    truth = frame.identity.to_numpy()
    labels, decisions = fit_scores(features, gallery, queries, truth, views)
    report = {}
    if seed != 'test':
        known = np.isin(truth[queries], labels)
        same_view = ((truth[queries, None] == truth[gallery]) & (views[queries, None] == views[gallery])).any(axis=1)
        ranking = labels[np.argsort(-decisions, axis=1)[:, :5]]
        ap = ((ranking == truth[queries, None]) / np.arange(1, 6)).sum(axis=1)
        report = {'standalone_known': float(ap[known].mean()),
                  'standalone_cross_view': float(ap[known & ~same_view].mean())}
    return data, mass, names, labels, decisions, report


def order(mass, names, labels, decision, trial):
    weight, strength = trial
    if weight == 0.:
        return mix_order(mass, names, mass, names, (0., 'joint'))
    proposal = softmax(strength * decision, axis=1)
    return mix_order(mass, names, proposal, labels, (weight, 'known'))


def run_species(train, test, frame, x, species, prior, output):
    novelty = novelty_fitting(train, frame, x) if species == 'hyena' else None
    baseline = (0., 0.)
    trials = [baseline, *((mix, sharp) for mix in (.15, .30, .50) for sharp in (1., 3.))]
    splits = {}
    for seed in (CALIBRATION, CONFIRMATION):
        data, mass, names, labels, decisions, report = recommendation(train, frame, x, species, seed, prior, novelty)
        scores = {trial: score(data, order(mass, names, labels, decisions, trial)) for trial in trials}
        if seed == CALIBRATION:
            choice = max(trials, key=lambda setting: scores[setting]['all'])
            trials = list(dict.fromkeys([baseline, choice]))
        splits[str(seed)] = dict(report, baseline=scores[baseline], candidate=scores[choice])
        print(species, seed, choice, splits[str(seed)], flush=True)
    selected = choice != baseline and all(s['candidate']['all'] > s['baseline']['all'] + .001 for s in splits.values())
    if selected and species == 'leopard':
        data, mass, names, labels, decisions, report = recommendation(
            train, frame, x, species, LEOPARD_EXTRA, prior, novelty)
        report.update(baseline=score(data, order(mass, names, labels, decisions, baseline)),
                      candidate=score(data, order(mass, names, labels, decisions, choice)))
        splits[str(LEOPARD_EXTRA)] = report
        selected = report['candidate']['all'] >= report['baseline']['all']
    result = {'blend': choice, 'splits': splits, 'selected': selected}
    if selected:
        data, mass, names, labels, decisions, _ = recommendation(
            train, frame, x, species, 'test', prior, novelty)
        before = order(mass, names, labels, decisions, baseline)
        after = order(mass, names, labels, decisions, choice)
        ids = frame.iloc[data['query'][blocks(data)[:-1]]].id.to_numpy()
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(row) for row in before])
        mask = test.species == species
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(pd.Series([' '.join(row) for row in after], index=ids))
        result['test_top1_changes'] = int((before[:, 0] != after[:, 0]).sum())
    return result


def main():
    train, test, frame, x = load()
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    previous = pd.read_csv(ROOT / BASE)
    output = previous.copy()
    reports = {sp: run_species(train, test, frame, x, sp, prior[sp], output) for sp in ('hyena', 'leopard')}
    verify_submission(output, test, train)
    filename = BASE if output.equals(previous) else 'submission_gallery_svm.csv'
    if filename != BASE:
        output.to_csv(ROOT / filename, index=False)
    result = {'recommendation': filename, 'rows': len(output), 'species': reports}
    (ROOT / 'gallery_svm_results.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
