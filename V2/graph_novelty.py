"""Distinguish an unseen query cluster from one connected to the gallery."""
import json

import numpy as np
import pandas as pd
from scipy.sparse import diags
from sklearn.metrics import roc_auc_score

from hard_example_training import mix_order
from known_identity_head import UNKNOWN, novelty_fitting, score
from novelty_gate import gallery_cases, new_estimator, new_posterior, predict_oof, strongest
from pose_rank_pipeline import read, verify_submission
from preference_ranker import BASE, reference
from run_listwise import CALIBRATION, CONFIRMATION
from verified_graph import gallery_injection, pair_graph
from verify_query_rank import PairEvidence, blocks
from wildlife import ROOT, load


FITTING = (123, 2026, 761, 31029, 7811, 7192, 9381)
CACHE = ROOT / 'graph_novelty_cache'


def graph_summary(graph, classes):
    n = len(classes)
    gallery = graph[n:, :n].tocsr()
    query = graph[n:, n:].tocsr()
    n_labels = int(classes.max()) + 1
    direct = gallery_injection(gallery, classes, n_labels, True)
    strongest_gallery = strongest(direct, 2)
    strongest_query = query.max(axis=1).toarray().ravel()
    features = [strongest_gallery, strongest_query, strongest_query - strongest_gallery[:, 0]]
    for threshold in (.55, .85):
        g = gallery.copy()
        q = query.copy()
        for edges in (g, q):
            edges.data = np.maximum((edges.data - threshold) / (1. - threshold), 0)
            edges.eliminate_zeros()
        gallery_mass = np.asarray(g.sum(axis=1)).ravel()
        query_mass = np.asarray(q.sum(axis=1)).ravel()
        denominator = gallery_mass + query_mass + .5
        direct_exit = gallery_mass / denominator
        transition = (diags(.90 / denominator) @ q).tocsr()
        exit_mass = direct_exit.copy()
        for step in range(15):
            exit_mass = direct_exit + transition @ exit_mass
            if step in (1, 5, 14):
                features.append(exit_mass.copy())
        path = g.max(axis=1).toarray().ravel()
        row, col = q.nonzero()
        strength = .9 * np.asarray(q[row, col]).ravel()
        for _ in range(3):
            next_path = path.copy()
            np.maximum.at(next_path, row, strength * path[col])
            path = next_path
        features.extend([direct_exit, exit_mass - direct_exit, path, np.log1p(query_mass),
                         np.log1p(gallery_mass), np.log1p(np.diff(q.indptr)),
                         np.log1p(np.diff(g.indptr))])
    return np.column_stack(features).astype(np.float32)


def make_case(extractor, gallery, queries, species, seed):
    old = read(ROOT / f'novelty_cache/{species}_{seed}.npz')
    assert np.array_equal(old['queries'], queries)
    path = CACHE / f'{species}_{seed}.npz'
    if path.exists():
        saved = read(path)
        assert np.array_equal(saved['queries'], queries)
        signals = saved['X']
    else:
        _, classes = np.unique(extractor.labels[gallery], return_inverse=True)
        graph = pair_graph(extractor, gallery, queries)
        signals = graph_summary(graph, classes)
        np.savez_compressed(path, queries=queries, X=signals)
        print(species, seed, len(queries), 'graph exit features ready', flush=True)
    return dict(old, X=np.column_stack([old['X'], signals]), original_width=old['X'].shape[1])


def ranks(mass, names, probability, blend):
    adjusted = new_posterior(mass, names, probability, blend)
    return mix_order(adjusted, names, adjusted, names, (0., 'joint'))


def run_species(train, test, frame, features, species, prior, output):
    novelty = novelty_fitting(train, frame, features) if species == 'hyena' else None
    extractor = PairEvidence(frame, species)
    cases = {seed: (gallery, queries) for seed, gallery, queries in gallery_cases(train, frame, extractor, species)}
    training = [make_case(extractor, *cases[seed], species, seed) for seed in FITTING]
    fitting = {key: np.concatenate([case[key] for case in training]) for key in ('X', 'y', 'groups')}
    width = training[0]['original_width']
    direct_training = dict(fitting, X=fitting['X'][:, :width])

    splits = {}
    for seed in (CALIBRATION, CONFIRMATION):
        case = make_case(extractor, *cases[seed], species, seed)
        data, mass, names, _ = reference(train, frame, features, species, seed, prior, novelty)
        assert np.array_equal(case['queries'], data['query'][blocks(data)[:-1]])
        assert np.array_equal(case['y'], data['y'][data['names'] == UNKNOWN].astype(bool))
        p = predict_oof(species, seed, data, fitting, case)
        direct = predict_oof(species, seed, data, direct_training, dict(case, X=case['X'][:, :width]))
        options = (0., .25, .50, .75, 1.) if seed == CALIBRATION else (0., chosen)
        metrics = {blend: score(data, ranks(mass, names, p, blend)) for blend in options}
        if seed == CALIBRATION:
            chosen = max(options, key=lambda blend: metrics[blend]['all'])
        report = {'baseline': metrics[0.], 'candidate': metrics[chosen],
                  'auc_baseline': roc_auc_score(case['y'], mass[:, np.searchsorted(names, UNKNOWN)]),
                  'auc_no_graph': roc_auc_score(case['y'], direct),
                  'auc_with_graph': roc_auc_score(case['y'], p)}
        splits[str(seed)] = report
        print(species, seed, chosen, report, flush=True)
    selected = chosen > 0. and all(x['candidate']['all'] > x['baseline']['all'] + .001 for x in splits.values())
    report = {'blend': chosen, 'splits': splits, 'selected': selected}
    if selected:
        case = make_case(extractor, *cases['test'], species, 'test')
        p = new_estimator().fit(fitting['X'], fitting['y']).predict_proba(case['X'])[:, 1]
        data, mass, names, _ = reference(train, frame, features, species, 'test', prior, novelty)
        assert np.array_equal(case['queries'], data['query'][blocks(data)[:-1]])
        ids = frame.iloc[case['queries']].id.to_numpy()
        before, after = ranks(mass, names, p, 0.), ranks(mass, names, p, chosen)
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(row) for row in before])
        mask = test.species == species
        values = pd.Series([' '.join(row) for row in after], index=ids)
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(values)
        report['test_top1_changes'] = int((before[:, 0] != after[:, 0]).sum())
    return report


def main():
    CACHE.mkdir(exist_ok=True)
    train, test, frame, x = load()
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    baseline = pd.read_csv(ROOT / BASE)
    output = baseline.copy()
    reports = {sp: run_species(train, test, frame, x, sp, prior[sp], output) for sp in ('hyena', 'leopard')}
    verify_submission(output, test, train)
    filename = BASE if output.equals(baseline) else 'submission_graph_novelty.csv'
    if filename != BASE:
        output.to_csv(ROOT / filename, index=False)
    result = {'recommendation': filename, 'rows': len(output), 'species': reports}
    (ROOT / 'graph_novelty_results.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
