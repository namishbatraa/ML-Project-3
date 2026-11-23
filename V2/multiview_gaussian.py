"""Fit a shared latent identity model with viewpoint-specific observations."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.utils.extmath import randomized_svd

from episodic_gallery import FOLDER
from episodic_ranker import SOURCE, anchor, placement, validate
from gallery_adaptation import domain_columns, sample_importance
from gallery_metric_modes import TEST_LIKE_SEED, gallery_space
from identity_likelihood import viewpoint_groups
from known_identity_head import novelty_fitting
from multi_retrieval import CACHE
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import SPLITS, insert_novel, prepare
from sift_query_links import catalog_split
from wildlife import ROOT, load


METRIC_CACHE = ROOT / 'multiview_gaussian_cache'


def sufficient(vector, cohorts, classes, A, precision, counts):
    n, k = counts.shape[0], A.shape[2]
    scores = np.zeros((n, k), dtype=np.float64)
    weighted = A * precision[:, :, None]
    scatter = np.einsum('vdk,vdl->vkl', A, weighted, optimize=True)
    for v in range(len(A)):
        mask = cohorts == v
        np.add.at(scores, classes[mask], vector[mask] @ weighted[v])
    correlation = np.einsum('nv,vkl->nkl', counts, scatter, optimize=True)
    return scores, correlation + np.eye(k)


def fit_model(gallery, cohorts, classes, rank=40):
    nv = int(cohorts.max()) + 1
    nc = int(classes.max()) + 1
    counts = np.zeros((nc, nv), dtype=np.int32)
    np.add.at(counts, (classes, cohorts), 1)
    totals = np.zeros((nc, gallery.shape[1]))
    np.add.at(totals, classes, gallery)
    means = totals / counts.sum(axis=1)[:, None]
    offsets = np.zeros((nv, gallery.shape[1]))
    for view in range(nv):
        mask = cohorts == view
        residual = gallery[mask] - means[classes[mask]]
        offsets[view] = residual.sum(axis=0) / (mask.sum() + 30.)
    g = gallery - offsets[cohorts]
    _, spectrum, basis = randomized_svd(means, n_components=min(rank, len(means) - 1), n_iter=5,
                                         random_state=285549)
    pooled = basis.T * spectrum / np.sqrt(len(means))
    A = np.repeat(pooled[None, :, :], nv, axis=0)
    energy = np.maximum(np.mean(g**2, axis=0), 1e-7)
    noise = np.tile(energy, (nv, 1)) * .85
    prior = np.eye(pooled.shape[1])
    for _ in range(13):
        s, J = sufficient(g, cohorts, classes, A, 1. / noise, counts)
        posterior_covariance = np.linalg.inv(J)
        latent = np.einsum('nij,nj->ni', posterior_covariance, s)
        outer = posterior_covariance + latent[:, :, None] * latent[:, None, :]
        for v in range(nv):
            use = cohorts == v
            m, y = latent[classes[use]], g[use]
            total = counts[:, v] @ outer.reshape(nc, -1)
            second = total.reshape(prior.shape)
            product = y.T @ m
            # Pool loadings and noise scales for sparsely observed poses.
            strength = 12. + .045 * len(y)
            A[v] = np.linalg.solve(second + strength * prior, (product + strength * pooled).T).T
            error = (np.sum(y**2, axis=0) - 2 * np.einsum('ij,ij->i', A[v], product) +
                     np.einsum('ij,ij->i', A[v] @ second, A[v]))
            noise[v] = np.maximum((error + 35. * energy) / (len(y) + 35.), .20 * energy)
    return A, noise, offsets, counts


def log_marginal(s, matrix):
    inv = np.linalg.inv(matrix)
    quad = np.einsum('ni,nij,nj->n', s, inv, s, optimize=True)
    return .5 * (quad - np.linalg.slogdet(matrix)[1])


def score_identities(g, q, gv, qv, y):
    A, noise, offsets, counts = fit_model(g, gv, y)
    s, J = sufficient(g - offsets[gv], gv, y, A, 1. / noise, counts)
    existing = log_marginal(s, J)
    dim = A.shape[2]
    relative = np.empty((len(q), len(existing)), np.float32)
    for v in range(len(A)):
        use = qv == v
        if not use.any():
            continue
        w = A[v] / noise[v, :, None]
        query_stats = (q[use] - offsets[v]) @ w
        increment = A[v].T @ w
        posterior = np.linalg.inv(J + increment)
        coeff = np.einsum('nij,nj->ni', posterior, s)
        shift = np.einsum('ni,ni->n', coeff, s) - np.linalg.slogdet(J + increment)[1]
        terms = np.einsum('qi,nij,qj->qn', query_stats, posterior, query_stats, optimize=True)
        terms += 2 * query_stats @ coeff.T + shift
        initial = log_marginal(query_stats, np.broadcast_to(np.eye(dim) + increment, (use.sum(), dim, dim)))
        relative[use] = .5 * terms - existing[None, :] - initial[:, None]
    return relative


def retrieve(train, frame, features, species, seed):
    METRIC_CACHE.mkdir(exist_ok=True)
    path = METRIC_CACHE / f'{species}_{seed}.npz'
    gallery, query = catalog_split(train, frame, species, seed)
    if path.exists():
        saved = read(path)
        assert np.array_equal(saved['query'], query)
        return saved
    truth = frame.identity.to_numpy()
    labels, classes = np.unique(truth[gallery], return_inverse=True)
    g, q = gallery_space(features, gallery, query, classes)
    g, q = g.astype(np.float64), q.astype(np.float64)
    # Use both regularized population and broad appearance directions.
    _, _, vectors = randomized_svd(g, n_components=150, n_iter=5, random_state=8022)
    g, q = g @ vectors.T, q @ vectors.T
    v = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    common = {k for k in np.unique(v[gallery]) if (v[gallery] == k).sum() >= 22}
    gv, qv = [np.where(np.isin(v[ids], list(common)), v[ids], 'other') for ids in (gallery, query)]
    named = np.unique(gv)
    if not np.isin(qv, named).all():
        # Map rare unobserved views to the largest available camera-facing mode.
        qv = np.where(np.isin(qv, named), qv, named[np.unique(gv, return_counts=True)[1].argmax()])
    matrix = score_identities(g, q, np.searchsorted(named, gv), np.searchsorted(named, qv), classes)
    same = np.stack([(qv[:, None] == gv[classes == i]).any(axis=1) for i in range(len(labels))], axis=1)
    values = {'names': labels.astype(str), 'matrix': matrix, 'query': query, 'same_view': same}
    np.savez_compressed(path, **values)
    if seed != 'test':
        actual = truth[query]
        known = np.isin(actual, labels)
        same_view = ((actual[:, None] == truth[gallery]) & (v[query, None] == v[gallery])).any(axis=1)
        order = labels[np.argsort(-matrix, axis=1)[:, :5]]
        rr = ((order == actual[:, None]) / np.arange(1, 6)).sum(axis=1)
        print(species, seed, 'standalone MAP known', round(float(rr[known].mean()), 5), 'missing view',
              round(float(rr[known & ~same_view].mean()), 5), flush=True)
    return values


def proposal(pack, before, channel, setting):
    w, temperature, gate = setting
    names = pack[7]
    cols = np.searchsorted(names, channel['names'])
    assert np.array_equal(names[cols], channel['names'])
    before_mass = anchor(pack, before)
    logits = channel['matrix']
    # Share temperature across queries despite variation with gallery size.
    refined = (logits - logits.mean(axis=1, keepdims=True)) / np.maximum(1., logits.std(axis=1, keepdims=True))
    alternate = softmax(temperature * refined, axis=1)
    combined = (1 - w) * before_mass
    combined[:, cols] += w * alternate
    next_order = names[np.argsort(-combined, axis=1, kind='stable')[:, :5]].astype(before.dtype)
    output = insert_novel(next_order, placement(before))
    if gate:
        winner = alternate.argmax(axis=1)
        valid = ~channel['same_view'][np.arange(len(before)), winner]
        output[~valid] = before[~valid]
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', required=True, choices=SPLITS)
    args = parser.parse_args()
    species = args.species
    train, test, frame, features = load()
    case_data = {}
    match = domain_columns(read(CACHE / f'{species}_test.npz'))
    for path in sorted(FOLDER.glob(f'{species}_*_reference.npz')):
        seed = int(path.stem.split('_')[1])
        values = read(path)
        original = {key: values[k] for key, k in (('query', 'row_query'), ('names', 'row_label'),
                                                  ('groups', 'row_groups'), ('y', 'row_y'))}
        info = {key: values[key] for key in ('query', 'groups', 'novel')}
        pack = (original, info, None, None, None, values['open_mass'], values['known_mass'], values['labels'])
        source = retrieve(train, frame, features, species, seed)
        assert np.array_equal(source['query'], info['query'])
        weight = sample_importance(domain_columns(read(CACHE / f'{species}_{seed}.npz')), match)
        case_data[seed] = pack, values['before'], source, weight
    assert TEST_LIKE_SEED in case_data

    def examine(seed, setting):
        pack, before, channel, weight = case_data[seed]
        return validate(pack, before, proposal(pack, before, channel, setting), weight)

    candidates = [(w, t, gate) for w in (.12, .23, .38) for t in (1.8, 3.5, 5.) for gate in (True, False)]
    development = SPLITS[species]
    grid = {setting: [examine(seed, setting) for seed in development] for setting in candidates}
    select = lambda entries: max(entries, key=lambda s: sum(v['weighted_gain'] for v in grid[s]))
    options = {'cross_view': select([x for x in candidates if x[-1]]),
               'all': select([x for x in candidates if not x[-1]])}
    checked = {name: {seed: examine(seed, setting) for seed in case_data} for name, setting in options.items()}
    accepted = [name for name, values in checked.items() if all(
        item['candidate']['all'] >= item['baseline']['all'] - .5 / item['baseline']['queries']
        for item in values.values()) and values[TEST_LIKE_SEED]['weighted_gain'] > 0
        and values[TEST_LIKE_SEED]['candidate']['all'] > values[TEST_LIKE_SEED]['baseline']['all']]
    selected = max(accepted, key=lambda name: sum(checked[name][s]['weighted_gain'] for s in development)) if accepted else None
    report = {'settings': options, 'validation': checked, 'selected': selected}
    if selected:
        prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species'][species]
        current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species'][species]['setting']
        novel = novelty_fitting(train, frame, features) if species == 'hyena' else None
        pack = prepare(train, frame, features, species, 'test', prior, current, novel)
        values = retrieve(train, frame, features, species, 'test')
        assert np.array_equal(pack[1]['query'], values['query'])
        ids = frame.iloc[values['query']].id
        output = pd.read_csv(ROOT / SOURCE)
        original = np.asarray(output.set_index('id').loc[ids, 'predictions'].str.split().tolist())
        revised = proposal(pack, original, values, options[selected])
        mask = test.species == species
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(pd.Series([' '.join(r) for r in revised], index=ids))
        verify_submission(output, test, train)
        report['submission'] = f'submission_multiview_gaussian_{species}.csv'
        report['test_first_changes'] = int((revised[:, 0] != original[:, 0]).sum())
        output.to_csv(ROOT / report['submission'], index=False)
    (ROOT / f'multiview_gaussian_results_{species}.json').write_text(json.dumps(report, indent=2) + '\n')
    print(species, 'multiview result', report['selected'], json.dumps(options), flush=True)


if __name__ == '__main__':
    main()
