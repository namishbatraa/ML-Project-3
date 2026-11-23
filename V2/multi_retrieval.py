"""Jointly rerank a union of global, prototype, and SIFT retrieval results."""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from gallery_metric_modes import features_for, score_channels
from hard_example_audit import FRESH_SEED as HYENA_EXTRA
from hard_example_training import FOLDER as HARD_CACHE, SCENARIOS, hard_split, mix_order
from identity_likelihood import viewpoint_groups
from improve_v3 import SEEDS
from known_identity_head import UNKNOWN, baseline_case, novelty_fitting, score
from listwise_mlp import CandidateMLP, FeatureScale, softmax_by_query
from novelty_gate import pair_predictions
from pose_rank_pipeline import combine, density, read, verify_submission
from preference_ranker import BASE, LEOPARD_EXTRA, reference
from run_listwise import CALIBRATION, CONFIRMATION, matched_folds
from uncertain_novelty import adjust
from verify_query_rank import PairEvidence, blocks, probability_consensus
from wildlife import ROOT, load


CACHE = ROOT / 'multi_retrieval_cache'
HARD_SEEDS = dict(SCENARIOS)
SPECIES = ('hyena', 'leopard')
DENSE_CANDIDATE_FEATURES = 42
DENSE_CONTEXT_FEATURES = 36
RETRIEVAL_COLUMNS = np.array([0, 1, 2, 3, 4, 7, 8, 14, 15, 16, 17])


def geometry(extractor, gallery, query, raw, white, vlad, model):
    chosen = np.zeros(raw.shape, dtype=bool)
    for values, count in ((raw, 20), (white, 40), (vlad, 18)):
        nearest = np.argpartition(-values, count - 1, axis=1)[:, :count]
        np.put_along_axis(chosen, nearest, True, axis=1)
    cached = extractor.evidence_index[query][:, gallery].tocsr()
    chosen[cached.nonzero()] = True
    row, col = np.where(chosen)
    verified, inliers, ratios = (np.zeros_like(white) for _ in range(3))
    for offset in range(0, len(row), 60000):
        part = slice(offset, offset + 60000)
        a, b = row[part], col[part]
        confidence, local = pair_predictions(extractor, model, query[a], gallery[b])
        verified[a, b] = confidence
        inliers[a, b] = np.log1p(np.maximum(local[:, 4], local[:, 5]))
        ratios[a, b] = np.log1p(local[:, 2])
    return verified, inliers, ratios


def summarize_gallery(gallery, query, extractor, vlad_vectors, channels, labels, classes, model):
    u, v = extractor.local[query], extractor.local[gallery]
    raw = extractor.raw[np.ix_(query, gallery)]
    white = extractor.white[np.ix_(u, v)]
    vlad = vlad_vectors[u] @ vlad_vectors[v].T
    pair, sift, ratio = geometry(extractor, gallery, query, raw, white, vlad, model)
    gv, qv = viewpoint_groups(extractor.views[gallery]), viewpoint_groups(extractor.views[query])
    share_view = (qv[:, None] == gv) & (qv[:, None] != 'missing')
    parts = []
    for c in range(len(labels)):
        mask = classes == c
        same = share_view[:, mask]
        pw, local = white[:, mask], pair[:, mask]
        ranked = np.sort(local, axis=1)
        parts.append(np.column_stack([
            raw[:, mask].max(axis=1), pw.max(axis=1), vlad[:, mask].max(axis=1),
            local.max(axis=1), sift[:, mask].max(axis=1), ratio[:, mask].max(axis=1),
            ranked[:, -min(3, ranked.shape[1]):].mean(axis=1),
            np.where(same, pw, -.5).max(axis=1),
            np.where(~same, pw, -.5).max(axis=1),
            np.where(same, local, 0.).max(axis=1), np.where(~same, local, 0.).max(axis=1),
            np.log1p(same.sum(axis=1)), np.log1p((local > .8).sum(axis=1)),
            np.full(len(query), np.log1p(mask.sum())),
            channels[:, c, 1], channels[:, c, 2], channels[:, c, 4], channels[:, c, 6],
        ]))
    return np.stack(parts, axis=1).astype(np.float32)


def expand(data, query, labels, values, neighbors, links):
    span = blocks(data)
    assert np.array_equal(query, data['query'][span[:-1]])
    # Combine complementary searches. A few labels per channel preserve
    # alternatives from weak or missing views without training on all animals.
    retrieval = values[:, :, RETRIEVAL_COLUMNS]
    ranked = np.argsort(-retrieval, axis=1, kind='stable')
    best = np.take_along_axis(retrieval, ranked[:, :2, :], axis=1)
    ranks = np.argsort(ranked, axis=1, kind='stable')
    rel = retrieval - best[:, :1, :]

    # Borrow retrieval evidence across high-confidence links, without using
    # predicted identities or labels of the linked sightings.
    link_weight = np.maximum(links - .82, 0) / .18
    supported = np.zeros(values.shape[:2], dtype=np.float32)
    for column in range(neighbors.shape[1]):
        linked = values[neighbors[:, column], :, 3] * link_weight[:, column, None]
        np.maximum(supported, linked, out=supported)
    linked_rank = np.argsort(-supported, axis=1, kind='stable')[:, :3]
    out = {key: [] for key in ('X', 'query', 'names', 'groups', 'y')}
    stats = np.zeros(4, dtype=np.int64)  # known, prior recall, new recall, candidates
    for row, (start, end) in enumerate(zip(span[:-1], span[1:])):
        original = data['names'][start:end]
        previous = data['X'][start:end]
        missing = original == UNKNOWN
        prior_labels = original[~missing]
        prior_columns = np.searchsorted(labels, prior_labels)
        assert np.array_equal(labels[prior_columns], prior_labels)
        selected = ranked[row, :5, :].ravel()
        # Zero-count geometric matches and empty linked groups give no vote.
        selected = selected[np.tile([True, True, True, True, best[row, 0, 4] > 0,
                                     True, True, True, True, True, True], 5)]
        linked = linked_rank[row]
        linked = linked[supported[row, linked] > .20]
        picked = np.unique(np.r_[prior_columns, selected, linked])
        count = len(picked)
        candidate_labels = np.concatenate([labels[picked], [UNKNOWN]])
        legacy = np.full((count + 1, previous.shape[1]), np.nan, np.float32)
        legacy[np.searchsorted(picked, prior_columns)] = previous[~missing]
        legacy[-1] = previous[missing][0]
        strength = np.column_stack([
            values[row, picked], rel[row, picked], np.log1p(ranks[row, picked]),
            supported[row, picked], ((ranks[row, picked] < 5).sum(axis=1)),
        ])
        context = np.r_[best[row].ravel(), best[row, 0] - best[row, 1],
                        link_weight[row].max(), np.log1p(count)]
        dense = np.column_stack([
            np.vstack([strength, np.full(strength.shape[1], np.nan, np.float32)]),
            np.broadcast_to(context, (count + 1, len(context))),
            np.arange(count + 1) == count,
        ])
        assert dense.shape[1] == DENSE_CANDIDATE_FEATURES + DENSE_CONTEXT_FEATURES
        truth = data['groups'][start]
        unknown = bool(data['y'][start:end][missing][0])
        out['X'].append(np.column_stack([legacy, dense]).astype(np.float32))
        out['names'].append(candidate_labels)
        out['query'].append(np.repeat(query[row], count + 1))
        out['groups'].append(np.repeat(truth, count + 1))
        out['y'].append(candidate_labels == (UNKNOWN if unknown else truth))
        stats += [not unknown, not unknown and truth in prior_labels,
                  not unknown and truth in candidate_labels, count]
    return {key: np.concatenate(items) for key, items in out.items()}, stats


def original_case(train, frame, x, species, seed):
    scenario = 'view' if seed == HYENA_EXTRA else HARD_SEEDS.get(seed)
    if scenario is not None:
        data = read(HARD_CACHE / f'{species}_{scenario}_{seed}.npz')
    elif seed == LEOPARD_EXTRA:
        data = read(ROOT / f'engineered_cache/{species}_stress_gallery.npz')
    else:
        data = baseline_case(train, frame, x, species, seed)
    return data


def query_links(extractor, query, model):
    local = extractor.local[query]
    similarities = extractor.white[np.ix_(local, local)].copy()
    np.fill_diagonal(similarities, -1.)
    nearest = np.argpartition(-similarities, 11, axis=1)[:, :12]
    weights, _ = pair_predictions(extractor, model, np.repeat(query, nearest.shape[1]), query[nearest.ravel()])
    return nearest, weights.reshape(nearest.shape)


def build(train, frame, x, species, seed, extractor, vlad, original=None, links=None, gallery_split=None):
    path = CACHE / f'{species}_{seed}.npz'
    data = original if original is not None else original_case(train, frame, x, species, seed)
    query_ids = data['query'][blocks(data)[:-1]]
    if path.exists():
        saved = read(path)
        assert np.array_equal(query_ids, saved['query'][blocks(saved)[:-1]])
        return saved

    scenario = 'view' if seed == HYENA_EXTRA else HARD_SEEDS.get(seed)
    if gallery_split is not None or scenario is not None:
        gallery, query = gallery_split if gallery_split is not None else hard_split(train, frame, species, seed, scenario)
        labels, channels = score_channels(x, gallery, query, extractor.labels,
                                          extractor.views)
    else:
        gallery, query, labels, channels = features_for(train, frame, x, species, seed)
    assert np.array_equal(query_ids, query)
    assert not np.intersect1d(gallery, query).size
    gallery_names, classes = np.unique(extractor.labels[gallery], return_inverse=True)
    assert np.array_equal(gallery_names, labels)
    model = extractor.fit_pair_classifier(gallery)
    values = summarize_gallery(gallery, query, extractor, vlad, channels, labels, classes, model)
    if links is None:
        if 'neighbors' in data:
            links = data['neighbors'], data['links']
        else:
            path_to_links = ROOT / f'query_rank_cache/{species}_{seed}.npz'
            if path_to_links.exists():
                cache = read(path_to_links)
                assert np.array_equal(query_ids, cache['query'][blocks(cache)[:-1]])
                links = cache['neighbors'], cache['link_probability']
            else:
                links = query_links(extractor, query, model)
    extended, stats = expand(data, query, labels, values, *links)
    saved = dict(extended, stats=stats, neighbors=links[0], links=links[1])
    np.savez_compressed(path, **saved)
    print(species, seed, 'shortlist known recalled', stats[:3].tolist(), 'mean size',
          round(stats[-1] / len(query), 1), flush=True)
    return saved


def predictions(training, weight, data, original, species, seed):
    path = CACHE / f'{species}_{seed}_predictions.npz'
    if path.exists():
        saved = read(path)
        assert np.array_equal(saved['query'], data['query'])
        assert np.array_equal(saved['names'], data['names'])
        return saved['hgb'], saved['mlp']
    hgb = np.zeros(len(data['y']), dtype=np.float32)
    mlp = np.zeros_like(hgb)
    span = blocks(training)
    positives = np.add.reduceat(training['y'], span[:-1])
    miss = np.repeat(positives == 0, np.diff(span))
    fit_folds = (None,) if seed == 'test' else tuple(matched_folds(species, seed, original))
    for number, excluded in enumerate(fit_folds, 1):
        keep = np.ones(len(training['y']), dtype=bool) if excluded is None else ~np.isin(training['groups'], excluded)
        valid = np.ones(len(data['y']), dtype=bool) if excluded is None else np.isin(data['groups'], excluded)
        keep &= ~miss
        train_rows = {key: values[keep] for key, values in training.items()}
        test_rows = {key: data[key][valid] for key in training}
        model = HistGradientBoostingClassifier(max_iter=145, max_leaf_nodes=19, min_samples_leaf=85,
                                               learning_rate=.075, l2_regularization=20., random_state=534)
        model.fit(train_rows['X'], train_rows['y'], sample_weight=weight[keep])
        p = model.predict_proba(test_rows['X'])[:, 1]
        hgb[valid] = p / np.maximum(1 - p, .035)
        mlp[valid] = CandidateMLP(seed=780 + number, epochs=14).fit(
            train_rows, sample_weight=weight[keep]).predict(test_rows)
        print(species, seed, 'dual ranker fold', number, 'ready', flush=True)
    np.savez_compressed(path, query=data['query'], names=data['names'], hgb=hgb, mlp=mlp)
    return hgb, mlp


def merged_mass(data, hgb, mlp):
    first, labels = probability_consensus(data, hgb, data['neighbors'], data['links'], .50)
    second, other_labels = probability_consensus(data, mlp, data['neighbors'], data['links'], .50)
    assert np.array_equal(labels, other_labels)
    return {'trees': first, 'mlp': second, 'stack': .45 * first + .55 * second}, labels


def ridge_comparisons(training, weight, data, original, species, seed):
    """Learn a conditional known-ID ranking from within-query differences."""
    path = CACHE / f'{species}_{seed}_ridge.npz'
    known = data['names'] != UNKNOWN
    if path.exists():
        cached = read(path)
        assert np.array_equal(cached['query'], data['query'])
        assert np.array_equal(cached['names'], data['names'])
        return cached['p']

    span = blocks(training)
    counts = np.diff(span)
    block_index = np.repeat(np.arange(len(counts)), counts)
    positive = (training['names'] != UNKNOWN) & training['y'].astype(bool)
    truth = np.full(len(counts), -1)
    truth[block_index[positive]] = np.flatnonzero(positive)
    negatives = ((training['names'] != UNKNOWN) & ~positive & (truth[block_index] >= 0))
    other = np.flatnonzero(negatives)
    winners = truth[block_index[other]]
    # Context columns are identical within each query. Use the individual
    # evidence, its rank among rivals, and interactions between channels.
    own_columns = slice(-DENSE_CANDIDATE_FEATURES - DENSE_CONTEXT_FEATURES, -DENSE_CONTEXT_FEATURES)
    dense = training['X'][:, own_columns]
    target = data['X'][:, own_columns]
    pair_weights = weight[winners] / np.maximum(counts[block_index[other]] - 2, 1)
    new_evidence_only = np.isnan(training['X'][winners, 0])
    pair_weights *= np.where(new_evidence_only, 1.8, 1.)
    logits = np.full(len(data['y']), -1e6, np.float32)
    folds = (None,) if seed == 'test' else tuple(matched_folds(species, seed, original))
    for excluded in folds:
        keep = np.ones(len(other), dtype=bool) if excluded is None else ~np.isin(training['groups'][winners], excluded)
        use = known if excluded is None else known & np.isin(data['groups'], excluded)
        a, b = winners[keep], other[keep]
        scaler = FeatureScale().fit(np.concatenate([dense[a], dense[b]]))
        difference = scaler.transform(dense[a]) - scaler.transform(dense[b])
        w = pair_weights[keep] / pair_weights[keep].sum()
        regularized = (difference.T * w) @ difference + .12 * np.eye(difference.shape[1])
        direction = np.linalg.solve(regularized, difference.T @ w)
        logits[use] = 5. * (scaler.transform(target[use]) @ direction)
    p = softmax_by_query(logits, blocks(data))
    np.savez_compressed(path, query=data['query'], names=data['names'], p=p)
    return p


def rank(base, names, scores, labels, choice):
    variant, weight, mode, limit = choice
    if limit < 1.:
        current = mix_order(base, names, base, names, (0., 'joint'))
        active = base.max(axis=1) < limit
        if active.any():
            current[active] = mix_order(base[active], names, scores[variant][active], labels, (weight, mode))
        return current
    return mix_order(base, names, scores[variant], labels, (weight, mode))


def training_cases(train, frame, x, species, extractor, vlad):
    seeds = [seed for seed, _ in SEEDS] + list(HARD_SEEDS)
    if species == 'leopard':
        seeds += [7811, 7192]
    parts = [build(train, frame, x, species, seed, extractor, vlad) for seed in seeds]
    weights = []
    for seed, rows in zip(seeds, parts):
        # Upweight realistic appearance holdouts without dominating the
        # full set of open-set prevalence and gallery sizes.
        weight = 1.35 if seed in (7811, 7192) else (.85 if seed in HARD_SEEDS else 1.)
        weights.append(np.full(len(rows['y']), weight, dtype=np.float32))
    return combine(parts), np.concatenate(weights)


def audit_reference(train, frame, x, species, seed, prior, novelty):
    if seed != HYENA_EXTRA:
        return reference(train, frame, x, species, seed, prior, novelty)
    data = original_case(train, frame, x, species, seed)
    cached = read(HARD_CACHE / f'{species}_fresh_{seed}_probabilities.npz')
    links = data['neighbors'], data['links']
    old, names = density(data, cached['old'], *links)
    new, new_names = density(data, cached['new'], *links)
    assert np.array_equal(names, new_names)
    old = adjust(old, names, cached['unseen'], cached['measurements'])
    new = adjust(new, names, cached['unseen'], cached['measurements'])
    weight, mode = prior['mix']
    assert mode == 'joint'
    return data, (1 - weight) * old + weight * new, names, links


def recovered_by_source(data, original_miss):
    rescued = np.repeat(original_miss, np.diff(blocks(data))) & data['y'].astype(bool)
    start = data['X'].shape[1] - DENSE_CANDIDATE_FEATURES - DENSE_CONTEXT_FEATURES
    count = len(RETRIEVAL_COLUMNS)
    rank_start = start + DENSE_CANDIDATE_FEATURES - count - 2
    in_top_five = data['X'][rescued, rank_start:rank_start + count] < np.log1p(5)
    in_top_five[:, 4] &= data['X'][rescued, start + 4] > 0
    names = {'global_cosine': (0, 1), 'sift_pooling': (2,), 'verified_pairs': (3, 4),
             'viewpoint': (5, 6), 'metric_prototypes': (7, 8, 9, 10)}
    return {key: int(in_top_five[:, channels].any(axis=1).sum()) for key, channels in names.items()}


def run_species(train, test, frame, x, species, prior, baseline):
    extractor = PairEvidence(frame, species)
    vlad = np.load(ROOT / f'sift_vlad_{species}.npy', mmap_mode='r')
    fitting, weight = training_cases(train, frame, x, species, extractor, vlad)
    novelty = novelty_fitting(train, frame, x) if species == 'hyena' else None
    unchanged = ('stack', 0., 'joint', 1.)
    standard = [(model, w, mode, 1.) for model in ('trees', 'mlp', 'stack')
                for w in (.25, .50, .75, 1.) for mode in ('known', 'joint')]
    alternative = [(model, w, mode, .85) for model, w, mode, _ in standard]
    alternative.extend(('ridge', w, 'known', limit) for w in (.25, .50, .75, 1.) for limit in (.85, 1.))
    families = {'standard': [unchanged, *standard], 'guarded_or_ridge': [unchanged, *alternative]}
    reports = {family: {} for family in families}
    split_list = (CALIBRATION, CONFIRMATION, LEOPARD_EXTRA if species == 'leopard' else HYENA_EXTRA)
    for seed in split_list:
        original, base, names, links = audit_reference(train, frame, x, species, seed, prior, novelty)
        data = build(train, frame, x, species, seed, extractor, vlad, original, links)
        scores, labels = merged_mass(data, *predictions(fitting, weight, data, original, species, seed))
        ridge = ridge_comparisons(fitting, weight, data, original, species, seed)
        scores['ridge'], ridge_labels = probability_consensus(data, ridge, data['neighbors'], data['links'], .4)
        assert np.array_equal(labels, ridge_labels)
        if seed == CALIBRATION:
            frozen = {family: max(variants, key=lambda trial: score(
                original, rank(base, names, scores, labels, trial))['all'])
                      for family, variants in families.items()}
        baseline_ranks = rank(base, names, scores, labels, unchanged)
        total, old_found, new_found, count = map(int, data['stats'])
        unseen = original['y'][original['names'] == UNKNOWN].astype(bool)
        truth = np.where(unseen, UNKNOWN, original['groups'][blocks(original)[:-1]])
        original_miss = ~unseen & (np.add.reduceat(original['y'], blocks(original)[:-1]) == 0)
        before = baseline_ranks[:, 0] == truth
        shared = {'baseline': score(original, baseline_ranks),
                  'standalone': {name: score(original, labels[np.argsort(-value, axis=1)[:, :5]])
                                 for name, value in scores.items() if name != 'ridge'},
                  'shortlist': {'known': total, 'old_hits': old_found, 'union_hits': new_found,
                                'mean_candidates': count / len(truth),
                                'recovered_by_source': recovered_by_source(data, original_miss)}}
        for family, choice in frozen.items():
            proposed = rank(base, names, scores, labels, choice)
            after = proposed[:, 0] == truth
            item = dict(shared, candidate=score(original, proposed),
                        top1_recovered=int((after & ~before).sum()),
                        top1_lost=int((before & ~after).sum()),
                        new_to_top5=int((original_miss & (proposed == truth[:, None]).any(axis=1)
                                         & ~(baseline_ranks == truth[:, None]).any(axis=1)).sum()))
            reports[family][str(seed)] = item
            print(species, seed, family, choice, item, flush=True)
    confirmed = [family for family, checks in reports.items()
                 if all(v['candidate']['all'] > v['baseline']['all'] for v in checks.values())]
    chosen_family = max(confirmed or list(families),
                        key=lambda family: reports[family][str(CALIBRATION)]['candidate']['all'])
    chosen = frozen[chosen_family]
    result = {'selected': bool(confirmed), 'setting': chosen, 'splits': reports[chosen_family],
              'trial_settings': frozen, 'trials': reports}
    if not confirmed:
        return result, baseline
    original, base, names, links = reference(train, frame, x, species, 'test', prior, novelty)
    data = build(train, frame, x, species, 'test', extractor, vlad, original, links)
    scores, labels = merged_mass(data, *predictions(fitting, weight, data, original, species, 'test'))
    if chosen[0] == 'ridge':
        ridge = ridge_comparisons(fitting, weight, data, original, species, 'test')
        scores['ridge'], ridge_labels = probability_consensus(data, ridge, data['neighbors'], data['links'], .4)
        assert np.array_equal(labels, ridge_labels)
    previous = rank(base, names, scores, labels, unchanged)
    proposed = rank(base, names, scores, labels, chosen)
    ids = frame.iloc[data['query'][blocks(data)[:-1]]].id
    assert np.array_equal(baseline.set_index('id').loc[ids, 'predictions'], [' '.join(row) for row in previous])
    assignments = pd.Series([' '.join(row) for row in proposed], index=ids)
    output = baseline.copy()
    mask = test.species == species
    output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(assignments)
    result['top1_changes'] = int((previous[:, 0] != proposed[:, 0]).sum())
    result['ranking_changes'] = int((previous != proposed).any(axis=1).sum())
    return result, output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPECIES)
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    train, test, frame, x = load()
    base = pd.read_csv(ROOT / BASE)
    output = base.copy()
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    results = {}
    for species in ((args.species,) if args.species else SPECIES):
        results[species], output = run_species(train, test, frame, x, species, prior[species], output)
    verify_submission(output, test, train)
    assert set(train.id).isdisjoint(output.id)
    suffix = f'_{args.species}' if args.species else ''
    file = BASE if output.equals(base) else f'submission_multi_retrieval{suffix}.csv'
    if file != BASE:
        output.to_csv(ROOT / file, index=False)
    result = {'recommendation': file, 'rows': len(output), 'species': results, 'overall': {}}
    for seed in (CALIBRATION, CONFIRMATION):
        cases = [(r['splits'][str(seed)], r['selected']) for r in results.values()]
        count = sum(v['baseline']['queries'] for v, _ in cases)
        result['overall'][str(seed)] = {
            'queries': count,
            'baseline': sum(v['baseline']['all'] * v['baseline']['queries'] for v, _ in cases) / count,
            'selected': sum(v['candidate' if selected else 'baseline']['all'] * v['baseline']['queries']
                            for v, selected in cases) / count,
        }
    (ROOT / f'multi_retrieval_results{suffix}.json').write_text(json.dumps(result, indent=2) + '\n')
    print(file, len(output), 'verified test rows', flush=True)


if __name__ == '__main__':
    main()
