"""Train a listwise ensemble on the union of full-gallery and shortlist matches."""
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from catalog_counterfactual import CACHE as REFERENCE, SECONDARY
from catalog_novelty_ranker import SOURCE, old_pack
from episodic_gallery import EPISODES, FOLDER as EPISODIC
from episodic_ranker import anchor, placement, validate
from full_gallery_reranker import consensus, scale, view_counts
from gallery_adaptation import domain_columns, sample_importance
from gallery_match_probability import CACHE as GALLERY
from gallery_metric_modes import TEST_LIKE_SEED
from identity_likelihood import viewpoint_groups
from known_identity_head import UNKNOWN, novelty_fitting
from listwise_mlp import CandidateMLP
from multi_retrieval import CACHE
from pose_rank_pipeline import combine, read, verify_submission
from retrieval_refinement import SPLITS, insert_novel, prepare
from verify_query_rank import blocks
from wildlife import ROOT, load


def episode_view_counts(frame, species, seed, names):
    saved = read(EPISODIC / f'{species}_{seed}.npz')
    gallery, query = saved['gallery'], saved['held_out']
    views = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    labels = frame.iloc[gallery].identity.to_numpy()
    return np.stack([(views[query, None] == views[gallery[labels == name]]).sum(axis=1) for name in names], axis=1)


def table(gallery, shortlist, count):
    span = blocks(shortlist)
    query, names, scores = gallery['query'], gallery['names'], gallery['X']
    assert np.array_equal(shortlist['query'][span[:-1]], query)
    normalized = np.stack([scale(scores[:, :, j]) for j in range(scores.shape[2])], axis=2)
    ranks = np.argsort(-scores, axis=1, kind='stable')
    order = np.argsort(ranks, axis=1, kind='stable')
    top = np.take_along_axis(scores, ranks[:, :2], axis=1)
    neighbors, links = shortlist['neighbors'], shortlist['links']
    transfer = np.maximum((links - .90) / .10, 0.)
    # Independent corroboration applies to geometry and raw rarity, not to
    # the training labels of any neighboring sighting.
    witness = np.maximum.reduce([normalized[neighbors[:, j], :, 2] * transfer[:, j, None]
                                  for j in range(neighbors.shape[1])])
    witness = np.where(transfer.max(axis=1, keepdims=True) > 0, witness, 0.)
    fields = ('X', 'query', 'groups', 'names', 'y', 'same_view')
    output = {key: [] for key in fields}
    for i, (lo, hi) in enumerate(zip(span[:-1], span[1:])):
        exists = shortlist['names'][lo:hi] != UNKNOWN
        old_names = shortlist['names'][lo:hi][exists]
        previous = np.searchsorted(names, old_names)
        assert np.array_equal(names[previous], old_names)
        seed = np.r_[ranks[i, :17, 2], ranks[i, :9, 1], ranks[i, :7, 8]]
        selected = np.union1d(previous, seed)
        idx = np.searchsorted(selected, previous)
        legacy = np.full((len(selected), 49), np.nan, dtype=np.float32)
        source = shortlist['X'][lo:hi][exists]
        legacy[idx] = np.column_stack([source[:, :7], source[:, -78:-36]])
        same = count[i, selected]
        absolute = scores[i, selected]
        relative = absolute - top[i, 0]
        info = np.column_stack([absolute, normalized[i, selected], relative, np.log1p(order[i, selected]),
                                np.log1p(same), (order[i, selected] < 5).sum(axis=1),
                                witness[i, selected], legacy,
                                np.broadcast_to(np.r_[top[i, 0], top[i, 0] - top[i, 1],
                                                      links[i].max(), np.log1p(len(selected))],
                                                (len(selected), 20))])
        label = shortlist['groups'][lo]
        ordinal = np.arange(len(selected))
        outcome = (names[selected] == label) & (~shortlist['y'][hi - 1])
        values = (info.astype(np.float32), np.full(len(ordinal), query[i]), np.full(len(ordinal), label),
                  names[selected], outcome, same > 0)
        for key, feature in zip(fields, values):
            output[key].append(feature)
    return {k: np.concatenate(v) for k, v in output.items()}


def prepare_model(train, frame, species):
    datasets, weights = [], []
    domain = domain_columns(read(CACHE / f'{species}_test.npz'))
    for episode in EPISODES:
        complete = read(GALLERY / f'{species}_{episode}.npz')
        shortlist = read(CACHE / f'{species}_{episode}.npz')
        view_count = episode_view_counts(frame, species, episode, complete['names'])
        candidate = table(complete, shortlist, view_count)
        spans = blocks(candidate)
        available = np.add.reduceat(candidate['y'], spans[:-1]) == 1
        no_view = np.add.reduceat(candidate['y'] & ~candidate['same_view'], spans[:-1]) == 1
        weight = sample_importance(domain_columns(shortlist), domain)
        weight *= np.where(no_view, 1.9, .8)
        active = np.repeat(available, np.diff(spans))
        datasets.append({k: v[active] for k, v in candidate.items()})
        weights.append(np.repeat(weight, np.diff(spans))[active])
    return combine(datasets), np.concatenate(weights)


def fit(source, weights, omit):
    take = np.ones(len(weights), bool) if omit is None else ~np.isin(source['groups'], omit)
    train = {k: v[take] for k, v in source.items()}
    w = weights[take]
    size = np.diff(blocks(train))
    sample = (np.where(train['y'], w, w / np.maximum(np.repeat(size, size) - 1, 1)) * 4.)
    model = HistGradientBoostingClassifier(max_iter=112, max_leaf_nodes=15, min_samples_leaf=56,
                                            l2_regularization=26., learning_rate=.063, random_state=5216)
    model.fit(train['X'], train['y'], sample_weight=sample)
    deep = CandidateMLP(seed=41935, epochs=14).fit(train, w)
    return model, deep


def inference(heads, candidate, omit, out):
    take = np.ones(len(candidate['query']), bool) if omit is None else np.isin(candidate['groups'], omit)
    if not take.any():
        return
    data = {k: v[take] for k, v in candidate.items()}
    model, net = heads
    p = model.predict_proba(data['X'])[:, 1]
    out[0][take] = np.exp(np.clip(logit(np.clip(p, 1e-5, 1 - 1e-5)), -9., 9.))
    out[1][take] = net.predict(data)


def dense(candidate, predictions, names):
    span = blocks(candidate)
    owner = np.repeat(np.arange(len(span) - 1), np.diff(span))
    cols = np.searchsorted(names, candidate['names'])
    assert np.array_equal(names[cols], candidate['names'])
    for values in predictions:
        scores = np.zeros((len(span) - 1, len(names)), dtype=np.float32)
        scores[owner, cols] = values
        yield scores / np.maximum(scores.sum(axis=1, keepdims=True), 1e-12)


def combine_case(pack, before, computed, candidate, prediction, views, neighbors, config):
    strategy, strength, scope = config
    own = anchor(pack, before)
    trees, net = dense(candidate, prediction, computed['names'])
    channels = {'tree': trees, 'mlp': net, 'joint': .53 * trees + .47 * net}
    fresh = consensus(channels[strategy], neighbors)
    combined = (1. - strength) * own + strength * fresh
    guide = np.argsort(-combined, axis=1, kind='stable')[:, :5]
    active = own.max(axis=1) < .96
    if scope == 'cross':
        first = before[np.arange(len(before)), (before != UNKNOWN).argmax(axis=1)]
        old = np.searchsorted(pack[7], first)
        active &= (views[np.arange(len(before)), guide[:, 0]] == 0) | (views[np.arange(len(before)), old] == 0)
    result = insert_novel(pack[7][guide].astype(before.dtype), placement(before))
    return np.where(active[:, None], result, before)


def run(train, test, frame, features, species, output):
    dev = SPLITS[species]
    seeds = (*dev, TEST_LIKE_SEED) + ((SECONDARY[species],) if species == 'leopard' else ())
    domain = domain_columns(read(CACHE / f'{species}_test.npz'))
    prior, weights = prepare_model(train, frame, species)
    labels = train.loc[train.species.eq(species), 'identity'].to_numpy()
    before_data, records, predicted = {}, {}, {}

    def load_case(seed, pack):
        known = read(GALLERY / f'{species}_{seed}.npz')
        current = read(CACHE / f'{species}_{seed}.npz')
        presence = view_counts(train, frame, species, seed, pack, known['names'])
        assert np.array_equal(pack[7], known['names'])
        return known, table(known, current, presence), presence, current

    for s in seeds:
        anchor_file = read(REFERENCE / f'{species}_{s}_anchor.npz')
        pack = old_pack(anchor_file)
        before_data[s] = pack, anchor_file['before']
        records[s] = load_case(s, pack)
        predicted[s] = np.zeros((2, len(records[s][1]['y'])), dtype=np.float32)
    for fold, (_, part) in enumerate(GroupKFold(4).split(labels, groups=labels), 1):
        omit = np.unique(labels[part])
        trained = fit(prior, weights, omit)
        for s in seeds:
            inference(trained, records[s][1], omit, predicted[s])
        print(species, 'full gallery listwise fold', fold, 'ready', flush=True)
    weight = {s: sample_importance(domain_columns(item[-1]), domain) for s, item in records.items()}
    options = [(head, mix, scope) for head in ('tree', 'mlp', 'joint') for mix in (.16, .31, .48)
               for scope in ('cross', 'all')]

    def assess(seed, policy):
        pack, old = before_data[seed]
        known, candidate, view, current = records[seed]
        return validate(pack, old, combine_case(pack, old, known, candidate, predicted[seed], view, current, policy),
                        weight[seed])

    def merit(policy):
        checks = [assess(s, policy) for s in dev]
        deltas = [v['candidate']['all'] - v['baseline']['all'] for v in checks]
        return .6 * np.mean([v['weighted_gain'] for v in checks]) + .4 * np.mean(deltas) + .6 * min(deltas)

    chosen = {scope: max((c for c in options if c[-1] == scope), key=merit) for scope in ('cross', 'all')}
    tested = {mode: {seed: assess(seed, setting) for seed in seeds} for mode, setting in chosen.items()}
    admitted = [mode for mode, rows in tested.items() if all(
        v['candidate']['all'] >= v['baseline']['all'] - .5 / v['baseline']['queries'] for v in rows.values())
        and rows[TEST_LIKE_SEED]['weighted_gain'] > 0
        and rows[TEST_LIKE_SEED]['candidate']['all'] > rows[TEST_LIKE_SEED]['baseline']['all']]
    selected = max(admitted, key=lambda mode: merit(chosen[mode])) if admitted else None
    report = {'selected': selected, 'settings': chosen, 'validation': tested}
    if selected is None:
        return report
    model = json.loads((ROOT / 'hard_examples_results.json').read_text())['species'][species]
    tune = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species'][species]['setting']
    novelty = novelty_fitting(train, frame, features) if species == 'hyena' else None
    pack = prepare(train, frame, features, species, 'test', model, tune, novelty)
    ids = frame.iloc[pack[1]['query']].id
    previous = np.asarray(output.set_index('id').loc[ids, 'predictions'].str.split().tolist())
    known, candidate, view, current = load_case('test', pack)
    prediction = np.zeros((2, len(candidate['y'])), dtype=np.float32)
    inference(fit(prior, weights, None), candidate, None, prediction)
    revised = combine_case(pack, previous, known, candidate, prediction, view, current, chosen[selected])
    region = test.species == species
    output.loc[region, 'predictions'] = output.loc[region, 'id'].map(
        pd.Series([' '.join(update) for update in revised], index=ids))
    report['test_first_changes'] = int((previous[:, 0] != revised[:, 0]).sum())
    return report


def main():
    np.random.seed(516)
    train, test, frame, features = load()
    previous = pd.read_csv(ROOT / SOURCE)
    output = previous.copy()
    report = {}
    for species in SPLITS:
        report[species] = run(train, test, frame, features, species, output)
        print(species, report[species]['selected'], report[species]['settings'], flush=True)
    verify_submission(output, test, train)
    result = {'reference': SOURCE, 'species': report}
    if not output.equals(previous):
        result['candidate'] = 'submission_gallery_identity_ranker.csv'
        output.to_csv(ROOT / result['candidate'], index=False)
    (ROOT / 'gallery_identity_ranker_results.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
