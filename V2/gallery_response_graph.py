"""Link sightings through agreement across independent gallery retrieval signals."""
import json

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from catalog_counterfactual import CACHE as REFERENCE, SECONDARY
from catalog_novelty_ranker import SOURCE, old_pack
from episodic_gallery import EPISODES
from episodic_ranker import placement, validate
from full_gallery_reranker import scale
from gallery_adaptation import domain_columns, sample_importance
from gallery_match_probability import CACHE as RETRIEVAL
from gallery_metric_modes import TEST_LIKE_SEED
from identity_likelihood import viewpoint_groups
from known_identity_head import novelty_fitting
from listwise_mlp import FeatureScale
from multi_retrieval import CACHE
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import SPLITS, insert_novel, prepare
from sighting_tree import build_forest, incoming_messages, independent_mass
from spatial_link_graph import probabilities
from verify_query_rank import PairEvidence
from wildlife import ROOT, load, normalize


STORE = ROOT / 'gallery_response_cache'


def identity_profile(gallery, channel):
    scores = scale(gallery['X'][:, :, channel])
    ranks = np.argpartition(-scores, 13, axis=1)[:, :14]
    mask = np.zeros(scores.shape, dtype=bool)
    np.put_along_axis(mask, ranks, True, axis=1)
    return softmax(np.where(mask, 1.35 * scores, -30.), axis=1)


def features_for(species, seed, extractor):
    path = STORE / f'{species}_{seed}.npz'
    if path.exists():
        return read(path)
    source = read(RETRIEVAL / f'{species}_{seed}.npz')
    query = source['query']
    n = len(query)
    raw = np.asarray(extractor.raw[np.ix_(query, query)]).copy()
    white = np.asarray(extractor.white[np.ix_(extractor.local[query], extractor.local[query])]).copy()
    profiles = [identity_profile(source, channel) for channel in (1, 2, 8)]
    projection = [normalize(np.sqrt(p)) for p in profiles]
    match = [p @ p.T for p in projection]
    mask = np.zeros((n, n), dtype=bool)
    top = []
    for matrix, size in zip((raw, white, *match), (11, 16, 12, 18, 12)):
        np.fill_diagonal(matrix, -1.)
        neighbors = np.argpartition(-matrix, size - 1, axis=1)[:, :size]
        current = np.zeros_like(mask)
        np.put_along_axis(current, neighbors, True, axis=1)
        top.append(current)
        mask |= current
    exact = extractor.evidence_index[query][:, query]
    hits = exact.nonzero()
    mask[hits] = True
    a, b = np.where(np.triu(mask | mask.T, 1))
    votes = np.asarray(exact[a, b]).ravel()
    g = extractor.values[votes]
    views = viewpoint_groups(extractor.views[query])
    x = [raw[a, b], white[a, b], views[a] == views[b], (views[a] == 'missing') | (views[b] == 'missing'),
         np.log1p(g[:, :6]), g[:, 6], g[:, 4] / np.maximum(g[:, 2], 1)]
    x += [m[a, b] for m in match]
    x += [(m[a, b] & m[b, a]) for m in top]
    for p in profiles:
        lead_a, lead_b = p[a].argmax(axis=1), p[b].argmax(axis=1)
        local = p[a] * p[b]
        strongest = local.max(axis=1)
        x.extend([lead_a == lead_b, strongest, local.sum(axis=1) - strongest,
                  np.maximum(p[a].max(axis=1), p[b].max(axis=1)),
                  np.minimum(p[a].max(axis=1), p[b].max(axis=1))])
    result = {'X': np.column_stack(x).astype(np.float32), 'a': a, 'b': b, 'query': query,
              'left': extractor.labels[query[a]].astype(str), 'right': extractor.labels[query[b]].astype(str)}
    np.savez_compressed(path, **result)
    print(species, seed, len(a), 'candidate sighting links with gallery profiles', flush=True)
    return result


def score_pairs(fitting, target, test):
    X, left, right = [np.concatenate([case[k] for case in fitting]) for k in ('X', 'left', 'right')]
    known = left == right
    output = np.zeros(len(target['X']), dtype=np.float32)
    valid = ((None, np.arange(len(output))),) if test else GroupKFold(4).split(target['X'], groups=target['left'])
    for _, selection in valid:
        excluded = np.unique(target['left'][selection])
        keep = np.ones(len(X), dtype=bool) if test else ~(np.isin(left, excluded) | np.isin(right, excluded))
        model = HistGradientBoostingClassifier(max_iter=134, max_leaf_nodes=15, min_samples_leaf=90,
                                                 l2_regularization=22., learning_rate=.066, random_state=88190)
        group = X[keep]
        y = known[keep]
        model.fit(group, y)
        scale = FeatureScale().fit(group)
        linear = LogisticRegression(C=.095, max_iter=225).fit(scale.transform(group), y)
        values = target['X'][selection]
        output[selection] = .78 * model.predict_proba(values)[:, 1] + .22 * linear.predict_proba(
            scale.transform(values))[:, 1]
    return output


def attach(base, before, trial, scores, cutoff, use):
    pack, data, source = base
    assert np.array_equal(trial['query'], pack[1]['query'])
    joint, direct = probabilities(pack, before, source)
    a, b = trial['a'], trial['b']
    n = len(before)
    graph = np.zeros((n, n), dtype=np.float32)
    graph[np.arange(n)[:, None], data['neighbors']] = data['links']
    graph = np.maximum(graph, graph.T)
    new = (scores > cutoff) & (graph[a, b] < .94)
    # Require genuine appearance evidence as well as retrieval agreement.
    new &= (trial['X'][:, 1] > .15) | (trial['X'][:, 8:10].max(axis=1) >= np.log1p(8.))
    if use == 'cross':
        new &= ~trial['X'][:, 2].astype(bool)
    graph[a[new], b[new]] = graph[b[new], a[new]] = scores[new]
    rows = np.argsort(-graph, axis=1)[:, :24]
    p = np.take_along_axis(graph, rows, axis=1)
    still = np.zeros(n, dtype=bool)
    still[a[new]] = still[b[new]] = True
    return (build_forest(rows, p, direct, .94), joint, direct, still, new)


def inference(base, before, tree, intensity):
    pack = base[0]
    graph, joint, direct, active, _ = tree
    bias = incoming_messages(graph, direct, .94, intensity)
    p = joint[:, :-1] * np.exp(np.clip(bias[:, :-1], -8., 8.))
    order = pack[7][np.argsort(-p, axis=1)[:, :5]].astype(before.dtype)
    updated = insert_novel(order, placement(before))
    strength = joint.max(axis=1)
    return np.where((active & (strength < .93))[:, None], updated, before)


def run(train, test, frame, x, species, output):
    dev = SPLITS[species]
    checks = (*dev, TEST_LIKE_SEED) + ((SECONDARY[species],) if species == 'leopard' else ())
    extractor = PairEvidence(frame, species)
    local = {s: features_for(species, s, extractor) for s in (*EPISODES, *checks)}
    pair_scores = {s: score_pairs([local[i] for i in (*EPISODES, *dev) if i != s], local[s], False)
                   for s in checks}
    domain = domain_columns(read(CACHE / f'{species}_test.npz'))
    baseline, weights = {}, {}

    def initial(s, pack, ranks):
        current = read(CACHE / f'{species}_{s}.npz')
        out = read(CACHE / f'{species}_{s}_predictions.npz')
        mass = independent_mass(current, out, species, pack[7], pack[5])
        return (pack, current, mass), sample_importance(domain_columns(current), domain)

    for s in checks:
        storage = read(REFERENCE / f'{species}_{s}_anchor.npz')
        before = storage['before']
        base, weights[s] = initial(s, old_pack(storage), before)
        baseline[s] = base, before
    parameters = [(threshold, level, use) for threshold in (.96, .982, .994)
                  for level in (.28, .52) for use in ('all', 'cross')]
    graphs = {(s, c, use): attach(*baseline[s], local[s], pair_scores[s], c, use)
              for s in checks for c, use in {(c, use) for c, _, use in parameters}}

    def verify(seed, configuration):
        threshold, amount, use = configuration
        base, previous = baseline[seed]
        tree = graphs[seed, threshold, use]
        after = inference(base, previous, tree, amount)
        record = validate(base[0], previous, after, weights[seed])
        actual = local[seed]['left'] == local[seed]['right']
        fresh = tree[-1]
        record.update(new_links=int(fresh.sum()), correct_links=int((fresh & actual).sum()))
        return record

    def merit(config):
        result = [verify(s, config) for s in dev]
        gain = [a['candidate']['all'] - a['baseline']['all'] for a in result]
        return np.mean([a['weighted_gain'] for a in result]) + .65 * min(gain)

    plans = {use: max((item for item in parameters if item[-1] == use), key=merit) for use in ('all', 'cross')}
    audited = {name: {s: verify(s, setup) for s in checks} for name, setup in plans.items()}
    eligible = [name for name, value in audited.items() if all(
        item['candidate']['all'] >= item['baseline']['all'] - .5 / item['baseline']['queries']
        for item in value.values()) and value[TEST_LIKE_SEED]['candidate']['all'] > value[TEST_LIKE_SEED]['baseline']['all']
        and value[TEST_LIKE_SEED]['weighted_gain'] > 0.]
    selected = max(eligible, key=lambda name: merit(plans[name])) if eligible else None
    result = {'settings': plans, 'selected': selected, 'validation': audited}
    if selected is None:
        return result
    settings = json.loads((ROOT / 'hard_examples_results.json').read_text())['species'][species]
    existing = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species'][species]['setting']
    novelty = novelty_fitting(train, frame, x) if species == 'hyena' else None
    pack = prepare(train, frame, x, species, 'test', settings, existing, novelty)
    ids = frame.iloc[pack[1]['query']].id
    before = np.asarray(output.set_index('id').loc[ids, 'predictions'].str.split().tolist())
    base, _ = initial('test', pack, before)
    geometry = features_for(species, 'test', extractor)
    score = score_pairs([local[s] for s in (*EPISODES, *dev)], geometry, True)
    threshold, level, use = plans[selected]
    tree = attach(base, before, geometry, score, threshold, use)
    after = inference(base, before, tree, level)
    mask = test.species == species
    output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(pd.Series([' '.join(r) for r in after], index=ids))
    result['test_first_changes'] = int((before[:, 0] != after[:, 0]).sum())
    return result


def main():
    STORE.mkdir(exist_ok=True)
    train, test, frame, features = load()
    np.random.seed(83038)
    previous = pd.read_csv(ROOT / SOURCE)
    output = previous.copy()
    result = {}
    for species in SPLITS:
        result[species] = run(train, test, frame, features, species, output)
        print(species, result[species]['selected'], result[species]['settings'], flush=True)
    verify_submission(output, test, train)
    assert set(output.id).isdisjoint(train.id)
    report = {'reference': SOURCE, 'species': result}
    if not output.equals(previous):
        report['candidate'] = 'submission_gallery_response_graph.csv'
        output.to_csv(ROOT / report['candidate'], index=False)
    (ROOT / 'gallery_response_graph_results.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
