"""Assemble rank-level evidence from the feature-only specialists."""
import json
from dataclasses import dataclass

import numpy as np

from background_sift import CACHE as PATCHES
from catalog_counterfactual import CACHE as REFERENCE, SECONDARY, read_evidence
from catalog_novelty_ranker import fit_models, old_pack, predict, training
from episodic_gallery import EPISODES
from episodic_ranker import FOLDER as EPISODIC, anchor, anchor_novelty, placement
from full_gallery_reranker import scale, view_counts
from gallery_adaptation import domain_columns, sample_importance
from gallery_identity_ranker import episode_view_counts
from gallery_match_probability import CACHE as PHOTO
from gallery_view_classifier import CACHE as VIEW_CLASSIFIER
from known_identity_head import UNKNOWN, novelty_fitting
from multi_retrieval import CACHE as RETRIEVAL
from pose_rank_pipeline import read
from retrieval_refinement import prepare
from shared_view_metric import RESIDUAL_CACHE
from shared_view_reranker import blend, gather
from test_like_hyena_audit import reference as independent_hyena_reference
from texture_fisher import CACHE as TEXTURE
from verify_query_rank import PairEvidence, blocks, probability_consensus
from wildlife import ROOT


OTHER = '__outside_retrieved_identities__'


@dataclass
class CandidateCase:
    data: dict
    prior: np.ndarray
    weights: np.ndarray
    before: np.ndarray
    queries: np.ndarray
    target: np.ndarray
    groups: np.ndarray
    known: np.ndarray


def forecast_matrices(data, forecast, names):
    nn = data['neighbors']
    links = data['links']
    trees, labels = probability_consensus(data, forecast['hgb'], nn, links, 0.)
    mlp, y = probability_consensus(data, forecast['mlp'], nn, links, 0.)
    assert np.array_equal(labels, y)
    cols = np.searchsorted(names, labels[labels != UNKNOWN])
    assert np.array_equal(names[cols], labels[labels != UNKNOWN])
    p = np.zeros((len(nn), len(names) + 1), dtype=np.float32)
    q = p.copy()
    p[:, cols], q[:, cols] = trees[:, labels != UNKNOWN], mlp[:, labels != UNKNOWN]
    p[:, -1], q[:, -1] = trees[:, labels == UNKNOWN].ravel(), mlp[:, labels == UNKNOWN].ravel()
    return p, q


def extra_arrays(species, seed, n, names, image_labels):
    count = len(names)
    shape = np.full((n, count, 4), np.nan, dtype=np.float32)
    file = PATCHES / f'{species}_{seed}_features.npz'
    if file.exists():
        geometry = read(file)
        code = np.searchsorted(names, image_labels[geometry['gallery_row']])
        assert np.array_equal(names[code], image_labels[geometry['gallery_row']])
        found = np.zeros((n, count, 4), dtype=np.float32)
        row = geometry['query_row']
        for j, k in enumerate((0, 2, 3, 4)):
            np.maximum.at(found[:, :, j], (row, code), geometry['direct'][:, k])
        shape = np.where(found[:, :, :1] > 0., found, np.nan)
    return shape


def optional_scores(path, query, names, width):
    if not path.exists():
        return np.full((len(query), len(names), width), np.nan, dtype=np.float32)
    file = read(path)
    assert np.array_equal(file['query'], query) and np.array_equal(file['names'], names)
    return file['X']


def old_reference(train, test, frame, features, species, seed, archive, domain):
    if seed in ('test', SECONDARY['hyena']):
        prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species'][species]
        current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species'][species]['setting']
        if seed == 'test':
            novelty = novelty_fitting(train, frame, features) if species == 'hyena' else None
            pack = prepare(train, frame, features, species, seed, prior, current, novelty)
            assert archive.id.equals(test.id)
            ids = frame.iloc[pack[1]['query']].id
            old = np.asarray(archive.set_index('id').loc[ids, 'predictions'].str.split().tolist())
            return pack, old
        reference = independent_hyena_reference(train, frame, features, PairEvidence(frame, species), prior, seed)
        pack = prepare(train, frame, features, species, seed, prior, current, None, reference_case=reference)
        before = pack[2]
    else:
        stored = read(REFERENCE / f'{species}_{seed}_anchor.npz')
        pack = old_pack(stored)
        before = stored['before']
    schedule = json.loads((ROOT / 'shared_view_ensemble_results.json').read_text())['species'][species]
    if schedule['selected'] == 'blend':
        comparison = gather(train, frame, species, seed, pack, before, domain, metric_only=False)
        before = blend(comparison, schedule['settings']['blend'])
    return pack, before


def retrieval_context(train, test, frame, features, species, seed, archive):
    source = read(RETRIEVAL / f'{species}_{seed}.npz')
    forecast = read(RETRIEVAL / f'{species}_{seed}_predictions.npz')
    domain = domain_columns(read(RETRIEVAL / f'{species}_test.npz'))
    own = read(PHOTO / f'{species}_{seed}.npz')
    names, query = own['names'], own['query']
    assert np.array_equal(source['query'], forecast['query']) and np.array_equal(source['names'], forecast['names'])
    trees, mlp = forecast_matrices(source, forecast, names)
    span = blocks(source)
    assert np.array_equal(query, source['query'][span[:-1]])
    if seed in EPISODES:
        assert np.all(source['names'][span[1:] - 1] == UNKNOWN)
        p = .56 * trees + .44 * mlp
        prior_order = np.argsort(-p, axis=1, kind='stable')[:, :5]
        alpha = np.append(names, UNKNOWN)
        before = alpha[prior_order]
        known = p[:, :-1] / np.maximum(1 - p[:, -1:], 1e-7)
        p_open = p[:, -1]
        count = episode_view_counts(frame, species, seed, names)
        groups = source['groups'][span[:-1]]
        target = np.where(source['y'][span[1:] - 1], UNKNOWN, groups)
    else:
        pack, before = old_reference(train, test, frame, features, species, seed, archive, domain)
        assert np.array_equal(query, pack[1]['query']) and np.array_equal(names, pack[7])
        known = anchor(pack, before)
        p_open = anchor_novelty(known, pack[5], placement(before))
        count = view_counts(train, frame, species, seed, pack, names)
        groups = pack[1]['groups'].astype(str)
        target = np.where(pack[1]['novel'], UNKNOWN, groups)
    joint = known * (1. - p_open[:, None])
    # Three direct sources plus compact validation-only pose, graph, and
    # local-pattern signals. Missing modes are explicit inputs.
    novelty_path = REFERENCE / f'{species}_{seed}_novelty_predictions.npz'
    aux = np.full((len(query), 3), np.nan, dtype=np.float32)
    if seed == 'test':
        observations = read_evidence(REFERENCE / f'{species}_test.npz')
        extra = predict(fit_models(*training(species), None), observations['X'])
        aux = np.column_stack([extra[k] for k in ('logistic', 'boosted', 'stack')])
    elif novelty_path.exists():
        history = read(novelty_path)
        assert np.array_equal(query, history['query'])
        aux = np.column_stack([history[k] for k in ('logistic', 'boosted', 'stack')])
    elif seed in EPISODES:
        history = read(EPISODIC / f'{species}_{seed}_posterior.npz') if (EPISODIC / f'{species}_{seed}_posterior.npz').exists() else {}
        if 'novel' in history:
            aux[:, 2] = history['novel']
    residual = optional_scores(RESIDUAL_CACHE / f'{species}_{seed}.npz', query, names, 5)
    classifier = optional_scores(VIEW_CLASSIFIER / f'{species}_{seed}.npz', query, names, 5)
    texture = optional_scores(TEXTURE / f'{species}_{seed}.npz', query, names, 4)
    geometry = extra_arrays(species, seed, len(query), names, frame.identity.to_numpy())
    mixture = .57 * trees + .43 * mlp
    links = np.maximum(source['links'] - .92, 0.) / .08
    graph = np.maximum.reduce([mixture[source['neighbors'][:, j]] * links[:, j, None] for j in range(links.shape[1])])
    strengths = domain_columns(source)[:, [0, 1, 3, 4, 18, 22, 23, -3, -2, -1]]
    context = np.column_stack([p_open, known.max(axis=1), aux, strengths, placement(before), trees[:, -1],
                               mlp[:, -1], graph[:, -1], np.log1p(count.max(axis=1))])
    return (source, span, own, trees, mlp, joint, p_open, count, groups, target, before, aux,
            residual, classifier, geometry, texture, graph, context, domain)


def build_cases(train, test, frame, features, species, seed, archive):
    (source, span, own, trees, mlp, joint, p_open, count, groups, target, before, _, residual,
     classifier, geometry, texture, graph, context, domain) = retrieval_context(
        train, test, frame, features, species, seed, archive)
    pos = placement(before)
    labels = own['names']
    signals = own['X']
    n, classes, _ = signals.shape
    experts = [signals[:, :, 2], signals[:, :, 5], joint, .55 * trees[:, :-1] + .45 * mlp[:, :-1],
               residual[:, :, 4], classifier[:, :, 4], graph[:, :-1]]
    if species == 'leopard':
        experts.append(texture[:, :, 3])
    best_by = np.stack(experts, axis=2)
    best_by[:, :, 6] = np.where(graph[:, :-1].max(axis=1, keepdims=True) > 0, graph[:, :-1], np.nan)
    scores = np.argsort(-np.nan_to_num(best_by, nan=-1e6), axis=1, kind='stable')
    rank = np.argsort(scores, axis=1, kind='stable')
    coverage = np.stack([scale(signals[:, :, i]) for i in (0, 1, 2, 3, 4, 5, 6)], axis=2)
    if species == 'leopard':
        # The margin from the strongest texture match helps distinguish a
        # distinctive coat pattern from a long list of equally close ones.
        peak = np.max(texture, axis=1, keepdims=True)
        centered = texture - peak
        texture = np.concatenate([texture, centered], axis=2)
    weight = sample_importance(domain_columns(source), domain)
    # Reduce every query to a few high-ranked proposals without removing
    # its incumbent identities. OTHER represents the unreturned catalog.
    out = {key: [] for key in ('X', 'y', 'groups', 'query', 'names', 'offset')}
    for i, (start, end) in enumerate(zip(span[:-1], span[1:])):
        are_known = source['names'][start:end] != UNKNOWN
        old_names = source['names'][start:end][are_known]
        old_cols = np.searchsorted(labels, old_names)
        assert np.array_equal(labels[old_cols], old_names)
        old_ranks = before[i][before[i] != UNKNOWN]
        baseline_cols = np.searchsorted(labels, old_ranks)
        proposed = np.unique(np.r_[scores[i, :13, 0], scores[i, :5, 1], scores[i, :9, 2],
                                  scores[i, :6, 3], old_cols, baseline_cols])
        for j in range(4, len(experts)):
            if np.isfinite(best_by[i, 0, j]):
                proposed = np.union1d(proposed, scores[i, :6, j])
        m = len(proposed)
        previous = np.full(m, 6., dtype=np.float32)
        previous[np.searchsorted(proposed, baseline_cols)] = np.flatnonzero(before[i] != UNKNOWN)
        prior_rows = joint[i, proposed]
        outside = max(1. - p_open[i] - prior_rows.sum(), 1e-7)
        expected = np.maximum(np.r_[prior_rows, p_open[i], outside], 1e-7)
        expected /= expected.sum()
        legacy = np.full((m, 21), np.nan, dtype=np.float32)
        retrieved = source['X'][start:end][are_known]
        legacy[np.searchsorted(proposed, old_cols)] = np.column_stack([retrieved[:, :7], retrieved[:, -78:-64]])
        texture_features = texture[i, proposed] if species == 'leopard' else np.empty((m, 0), dtype=np.float32)
        known_features = np.column_stack([
            signals[i, proposed], coverage[i, proposed], residual[i, proposed], classifier[i, proposed],
            texture_features,
            np.log1p(np.maximum(geometry[i, proposed], 0.)),
            np.where(np.isfinite(best_by[i, proposed]), np.log1p(rank[i, proposed]), np.nan),
            np.log1p(count[i, proposed]), previous, trees[i, proposed], mlp[i, proposed], graph[i, proposed],
            ((rank[i, proposed, :] < 3) & np.isfinite(best_by[i, proposed])).sum(axis=1), legacy,
        ])
        case_features = np.full((m + 2, known_features.shape[1]), np.nan, dtype=np.float32)
        case_features[:m] = known_features
        role = np.r_[np.zeros(m), 1., 2.]
        raw = np.column_stack([case_features, np.log(expected), expected, role == 1, role == 2,
                               np.broadcast_to(context[i], (m + 2, context.shape[1]))]).astype(np.float32)
        names = np.r_[labels[proposed], [UNKNOWN, OTHER]]
        label = target[i] if target[i] in names else OTHER
        out['X'].append(raw)
        out['y'].append(names == label)
        out['groups'].append(np.full(m + 2, groups[i]))
        out['query'].append(np.full(m + 2, own['query'][i], dtype=np.int32))
        out['names'].append(names)
        out['offset'].append(np.log(expected).astype(np.float32))
    data = {key: np.concatenate(values) for key, values in out.items()}
    return CandidateCase(data, np.exp(data['offset']), weight, before, own['query'], target, groups, target != UNKNOWN)
