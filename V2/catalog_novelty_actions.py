"""Use full-catalog evidence to assess actual MAP@5 novelty rank changes."""
import json

import numpy as np
import pandas as pd
from scipy.special import logit

from background_sift import CACHE as PATCHES
from catalog_counterfactual import CACHE, SECONDARY, read_evidence
from catalog_novelty_ranker import SOURCE, fit_models, old_pack, predict, prepare_novelty, training
from episodic_ranker import placement
from gallery_adaptation import domain_columns, sample_importance
from gallery_metric_modes import TEST_LIKE_SEED
from identity_likelihood import viewpoint_groups
from known_identity_head import UNKNOWN, novelty_fitting
from multi_retrieval import CACHE as RETRIEVAL
from pose_rank_pipeline import read, verify_submission
from query_link_arbitration import Case, make_predictions, metrics, paired_interval, revise
from retrieval_refinement import SPLITS, insert_novel, prepare
from sift_query_links import catalog_split
from wildlife import ROOT, load


def add_features(train, frame, species, seed, pack, old, dataset, catalog, prediction):
    gallery, query = catalog_split(train, frame, species, seed)
    assert np.array_equal(query, catalog['query'])
    first = old[np.arange(len(old)), (old != UNKNOWN).argmax(axis=1)]
    views = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    own_side, gallery_side = views[query], views[gallery]
    gallery_identity = frame.iloc[gallery].identity.to_numpy()
    supported = (first[:, None] == gallery_identity)
    same = supported & (own_side[:, None] == gallery_side) & (own_side[:, None] != 'missing')
    known_counts = np.column_stack([same.sum(axis=1), (supported & ~same).sum(axis=1)])
    links = dataset['links']
    neighbor = dataset['neighbors']
    strongest = links > .94
    support = (first[neighbor] == first[:, None]) & strongest
    opposite = (own_side[neighbor] != own_side[:, None]) & support
    p = np.column_stack([prediction[key] for key in ('logistic', 'boosted', 'stack')])
    votes = np.maximum(links - .9, 0) / .1
    peer = (votes * (1. - p[neighbor, 2])).max(axis=1)
    peer_known = (votes * (1. - p[neighbor, 2]) * support).max(axis=1)
    old_novel = pack[5]
    local = read(PATCHES / f'{species}_{seed}_features.npz')
    which = local['query_row']
    gallery_names = frame.iloc[local['gallery_row']].identity.to_numpy()
    original, _, recurring, clean, area, _, _ = local['direct'].T
    direct = np.zeros((len(query), 4), dtype=np.float32)
    if len(which):
        belongs = gallery_names == first[which]
        for k, values in enumerate((original, recurring, clean, area)):
            np.maximum.at(direct[:, k], which[belongs], values[belongs])
    x = catalog['X']
    return np.column_stack([x[:, :32], x[:, -7:], np.log1p(known_counts), (own_side == 'left'), (own_side == 'right'),
                            strongest.sum(axis=1), support.sum(axis=1), opposite.sum(axis=1),
                            peer, peer_known, old_novel, p,
                            np.log1p(direct[:, :3]), direct[:, 3]]), p, same.any(axis=1)


def actions(train, frame, species, seed, pack, before, catalog, data, probability, weights):
    context, posterior, same_view = add_features(train, frame, species, seed, pack, before, data, catalog, probability)
    initial, known_scores, anchored, known, _, base = prepare_novelty(pack, before, probability)
    who = np.where(pack[1]['novel'], UNKNOWN, pack[1]['groups'])
    nov = anchored
    reciprocal = 1. / np.arange(1, 6)
    current = ((before == who[:, None]) * reciprocal).sum(axis=1)
    features, edits, rows, gains = [], [], [], []
    for step in (-2, -1, 1, 2):
        at = initial + step
        valid = (at >= 0) & (at <= 5) & (base < .989) & ((1. - base) * known_scores[:, 0] < .989)
        take = np.flatnonzero(valid)
        before_site, after_site = initial[take], at[take]
        move = insert_novel(known[take], after_site)
        target = who[take]
        scores = ((move == target[:, None]) * reciprocal).sum(axis=1)
        slot = np.minimum(before_site, after_site).clip(0, 4)
        rival = known_scores[take, slot]
        odds = np.log(np.maximum(rival, 1e-7))
        opposite = logit(np.clip(posterior[take], .001, .999)) - odds[:, None]
        opened = (step < 0)
        agreeing = (opposite > 0).sum(axis=1) if opened else (opposite < 0).sum(axis=1)
        common = np.column_stack([context[take], base[take], nov[take], known_scores[take, :3],
                                  rival, before_site, after_site, opposite, agreeing, same_view[take],
                                  np.full(len(take), step), np.full(len(take), float(opened))])
        features.append(common)
        edits.append(move)
        rows.append(take)
        gains.append(scores - current[take])
    indices = np.concatenate(rows)
    return Case(pack, before, who, np.concatenate(edits), np.concatenate(features).astype(np.float32), indices,
                indices.copy(), np.concatenate(gains), weights, {})


def restrict(case, forecasts, direction):
    out = {}
    step = case.info[:, -2]
    agreement = case.info[:, -4]
    for key, p in forecasts.items():
        values = p.copy()
        if direction == 'promote':
            values[step > 0] = -np.inf
        elif direction == 'demote':
            values[step < 0] = -np.inf
        elif direction == 'agreement':
            values[agreement < 2] = -np.inf
        out[key] = values
    return out


def run_species(train, test, frame, features, species, output):
    dev = SPLITS[species]
    evaluate = (*dev, TEST_LIKE_SEED) + ((SECONDARY[species],) if species == 'leopard' else ())
    domain = domain_columns(read(RETRIEVAL / f'{species}_test.npz'))
    selection = {}

    def make_case(seed, pack, before, probs):
        data = read(RETRIEVAL / f'{species}_{seed}.npz')
        evidence = read_evidence(CACHE / f'{species}_{seed}.npz')
        weights = sample_importance(domain_columns(data), domain)
        assert np.array_equal(evidence['query'], pack[1]['query'])
        return actions(train, frame, species, seed, pack, before, evidence, data, probs, weights)

    for seed in evaluate:
        reference = read(CACHE / f'{species}_{seed}_anchor.npz')
        forecast = read(CACHE / f'{species}_{seed}_novelty_predictions.npz')
        assert np.array_equal(forecast['query'], reference['query'])
        pack = old_pack(reference)
        # Matched folds need a row-aligned array to determine identity groups.
        pack[0]['X'] = pack[0]['query'][:, None]
        selection[seed] = make_case(seed, pack, reference['before'], forecast)
    predicted = {s: make_predictions([selection[j] for j in dev if j != s], target, s, species)
                 for s, target in selection.items()}
    modes = ('both', 'demote', 'promote', 'agreement')
    configs = [(model, cutoff) for model in ('ridge', 'trees', 'ensemble') for cutoff in (.008, .022, .045, .075)]

    def inspect(seed, option, direction):
        case = selection[seed]
        return metrics(case, revise(case, restrict(case, predicted[seed], direction), option, 'joint'))

    def merit(option, mode):
        result = [inspect(seed, option, mode) for seed in dev]
        change = [v['candidate']['all'] - v['baseline']['all'] for v in result]
        return .6 * np.mean([v['test_like_gain'] for v in result]) + .4 * np.mean(change) + .85 * min(change)

    choices = {mode: max(configs, key=lambda config: merit(config, mode)) for mode in modes}
    audits = {mode: {s: inspect(s, choices[mode], mode) for s in evaluate} for mode in modes}
    eligible = [mode for mode in modes if all(
        v['candidate']['all'] >= v['baseline']['all'] - .5 / v['baseline']['queries'] for v in audits[mode].values())
        and audits[mode][TEST_LIKE_SEED]['candidate']['all'] > audits[mode][TEST_LIKE_SEED]['baseline']['all']
        and audits[mode][TEST_LIKE_SEED]['test_like_gain'] > 0.]
    selected = max(eligible, key=lambda mode: merit(choices[mode], mode)) if eligible else None
    result = {'validation': audits, 'settings': choices, 'selected': selected}
    if selected is None:
        return result
    target = selection[TEST_LIKE_SEED]
    checked = revise(target, restrict(target, predicted[TEST_LIKE_SEED], selected), choices[selected], 'joint')
    result['holdout_95_percent_interval'] = paired_interval(target, checked)
    legacy = json.loads((ROOT / 'hard_examples_results.json').read_text())['species'][species]
    settings = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species'][species]['setting']
    unknown = novelty_fitting(train, frame, features) if species == 'hyena' else None
    pack = prepare(train, frame, features, species, 'test', legacy, settings, unknown)
    table = read_evidence(CACHE / f'{species}_test.npz')
    ids = frame.iloc[table['query']].id
    before = np.asarray(output.set_index('id').loc[ids, 'predictions'].str.split().tolist())
    raw = predict(fit_models(*training(species), None), table['X'])
    case = make_case('test', pack, before, raw)
    gain = make_predictions([selection[i] for i in dev], case, 'test', species)
    replacement = revise(case, restrict(case, gain, selected), choices[selected], 'joint')
    take = test.species == species
    output.loc[take, 'predictions'] = output.loc[take, 'id'].map(pd.Series([' '.join(row) for row in replacement], index=ids))
    result['test_first_changes'] = int((before[:, 0] != replacement[:, 0]).sum())
    return result


def main():
    np.random.seed(25716)
    train, test, frame, features = load()
    baseline = pd.read_csv(ROOT / SOURCE)
    output = baseline.copy()
    report = {}
    for species in SPLITS:
        report[species] = run_species(train, test, frame, features, species, output)
        print(species, report[species]['selected'], json.dumps(report[species]['settings']), flush=True)
    verify_submission(output, test, train)
    assert set(output.id).isdisjoint(train.id)
    result = {'reference': SOURCE, 'species': report}
    if not output.equals(baseline):
        result['candidate'] = 'submission_catalog_novelty_actions.csv'
        output.to_csv(ROOT / result['candidate'], index=False)
    (ROOT / 'catalog_novelty_actions_results.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
