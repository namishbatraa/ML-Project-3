"""Learn open-set odds from full-catalog counterfactuals and natural episodes."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from background_sift_ranker import SOURCE as PATCH_BASE, execute as background_baseline
from catalog_counterfactual import CACHE, SECONDARY, read_evidence
from episodic_gallery import EPISODES
from episodic_ranker import anchor, anchor_novelty, placement, validate
from gallery_adaptation import domain_columns, sample_importance
from gallery_metric_modes import TEST_LIKE_SEED
from known_identity_head import UNKNOWN, novelty_fitting
from listwise_mlp import FeatureScale
from multi_retrieval import CACHE as RETRIEVAL
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import SPLITS, insert_novel, prepare
from wildlife import ROOT, load


SOURCE = 'submission_background_sift.csv'


def model_features(x):
    # The matched absence operation removes one identity by construction.
    # Catalog size is therefore omitted from both the fit and prediction.
    return np.concatenate([x[:, :-8], x[:, -7:]], axis=1)


def training(species):
    pairs = read(CACHE / f'{species}_training.npz')
    episodes = [read_evidence(CACHE / f'{species}_{seed}.npz') for seed in EPISODES]
    ordinary = {key: np.concatenate([ep[key] for ep in episodes]) for key in ('X', 'novel', 'groups')}
    return pairs, ordinary


def fit_models(synthetic, natural, excluded):
    retain = np.ones(len(synthetic['X']), bool) if excluded is None else ~np.isin(synthetic['groups'], excluded)
    labeled = np.ones(len(natural['X']), bool) if excluded is None else ~np.isin(natural['groups'], excluded)
    present = model_features(synthetic['X'][retain])
    missing = model_features(synthetic['removed'][retain])
    natural_x, natural_y = model_features(natural['X'][labeled]), natural['novel'][labeled]
    real = np.concatenate([natural_x, present, missing])
    y = np.r_[natural_y, np.zeros(len(present), bool), np.ones(len(missing), bool)]
    weights = np.r_[np.full(len(natural_x), .82), np.full(len(present), .66), np.full(len(missing), .32)]
    scale = FeatureScale().fit(real)
    values = scale.transform(real)
    diff = scale.transform(missing) - scale.transform(present)
    combined = np.concatenate([values, diff, -diff])
    intercept = np.r_[np.ones(len(real)), np.zeros(len(diff) * 2)]
    targets = np.r_[y, np.ones(len(diff), bool), np.zeros(len(diff), bool)]
    w = np.r_[weights, np.full(len(diff) * 2, .33)]
    regression = LogisticRegression(C=.072, fit_intercept=False, max_iter=240)
    regression.fit(np.column_stack([combined, intercept]), targets, sample_weight=w)
    trees = HistGradientBoostingClassifier(max_iter=137, max_leaf_nodes=13, min_samples_leaf=45,
                                            l2_regularization=24., learning_rate=.057, random_state=4093)
    trees.fit(real, y, sample_weight=weights)
    return scale, regression, trees


def predict(fits, x):
    scale, regression, trees = fits
    x = model_features(x)
    base = regression.predict_proba(np.column_stack([scale.transform(x), np.ones(len(x))]))[:, 1]
    boost = trees.predict_proba(x)[:, 1]
    blended = expit(.52 * logit(np.clip(base, .001, .999)) + .48 * logit(np.clip(boost, .001, .999)))
    return {'logistic': base, 'boosted': boost, 'stack': blended}


def old_pack(cached):
    ordinary = {key: cached[name] for key, name in (('query', 'row_query'), ('names', 'row_label'),
                                                    ('groups', 'row_groups'), ('y', 'row_y'))}
    info = {key: cached[key] for key in ('query', 'groups', 'novel')}
    return (ordinary, info, None, None, None, cached['p_open'], cached['p_known'], cached['names'])


def write_reference(train, test, frame, features, species, initial):
    orders = {}
    output = initial.copy()
    background_baseline(train, test, frame, features, species, output, validation_orders=orders)
    current = pd.read_csv(ROOT / SOURCE)
    use = test.species == species
    assert np.array_equal(output.loc[use, 'predictions'], current.loc[use, 'predictions'])
    for seed, (pack, before) in orders.items():
        ordinary, case = pack[:2]
        np.savez_compressed(CACHE / f'{species}_{seed}_anchor.npz',
                            before=before, row_query=ordinary['query'], row_label=ordinary['names'],
                            row_groups=ordinary['groups'], row_y=ordinary['y'], p_open=pack[5],
                            p_known=pack[6], names=pack[7], query=case['query'],
                            groups=case['groups'], novel=case['novel'])


def fill_tail(before, pack, original):
    width = before.shape[1]
    columns = np.argsort(-original, axis=1, kind='stable')[:, :width + 1]
    top = pack[7][columns]
    result = np.empty_like(before)
    for i, row in enumerate(before):
        intact = row[row != UNKNOWN]
        if len(intact) < width:
            proposal = top[i, ~np.isin(top[i], intact)][0]
            intact = np.append(intact, proposal)
        result[i] = intact
    return result


def prepare_novelty(pack, before, posterior):
    known = anchor(pack, before)
    place = placement(before)
    base = anchor_novelty(known, pack[5], place)
    scores = np.sort(known, axis=1)[:, -5:][:, ::-1]
    odds = logit(np.clip(base, .002, .998))
    replicated = fill_tail(before, pack, known)
    forecast = {}
    for model, values in posterior.items():
        linear = logit(np.clip(values, .002, .998))
        intercept = brentq(lambda move: expit(linear + move).mean() - np.clip(base.mean(), .015, .85), -20., 20.)
        forecast[model] = {'natural': linear, 'anchored': linear + intercept}
    return (place, scores, odds, replicated, forecast, base)


def move_novelty(before, bundle, setting):
    model, mode, weight, limit, trade = setting
    current, scores, prior, identities, predictions, base = bundle
    state = expit((1 - weight) * prior + weight * predictions[model][mode])
    position = ((1. - state[:, None]) * scores > state[:, None]).sum(axis=1)
    position = np.clip(position, np.maximum(0, current - limit), np.minimum(5, current + limit))
    certain = (base > .955) | ((1. - base) * scores[:, 0] > .955)
    if trade == 'promote':
        position = np.minimum(position, current)
    elif trade == 'demote':
        position = np.maximum(position, current)
    result = before.copy()
    changed = (position != current) & ~certain
    result[changed] = insert_novel(identities[changed], position[changed])
    return result


def run_species(train, test, frame, features, species, output):
    pairs, natural = training(species)
    dev = SPLITS[species]
    use = (*dev, TEST_LIKE_SEED) + ((SECONDARY[species],) if species == 'leopard' else ())
    versions = {s: read_evidence(CACHE / f'{species}_{s}.npz') for s in use}
    forecasts = {s: {key: np.full(len(data['query']), np.nan) for key in ('logistic', 'boosted', 'stack')}
                 for s, data in versions.items()}
    groups = train.loc[train.species == species, 'identity'].to_numpy()
    for _, test_rows in GroupKFold(4).split(groups, groups=groups):
        excluded = np.unique(groups[test_rows])
        model = fit_models(pairs, natural, excluded)
        for seed, target in versions.items():
            cover = np.isin(target['groups'], excluded)
            if cover.any():
                outputs = predict(model, target['X'][cover])
                for key, value in outputs.items():
                    forecasts[seed][key][cover] = value
    domain = domain_columns(read(RETRIEVAL / f'{species}_test.npz'))
    forecast = {}
    for seed, data in versions.items():
        saved = read(CACHE / f'{species}_{seed}_anchor.npz')
        pack = old_pack(saved)
        assert np.array_equal(pack[1]['query'], data['query']) and np.array_equal(pack[1]['novel'], data['novel'])
        assert all(np.isfinite(value).all() for value in forecasts[seed].values())
        np.savez_compressed(CACHE / f'{species}_{seed}_novelty_predictions.npz', query=data['query'], **forecasts[seed])
        weight = sample_importance(domain_columns(read(RETRIEVAL / f'{species}_{seed}.npz')), domain)
        bundle = prepare_novelty(pack, saved['before'], forecasts[seed])
        forecast[seed] = (pack, saved['before'], bundle, weight)

    def measured(seed, setting):
        pack, previous, bundle, weight = forecast[seed]
        return validate(pack, previous, move_novelty(previous, bundle, setting), weight)

    modes = ('both', 'promote', 'demote')
    choices = [(m, alignment, w, step, f) for m in ('logistic', 'boosted', 'stack')
               for alignment in ('natural', 'anchored') for w in (.28, .52, .74) for step in (1, 3) for f in modes]

    def merit(config):
        data = [measured(s, config) for s in dev]
        deltas = [item['candidate']['all'] - item['baseline']['all'] for item in data]
        return .60 * np.mean([item['weighted_gain'] for item in data]) + .40 * np.mean(deltas) + .65 * min(deltas)

    selection = {mode: max((item for item in choices if item[-1] == mode), key=merit) for mode in modes}
    audits = {name: {s: measured(s, config) for s in use} for name, config in selection.items()}
    eligible = [name for name, scores in audits.items() if all(
        result['candidate']['all'] >= result['baseline']['all'] - .5 / result['baseline']['queries']
        for result in scores.values()) and scores[TEST_LIKE_SEED]['weighted_gain'] > 0
        and scores[TEST_LIKE_SEED]['candidate']['all'] > scores[TEST_LIKE_SEED]['baseline']['all']]
    selected = max(eligible, key=lambda m: merit(selection[m])) if eligible else None
    auc = {str(s): {key: float(roc_auc_score(versions[s]['novel'], value))
                    for key, value in {'previous': forecast[s][0][5], **forecasts[s]}.items()} for s in use}
    report = {'selected': selected, 'settings': selection, 'validation': audits, 'auc': auc,
              'paired_sightings': len(pairs['X']), 'natural_sightings': len(natural['X'])}
    if selected is None:
        return report
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species'][species]
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species'][species]['setting']
    novelty = novelty_fitting(train, frame, features) if species == 'hyena' else None
    pack = prepare(train, frame, features, species, 'test', prior, current, novelty)
    target = read_evidence(CACHE / f'{species}_test.npz')
    assert np.array_equal(pack[1]['query'], target['query'])
    ids = frame.iloc[target['query']].id
    before = np.asarray(output.set_index('id').loc[ids, 'predictions'].str.split().tolist())
    fit = predict(fit_models(pairs, natural, None), target['X'])
    revised = move_novelty(before, prepare_novelty(pack, before, fit), selection[selected])
    mask = test.species == species
    output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(pd.Series([' '.join(r) for r in revised], index=ids))
    report['test_first_changes'] = int((before[:, 0] != revised[:, 0]).sum())
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    np.random.seed(35159)
    train, test, frame, features = load()
    if args.freeze:
        start = pd.read_csv(ROOT / PATCH_BASE)
        for species in SPLITS:
            write_reference(train, test, frame, features, species, start)
            print(species, 'background-aware baseline reproduced', flush=True)
        return
    baseline = pd.read_csv(ROOT / SOURCE)
    output = baseline.copy()
    report = {}
    for species in SPLITS:
        report[species] = run_species(train, test, frame, features, species, output)
        print(species, report[species]['selected'], json.dumps(report[species]['settings']), flush=True)
    verify_submission(output, test, train)
    assert set(output.id).isdisjoint(train.id)
    results = {'reference': SOURCE, 'species': report}
    if not output.equals(baseline):
        results['candidate'] = 'submission_catalog_novelty.csv'
        output.to_csv(ROOT / results['candidate'], index=False)
    (ROOT / 'catalog_novelty_results.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
