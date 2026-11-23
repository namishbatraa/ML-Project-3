"""Calibrate matches against each identity's gallery impostors."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from corroborated_ensemble import fused, neighborhood, pack_cases, novelty_position
from descriptor_search import index_data
from gallery_adaptation import domain_columns, sample_importance
from gallery_metric_modes import split_for
from hard_example_training import hard_split
from identity_likelihood import viewpoint_groups
from improve_v3 import SEEDS
from known_identity_head import UNKNOWN, novelty_fitting, score
from listwise_mlp import FeatureScale
from multi_retrieval import CACHE, HARD_SEEDS, HYENA_EXTRA
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import SPECIES, SPLITS, insert_novel, novelty_features, prepare
from run_listwise import CALIBRATION, CONFIRMATION, matched_folds
from verify_query_rank import PairEvidence
from wildlife import ROOT, load


FOLDER = ROOT / 'impostor_calibration_cache'
PUBLISHED = 'submission_corroborated_ensemble.csv'


def split(train, frame, species, seed):
    scenario = 'view' if seed == HYENA_EXTRA else HARD_SEEDS.get(seed)
    if scenario is not None:
        return hard_split(train, frame, species, seed, scenario)
    return split_for(train, frame, species, seed)


def estimate_similarity(same, target, labeled, class_size, gallery_views, query_views):
    count = len(class_size)
    boundaries = np.r_[0, class_size.cumsum()[:-1]]
    leave_one_out = same.copy()
    np.fill_diagonal(leave_one_out, -2.)
    known = np.maximum.reduceat(leave_one_out, boundaries, axis=1)
    peers = known[np.arange(len(known)), labeled]
    peak = np.maximum.reduceat(target, boundaries, axis=1)
    tail = np.zeros_like(peak)
    excess = np.zeros_like(peak)
    typical = np.zeros_like(peak)
    related = np.where(class_size[labeled] > 1, peers, np.nan)
    population = np.nanmedian(related)
    for c in range(count):
        choose = labeled != c
        background = np.sort(known[choose, c])
        source = peak[:, c]
        quantile = np.quantile(background, [.94, .99])
        p = (len(background) - np.searchsorted(background, source, side='left') + .75) / (len(background) + 1.5)
        tail[:, c] = -np.log(p)
        excess[:, c] = (source - quantile[1]) / max(float(quantile[1] - quantile[0]), .035)
        history = peers[~choose & np.isfinite(related)]
        positive_center = np.median(history) if len(history) else population
        shrunk = (len(history) * positive_center + 9. * population) / (len(history) + 9.)
        typical[:, c] = source - shrunk
        for pose in np.unique(query_views):
            selected = query_views == pose
            comparison = choose & (gallery_views == pose)
            if comparison.sum() < 80 or pose == 'missing':
                continue
            regional = np.sort(known[comparison, c])
            own_scores = source[selected]
            chance = (len(regional) - np.searchsorted(regional, own_scores, side='left') + .75) / (len(regional) + 1.5)
            # Shrink the smaller view-specific null to the full gallery null.
            strength = .55 * len(regional) / (len(regional) + 100.)
            tail[selected, c] = -np.log((1. - strength) * p[selected] + strength * chance)
    return peak, tail, excess.clip(-9., 9.), typical


def tables(train, frame, species, seed, extractor):
    path = FOLDER / f'{species}_{seed}_tables.npz'
    gallery, query = split(train, frame, species, seed)
    if path.exists():
        saved = read(path)
        assert np.array_equal(saved['query'], query) and np.array_equal(saved['gallery'], gallery)
        return saved
    names, classes, count = np.unique(extractor.labels[gallery], return_inverse=True, return_counts=True)
    order = np.argsort(classes, kind='stable')
    g = gallery[order]
    views = viewpoint_groups(extractor.views)
    known, qv = views[g], views[query]
    a, b = extractor.local[g], extractor.local[query]
    channels = []
    for matrix, gg, qq in ((extractor.raw, g, query), (extractor.white, a, b)):
        result = estimate_similarity(matrix[np.ix_(gg, gg)], matrix[np.ix_(qq, gg)], classes[order],
                                     count, known, qv)
        channels.extend(result)
    same_view = np.stack([(qv[:, None] == known[classes[order] == c]).sum(axis=1)
                          for c in range(len(names))], axis=1)
    result = {'query': query, 'gallery': gallery, 'names': names.astype(str),
              'X': np.stack([*channels, np.log1p(same_view)], axis=2).astype(np.float32)}
    np.savez_compressed(path, **result)
    print(species, seed, len(query), len(names), 'gallery impostor distributions', flush=True)
    return result


def query_data(features, old):
    a = features['X']
    indicators = [0, 1, 2, 4, 5, 6, 3, 7]
    display = a[:, :, indicators]
    top = np.argsort(-display, axis=1, kind='stable')[:, :2]
    values = np.take_along_axis(display, top, axis=1)
    best, second = values[:, 0], values[:, 1]
    group = top[:, 0]
    pairs = (group[:, :, None] == group[:, None, :]).sum(axis=1)
    selector = np.arange(len(a))
    head = a[selector, group[:, 4]]
    peak = a[selector, group[:, 3]]
    score = np.column_stack([best, second, best - second, pairs, head, peak, old['X']])
    assert np.array_equal(features['query'], old['query'])
    return {'X': score.astype(np.float32), 'y': old['novel'], 'groups': old['groups']}


def training_cases(train, frame, species, extractor):
    seeds = [seed for seed, _ in SEEDS] + list(HARD_SEEDS)
    if species == 'leopard':
        seeds.extend((7811, 7192))
    data = [query_data(tables(train, frame, species, seed, extractor),
                       novelty_features(read(CACHE / f'{species}_{seed}.npz'))) for seed in seeds]
    return {key: np.concatenate([case[key] for case in data]) for key in data[0]}


def forecasts(training, case, original, species, seed):
    y = training['y']
    result = {method: np.full(len(case['y']), np.nan) for method in ('linear', 'trees')}
    folds = (None,) if seed == 'test' else tuple(matched_folds(species, seed, original))
    for banned in folds:
        learn = np.ones(len(y), bool) if banned is None else ~np.isin(training['groups'], banned)
        predict = np.ones(len(case['y']), bool) if banned is None else np.isin(case['groups'], banned)
        x, target = training['X'][learn], case['X'][predict]
        transformer = FeatureScale().fit(x)
        linear = LogisticRegression(C=.026, max_iter=250).fit(transformer.transform(x), y[learn])
        result['linear'][predict] = linear.predict_proba(transformer.transform(target))[:, 1]
        tree = HistGradientBoostingClassifier(max_iter=145, max_leaf_nodes=13, min_samples_leaf=90,
                                              l2_regularization=30., learning_rate=.059, random_state=468)
        tree.fit(x, y[learn])
        result['trees'][predict] = tree.predict_proba(target)[:, 1]
    assert all(np.isfinite(v).all() for v in result.values())
    result['mixed'] = .42 * result['linear'] + .58 * result['trees']
    return result


def ranking(pack, old, data, forecast, params):
    family, name, amount, gated = params
    if amount == 0:
        return old
    current, known_names = pack[6:8]
    a = data['X']
    position = novelty_position(old)
    if family == 'known':
        if name == 'conservative':
            quality = 13. * (.4 * a[:, :, 0] + .6 * a[:, :, 4]) + .32 * (a[:, :, 1] + a[:, :, 5])
        else:
            quality = 8. * (.3 * a[:, :, 0] + .7 * a[:, :, 4]) + .68 * (a[:, :, 1] + a[:, :, 5])
        names = np.union1d(known_names, data['names'])
        combined = np.zeros((len(old), len(names)), dtype=np.float32)
        combined[:, np.searchsorted(names, known_names)] = (1. - amount) * current
        combined[:, np.searchsorted(names, data['names'])] += amount * softmax(quality, axis=1)
        active = (current.max(axis=1) < .83) if gated else np.ones(len(old), bool)
        output = old.copy()
        order = names[np.argsort(-combined[active], axis=1, kind='stable')[:, :5]].astype(old.dtype)
        output[active] = insert_novel(order, position[active])
        return output
    prior = pack[5]
    raw = pack[4]
    p = (1. - amount) * prior + amount * forecast[name]
    conditional = raw / np.maximum(1. - prior[:, None], 1e-8)
    desired = ((1. - p[:, None]) * conditional > p[:, None]).sum(axis=1)
    active = (desired != position)
    if gated:
        active &= (raw[:, 0] < .88) & (prior < .91)
    # Recover the current known ranking including any already verified SIFT
    # corrections. Fall back to the underlying model outside the top five.
    ranks = old.copy()
    for i in np.flatnonzero(active):
        preserved = old[i, old[i] != UNKNOWN]
        extras = pack[3][i, ~np.isin(pack[3][i], preserved)]
        full = np.r_[preserved, extras][:5].astype(old.dtype)
        ranks[i] = insert_novel(full[None, :], desired[i:i+1])[0]
    return ranks


def run_species(train, test, frame, x, species, prior, current, output):
    extractor = PairEvidence(frame, species)
    training = training_cases(train, frame, species, extractor)
    novelty = novelty_fitting(train, frame, x) if species == 'hyena' else None
    test_domain = domain_columns(read(CACHE / f'{species}_test.npz'))
    if species == 'leopard':
        fusion = json.loads((ROOT / 'corroborated_ensemble_results.json').read_text())
        recipe = fusion['settings'][fusion['selected']]
        standard = index_data(train, frame, species)

    def baseline(seed):
        if species == 'leopard':
            case = pack_cases(train, frame, x, prior, current, seed, standard, test_domain)
            return case[0], fused(case, neighborhood(case, .92, .32), recipe)
        pack = prepare(train, frame, x, species, seed, prior, current, novelty)
        return pack, pack[2]

    families = {'known': [('known', head, w, hint) for head in ('conservative', 'significant')
                          for w in (.12, .25, .40) for hint in (False, True)],
                'novelty': [('novelty', head, w, hint) for head in ('linear', 'trees', 'mixed')
                            for w in (.16, .32, .55) for hint in (False, True)]}
    selected = {}
    reports = {k: {} for k in families}
    for seed in SPLITS[species]:
        pack, before = baseline(seed)
        data = tables(train, frame, species, seed, extractor)
        case = query_data(data, pack[1])
        prediction = forecasts(training, case, pack[0], species, seed)
        roc = {name: float(roc_auc_score(case['y'], p)) for name, p in {'baseline': pack[5], **prediction}.items()}
        test_weights = sample_importance(domain_columns(read(CACHE / f'{species}_{seed}.npz')), test_domain)
        truth = np.where(case['y'], UNKNOWN, case['groups'])
        def weighted(ap):
            value = ((ap == truth[:, None]) / np.arange(1, 6)).sum(axis=1)
            return float(np.average(value, weights=test_weights))
        for family, configs in families.items():
            if seed == CALIBRATION:
                selected[family] = max(configs, key=lambda option: score(
                    pack[0], ranking(pack, before, data, prediction, option))['all'])
            cfg = selected[family]
            after = ranking(pack, before, data, prediction, cfg)
            result = {'baseline': score(pack[0], before), 'candidate': score(pack[0], after),
                      'auc': roc, 'test_like_baseline': weighted(before), 'test_like_candidate': weighted(after),
                      'first_changes': int((before[:, 0] != after[:, 0]).sum())}
            reports[family][str(seed)] = result
            print(species, seed, family, cfg, result, flush=True)
    good = [family for family, values in reports.items() if all(
        v['candidate']['all'] > v['baseline']['all'] + 1e-10 and
        v['test_like_candidate'] >= v['test_like_baseline'] for v in values.values())]
    chosen = max(good, key=lambda family: reports[family][str(CONFIRMATION)]['candidate']['all']) if good else None
    summary = {'settings': selected, 'selected': chosen, 'validation': reports}
    if chosen is not None:
        pack, before = baseline('test')
        data = tables(train, frame, species, 'test', extractor)
        case = query_data(data, pack[1])
        prediction = forecasts(training, case, pack[0], species, 'test')
        after = ranking(pack, before, data, prediction, selected[chosen])
        ids = frame.iloc[data['query']].id
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(row) for row in before])
        mask = test.species == species
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(
            pd.Series([' '.join(row) for row in after], index=ids))
        summary['test_first_changes'] = int((before[:, 0] != after[:, 0]).sum())
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPECIES)
    args = parser.parse_args()
    FOLDER.mkdir(exist_ok=True)
    train, test, frame, features = load()
    baseline = pd.read_csv(ROOT / PUBLISHED)
    output = baseline.copy()
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species']
    result = {sp: run_species(train, test, frame, features, sp, prior[sp], current[sp]['setting'], output)
              for sp in ((args.species,) if args.species else SPECIES)}
    verify_submission(output, test, train)
    assert set(train.id).isdisjoint(output.id)
    suffix = '' if args.species is None else f'_{args.species}'
    filename = PUBLISHED if output.equals(baseline) else f'submission_impostor_calibration{suffix}.csv'
    if filename != PUBLISHED:
        output.to_csv(ROOT / filename, index=False)
    (ROOT / f'impostor_calibration_results{suffix}.json').write_text(json.dumps(
        {'recommendation': filename, 'species': result, 'rows': len(output)}, indent=2) + '\n')
    print(filename, len(output), 'verified test IDs', flush=True)


if __name__ == '__main__':
    main()
