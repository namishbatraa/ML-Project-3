"""Compare the two leading labels using independent support from related sightings."""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from anchor_portfolio_forecasts import CACHE, REFERENCE, prepare
from catalog_counterfactual import SECONDARY
from collaborative_ranker import evidence
from episodic_ranker import anchor_novelty, placement
from gallery_adaptation import domain_columns
from gallery_match_probability import CACHE as PHOTO
from gallery_metric_modes import TEST_LIKE_SEED
from identity_likelihood import viewpoint_groups
from known_identity_head import UNKNOWN
from listwise_mlp import FeatureScale
from multi_retrieval import CACHE as RETRIEVAL
from portfolio_ranker import evaluate, paired_interval
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import SPLITS
from verify_query_rank import blocks
from wildlife import ROOT, load


def link_statistics(known, novel, neighbor, link, rival, heading, viewpoints, query):
    sim = np.array(link, dtype=np.float32, copy=True)
    src = np.broadcast_to(np.arange(len(neighbor))[:, None], neighbor.shape)
    sim[src == neighbor] = 0.
    neighbor_known = known[neighbor, rival[:, None]]
    neighbor_novel = novel[neighbor]
    carries = neighbor_known - neighbor_novel
    odds = np.log(np.maximum(neighbor_known, .002)) - np.log(np.maximum(neighbor_novel, .002))
    same = heading[neighbor] == rival[:, None]
    angle = viewpoints[query][neighbor] != viewpoints[query][:, None]
    features = []
    for cutoff in (.88, .94, .977):
        weight = np.maximum(sim - cutoff, 0.) / (1. - cutoff)
        total = weight.sum(axis=1)
        norm = np.maximum(total, 1e-6)
        best = (weight * neighbor_known).max(axis=1)
        opened = (weight * neighbor_novel).max(axis=1)
        features += [
            total, (weight > 0).sum(axis=1), best, opened, best - opened, (weight * odds).sum(axis=1) / norm,
            (weight * carries).sum(axis=1) / norm, (weight * same).sum(axis=1), (weight * same * angle).sum(axis=1),
            (weight * (~same) * (1. - neighbor_novel)).sum(axis=1), (weight * same * neighbor_known).max(axis=1),
        ]
    return np.column_stack(features), sim.max(axis=1)


def table(train, frame, x, species, seed):
    del train, x
    photo = read(PHOTO / f'{species}_{seed}.npz')
    before, conditional, novel, _, _, names = evidence(species, seed, {
        **photo, 'observed': np.zeros(photo['X'].shape[:2], dtype=bool)}, CACHE)
    query = photo['query']
    source = read(RETRIEVAL / f'{species}_{seed}.npz')
    assert np.array_equal(query, source['query'][blocks(source)[:-1]])
    pos = placement(before.before)
    r = np.arange(len(query))
    match = before.before[r, np.where(pos == 0, 1, 0)]
    rival = np.searchsorted(names, match)
    assert np.array_equal(names[rival], match)
    mass = anchor_novelty(conditional, novel, pos)
    known = conditional * (1. - mass[:, None])
    qview = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    peers, strength = link_statistics(known, mass, source['neighbors'], source['links'], rival,
                                      known.argmax(axis=1), qview, query)
    winner = known[r, rival]
    p = winner / np.maximum(winner + mass, 1e-7)
    context = domain_columns(source)[:, [0, 1, 3, 4, 18, 22, 23, -3, -2, -1]]
    x_ = np.column_stack([peers, strength, p, mass, novel, winner, pos, context, photo['X'][r, rival]])
    relevant = (pos < 2) & (strength >= .88)
    y = before.target == match
    labeled = relevant & (y | (before.target == UNKNOWN))
    return SimpleNamespace(case=before, prior=p, pos=pos, strength=strength, relevant=relevant, labeled=labeled,
                           target=y, X=x_.astype(np.float32), query=query)


def fit(source, excluded):
    selected = [c.labeled if excluded is None else c.labeled & ~np.isin(c.case.groups, excluded) for c in source]
    x = np.concatenate([c.X[t] for c, t in zip(source, selected)])
    y = np.concatenate([c.target[t] for c, t in zip(source, selected)])
    weights = np.concatenate([c.case.weights[t] for c, t in zip(source, selected)])
    old = np.concatenate([c.prior[t] for c, t in zip(source, selected)])
    scale = FeatureScale().fit(x)
    features = scale.transform(x)
    p = logit(old.clip(.004, .996))

    def objective(beta):
        logits = p + features @ beta
        cost = weights @ (np.logaddexp(0., logits) - y * logits) + 76. * (beta @ beta)
        gradient = features.T @ (weights * (expit(logits) - y)) + 152. * beta
        return cost, gradient

    linear = minimize(objective, np.zeros(features.shape[1]), jac=True, method='L-BFGS-B',
                      options={'maxiter': 90, 'ftol': 1e-8})
    tree = HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=7, min_samples_leaf=26,
                                         l2_regularization=21., learning_rate=.052, random_state=5109)
    tree.fit(x, y, sample_weight=weights)
    return scale, linear.x, tree


def predict(model, case, use):
    scale, linear, tree = model
    a = expit(logit(case.prior[use].clip(.004, .996)) + scale.transform(case.X[use]) @ linear)
    b = tree.predict_proba(case.X[use])[:, 1]
    return {'linear': a, 'trees': b, 'ensemble': .62 * a + .38 * b}


def revise(case, model, setting):
    key, blend, floor, link, mode = setting
    p = (1. - blend) * case.prior + blend * model[key]
    known = (case.pos == 0) & (p > floor)
    unseen = (case.pos == 1) & (p < 1. - floor)
    eligible = (known if mode == 'known' else unseen if mode == 'novel' else (known | unseen))
    eligible &= case.relevant & (case.strength >= link)
    result = case.case.before.copy()
    result[eligible, :2] = result[eligible, :2][:, ::-1]
    return result


def run(train, test, frame, x, species, output):
    dev = SPLITS[species]
    held = (TEST_LIKE_SEED, SECONDARY[species])
    used = (*dev, *held)
    cases = {s: table(train, frame, x, species, s) for s in used}
    group = train.loc[train.species == species, 'identity'].to_numpy()
    scored = {s: {k: np.full(len(c.query), np.nan) for k in ('linear', 'trees', 'ensemble')}
              for s, c in cases.items()}
    for _, fold in GroupKFold(4).split(group, groups=group):
        excluded = np.unique(group[fold])
        model = fit([cases[s] for s in dev], excluded)
        for s, c in cases.items():
            test_ = np.isin(c.case.groups, excluded)
            if test_.any():
                for key, outcome in predict(model, c, test_).items():
                    scored[s][key][test_] = outcome
    assert all(np.isfinite(value).all() for fit_ in scored.values() for value in fit_.values())
    options = [(head, blend, floor, link, mode) for head in ('linear', 'trees', 'ensemble')
               for blend in (.35, .62, .90) for floor in (.54, .62, .73)
               for link in (.90, .95, .977) for mode in ('known', 'novel', 'both')]

    def trial(s, opt):
        return evaluate(cases[s].case, revise(cases[s], scored[s], opt))

    def merit(opt):
        values = [trial(s, opt) for s in dev]
        delta = [m['candidate'] - m['baseline'] for m in values]
        return .55 * np.mean([m['weighted_gain'] for m in values]) + .45 * np.mean(delta) + .65 * min(delta)

    settings = {m: max([opt for opt in options if opt[-1] == m], key=merit) for m in ('known', 'novel', 'both')}
    measured = {m: {s: trial(s, opt) for s in used} for m, opt in settings.items()}
    accepted = [m for m, rows in measured.items() if all(
        v['candidate'] >= v['baseline'] - .5 / v['queries'] for v in rows.values()) and all(
        rows[s]['candidate'] > rows[s]['baseline'] and rows[s]['weighted_gain'] > 0. for s in held)]
    selected = max(accepted, key=lambda m: merit(settings[m])) if accepted else None
    report = {'selected': selected, 'settings': settings, 'validation': measured}
    if selected:
        official = table(train, frame, x, species, 'test')
        forecasts = predict(fit([cases[s] for s in dev], None), official, np.arange(len(official.query)))
        result = revise(official, forecasts, settings[selected])
        ids = frame.iloc[official.query].id
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(row) for row in official.case.before])
        mask = test.species.eq(species)
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(pd.Series([' '.join(row) for row in result], index=ids))
        report['first_changes'] = int((result[:, 0] != official.case.before[:, 0]).sum())
        report['paired_95_percent_intervals'] = {
            s: paired_interval(cases[s].case, revise(cases[s], scored[s], settings[selected])) for s in held}
    print(species, selected, settings, flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPLITS)
    args = parser.parse_args()
    train, test, frame, x = load()
    prepare(train, frame, x)
    original = pd.read_csv(ROOT / REFERENCE)
    revised = original.copy()
    report = {'reference': REFERENCE, 'test_rows': len(test), 'species': {}}
    for s in ([args.species] if args.species else SPLITS):
        report['species'][s] = run(train, test, frame, x, s, revised)
    verify_submission(revised, test, train)
    assert set(revised.id).isdisjoint(train.id)
    suffix = f'_{args.species}' if args.species else ''
    if not revised.equals(original):
        report['candidate'] = f'submission_neighbor_novelty_duel{suffix}.csv'
        revised.to_csv(ROOT / report['candidate'], index=False)
    (ROOT / f'neighbor_novelty_duel_results{suffix}.json').write_text(json.dumps(report, indent=2) + '\n')
