"""Estimate test-batch novelty prevalence from gallery evidence by species."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from catalog_counterfactual import SECONDARY
from collaborative_ranker import evidence
from descriptor_reliability import retrieve
from episodic_ranker import anchor_novelty, placement
from gallery_metric_modes import TEST_LIKE_SEED
from known_identity_head import UNKNOWN
from latest_portfolio_forecasts import CACHE, REFERENCE, prepare
from novelty_support import revise
from portfolio_ranker import evaluate
from pose_rank_pipeline import verify_submission
from retrieval_refinement import SPLITS
from wildlife import ROOT, load


def extract(train, frame, x, species, seed):
    gallery = retrieve(train, frame, x, species, seed)
    case, known, prior, scaled, observed, names = evidence(species, seed, gallery, CACHE)
    pos = placement(case.before)
    row = np.arange(len(pos))
    rival = np.searchsorted(names, case.before[row, (pos == 0).astype(int)])
    viewed = observed[row, rival]
    anchored = anchor_novelty(known, prior, pos)
    ratio = (1. - anchored) * known[row, rival]
    ratio /= ratio + anchored
    mat = gallery['X']
    ordered = np.sort(mat, axis=1)
    scores = np.column_stack([mat[row, rival], scaled[row, rival], ordered[:, -1],
                              ordered[:, -1] - ordered[:, -2],
                              (scaled.argmax(axis=1) == rival[:, None]).sum(axis=1),
                              viewed, known[row, rival]])
    return SimpleNamespace(query=gallery['query'], case=case, pos=pos, ratio=ratio, X=scores,
                           seen=viewed, observed=viewed, positive_experts=np.zeros(len(row)))


def fit(source, excluded):
    mask = [~np.isin(c.case.groups, excluded) for c in source]
    values = np.concatenate([c.X[t] for t, c in zip(mask, source)])
    y = np.concatenate([c.case.target[t] == UNKNOWN for t, c in zip(mask, source)])
    scale = StandardScaler().fit(values)
    model = LogisticRegression(C=.035, max_iter=150).fit(scale.transform(values).clip(-7, 7), y)
    return scale, model, y.mean()


def raw_evidence(data, fit):
    scale, model, source_prior = fit
    return model.decision_function(scale.transform(data.X).clip(-7, 7)) - logit(source_prior)


def estimate(evidence, center, shrink):
    # EM learns the mixing weight of known and unseen components. Shrink
    # toward the cross-fitted source prevalence to limit domain-shift bias.
    mean = center
    for _ in range(40):
        update = expit(evidence + logit(mean)).mean()
        mean = np.clip((1. - shrink) * update + shrink * center, .035, .75)
    return float(mean)


def propose(case, odds, base_prior, setting):
    shrink, blend, threshold, local = setting
    overall = estimate(odds, base_prior, shrink)
    mix = np.full(len(odds), overall)
    if local:
        for same in (True, False):
            take = case.seen == same
            if take.sum() > 120:
                mix[take] = estimate(odds[take], overall, max(.45, shrink))
    forecast = (1. - expit(odds + logit(mix)))[:, None]
    return revise(case, forecast, (0, blend, threshold, 'both', 2, 'all')), overall


def run(train, test, frame, x, species, output):
    dev = SPLITS[species]
    checks = (TEST_LIKE_SEED, SECONDARY[species])
    cases = {s: extract(train, frame, x, species, s) for s in (*dev, *checks)}
    groups = np.unique(train.loc[train.species.eq(species), 'identity'].to_numpy())
    odds = {s: np.full(len(c.query), np.nan) for s, c in cases.items()}
    average_prior = []
    for _, indices in GroupKFold(4).split(groups, groups=groups):
        excluded = groups[indices]
        for s, c in cases.items():
            model = fit([cases[i] for i in dev if i != s], excluded)
            use = np.isin(c.case.groups, excluded)
            if use.any():
                odds[s][use] = raw_evidence(c, model)[use]
            if s in checks:
                average_prior.append(model[-1])
    assert all(np.isfinite(v).all() for v in odds.values())
    prior = float(np.mean(average_prior))
    options = [(shrink, blend, threshold, local) for shrink in (.10, .35, .65)
               for blend in (.25, .45, .7) for threshold in (.52, .60, .70) for local in (False, True)]

    def metrics(s, setting):
        c = cases[s]
        ranking, inferred = propose(c, odds[s], prior, setting)
        return {**evaluate(c.case, ranking), 'inferred_novelty': inferred,
                'actual_novelty': float((c.case.target == UNKNOWN).mean())}

    def merit(setting):
        stats = [metrics(s, setting) for s in dev]
        delta = [m['candidate'] - m['baseline'] for m in stats]
        return np.mean(delta) + .5 * np.mean([m['weighted_gain'] for m in stats]) + .6 * min(delta)

    setting = max(options, key=merit)
    audit = {s: metrics(s, setting) for s in cases}
    official = extract(train, frame, x, species, 'test')
    official_model = fit([cases[s] for s in dev], [])
    ranking, novelty = propose(official, raw_evidence(official, official_model), official_model[-1], setting)
    approved = all(audit[s]['candidate'] > audit[s]['baseline'] and audit[s]['weighted_gain'] > 0. for s in checks)
    approved &= all(audit[s]['candidate'] >= audit[s]['baseline'] - .5 / audit[s]['queries'] for s in dev)
    if approved:
        ids = frame.iloc[official.query].id
        use = test.species.eq(species)
        output.loc[use, 'predictions'] = output.loc[use, 'id'].map(
            pd.Series([' '.join(r) for r in ranking], index=ids))
    print(species, setting, approved, flush=True)
    return {'setting': setting, 'accepted': approved, 'validation': audit,
            'test_inferred_novelty': novelty, 'test_top1_changes_if_applied': int(
                (ranking[:, 0] != official.case.before[:, 0]).sum())}


if __name__ == '__main__':
    train, test, frame, x = load()
    prepare(train, frame, x)
    before = pd.read_csv(ROOT / REFERENCE)
    output = before.copy()
    report = {'reference': REFERENCE, 'species': {
        s: run(train, test, frame, x, s, output) for s in SPLITS}}
    verify_submission(output, test, train)
    assert set(output.id).isdisjoint(train.id)
    if not output.equals(before):
        report['candidate'] = 'submission_species_novelty_shift.csv'
        output.to_csv(ROOT / report['candidate'], index=False)
    (ROOT / 'species_novelty_shift_results.json').write_text(json.dumps(report, indent=2) + '\n')
