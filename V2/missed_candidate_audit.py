"""Test whether independent retrieval can recover labels absent from the top five."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from catalog_counterfactual import SECONDARY
from collaborative_ranker import evidence, joint_retrieval
from descriptor_reliability import retrieve
from gallery_match_probability import CACHE as PHOTO
from gallery_metric_modes import TEST_LIKE_SEED
from known_identity_head import UNKNOWN
from latest_portfolio_forecasts import CACHE, REFERENCE
from portfolio_ranker import evaluate, paired_interval
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import SPLITS
from view_stable_ensemble import grouped
from wildlife import ROOT, load


def build(train, frame, x, sp, seed):
    main = retrieve(train, frame, x, sp, seed)
    case, prior, _, z, seen, names = evidence(sp, seed, main, CACHE)
    variants = (grouped(train, frame, x, sp, seed), joint_retrieval(train, frame, x, sp, seed),
                read(PHOTO / f'{sp}_{seed}.npz'))
    signals = [z[:, :, [1, 3, 5]].mean(axis=2)]
    for pack, cols in zip(variants, ([0, 1, 2, 3], [4, 5, 6, 7, 8], [0, 1, 5, 6])):
        assert np.array_equal(pack['names'], names) and np.array_equal(pack['query'], main['query'])
        values = pack['X'][:, :, cols]
        s = (values - values.mean(axis=1, keepdims=True)) / np.maximum(values.std(axis=1, keepdims=True), .0001)
        signals.append(s.mean(axis=2))
    specialists = np.stack(signals, axis=2)
    mean = specialists.mean(axis=2)
    top = np.argsort(-specialists, axis=1, kind='stable')[:, :12]
    votes = np.zeros_like(mean)
    for model in range(top.shape[2]):
        np.add.at(votes, (np.arange(len(top))[:, None], top[:, :, model]), 1. / np.log2(np.arange(2, 14)))
    overlap = (names[None, :, None] == case.before[:, None, :]).any(axis=2)
    confidence = ((votes >= .9) * votes).clip(0., 3.)
    strength = .60 * mean + .50 * confidence + .12 * np.log(np.maximum(prior, 1e-7))
    ordering = np.argsort(-np.where(overlap, -np.inf, strength), axis=1, kind='stable')[:, :5]
    first = ordering[:, 0]
    row = np.arange(len(first))
    bottom = case.before[:, -1]
    col = np.clip(np.searchsorted(names, bottom), 0, len(names)-1)
    return SimpleNamespace(case=case, query=main['query'], alternative=names[first],
                           nominations=names[ordering], basis=votes[row, first],
                           advantage=strength[row, first]-strength[row, col], same=seen[row, first])


def revise(c, policy):
    votes, margin, same_view = policy
    replace = ((c.basis >= votes) & (c.advantage >= margin) & (c.case.before[:, -1] != UNKNOWN)
               & (c.same | (not same_view)))
    ranking = c.case.before.copy()
    ranking[replace, -1] = c.alternative[replace]
    return ranking


def run(train, test, frame, x, species, original, output):
    dev = SPLITS[species]
    checks = (TEST_LIKE_SEED, SECONDARY[species])
    cases = {s: build(train, frame, x, species, s) for s in (*dev, *checks)}
    options = [(vote, margin, view) for vote in (.9, 1.45, 2., 2.5)
               for margin in (0., .3, .6, 1.0) for view in (True, False)]

    def merit(policy):
        scores = [evaluate(cases[s].case, revise(cases[s], policy)) for s in dev]
        delta = [m['candidate'] - m['baseline'] for m in scores]
        return np.mean(delta) + .55 * min(delta)

    setting = max(options, key=merit)
    audit = {}
    with (ROOT / 'transfer_audit_rows.jsonl').open() as rows:
        flags = {r['id'] for r in map(json.loads, rows)
                 if r['species'] == species and r['high_relative_error_risk']}
    for seed, c in cases.items():
        missing = ~(c.case.before == c.case.target[:, None]).any(axis=1)
        recovered = (c.nominations == c.case.target[:, None]).any(axis=1)
        revised = revise(c, setting)
        audit[seed] = {**evaluate(c.case, revised),
                       'truth_missing_from_baseline_top5': int(missing.sum()),
                       'truth_available_in_five_new_nominations': int((missing & recovered).sum()),
                       'tail_replacements': int((revised[:, -1] != c.case.before[:, -1]).sum())}
    accepted = all(audit[s]['candidate'] > audit[s]['baseline'] and audit[s]['weighted_gain'] > 0 for s in checks)
    accepted &= all(audit[s]['candidate'] >= audit[s]['baseline'] for s in dev)
    official = build(train, frame, x, species, 'test')
    ids = frame.iloc[official.query].id
    assert original.set_index('id').loc[ids, 'predictions'].tolist() == [' '.join(r) for r in official.case.before]
    ranking = revise(official, setting)
    changes = ranking[:, -1] != official.case.before[:, -1]
    if accepted:
        use = test.species.eq(species)
        output.loc[use, 'predictions'] = output.loc[use, 'id'].map(
            pd.Series([' '.join(r) for r in ranking], index=ids))
    report = {'selected': bool(accepted), 'setting': setting, 'validation': audit,
              'test_tail_replacements_if_applied': int(changes.sum()),
              'test_flagged_rows_affected_if_applied': int((changes & ids.astype(str).isin(flags).to_numpy()).sum()),
              'paired_95_percent_intervals': {s: paired_interval(
                  cases[s].case, revise(cases[s], setting)) for s in checks}}
    print(species, accepted, setting, flush=True)
    return report


if __name__ == '__main__':
    train, test, frame, x = load()
    original = pd.read_csv(ROOT / REFERENCE)
    output = original.copy()
    report = {'reference': REFERENCE, 'species': {
        s: run(train, test, frame, x, s, original, output) for s in SPLITS}}
    verify_submission(output, test, train)
    if not output.equals(original):
        report['candidate'] = 'submission_candidate_recovery.csv'
        output.to_csv(ROOT / report['candidate'], index=False)
    (ROOT / 'missed_candidate_audit_results.json').write_text(json.dumps(report, indent=2) + '\n')
