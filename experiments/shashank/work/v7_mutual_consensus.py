"""Enforce a single consensus leader only in previously certified reciprocal-neighbor components."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pose_rank_pipeline import verify_submission
from v5_model_evaluation import compare_predictions, reference_archives, official_differences
from v7_mutual_cohort import episodes, join_heads
from wildlife import DATA, ROOT


def posterior(keys, order, novel, raw):
    tab = raw[raw.qi.isin(keys)]
    labels = pd.Index(np.unique(np.concatenate((tab.cand.to_numpy(), order.ravel(), ["new_individual"]))))
    ids = pd.Index(keys)
    qi = ids.get_indexer(tab.qi)
    ci = labels.get_indexer(tab.cand)
    pn = novel.reindex(ids).to_numpy()
    pc = tab.known.to_numpy()
    den = np.maximum(1.0, np.bincount(qi, weights=pc, minlength=len(keys)))
    p = np.zeros((len(keys), len(labels)))
    p[qi, ci] = (1 - pn[qi]) * pc / den[qi]
    p[:, labels.get_loc("new_individual")] = pn
    if not np.isfinite(p).all() or np.any(p.sum(1) > 1 + 1e-8):
        raise ValueError("Bad three-seed posterior")
    return labels, p


def common_winner(keys, groups, before, novel, raw):
    labels, p = posterior(keys, before, novel, raw)
    new = before.copy()
    first = labels.get_indexer(before[:, 0])
    size = np.bincount(groups)
    counts = {
        "mixed_groups": 0,
        "vote_pass": 0,
        "pair_reliability_pass": 0,
        "rank_two_pass": 0,
        "positive_regret_reduction": 0,
        "changed": 0,
    }
    for gid in np.flatnonzero(size > 1):
        rows = np.flatnonzero(groups == gid)
        leaders, which = np.unique(first[rows], return_inverse=True)
        if len(leaders) <= 1:
            continue
        counts["mixed_groups"] += 1
        # The rank-1 vs rank-2 reward difference for a correct label is 1/2.
        # Components vote only among actual original winners. Raw opinion margins
        # and pooled expected regret use no outcomes or labels of query sightings.
        mass = p[np.ix_(rows, leaders)]
        own = mass[np.arange(len(rows)), which]
        rival = mass.copy()
        rival[np.arange(len(rows)), which] = -1
        second = rival.max(1)
        margin = (own - second) / np.maximum(1e-12, own + second)
        weight = 0.5 + 0.5 * np.maximum(0.0, margin)
        votes = np.bincount(which, weights=weight, minlength=len(leaders))
        rank = np.argsort(-votes, kind="stable")
        winner = rank[0]
        if (votes[winner] - votes[rank[1]]) / votes.sum() < 0.2:
            continue
        counts["vote_pass"] += 1
        dissent = which != winner
        if len(rows) == 2 and margin[~dissent][0] - margin[dissent][0] < 0.25:
            continue
        counts["pair_reliability_pass"] += 1
        alternate = labels[leaders[winner]]
        if np.any(before[rows[dissent], 1] != alternate):
            continue
        counts["rank_two_pass"] += 1
        # With one latent animal per component, pooled nominee probabilities apply
        # to every photo. For an adjacent swap this is the exact expected RR gain.
        pooled = np.average(mass, weights=weight, axis=0)
        gain = 0.5 * (pooled[winner] - pooled[which[dissent]]).sum()
        if gain <= 0:
            continue
        counts["positive_regret_reduction"] += 1
        moved = rows[dissent]
        new[moved, :2] = before[moved, 1::-1]
        counts["changed"] += len(moved)
    return new, counts


def run(cache, oo, official):
    records = episodes(cache)
    refs = reference_archives()
    ref = refs["tail"]
    keys = pd.Index(ref["qi"])
    base = ref["predictions"]
    ranked = base.copy()
    old = pd.read_csv(ROOT / "submission_v4_leopard_tail.csv")
    testkeys = pd.Index(old.id)
    testbase = np.array(old.predictions.str.split().tolist())
    new = testbase.copy()
    inputs = {
        False: join_heads(oo, pd.read_pickle(cache / "dec_val.pkl")),
        True: join_heads(official, pd.read_pickle(cache / "dec_test.pkl")),
    }
    allstats = {}
    for sp, s, k, photo, a, b, score, group, edge in records:
        test = s == "test"
        ix = (testkeys if test else keys).get_indexer(k)
        if np.any(ix < 0):
            raise ValueError("Lost episode keys")
        start = testbase if test else base
        dest = new if test else ranked
        dest[ix], stats = common_winner(k, group, start[ix], *inputs[test])
        allstats[f"{sp}_{s}"] = stats
    path = ROOT / "v7_mutual_consensus_oof.npz"
    np.savez_compressed(path, qi=ref["qi"], predictions=ranked)
    report = compare_predictions(path, anchor="tail")
    report["episodes"] = allstats
    out = old.copy()
    out.predictions = [" ".join(x) for x in new]
    meta = DATA / "reid_student_data_main"
    verify_submission(out, pd.read_csv(meta / "test.csv"), pd.read_csv(meta / "train.csv"))
    distinct = not old.equals(out)
    target = ROOT / "v7_mutual_consensus_test.csv"
    if distinct:
        out.to_csv(target, index=False)
    report["official_csv"] = target.name if distinct else None
    report["official"] = official_differences(target if distinct else ROOT / "submission_v4_leopard_tail.csv")
    path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    r = report["comparisons"]["tail"]
    print(r["pooled_test_weighted"])
    print({s: (d["delta"], d["top1_wins"], d["top1_losses"]) for s, d in r["historical_checks"].items()})
    print({k: v for k, v in allstats.items() if k.endswith("test")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--head-oof", type=Path, default=ROOT / "v7_hyena_head_oof.npz")
    cli.add_argument("--head-test", type=Path, default=ROOT / "v7_hyena_head_official.npz")
    args = cli.parse_args()
    run(args.cache, args.head_oof, args.head_test)
