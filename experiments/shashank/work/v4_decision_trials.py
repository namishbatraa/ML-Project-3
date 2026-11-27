"""Four fixed leopard decision policies evaluated against the shipped V3 architecture.

Use the trusted local V3 replay artifacts. The held-out decision classifiers only train
on the three historical development catalogs, exclude the scored catalog, and exclude
the scored animal fold. No candidate identifier is a classifier feature.
"""
import argparse
import json
import os
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

NEW = "new_individual"
DEV = ("44291", "51901", "6300")
RAW = ("sim", "sim2", "cent", "rank", "s_wccn", "s_wccn_rk", "s_cop", "s_cop_rk",
       "s_copfull_rk", "mlp_p", "mlp_rank", "inl_max", "good_max", "inl_n8", "n_checked",
       "ngal", "vp_same", "vp_opp", "lk_min", "qq_agree", "n_kp_q", "sh_brank")
CONTEXT = ("top1", "top2", "qq_max", "qq_gap", "inl_q_max", "inl_second", "lk_n", "lk_qmax")


def prepare(q, v, baseline, novelty, conditional):
    q = q.loc[q.sp.eq("leopard")].copy()
    assert q.index.is_unique
    q["base"] = [list(baseline[i]) for i in q.index]
    q["novelty"] = pd.Series(novelty).reindex(q.index)
    v = v.assign(conditional=np.asarray(conditional))
    v = v.loc[v.sp.eq("leopard")].copy()
    assert not v.duplicated(["qi", "cand"]).any()
    checked = v.n_checked.clip(lower=1)
    v["sift_rate"] = np.log1p(v.inl_sum.clip(lower=0) / checked)
    v["geometry_margin"] = np.log1p(v.inl_max) - np.log1p(v.inl_second)
    v["view_penalty"] = v.vp_opp * v.s_cop_gap
    v["votes"] = (v[["rank", "s_wccn_rk", "s_cop_rk", "s_copfull_rk", "mlp_rank"]] < 3).sum(axis=1)
    return q, v


FEATURES = list(RAW) + ["sift_rate", "geometry_margin", "view_penalty", "votes"]


def candidate_pairs(q, v, mode, training):
    """Features refer to the catalog animal(s) being considered, never to the true label."""
    rows, features, targets = [], [], []
    for key, g in v.groupby("qi", sort=False):
        entry = q.loc[key]
        order = entry.before if training else entry.base
        known = [x for x in order if x != NEW]
        if mode == "novelty" and not training and order[0] != NEW:
            continue
        raw = g.set_index("cand")[FEATURES]
        context = g.iloc[0][list(CONTEXT)].to_numpy(dtype=float)
        if mode == "novelty":
            choices = [(x, None) for x in (known[:2] if training else known[:1])]
        else:
            choices = list(combinations(known[:3], 2)) if training else [(known[0], known[1])]
        for first, second in choices:
            if first not in raw.index or (second is not None and second not in raw.index):
                continue
            f = raw.loc[first].to_numpy(dtype=float)
            if second is None:
                y = int(entry.truth == first) + 2 * int(entry.truth == NEW) if training else -1
            else:
                if training and entry.truth not in (first, second):
                    continue
                other = raw.loc[second].to_numpy(dtype=float)
                f = np.r_[f - other, np.maximum(f, other)]
                y = int(entry.truth == second) if training else -1
            rows.append((key, entry.qid, str(entry.split), entry.get("fold", -1), first, second))
            features.append(np.r_[f, context])
            targets.append(y)
    return (pd.DataFrame(rows, columns=["qi", "qid", "split", "fold", "first", "second"]),
            np.asarray(features, dtype=np.float32), np.asarray(targets))


def trained_policy(train_data, target_data, mode, official):
    t, x, y = train_data
    (q, v) = target_data
    e, values, _ = candidate_pairs(q, v, mode, training=False)
    result = q.base.to_dict()
    for (split, fold), block in e.groupby(["split", "fold"], sort=False):
        allowed = t.split.isin(DEV)
        if not official:
            allowed &= t.split.ne(split) & t.fold.ne(fold)
        training = t[allowed]
        weights = 1 / training.groupby("qid").qid.transform("size").to_numpy()
        weights /= weights.mean()
        model = HistGradientBoostingClassifier(max_iter=105, learning_rate=.065, max_leaf_nodes=9,
                                               min_samples_leaf=60, l2_regularization=4,
                                               early_stopping=False, random_state=21)
        model.fit(x[allowed], y[allowed], sample_weight=weights)
        probabilities = model.predict_proba(values[block.index])
        for row, p in zip(block.itertuples(), probabilities):
            order = result[row.qi].copy()
            if mode == "novelty" and p[1] - p[2] > .20:
                order[0], order[1] = order[1], order[0]
            if mode == "duel" and p[1] > .76:
                a, b = order.index(row.first), order.index(row.second)
                order[a], order[b] = order[b], order[a]
            result[row.qi] = order
    return result


def linked_policy(q, v, cache, official):
    result = q.base.to_dict()
    for split, queries in q.groupby("split"):
        path = cache / ("qq_test.pkl" if official else f"qqS_leopard_{split}.pkl")
        links = pd.read_pickle(path)
        query_ids = set(queries.qid)
        valid = links.inl.ge(12) & links.gsim.ge(.10) & links.a.isin(query_ids) & links.b.isin(query_ids)
        neighbors = {i: set() for i in query_ids}
        for a, b in links.loc[valid, ["a", "b"]].itertuples(index=False):
            if a != b:
                neighbors[a].add(b)
                neighbors[b].add(a)
        evidence = v[v["split"].eq(split)].copy()
        # A neighbor votes from its direct query-to-gallery evidence only. No inferred
        # label can be forwarded again. Multiple incompatible witnesses veto a move.
        good = evidence.inl_max.ge(12) & evidence.s_cop_rk.le(2) & evidence.inl_rank.eq(1)
        votes = evidence[good].groupby("qid").cand.agg(set).to_dict()
        support = evidence.set_index(["qid", "cand"])
        for key, row in queries.iterrows():
            witnesses = set().union(*(votes.get(n, set()) for n in neighbors[row.qid]))
            if len(witnesses) != 1 or votes.get(row.qid, set()) - witnesses:
                continue
            candidate = next(iter(witnesses))
            if candidate == row.base[0] or (row.qid, candidate) not in support.index:
                continue
            direct = support.loc[(row.qid, candidate)]
            if direct.votes < 2 and not (direct.inl_max >= 6):
                continue
            result[key] = ([candidate] + [x for x in row.base if x != candidate])[:5]
    return result


def posterior_policy(q, v):
    result = q.base.to_dict()
    for key, g in v.groupby("qi", sort=False):
        p = g.conditional.to_numpy()
        pn = q.at[key, "novelty"]
        probabilities = dict(zip(g.cand, (1 - pn) * p / max(1., p.sum())))
        probabilities[NEW] = pn
        proposed = sorted(probabilities, key=probabilities.get, reverse=True)[:5]
        base = q.at[key, "base"]
        gain = sum((probabilities.get(a, 0.) - probabilities.get(b, 0.)) / rank
                   for rank, (a, b) in enumerate(zip(proposed, base), start=1))
        if gain > .05:
            result[key] = proposed
    return result


def conditional_tail(q, v):
    """Select known labels for unlocked slots conditional on an eligible known match."""
    result = q.base.to_dict()
    for key, g in v.groupby("qi", sort=False):
        base = q.at[key, "base"]
        slots = [j for j in range(1, 5) if base[j] != NEW]
        remaining = g[g.cand.ne(base[0])]
        mass = remaining.conditional.sum()
        if not slots or mass <= 0:
            continue
        conditional = dict(zip(remaining.cand, remaining.conditional / mass))
        candidates = sorted(conditional, key=conditional.get, reverse=True)[:len(slots)]
        if len(candidates) != len(slots):
            continue
        # Express gain as a fraction of the largest available reciprocal rank.
        gain = sum((conditional[a] - conditional.get(base[j], 0.)) / (j + 1)
                   for a, j in zip(candidates, slots)) * (slots[0] + 1)
        if gain > .05:
            order = base.copy()
            for j, a in zip(slots, candidates):
                order[j] = a
            result[key] = order
    return result


def load_inputs(cache, baseline_file):
    archive = np.load(baseline_file, allow_pickle=False)
    baseline = dict(zip(archive["qi"].astype(str), archive["predictions"].astype(str)))
    q, pn, pc, v = pd.read_pickle(cache / "dec_oof2.pkl")
    return prepare(q, v, baseline, pn, pc)


def official_inputs(cache, submission, need_probabilities):
    # Modules below are from the team's V3 checkout on PYTHONPATH. These
    # environment variables have the same meaning as in V3/run_v3.sh.
    from chainfeat import CHF, add_chain
    from common import te
    from config import V2_SUBMISSION
    from decision import CF, P, QF, R, decide, qtable

    v = pd.read_pickle(cache / "dec_test.pkl")
    links = pd.read_pickle(cache / "qq_test.pkl").assign(split="test")
    v = add_chain(v, links)
    q = qtable(v)
    q = q.join(v.groupby("qi")[["lk_n", "lk_qmax"]].first())
    leaders = v[v.sh_brank < 5].sort_values("sh_brank").groupby("qi").head(1).set_index("qi")
    q["his1_lk"] = leaders.lk_inl.reindex(q.index)
    q["lk_max"] = v.groupby("qi").lk_inl.max().reindex(q.index)
    base_v2 = pd.read_csv(V2_SUBMISSION).set_index("id").predictions
    q["before"] = [base_v2.at[i].split() for i in q.qid]
    final = submission.set_index("id").predictions
    assert submission.id.tolist() == te.id.tolist() and q.index.is_unique and set(q.qid) == set(te.id)
    baseline = {idx: final.at[key].split() for idx, key in q.qid.items()}
    pn = dict.fromkeys(q.index, 0.)
    pc = np.zeros(len(v))
    if need_probabilities:
        import lightgbm as lgb
        tq, _, _, tv = pd.read_pickle(cache / "dec_oof2.pkl")
        qf = QF + ["lk_n", "lk_qmax", "his1_lk", "lk_max"]
        cf = CF + CHF
        known = tv.truth.ne(NEW)
        probabilities, conditionals = [], []
        for seed in range(3):
            params = dict(P, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
            novelty = lgb.train(params, lgb.Dataset(tq[qf], tq.truth.eq(NEW).astype(int)), R)
            identity = lgb.train(params, lgb.Dataset(tv.loc[known, cf], tv.loc[known, "y"]), R)
            probabilities.append(novelty.predict(q[qf]))
            conditionals.append(identity.predict(v[cf]))
        pn = dict(zip(q.index, np.mean(probabilities, axis=0)))
        pc = np.mean(conditionals, axis=0)
        replay = decide(q, v, pn, pc, .05)
        leopard = q.index[q.sp.eq("leopard")]
        matches = sum(replay[i] == baseline[i] for i in leopard)
        print(json.dumps({"v3_leopard_test_exact_ranking_matches": matches,
                          "v3_leopard_test_total": len(leopard)}), flush=True)
    return prepare(q, v, baseline, pn, pc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=["novelty", "linked", "duel", "posterior", "tail"])
    parser.add_argument("--cache", type=Path, default=os.environ.get("WILDLIFE_WORK"), required="WILDLIFE_WORK" not in os.environ)
    parser.add_argument("--baseline", type=Path, default=Path("v4_baseline_oof.npz"))
    parser.add_argument("--write-csv", type=Path, help="Run the chosen policy on official features and write a local submission")
    parser.add_argument("--v3-csv", type=Path, default=Path("submission_v3_hyena_confidence.csv"))
    args = parser.parse_args()
    q, v = load_inputs(args.cache, args.baseline)
    target = (q, v)
    official = args.write_csv is not None
    if official:
        submission = pd.read_csv(args.v3_csv)
        target = official_inputs(args.cache, submission, args.policy in ("posterior", "tail"))
    if args.policy in ("novelty", "duel"):
        dev = q[q["split"].isin(DEV)]
        train = candidate_pairs(dev, v[v.qi.isin(dev.index)], args.policy, training=True)
        predictions = trained_policy(train, target, args.policy, official)
    elif args.policy == "linked":
        predictions = linked_policy(*target, args.cache, official)
    elif args.policy == "tail":
        predictions = conditional_tail(*target)
    else:
        predictions = posterior_policy(*target)
    q = target[0]
    matrix = np.array([predictions[i] for i in q.index], dtype=str)
    assert matrix.shape == (len(q), 5) and all(len(set(row)) == 5 for row in matrix)
    if official:
        from common import te, tr
        from pose_rank_pipeline import verify_submission
        if args.write_csv.exists():
            raise FileExistsError(args.write_csv)
        by_id = pd.Series([" ".join(row) for row in matrix], index=q.qid)
        use = submission.id.isin(by_id.index)
        assert set(submission.id[use]) == set(te.loc[te.species.eq("leopard"), "id"])
        submission.loc[use, "predictions"] = submission.loc[use, "id"].map(by_id)
        verify_submission(submission, te, tr)
        submission.to_csv(args.write_csv, index=False)
    else:
        np.savez_compressed(f"v4_{args.policy}_predictions.npz", qi=q.index.to_numpy(dtype=str), predictions=matrix)
    print(json.dumps({"policy": args.policy, "leopard_rows": len(q),
                      "changed": int((matrix != np.asarray(q.base.tolist())).any(axis=1).sum())}))


if __name__ == "__main__":
    main()
