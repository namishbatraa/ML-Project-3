"""A leave-own-sighting-out, incomplete-observation identity prior for V3 leopard probabilities.

Use --cache for the team's V3 cache, and --folds for its three-seed probability replay.
For --official, set the same V3 source paths and environment as in run_v3.sh.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from sift_query_links import catalog_split
from v4_paired_evaluation import NOVEL
from v5_leopard_posterior_mlp import three_seed
from v5_model_evaluation import compare_predictions, official_differences
from wildlife import ROOT, load, normalize


def catalog_exposure(embeddings, animal):
    names, identity = np.unique(animal, return_inverse=True)
    sim = embeddings @ embeddings.T
    equal = identity[:, None] == identity[None, :]
    # Count bursts only once. The same burst is unavailable as positive evidence
    # when estimating whether another encounter would identify this animal.
    _, encounter = connected_components(csr_matrix(equal & (sim > 0.82)), directed=False)
    different_encounter = encounter[:, None] != encounter[None, :]
    best = np.max(np.where(equal & different_encounter, sim, -np.inf), axis=1)
    impostor = np.max(np.where(~equal, sim, -np.inf), axis=1)
    tested = np.isfinite(best)
    well_seen = tested & (best > 0.22) & (best - impostor > 0.025)
    _, groups, number = np.unique(encounter, return_inverse=True, return_counts=True)
    weight = 1 / number[groups]
    n = np.bincount(identity, weights=weight, minlength=len(names))
    attempts = np.bincount(identity, weights=weight * tested, minlength=len(names))
    yes = np.bincount(identity, weights=weight * well_seen, minlength=len(names))
    global_rate = (yes.sum() + 1) / (attempts.sum() + 2)
    observability = (yes + 4 * global_rate) / (attempts + 4)
    exposure = np.sqrt(n + 1) * observability
    return names, exposure / exposure.sum()


def components(qids, links):
    index = pd.Index(qids)
    allowed = (links.inl >= 12) & (links.gsim >= 0.25)
    edges = links.loc[allowed, ["a", "b"]]
    a = index.get_indexer(edges.a)
    b = index.get_indexer(edges.b)
    use = (a >= 0) & (b >= 0) & (a != b)
    return connected_components(
        csr_matrix((np.ones(use.sum()), (a[use], b[use])), shape=(len(index), len(index))), directed=False
    )


def adapt(q, table, old, names, prior, links):
    qid = q.index.get_indexer(table.qi)
    cols = pd.Index(names).get_indexer(table.cand)
    if np.any(qid < 0) or np.any(cols < 0) or table.duplicated(["qi", "cand"]).any():
        raise ValueError("Invalid V3 candidate/gallery join")
    pn = q.novelty.to_numpy(float)
    scores = table.conditional.to_numpy(float)
    norm = np.maximum(np.bincount(qid, weights=scores, minlength=len(q)), 1.0)
    known = np.zeros((len(q), len(names)))
    known[qid, cols] = scores * (1 - pn[qid]) / norm[qid]
    abstain = np.maximum(0, 1 - pn - known.sum(1))
    if not np.isfinite(known).all() or not np.allclose(known.sum(1) + pn + abstain, 1):
        raise ValueError("Invalid initial V3 mass")
    lead = known.argmax(1)
    local = known[qid, cols]
    reliable = (
        (local >= 0.82)
        & (
            (table.inl_max.fillna(0).to_numpy() >= 8)
            | ((table.sim.to_numpy() >= 0.38) & (table["rank"].fillna(999).to_numpy() == 0))
        )
        & (cols == lead[qid])
    )
    ng, g = components(q.qid, links)
    votes = np.zeros((ng, len(names)), bool)
    votes[g[qid[reliable]], cols[reliable]] = True
    votes[votes.sum(1) != 1] = False
    support = votes.sum(0)[None, :] - votes[g]
    total = support.sum(1)
    expected = total[:, None] * prior[None, :]
    adjustment = 0.55 * np.clip(np.log((support + 5) / (expected + 5)), 0, 0.6)
    adjustment[support < 2] = 0
    adjusted = known * np.exp(adjustment)
    adjusted *= np.divide(known.sum(1), adjusted.sum(1), out=np.ones(len(q)), where=adjusted.sum(1) > 0)[
        :, None
    ]
    if not np.allclose(adjusted.sum(1) + pn + abstain, 1):
        raise ValueError("Changed unseen or off-list mass")
    index = {key: i for i, key in enumerate(names)}
    out = old.copy()
    for i, row in enumerate(old):
        entries = [(rank, index[n]) for rank, n in enumerate(row) if n != NOVEL]
        outside = adjusted[i].copy()
        outside[[k for _, k in entries]] = -np.inf
        challenger = int(outside.argmax())
        # Consider named slot exchanges plus replacement of the lowest named slot.
        actions = [(ra, a, rb, b) for j, (ra, a) in enumerate(entries) for rb, b in entries[j + 1 :]]
        actions.append((*entries[-1], 5, challenger))
        best = 0.0015
        choice = None
        for ra, a, rb, b in actions:
            old_a, old_b = known[i, a], known[i, b]
            a1, b1 = adjusted[i, a], adjusted[i, b]
            if b1 <= a1 or adjustment[i, b] <= adjustment[i, a] or b1 + a1 <= 0:
                continue
            if (old_b - old_a) / max(old_b + old_a, 1e-12) > 0.03 or (b1 - a1) / (b1 + a1) < 0.09:
                continue
            gain = (b1 - a1) * (1 / (ra + 1) - (1 / (rb + 1) if rb < 5 else 0.0))
            if gain > best:
                best = gain
                choice = (ra, a, rb, b)
        if choice is not None:
            ra, a, rb, b = choice
            out[i, ra] = names[b]
            if rb < 5:
                out[i, rb] = names[a]
    if not np.array_equal(out == NOVEL, old == NOVEL):
        raise ValueError("Moved new_individual")
    return out, {
        "queries": len(q),
        "components": int(ng),
        "anchor_components": int(votes.sum()),
        "anchored_names": int((votes.sum(0) > 0).sum()),
        "changes": int(np.any(out != old, axis=1).sum()),
        "top1_changes": int((out[:, 0] != old[:, 0]).sum()),
    }


def run(cache, folds, official, output, official_probabilities=None):
    tr, te, f, descriptor = load()
    x = normalize(descriptor)
    if official:
        if output.exists():
            raise FileExistsError(output)
        base = pd.read_csv(ROOT / "submission_v4_leopard_tail.csv")
        if official_probabilities is None:
            from v4_decision_trials import official_inputs

            q, t = official_inputs(cache, pd.read_csv(ROOT / "submission_v3_hyena_confidence.csv"), True)
        else:
            t = pd.read_pickle(cache / "dec_test.pkl")
            t = t.loc[t.sp.eq("leopard")].copy()
            q = t[["qi", "qid"]].drop_duplicates().set_index("qi")
            with np.load(official_probabilities, allow_pickle=False) as probs:
                pn = pd.Series(probs["pn"], index=probs["qi"])
                index = pd.MultiIndex.from_arrays([probs["cand_qi"], probs["cand"]])
                pc = pd.Series(probs["pc"], index=index)
            if not pn.index.is_unique or not pc.index.is_unique:
                raise ValueError("Duplicate official probability keys")
            q["novelty"] = pn.reindex(q.index)
            t["conditional"] = pc.reindex(pd.MultiIndex.from_frame(t[["qi", "cand"]])).to_numpy()

        episodes = ["test"]
        old = {k: v.split() for k, v in zip(base.id, base.predictions)}
    else:
        original, _, _, raw = pd.read_pickle(cache / "dec_oof2.pkl")
        pn, pc = three_seed(folds, original, raw)
        q = original.loc[original.sp == "leopard"].assign(novelty=pn)
        t = raw.loc[raw.sp == "leopard"].assign(conditional=pc)
        episodes = sorted(q.split.unique())
        with np.load(ROOT / "v5_reference_tail.npz") as archive:
            old = dict(zip(archive["qi"], archive["predictions"]))
    proposed = {}
    logs = {}
    for seed in episodes:
        part = q if official else q[q.split == seed]
        candidates = t[t.qi.isin(part.index)]
        gallery, query = catalog_split(tr, f, "leopard", "test" if official else int(seed))
        if set(part.qid) != set(f.iloc[query].id):
            raise ValueError("Mismatch between catalog and query identities")
        names, exposure = catalog_exposure(x[gallery], f.iloc[gallery].identity.to_numpy(str))
        links = pd.read_pickle(cache / ("qq_test.pkl" if official else f"qqS_leopard_{seed}.pkl"))
        prior_order = np.array([old[k] for k in part.index], dtype=str)
        updated, stats = adapt(part, candidates, prior_order, names, exposure, links)
        proposed.update(zip(part.index, updated))
        logs[str(seed)] = stats
    if official:
        from pose_rank_pipeline import verify_submission

        s = pd.Series({k: " ".join(row) for k, row in proposed.items()})
        base.predictions = base.id.map(s).fillna(base.predictions)
        verify_submission(base, te, tr)
        base.to_csv(output, index=False)
        report = {"official": official_differences(output), "episodes": logs}
    else:
        np.savez_compressed(
            output, qi=np.array(list(proposed)), predictions=np.array(list(proposed.values()))
        )
        report = compare_predictions(output, anchor="tail")
        report["episodes"] = logs
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(logs))
    if not official:
        print(json.dumps({k: v["pooled_test_weighted"] for k, v in report["comparisons"].items()}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--folds", type=Path)
    cli.add_argument("--official", action="store_true")
    cli.add_argument(
        "--official-probabilities", type=Path, help="Keyed original three-seed V3 probabilities"
    )
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if not args.official and args.folds is None:
        cli.error("Pass the production three-seed identity-fold directory")
    if args.output.suffix != (".csv" if args.official else ".npz"):
        cli.error("Use .csv for official or .npz for validation")
    run(args.cache, args.folds, args.official, args.output, args.official_probabilities)
