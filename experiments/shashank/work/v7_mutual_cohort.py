"""Audit and pool reciprocal global-descriptor near-neighbors in a query cohort.

Cosine thresholds are fitted and separately checked on gallery-only disjoint
edge components. Test identities and historical query identities are never used
by the threshold or pooling rules.
"""

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from sift_query_links import catalog_split
from v5_model_evaluation import compare_predictions, official_differences, reference_archives
from wildlife import ROOT, load, normalize


GRID = np.arange(0.56, 0.97, 0.02)


def components(n, a, b):
    return connected_components(csr_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)


def reciprocal(sim, positions, views):
    n = len(positions)
    if n < 3:
        return np.empty(0, int), np.empty(0, int), np.empty(0, float), np.empty(0, bool)
    s = sim[np.ix_(positions, positions)]
    s[s >= 1 - 1e-6] = -np.inf
    np.fill_diagonal(s, -np.inf)
    r = np.arange(n)
    first = np.argmax(s, axis=1)
    one = s[r, first].copy()
    s[r, first] = -np.inf
    second = np.argmax(s, axis=1)
    two = s[r, second]
    a = np.repeat(r, 2)
    b = np.column_stack([first, second]).ravel()
    score = np.column_stack([one, two]).ravel()
    take = (a < b) & ((first[b] == a) | (second[b] == a)) & np.isfinite(score)
    a, b, score = a[take], b[take], score[take]
    v = views[positions]
    same = (v[a] != "") & (v[a] == v[b])
    return a, b, score, same


def calibrate(sim, gallery, views, ident, ids):
    a, b, score, same = reciprocal(sim, gallery, views)
    truth = ident[gallery][a] == ident[gallery][b]
    n, g = components(len(gallery), a, b)
    h = np.array([zlib.crc32(x.encode()) for x in ids[gallery]], dtype=np.uint64)
    group = np.full(n, np.iinfo(np.uint64).max, np.uint64)
    np.minimum.at(group, g, h)
    held = (group[g[a]] % 2) == 0
    output = {}
    stats = {}
    for flag in (False, True):
        enough = (same == flag) & ~held
        verify = (same == flag) & held
        cut = None
        for t in GRID:
            keep = enough & (score >= t)
            if keep.sum() >= 20 and truth[keep].mean() >= 0.995:
                cut = float(t)
                break
        active = verify & (score >= (cut if cut is not None else 2.0))
        accepted = cut is not None and active.sum() >= 15 and truth[active].mean() >= 0.99
        output[flag] = cut if accepted else 2.0
        stats[str(flag)] = dict(
            fit_threshold=cut,
            validated=bool(accepted),
            validation_pairs=int(active.sum()),
            validation_hits=int(truth[active].sum()),
        )
    return output, stats


def episodes(cache):
    tr, te, frame, x = load()
    baseline = reference_archives()["tail"]
    records = []
    for sp in ("hyena", "leopard"):
        loc = np.flatnonzero(frame.species.eq(sp))
        meta = frame.iloc[loc]
        lookup = pd.Index(loc)
        ident = meta.identity.to_numpy()
        ids = meta.id.to_numpy(str)
        w = meta.viewpoint.fillna("").str.lower()
        side = np.where(w.str.endswith("left"), "L", np.where(w.str.endswith("right"), "R", ""))
        space = normalize(x[loc])
        sim = space @ space.T
        for seed in [*np.unique(baseline["split"][baseline["sp"] == sp]), "test"]:
            if sp == "hyena" and seed == 90131:
                continue
            gal, query = catalog_split(tr, frame, sp, seed)
            if seed == "test":
                keys = te.loc[te.species.eq(sp), "id"].to_numpy()
                qids = keys
            else:
                source = (baseline["sp"] == sp) & (baseline["split"] == seed)
                keys = baseline["qi"][source]
                qids = baseline["qid"][source]
            if set(frame.iloc[query].id) != set(qids):
                raise ValueError("Query catalog alignment failed")
            g = lookup.get_indexer(gal)
            q = pd.Index(ids).get_indexer(qids)
            cuts, stats = calibrate(sim, g, side, ident, ids)
            a, b, s, same = reciprocal(sim, q, side)
            use = s >= np.where(same, cuts[True], cuts[False])
            a, b, s = a[use], b[use], s[use]
            edges = pd.read_pickle(cache / ("qq_test.pkl" if seed == "test" else f"qqS_{sp}_{seed}.pkl"))
            edges = edges[edges.a.isin(qids) & edges.b.isin(qids)]
            key = lambda aa, bb: {tuple(sorted((x, y))) for x, y in zip(aa, bb)}
            all_pairs = key(edges.a, edges.b)
            verified = edges[edges.inl.ge(12) & edges.gsim.ge(0.25)]
            ev = key(verified.a, verified.b)
            accepted = key(qids[a], qids[b])
            nc, groups = components(len(keys), a, b)
            counts = np.bincount(groups)
            diag = {
                "thresholds": stats,
                "accepted": len(a),
                "outside_old_candidate_links": len(accepted - all_pairs),
                "outside_old_verified_links": len(accepted - ev),
                "components_with_links": int((counts > 1).sum()),
                "nontrivial_component_rows": int(np.sum(counts[counts > 1])),
            }
            records.append((sp, str(seed), keys, qids, a, b, s, groups, diag))
    return records


def join_heads(archive, raw):
    with np.load(archive) as f:
        novel = pd.Series(f["pn"], index=f["qi"])
        known = pd.Series(f["pc"], index=pd.MultiIndex.from_arrays([f["cand_qi"], f["cand"]]))
    if not novel.index.is_unique or not known.index.is_unique:
        raise ValueError("Repeated V3 probability keys")
    raw = raw.copy()
    raw["known"] = known.reindex(pd.MultiIndex.from_frame(raw[["qi", "cand"]])).to_numpy()
    if not np.isfinite(raw.known).all():
        raise ValueError("Missing original V3 probabilities")
    return novel, raw


def pool(keys, groups, base, novel, raw):
    output = base.copy()
    tab = raw[raw.qi.isin(keys)].copy()
    labels = np.unique(np.concatenate((tab.cand.to_numpy(), base.ravel(), ["__other__", "new_individual"])))
    names = pd.Index(labels)
    qi = pd.Index(keys).get_indexer(tab.qi)
    ci = names.get_indexer(tab.cand)
    new = names.get_loc("new_individual")
    other = names.get_loc("__other__")
    mass = np.zeros((len(keys), len(labels)))
    pn = novel.reindex(keys).to_numpy()
    pc = tab.known.to_numpy()
    denom = np.bincount(qi, weights=pc, minlength=len(keys))
    mass[qi, ci] = (1 - pn[qi]) * pc / np.maximum(denom[qi], 1.0)
    mass[:, new] = pn
    mass[:, other] = np.maximum(0, 1 - mass.sum(1))
    if not np.isfinite(mass).all() or not np.allclose(mass.sum(1), 1):
        raise ValueError("Misaligned posterior")
    raw_rank = tab[["rank", "s_wccn_rk", "s_cop_rk", "s_copfull_rk"]].fillna(999).to_numpy()
    direct = (raw_rank <= 1).sum(1) >= 2
    inliers = tab.inl_max.fillna(0).to_numpy()
    evidence = np.zeros_like(mass, bool)
    evidence[qi, ci] = direct | (inliers >= 8)
    global_inliers = tab.groupby("qi").inl_max.max().reindex(keys).fillna(0).to_numpy()
    evidence[:, new] = (pn >= 0.92) & (global_inliers < 5)
    best = mass.argmax(1)
    row = np.arange(len(keys))
    conf = mass[row, best]
    donor = (conf >= 0.84) & evidence[row, best] & (labels[best] == base[:, 0])
    sizes = np.bincount(groups)
    veto = 0
    supported = 0
    for group in np.flatnonzero(sizes > 1):
        members = np.flatnonzero(groups == group)
        strong = members[(conf[members] >= 0.75) & (best[members] != other)]
        if len(np.unique(best[strong])) != 1:
            veto += 1
            continue
        for i in members:
            donors = members[donor[members] & (members != i)]
            if not len(donors):
                continue
            support = mass[donors].mean(0)
            winner = best[donors[0]]
            slots = np.flatnonzero(base[i] == labels[winner])
            supported += 1
            if len(slots) != 1 or slots[0] == 0 or mass[i, winner] < 0.06:
                continue
            j = int(slots[0])
            prev = names.get_loc(base[i, j - 1])
            mixed = 0.55 * mass[i] + 0.45 * support
            delta = mixed[winner] - mixed[prev]
            if delta > 0.10 and delta * (1 / j - 1 / (j + 1)) > 0.005:
                output[i, j - 1], output[i, j] = output[i, j], output[i, j - 1]
    return output, {
        "conflict_components": veto,
        "rows_with_independent_supported_donor": supported,
        "changed": int(np.any(output != base, axis=1).sum()),
        "top1_changed": int((output[:, 0] != base[:, 0]).sum()),
    }


def run(cache, records, head_oof, head_test):
    from pose_rank_pipeline import verify_submission
    from wildlife import DATA

    ref = reference_archives()["tail"]
    qi = pd.Index(ref["qi"])
    pred = ref["predictions"].copy()
    submitted = pd.read_csv(ROOT / "submission_v4_leopard_tail.csv").set_index("id")
    official = np.array(submitted.predictions.str.split().tolist())
    qtest = pd.Index(submitted.index)
    raw = pd.read_pickle(cache / "dec_val.pkl")
    inputs = {
        False: join_heads(head_oof, raw),
        True: join_heads(head_test, pd.read_pickle(cache / "dec_test.pkl")),
    }
    details = {}
    for sp, seed, keys, qids, a, b, score, groups, diag in records:
        is_test = seed == "test"
        ix = (qtest if is_test else qi).get_indexer(keys)
        target = official if is_test else pred
        if (ix < 0).any():
            raise ValueError("Missing reference rows")
        before = target[ix].copy()
        first = before[:, 0]
        discord = first[a] != first[b]
        touches_novel = (first[a] == "new_individual") | (first[b] == "new_individual")
        mixed_groups = np.unique(groups[a[discord]])
        possible = 0
        for group in mixed_groups:
            member = np.flatnonzero(groups == group)
            possible += int(np.isin(before[member, 1], np.unique(first[member])).sum())
        diag = {
            **diag,
            "discordant_top1_edges": int(discord.sum()),
            "discordant_known_known_edges": int((discord & ~touches_novel).sum()),
            "discordant_novel_known_edges": int((discord & touches_novel).sum()),
            "direct_disagreement_endpoints": int(len(np.unique(np.r_[a[discord], b[discord]]))),
            "rows_in_top1_mixed_components": int(np.isin(groups, mixed_groups).sum()),
            "rows_with_alternative_component_first_at_rank_two": possible,
        }
        target[ix], stats = pool(keys, groups, before, *inputs[is_test])
        details[f"{sp}_{seed}"] = {**diag, **stats}
    artifact = ROOT / "v7_mutual_cohort_oof.npz"
    np.savez_compressed(artifact, qi=ref["qi"], predictions=pred)
    report = compare_predictions(artifact, anchor="tail")
    report["graph"] = details
    submitted["predictions"] = [" ".join(z) for z in official]
    out = submitted.reset_index()
    base = DATA / "reid_student_data_main"
    verify_submission(out, pd.read_csv(base / "test.csv"), pd.read_csv(base / "train.csv"))
    path = ROOT / "v7_mutual_cohort_test.csv"
    source = ROOT / "submission_v4_leopard_tail.csv"
    distinct = not out.equals(pd.read_csv(source))
    if distinct:
        out.to_csv(path, index=False)
    report["official_csv"] = str(path.name) if distinct else None
    report["official"] = official_differences(path if distinct else source)
    (ROOT / "v7_mutual_cohort_results.json").write_text(json.dumps(report, indent=2) + "\n")
    print("tail", report["comparisons"]["tail"]["pooled_test_weighted"])
    print("actual changes", [(key, x["changed"], x["top1_changed"]) for key, x in details.items()])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--pool", action="store_true")
    cli.add_argument("--head-oof", type=Path, default=ROOT / "v7_hyena_head_oof.npz")
    cli.add_argument("--head-test", type=Path, default=ROOT / "v7_hyena_head_official.npz")
    args = cli.parse_args()
    records = episodes(args.cache)
    diag = {f"{sp}_{s}": d for sp, s, *_, d in records}
    (ROOT / "v7_mutual_cohort_edges.json").write_text(json.dumps(diag, indent=2) + "\n")
    print(
        [
            (k, v["accepted"], v["outside_old_candidate_links"], v["outside_old_verified_links"])
            for k, v in diag.items()
        ],
        flush=True,
    )
    if args.pool:
        run(args.cache, records, args.head_oof, args.head_test)
