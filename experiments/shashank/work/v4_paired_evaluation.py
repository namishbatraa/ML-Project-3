"""Rebuild the V3 validation reference and compare aligned, five-label rankings.

python v4_paired_evaluation.py --oof /path/to/trusted/V3/cache/dec_oof2.pkl
WILDLIFE_DATA_DIR follows wildlife.py. Use a pickle only from the local V3 run.
"""

import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from wildlife import ROOT, load


BASELINE = ROOT / "v4_baseline_oof.npz"
NOVEL = "new_individual"
CHECKS = {"73991": {"hyena": 73991, "leopard": 73991}, "69761_8881": {"hyena": 69761, "leopard": 8881}}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def leopard_decision(before, candidates, candidate_prob, novel_prob):
    """V3/decision.py's fixed .05 expected-reciprocal-rank action."""
    known_mass = (1 - novel_prob) * candidate_prob / max(candidate_prob.sum(), 1.0)
    probs = dict(zip(candidates, known_mass))
    probs[NOVEL] = novel_prob
    best_known = candidates[candidate_prob.argmax()]
    proposals = [
        before,
        [best_known, NOVEL] + [x for x in before if x not in (best_known, NOVEL)],
        [NOVEL] + [x for x in before if x != NOVEL],
    ]
    expected = [sum(probs.get(x, 0.0) / i for i, x in enumerate(row[:5], 1)) for row in proposals]
    best = int(np.argmax(expected))
    return proposals[best][:5] if expected[best] - expected[0] > 0.05 else before


def build_baseline(oof_path, output=BASELINE):
    from cohort_mass_transport import build, estimate, revise
    from sift_query_links import catalog_split

    train, test, frame, features = load()
    require(
        train.id.is_unique and not train[["id", "species", "identity"]].isna().any().any(),
        "Invalid training IDs",
    )
    with Path(oof_path).open("rb") as source:
        queries, novel_prob, candidate_prob, candidates = pickle.load(source)
    require(len(queries) == 11312 and queries.index.is_unique, "Unexpected V3 query table")
    require(
        len(candidates) == len(candidate_prob) and not candidates.duplicated(["qi", "cand"]).any(),
        "Invalid V3 candidate table",
    )
    require(set(queries.index) == set(novel_prob) == set(candidates.qi), "Incomplete V3 probabilities")
    ids = queries.qidx.to_numpy(int)
    require(np.all((ids >= 0) & (ids < len(train))), "Query index outside train")
    joined = train.iloc[ids]
    require(
        np.array_equal(joined.id, queries.qid) and np.array_equal(joined.species, queries.sp),
        "Query indices disagree with training metadata",
    )
    lookup = queries.index.get_indexer(candidates.qi)
    for col in ("qid", "qidx", "sp", "truth", "split"):
        require(
            np.array_equal(queries[col].to_numpy()[lookup], candidates[col]),
            f"Candidate query join failed for {col}",
        )
    require(
        np.isfinite(candidate_prob).all() and np.isfinite(list(novel_prob.values())).all(),
        "Nonfinite model probabilities",
    )
    base = np.array(queries.before.tolist(), dtype=str)
    rankings = base.copy()
    for key, positions in candidates.groupby("qi", sort=False).indices.items():
        i = queries.index.get_loc(key)
        if queries.sp.iat[i] == "leopard":
            names = candidates.cand.to_numpy()[positions]
            rankings[i] = leopard_decision(
                base[i].tolist(), names, candidate_prob[positions], novel_prob[key]
            )
    masks, names = [], []
    curated = pd.read_csv(ROOT / "submission_v3_hyena_confidence.csv").set_index("id").predictions

    def hyena_ranks(seed):
        data = build(train, frame, features, "hyena", seed)
        revised = revise(
            data, estimate(data, "catalog", 0.22, confidence_weight=0.25), 0.75, 0.04, "joint"
        )
        return data, revised

    for (sp, split), positions in queries.groupby(["sp", "split"]).indices.items():
        gallery, query = catalog_split(train, frame, sp, int(split))
        require(
            set(query) == set(ids[positions]) and len(query) == len(positions),
            "Episode query join failed",
        )
        known_names = np.unique(train.identity.to_numpy()[gallery]).astype(str)
        true_ids = joined.identity.to_numpy()[positions]
        truth = np.where(np.isin(true_ids, known_names), true_ids, NOVEL)
        require(
            np.array_equal(truth, queries.truth.to_numpy()[positions]),
            "Gallery disagrees with open-set truth",
        )
        labels = np.r_[known_names, np.asarray([NOVEL])]
        masks.extend([f"{sp}_{split}"] * len(labels))
        names.extend(labels)
        if sp == "hyena":
            data, predictions = hyena_ranks(int(split))
            take = pd.Index(data[2]).get_indexer(ids[positions])
            require(np.all(take >= 0), "Missing hyena query")
            require(
                np.array_equal(data[0].before[take], base[positions]),
                "Hyena pre-transport ranking mismatch",
            )
            rankings[positions] = predictions[take]
    official, replay = hyena_ranks("test")
    official_ids = frame.iloc[official[2]].id.to_numpy()
    require(
        np.array_equal(curated.loc[official_ids], [" ".join(row) for row in replay]),
        "Official hyena replay mismatch",
    )
    species, counts = np.unique(test.species, return_counts=True)
    result = dict(
        qi=np.asarray(queries.index, dtype=str),
        qid=queries.qid.to_numpy(str),
        qidx=ids,
        identity=joined.identity.to_numpy(str),
        truth=queries.truth.to_numpy(str),
        sp=queries.sp.to_numpy(str),
        split=queries.split.to_numpy(int),
        predictions=rankings,
        test_species=species.astype(str),
        test_counts=counts,
        gallery_episode=np.array(masks),
        gallery_label=np.array(names),
    )
    check_reference(result)
    np.savez_compressed(output, **result)
    return result


def as_archive(value):
    if isinstance(value, (Path, str)):
        with np.load(value, allow_pickle=False) as data:
            return dict(data)
    return value


def validate_order(data, order):
    require(
        order.shape == (len(data["qi"]), 5) and order.dtype.kind in "UO",
        "Expected an aligned n-by-five string array",
    )
    require(
        not (np.sort(order, axis=1)[:, 1:] == np.sort(order, axis=1)[:, :-1]).any(),
        "Duplicate prediction within a row",
    )
    for sp, seed in set(zip(data["sp"], data["split"])):
        scope = (data["sp"] == sp) & (data["split"] == seed)
        valid = data["gallery_label"][data["gallery_episode"] == f"{sp}_{seed}"]
        require(np.isin(order[scope], valid).all(), f"Invalid gallery identity for {sp}/{seed}")


def check_reference(data):
    n = len(data["qi"])
    for key in ("qid", "truth", "sp", "split", "identity", "qidx"):
        require(data[key].shape == (n,), f"Invalid column {key}")
    require(
        len(np.unique(data["qi"])) == n and len(set(zip(data["sp"], data["split"], data["qid"]))) == n,
        "Duplicate episode query",
    )
    require(
        np.all((data["truth"] == NOVEL) | (data["truth"] == data["identity"])), "Invalid query target"
    )
    unique = pd.DataFrame({k: data[k] for k in ("qid", "qidx", "sp", "identity")}).drop_duplicates()
    require(
        unique.qid.is_unique and unique.qidx.is_unique, "Inconsistent metadata for repeated sightings"
    )
    require(
        np.all(data["test_counts"] > 0) and set(data["test_species"]) == set(data["sp"]),
        "Invalid test species counts",
    )
    validate_order(data, data["predictions"])


def evaluate(baseline, predictions, *, draws=4000, seed=347219):
    """Compare a matrix in reference qi order, or supply {qi, predictions} to join by key.

    The headline weights each historical episode equally within species, then uses
    test.csv species proportions. All appearances of one animal are resampled
    together across episodes for percentile bootstrap intervals on the MAP delta.
    """
    data = as_archive(baseline)
    check_reference(data)
    base = data["predictions"]
    if not isinstance(predictions, (list, tuple, np.ndarray)):
        artifact = as_archive(predictions)
        keys = pd.Index(artifact["qi"])
        require(
            keys.is_unique and len(keys) == len(data["qi"]), "Duplicate or missing candidate query keys"
        )
        index = keys.get_indexer(data["qi"])
        require(np.all(index >= 0), "Candidate query keys disagree with reference")
        for field in ("qid", "identity", "sp", "split", "truth"):
            if field in artifact:
                require(
                    np.array_equal(data[field], artifact[field][index]),
                    f"Candidate metadata mismatch: {field}",
                )
        predictions = artifact["predictions"][index]
    new = np.asarray(predictions)
    validate_order(data, new)
    reward = 1 / np.arange(1.0, 6.0)
    target = data["truth"][:, None]
    old_ap = (base == target) @ reward
    new_ap = (new == target) @ reward
    change = new_ap - old_ap
    rank_changes = np.any(new != base, axis=1)
    require(draws >= 100, "Use at least 100 bootstrap draws")
    rng = np.random.default_rng(seed)
    shares = dict(zip(data["test_species"], data["test_counts"] / data["test_counts"].sum()))
    rows = {}
    boots = {}
    report = {"species": {}, "per_split": {}, "historical_checks": {}}
    for sp in sorted(shares):
        row = np.flatnonzero(data["sp"] == sp)
        labels, classes = np.unique(data["identity"][row], return_inverse=True)
        group_draw = rng.multinomial(len(labels), np.full(len(labels), 1.0 / len(labels)), draws)
        for split in np.unique(data["split"][row]):
            local = data["split"][row] == split
            take = row[local]
            key = (sp, int(split))
            rows[key] = take
            n = np.bincount(classes[local], minlength=len(labels))
            diff = np.bincount(classes[local], weights=change[take], minlength=len(labels))
            denominator = group_draw @ n
            boots[key] = np.divide(
                group_draw @ diff, denominator, out=np.full(draws, np.nan), where=denominator > 0
            )

    def summary(mixture):
        selected = np.concatenate([rows[k] for k in mixture])
        b = sum(w * old_ap[rows[k]].mean() for k, w in mixture.items())
        c = sum(w * new_ap[rows[k]].mean() for k, w in mixture.items())
        boot = sum(w * boots[k] for k, w in mixture.items())
        interval = np.nanquantile(boot, [0.005, 0.025, 0.975, 0.995]).tolist()
        return dict(
            rows=len(selected),
            unique_sightings=len(np.unique(data["qid"][selected])),
            identities=len(set(zip(data["sp"][selected], data["identity"][selected]))),
            baseline=float(b),
            candidate=float(c),
            delta=float(c - b),
            delta_ci95=interval[1:3],
            delta_ci99=[interval[0], interval[3]],
            changed=int(rank_changes[selected].sum()),
            top1_changed=int((base[selected, 0] != new[selected, 0]).sum()),
            correct=int((change[selected] > 0).sum()),
            worse=int((change[selected] < 0).sum()),
            correct_top1_before=int((old_ap[selected] == 1).sum()),
            correct_top1_after=int((new_ap[selected] == 1).sum()),
        )

    def mixture(species_weights, row_weighted=False):
        result = {}
        for sp, w in species_weights.items():
            keys = [k for k in rows if k[0] == sp]
            sizes = np.array([len(rows[k]) if row_weighted else 1 for k in keys])
            result.update(zip(keys, w * sizes / sizes.sum()))
        return result

    for key in rows:
        report["per_split"][f"{key[0]}_{key[1]}"] = summary({key: 1.0})
    for sp in shares:
        report["species"][sp] = summary(mixture({sp: 1.0}))
    report["pooled_test_weighted"] = summary(mixture(shares))
    report["pooled_test_weighted_by_rows"] = summary(mixture(shares, True))
    report["pooled_equal_species"] = summary(mixture({s: 1 / len(shares) for s in shares}))
    for name, chosen in CHECKS.items():
        report["historical_checks"][name] = summary(
            {(sp, split): shares[sp] for sp, split in chosen.items()}
        )
    report["species_weights"] = {sp: float(w) for sp, w in shares.items()}
    report["bootstrap"] = {
        "draws": draws,
        "seed": seed,
        "unit": "animal identity, stratified by species across all episodes",
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--oof", type=Path, default=Path(os.getenv("WILDLIFE_WORK", "work_cache")) / "dec_oof2.pkl"
    )
    parser.add_argument("--output", type=Path, default=BASELINE)
    args = parser.parse_args()
    ref = build_baseline(args.oof, args.output)
    print(json.dumps(evaluate(ref, ref["predictions"])["pooled_test_weighted"], indent=2))
