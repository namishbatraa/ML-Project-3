"""Estimate a leopard query cohort's novelty prevalence from unlabeled match evidence.

Validation uses fixed historical development episodes and disjoint outer/inner animal
folds. Probability adjustment is limited to concordant first/second novelty decisions.
"""

import argparse
import json
import pickle
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from v4_paired_evaluation import BASELINE, NOVEL, as_archive
from wildlife import ROOT

DEVELOPMENT = (44291, 51901, 6300)
RECIPE = (
    "5 outer identity folds, leave target episode out, 3 inner identity folds; "
    "logistic C=.5, equal episode means, soft adjusted count, minimum separation .12, "
    "prevalence bounds .03/.85, half log odds shift capped at +/-.40, "
    "only concordant first/second novel-known switches with corrected expected RR advantage >.01"
)


def folds(animals, n, prefix=""):
    return np.array([zlib.crc32(f"{prefix}{animal}".encode()) % n for animal in animals])


def features(queries):
    direct = queries[["top1", "top2", "qq_max", "qq_nb_top"]].to_numpy(float)
    gap = direct[:, 0] - direct[:, 1]
    counts = queries[["inl_q_max", "inl_second", "n_kp_q"]].to_numpy(float)
    x = np.column_stack([direct, gap, np.log1p(np.maximum(counts, 0.0))])
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite raw descriptor or geometry evidence")
    return x


def episode_weights(seeds):
    _, group, n = np.unique(seeds, return_inverse=True, return_counts=True)
    return len(seeds) / (len(n) * n[group])


def estimate_shift(development, population):
    """Use labeled source queries and raw evidence only for the unlabelled target population."""
    y = development.truth.eq(NOVEL).to_numpy()
    episode = development.split.to_numpy()
    weights = episode_weights(episode)
    prior = np.average(y, weights=weights)
    if not 0 < prior < 1:
        raise ValueError("Source requires both known and novel examples")
    source = features(development)
    target = features(population)
    inner = folds(development.identity.to_numpy(), 3, "prior-calibration|")
    estimates = []
    for part in range(3):
        fit = inner != part
        calibration = ~fit
        if np.unique(y[fit]).size < 2 or np.unique(y[calibration]).size < 2:
            estimates.append(prior)
            continue
        fit_weights = episode_weights(episode[fit])
        scaler = StandardScaler().fit(source[fit], sample_weight=fit_weights)
        model = LogisticRegression(C=0.5, max_iter=400).fit(
            scaler.transform(source[fit]), y[fit], sample_weight=fit_weights
        )
        observed = model.predict_proba(scaler.transform(source[calibration]))[:, 1]
        calibration_weights = episode_weights(episode[calibration])
        positive = y[calibration]
        known_mean = np.average(observed[~positive], weights=calibration_weights[~positive])
        novel_mean = np.average(observed[positive], weights=calibration_weights[positive])
        if novel_mean - known_mean < 0.12:
            estimates.append(prior)
            continue
        population_mean = model.predict_proba(scaler.transform(target))[:, 1].mean()
        estimates.append(np.clip((population_mean - known_mean) / (novel_mean - known_mean), 0.03, 0.85))
    estimate = np.mean(estimates)
    shift = np.clip(0.5 * (logit(estimate) - logit(prior)), -0.4, 0.4)
    return {
        "source": float(prior),
        "estimated": float(estimate),
        "applied": float(expit(logit(prior) + shift)),
        "log_odds_shift": float(shift),
        "population": len(population),
    }


def revise_ranks(rankings, p_novel, p_known, shift):
    """p_known is P(candidate | known), for the known candidate in positions one/two."""
    output = np.asarray(rankings).copy()
    if len(output) != len(p_novel) or len(output) != len(p_known) or output.shape[1:] != (5,):
        raise ValueError("Misaligned novelty adjustment probabilities")
    if not np.isfinite(p_novel).all() or not np.isfinite(p_known).all():
        raise ValueError("Invalid V3 probabilities")
    novel_first = output[:, 0] == NOVEL
    eligible = novel_first | (output[:, 1] == NOVEL)
    direction = np.where(novel_first, 1.0, -1.0)
    original_margin = p_novel - (1.0 - p_novel) * p_known
    revised_p = expit(logit(np.clip(p_novel, 1e-12, 1 - 1e-12)) + shift)
    revised_margin = revised_p - (1.0 - revised_p) * p_known
    switch = eligible & (direction * original_margin > 0) & (-0.5 * direction * revised_margin > 0.01)
    output[switch, :2] = output[switch, 1::-1]
    return output


def known_second_probability(queries, table, pc, rankings):
    """Align the official V3 per-candidate conditional, including its normalization."""
    if len(table) != len(pc) or table.duplicated(["qi", "cand"]).any():
        raise ValueError("Invalid V3 candidate keys")
    probability = pd.DataFrame({"qi": table.qi.to_numpy(), "cand": table.cand.to_numpy(), "pc": pc})
    denominator = probability.groupby("qi", sort=False).pc.transform("sum").clip(lower=1.0)
    probability["conditional"] = probability.pc / denominator
    known = np.where(rankings[:, 0] == NOVEL, rankings[:, 1], rankings[:, 0])
    lookup = pd.MultiIndex.from_arrays((queries.index, known), names=["qi", "cand"])
    joined = probability.set_index(["qi", "cand"]).conditional.reindex(lookup)
    if not queries.index.isin(probability.qi.unique()).all():
        raise ValueError("Missing V3 query probability group")
    # V3 expected AP gives zero mass to incumbent labels absent from its candidate table.
    return joined.fillna(0.).to_numpy()


def predict_leopard(development, population, rankings, pn, candidate_table, pc):
    """Official inference. Inputs are leopard rows only, in population.index order.

    development has V3 raw query fields+split+identity+truth. population needs only
    raw query fields and unique query keys as its index. pn is key-indexed (dict or
    Series); pc is a positional array aligned to candidate_table. No test labels used.
    """
    if not population.index.is_unique or len(population) != len(rankings):
        raise ValueError("Invalid target rows")
    if ("sp" in population and not population.sp.eq("leopard").all()) or not development.sp.eq(
        "leopard"
    ).all():
        raise ValueError("Only leopard cases permitted")
    development = development[development.split.astype(int).isin(DEVELOPMENT)]
    shift = estimate_shift(development, population)
    novel_p = pd.Series(pn).reindex(population.index).to_numpy(float)
    known_p = known_second_probability(population, candidate_table, pc, np.asarray(rankings))
    return revise_ranks(rankings, novel_p, known_p, shift["log_odds_shift"]), shift


def run(oof_path, baseline, output):
    reference = as_archive(baseline)
    with Path(oof_path).open("rb") as source:
        queries, pn, pc, candidates = pickle.load(source)
    keys = pd.Index(reference["qi"])
    if not keys.equals(queries.index):
        raise ValueError("OOF and V3 replay query order differ")
    rankings = reference["predictions"].copy()
    leopard = queries.sp.eq("leopard").to_numpy()
    q = queries.loc[leopard].copy()
    q["split"] = q.split.astype(int)
    q["identity"] = reference["identity"][leopard]
    outer = folds(q.identity, 5)
    if not np.array_equal(q.fold.to_numpy(int), outer):
        raise ValueError("Outer partitions differ from saved V3 animal folds")
    pmask = candidates.sp.eq("leopard").to_numpy()
    original = rankings[leopard]
    revised = original.copy()
    p_new = pd.Series(pn).reindex(q.index).to_numpy(float)
    p_known = known_second_probability(q, candidates.loc[pmask], pc[pmask], original)
    meta = {}
    for seed in sorted(q.split.unique()):
        episode = q.split.eq(seed).to_numpy()
        historical = q.split.isin(DEVELOPMENT).to_numpy() & ~episode
        estimates = []
        for fold in np.unique(outer):
            count = (outer == fold) & episode
            if not count.any():
                continue
            train = (outer != fold) & historical
            if set(q.identity[train]) & set(q.identity[count]):
                raise ValueError("Outer identity contamination")
            estimated = estimate_shift(q.loc[train], q.loc[count])
            estimates.append(estimated)
            revised[count] = revise_ranks(
                original[count], p_new[count], p_known[count], estimated["log_odds_shift"]
            )
        weights = [e["population"] for e in estimates]
        meta[int(seed)] = {
            k: float(np.average([e[k] for e in estimates], weights=weights))
            for k in ("source", "estimated", "applied", "log_odds_shift")
        }
    rankings[leopard] = revised
    np.savez_compressed(output, qi=reference["qi"], predictions=rankings)
    # Outcome inspection is performed only after predictions for every species/episode are frozen.
    for seed, stats in meta.items():
        stats["observed"] = float(q.loc[q.split.eq(seed), "truth"].eq(NOVEL).mean())
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof", required=True, type=Path)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--output", type=Path, default=ROOT / "v4_prevalence_predictions.npz")
    args = parser.parse_args()
    print(RECIPE, flush=True)
    diagnostics = json.dumps(run(args.oof, args.baseline, args.output), indent=2)
    args.output.with_suffix(".calibration.json").write_text(diagnostics + "\n")
    print(diagnostics)
