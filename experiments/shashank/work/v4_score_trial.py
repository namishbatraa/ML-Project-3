"""Score a fixed intervention by query key, leaving other species at their V3 ranks."""
import argparse
import json
from pathlib import Path

import numpy as np

from v4_paired_evaluation import BASELINE, as_archive, evaluate


def compare(path, baseline_path=BASELINE):
    ref = as_archive(baseline_path)
    candidate = as_archive(path)
    keys = list(map(str, ref["qi"]))
    positions = {key: i for i, key in enumerate(keys)}
    changed_species_keys = [key for key, sp in zip(keys, ref["sp"]) if sp == "leopard"]
    proposed = candidate["qi"].astype(str).tolist()
    if len(proposed) != len(set(proposed)) or set(proposed) not in (set(changed_species_keys), set(keys)):
        raise ValueError("Expected a complete keyed leopard or all-species prediction matrix")
    if candidate["predictions"].shape != (len(proposed), 5):
        raise ValueError("Each supplied query must have five ranks")
    width = max(ref["predictions"].astype(str).dtype.itemsize, candidate["predictions"].astype(str).dtype.itemsize) // 4
    order = ref["predictions"].astype(f"U{width}", copy=True)
    order[[positions[i] for i in proposed]] = candidate["predictions"]
    report = evaluate(ref, order)
    old = ref["predictions"]
    y = ref["truth"]
    reward = 1. / np.arange(1, 6)
    difference = ((order == y[:, None]).astype(float) - (old == y[:, None])) @ reward
    leopard = ref["sp"] == "leopard"
    report["leopard_error_slices"] = {}
    for name, select in {"genuinely_novel": y == "new_individual",
                         "known_with_v3_novel_first": (y != "new_individual") & (old[:, 0] == "new_individual"),
                         "known_with_v3_known_first": (y != "new_individual") & (old[:, 0] != "new_individual")}.items():
        take = select & leopard
        report["leopard_error_slices"][name] = {
            "appearances": int(take.sum()), "credit_gained": float(difference[take].sum()),
            "helped": int((difference[take] > 0).sum()), "hurt": int((difference[take] < 0).sum())}
    species_weight = report["species_weights"]["leopard"]
    other_delta = sum(weight * report["species"][species]["delta"]
                      for species, weight in report["species_weights"].items() if species != "leopard")
    stress = {}
    for factor in (.5, 1., 2.):
        values = []
        for seed in np.unique(ref["split"][leopard]):
            take = leopard & (ref["split"] == seed)
            weights = np.where(y[take] == "new_individual", factor, 1.)
            values.append(np.average(difference[take], weights=weights))
        stress[str(factor)] = float(other_delta + species_weight * np.mean(values))
    report["overall_delta_if_leopard_novelty_odds_scaled"] = stress
    pooled = report["pooled_test_weighted"]
    checks = report["historical_checks"].values()
    report["promote"] = bool(pooled["delta_ci99"][0] > 0 and all(s["delta"] > 0 for s in checks))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    args = parser.parse_args()
    report = compare(args.predictions, args.baseline)
    destination = args.predictions.with_suffix(".json")
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("pooled_test_weighted", "historical_checks", "promote")}))
