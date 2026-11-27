"""Calibrate all retrieved leopard candidates, novelty and missing-known with a shared residual MLP."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import softmax

from v5_model_evaluation import reference_archives, compare_predictions
from wildlife import ROOT


NEW = "new_individual"
OTHER = "__other_known__"
DEV = ("44291", "51901", "6300")
STRESS = ("73991", "8881")
BATCH = 192


def design(q, table):
    q = q[q.sp.eq("leopard")].copy()
    v = table[table.sp.eq("leopard")].copy()
    assert q.index.is_unique and not v.duplicated(["qi", "cand"]).any()
    ix = q.index.get_indexer(v.qi)
    assert (ix >= 0).all() and np.array_equal(q.qid.to_numpy()[ix], v.qid)
    slot = v.groupby("qi", sort=False).cumcount().to_numpy()
    lengths = np.bincount(ix, minlength=len(q))
    assert np.all(lengths >= 1)
    k = int(lengths.max()) + 2
    valid = np.zeros((len(q), k), bool)
    valid[ix, slot] = True
    valid[:, -2:] = True
    names = np.full(valid.shape, "", dtype="U32")
    names[ix, slot] = v.cand.to_numpy(str)
    names[:, -2] = NEW
    names[:, -1] = OTHER

    flags = [
        "vp_same",
        "vp_opp",
        "qq_agree",
        "sh_p_rel",
        "sim",
        "sim2",
        "cent",
        "gap",
        "s_wccn",
        "s_wccn_gap",
        "s_cop",
        "s_cop_gap",
        "s_copfull",
        "s_copfull_gap",
        "mlp_p",
        "mlp_p_gap",
    ]
    counts = [
        "inl_max",
        "inl_sum",
        "inl_first",
        "good_max",
        "inl_n8",
        "n_checked",
        "ngal",
        "lk_inl",
        "lk_min",
    ]
    ranks = [
        "rank",
        "s_wccn_rk",
        "s_cop_rk",
        "s_copfull_rk",
        "mlp_rank",
        "inl_rank",
        "sh_prank",
        "sh_brank",
    ]
    raw = v[flags].to_numpy(np.float32)
    count = np.log1p(v[counts].clip(lower=0).to_numpy(np.float32))
    rank = 1 / (1 + v[ranks].fillna(500).clip(lower=0).to_numpy(np.float32))
    known = np.column_stack([raw, count, rank])
    known = np.nan_to_num(known, nan=-0.02)
    context = q[
        [
            "sh_pnew",
            "sh_pmaxk",
            "sh_newpos",
            "top1",
            "top2",
            "qq_max",
            "qq_gap",
            "mx_wccn",
            "mx_cop",
            "mx_copf",
            "mx_mlp",
        ]
    ].to_numpy(np.float32)
    context = np.column_stack(
        [
            context,
            np.log1p(
                q[["inl_q_max", "inl_second", "lk_n", "lk_qmax", "lk_max", "n_kp_q", "n_cands"]]
                .clip(lower=0)
                .to_numpy(np.float32)
            ),
        ]
    )
    prior = np.zeros(valid.shape, np.float32)
    supplied = v.sh_p.to_numpy(np.float32)
    missing = supplied <= 0
    # Reserve modest prior support for new candidates using their best raw gallery rank.
    floor = 0.03 * np.maximum.reduce([rank[:, i] for i in (0, 1, 2, 3, 4)])
    prior[ix, slot] = np.where(missing, np.maximum(floor, 0.0001), supplied)
    prior[:, -2] = np.maximum(q.sh_pnew.to_numpy(np.float32), 0.0003)
    accounted = np.bincount(ix, weights=supplied, minlength=len(q)) + q.sh_pnew.to_numpy()
    prior[:, -1] = np.maximum(1 - accounted, 0.001)
    prior /= prior.sum(axis=1, keepdims=True)
    offset = np.log(np.maximum(prior, 1e-9))

    d = known.shape[1]
    c = context.shape[1]
    X = np.zeros((*valid.shape, d + c + 5), np.float32)
    X[ix, slot, :d] = known
    X[:, :, d : d + c] = np.nan_to_num(context, nan=0.0)[:, None]
    X[:, :, -5] = offset
    X[ix, slot, -4] = missing
    X[ix, slot, -3] = 1.0
    X[:, -2, -2] = 1.0
    X[:, -1, -1] = 1.0
    truth = q.truth.to_numpy(str)
    hit = (names == truth[:, None]) & valid
    Y = np.where(hit.any(axis=1), hit.argmax(axis=1), k - 1)
    yidx = q.qidx.to_numpy(int)
    return SimpleNamespace(
        X=X,
        offset=offset,
        valid=valid,
        names=names,
        y=Y,
        qi=q.index.to_numpy(str),
        qid=q.qid.to_numpy(str),
        episode=q.split.to_numpy(str),
        qidx=yidx,
        fold=q.fold.to_numpy(int) if "fold" in q else np.full(len(q), -1),
        source_q=q.index,
        source_v=v.index,
        ix=ix,
        slot=slot,
    )


class Residual:
    def __init__(self, d, kind):
        self.kind = kind
        self.rng = np.random.default_rng(5091)
        self.w = [
            (self.rng.standard_normal((d, 32)) * np.sqrt(1 / d)).astype(np.float32),
            (self.rng.standard_normal((32, 16)) * np.sqrt(1 / 32)).astype(np.float32),
            np.zeros((16, 1), np.float32),
        ]
        self.b = [np.zeros(w.shape[1], np.float32) for w in self.w]

    def activate(self, x):
        return np.maximum(x, 0) if self.kind == "relu" else np.tanh(x)

    def forward(self, x):
        a = self.activate(x @ self.w[0] + self.b[0])
        b = self.activate(a @ self.w[1] + self.b[1])
        bounded = np.tanh((b @ self.w[2] + self.b[2]) / 3.0)
        return a, b, bounded

    def fit(self, data, idx):
        valid = data.valid[idx]
        inputs = data.X[idx][valid]
        self.mean = inputs.mean(0)
        self.std = np.maximum(inputs.std(0), 0.06)
        # The same photograph can map to different targets in other catalogs.
        # Balance its total contribution without deduplicating distinct gallery contexts.
        _, inverse, size = np.unique(data.qid[idx], return_inverse=True, return_counts=True)
        weights = (1 / size[inverse]).astype(np.float32)
        x = np.clip((data.X[idx] - self.mean) / self.std, -6.0, 6.0)
        offsets = data.offset[idx]
        target = data.y[idx]
        params = [*self.w, *self.b]
        mean, sq = [[np.zeros_like(p) for p in params] for _ in range(2)]
        step = 0
        for epoch in range(18):
            order = self.rng.permutation(len(idx))
            for start in range(0, len(idx), BATCH):
                chosen = order[start : start + BATCH]
                use = valid[chosen]
                row, slot = np.nonzero(use)
                batch = x[chosen][use]
                a, b, u = self.forward(batch)
                score = offsets[chosen].copy()
                score[~use] = -1e4
                score[row, slot] += 3 * u[:, 0]
                err = softmax(score, axis=1)
                err[np.arange(len(chosen)), target[chosen]] -= 1
                d3 = (err[row, slot] * weights[chosen[row]] / weights[chosen].sum())[:, None] * (
                    1 - u * u
                )
                d2 = (d3 @ self.w[2].T) * ((b > 0) if self.kind == "relu" else (1 - b * b))
                d1 = (d2 @ self.w[1].T) * ((a > 0) if self.kind == "relu" else (1 - a * a))
                grad = [
                    batch.T @ d1 + 0.0004 * self.w[0],
                    a.T @ d2 + 0.0004 * self.w[1],
                    b.T @ d3 + 0.0004 * self.w[2],
                    d1.sum(0),
                    d2.sum(0),
                    d3.sum(0),
                ]
                step += 1
                rate = 0.0014 if epoch < 12 else 0.0007
                for j, (p, g) in enumerate(zip(params, grad)):
                    mean[j] = 0.9 * mean[j] + 0.1 * g
                    sq[j] = 0.999 * sq[j] + 0.001 * g * g
                    p -= rate * (mean[j] / (1 - 0.9**step)) / (np.sqrt(sq[j] / (1 - 0.999**step)) + 1e-7)
        return self

    def predict(self, data, idx):
        use = data.valid[idx]
        x = np.clip((data.X[idx][use] - self.mean) / self.std, -6, 6)
        score = data.offset[idx].copy()
        score[use] += 3 * self.forward(x)[-1][:, 0]
        score[~use] = -1e4
        return softmax(score, axis=1)


def oof(data):
    p = np.zeros_like(data.offset)
    covered = np.zeros(len(p), bool)
    # The protected catalogs share a training population, so they can be scored together.
    for subset in (*DEV, "protected"):
        development = np.isin(data.episode, DEV) & (data.episode != subset)
        evaluating = np.isin(data.episode, STRESS) if subset == "protected" else data.episode == subset
        for fold in range(5):
            fitting = np.flatnonzero(development & (data.fold != fold))
            target = np.flatnonzero(evaluating & (data.fold == fold))
            assert not np.intersect1d(data.qid[fitting], data.qid[target]).size
            p[target] = np.mean(
                [
                    Residual(data.X.shape[-1], kind).fit(data, fitting).predict(data, target)
                    for kind in ("relu", "tanh")
                ],
                axis=0,
            )
            covered[target] = True
        print("Scored full candidate lists", subset, flush=True)
    assert covered.all() and np.allclose(p.sum(axis=1), 1.0)
    return p


def three_seed(cache_dir, q, table):
    pn = np.full(len(q), np.nan)
    pc = np.full(len(table), np.nan)
    for fold in range(5):
        with np.load(cache_dir / f"fold_{fold}_probabilities.npz") as data:
            a, b = data["query_rows"], data["candidate_rows"]
            assert np.all(q.fold.to_numpy()[a] == fold) and np.all(table.fold.to_numpy()[b] == fold)
            assert np.isnan(pn[a]).all() and np.isnan(pc[b]).all()
            pn[a], pc[b] = data["pn"], data["pc"]
    return pd.Series(pn, index=q.index), pd.Series(pc, index=table.index)


def full_head(data, pn, pc):
    pnew = pn.loc[data.source_q].to_numpy()
    known = pc.loc[data.source_v].to_numpy()
    assert np.isfinite(known).all() and np.isfinite(pnew).all()
    mass = np.zeros_like(data.offset)
    total = np.bincount(data.ix, weights=known, minlength=len(pnew))
    mass[data.ix, data.slot] = known * (1 - pnew[data.ix]) / np.maximum(total[data.ix], 1.0)
    mass[:, -2] = pnew
    mass[:, -1] = (1 - pnew) * np.maximum(1 - total, 0.0)
    assert np.allclose(mass.sum(axis=1), 1, atol=1e-5)
    return mass


def promote(data, raw, original, v3):
    decision = 0.5 * (raw + v3)
    row = np.arange(len(raw))
    proposed = raw.argmax(axis=1)
    winner = data.names[row, proposed]
    other_slot = data.valid.shape[1] - 1
    match = data.names == original[:, 0, None]
    incumbent = np.where(match.any(axis=1), match.argmax(axis=1), other_slot)
    change = (winner != original[:, 0]) & (proposed == v3.argmax(axis=1)) & (proposed != other_slot)
    change &= decision[row, proposed] - decision[row, incumbent] > 0.12
    result = original.copy()
    for i in np.flatnonzero(change):
        best = winner[i]
        result[i] = ([best] + [n for n in original[i] if n != best])[:5]
    return result, change


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache",
        type=Path,
        default=os.environ.get("WILDLIFE_WORK"),
        required="WILDLIFE_WORK" not in os.environ,
    )
    parser.add_argument("--folds", type=Path)
    parser.add_argument("--official-dir", type=Path)
    args = parser.parse_args()
    q, _, _, table = pd.read_pickle(args.cache / "dec_oof2.pkl")
    raw = design(q, table)
    if args.official_dir:
        from v4_decision_trials import official_inputs
        from v5_model_evaluation import official_differences

        output = args.official_dir
        paths = {name: output / f"submission_v5_leopard_posterior_{name}.csv" for name in ("v3", "tail")}
        if any(p.exists() for p in paths.values()):
            raise FileExistsError("Choose an output directory with no existing posterior candidate CSVs")
        existing = pd.read_csv(ROOT / "submission_v3_hyena_confidence.csv")
        qt, v = official_inputs(args.cache, existing, True)
        official = design(qt, v)
        train = np.flatnonzero(np.isin(raw.episode, DEV))
        query = np.arange(len(official.y))
        pr = np.mean(
            [
                Residual(raw.X.shape[-1], k).fit(raw, train).predict(official, query)
                for k in ("relu", "tanh")
            ],
            axis=0,
        )
        previous = full_head(official, qt.novelty, v.conditional)
        for name, source in (
            ("v3", existing),
            ("tail", pd.read_csv(ROOT / "submission_v4_leopard_tail.csv")),
        ):
            before = np.array(
                source.set_index("id").loc[official.qid, "predictions"].str.split().tolist(), dtype=str
            )
            revised, _ = promote(official, pr, before, previous)
            candidate = source.copy()
            override = pd.Series([" ".join(r) for r in revised], index=official.qid)
            candidate["predictions"] = candidate.id.map(override).fillna(candidate.predictions)
            candidate.to_csv(paths[name], index=False)
            print(name, official_differences(paths[name]), flush=True)
        return
    if args.folds is None:
        parser.error("--folds is required for three-seed out-of-fold probabilities")
    refs = reference_archives()
    full = full_head(raw, *three_seed(args.folds, q, table))
    del q, table
    pr = oof(raw)
    report = {}
    for name, reference in refs.items():
        idx = pd.Index(reference["qi"]).get_indexer(raw.qi)
        assert (idx >= 0).all() and np.array_equal(reference["qid"][idx], raw.qid)
        truth = reference["truth"][idx]
        contains = (raw.names == truth[:, None]).any(axis=1)
        assert np.array_equal(~contains, raw.y == raw.names.shape[1] - 1)
        assert np.array_equal(truth[contains], raw.names[np.flatnonzero(contains), raw.y[contains]])
        proposed, changed = promote(raw, pr, reference["predictions"][idx], full)
        output = ROOT / f"v5_leopard_posterior_{name}_predictions.npz"
        np.savez_compressed(output, qi=raw.qi, predictions=proposed)
        report[name] = compare_predictions(output, anchor=name)
        print(name, report[name]["comparisons"][name]["pooled_test_weighted"], flush=True)
    (ROOT / "v5_leopard_posterior_mlp_results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
