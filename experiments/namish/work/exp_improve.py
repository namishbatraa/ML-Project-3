"""Untried modifications of the v13 leopard decision layer, scored like the ablation:
leopard MAP@5 per test-like split vs the unchanged v13 layer (same data, identity-grouped folds, seeds 0-2).
Usage: python exp_improve.py [seed_offset]   (seed_offset=3 re-runs everything on fresh seeds 3-5)"""
import warnings; warnings.filterwarnings('ignore')
import sys, numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
import exp_ablate as A
from exp_decision4 import oof, P, R
from decision import decide, exp_ap, ap, NEW

off = int(sys.argv[1]) if len(sys.argv) > 1 else 0
V, q, QF2, CF2 = A.V, A.q, A.QF2, A.CF2
SEEDS = [off, off + 1, off + 2]


def run(qf=QF2, cf=CF2, params=P, rounds=R, seeds=SEEDS, rows=None):
    """OOF predictions averaged over seeds; rows=leopard-only training if requested."""
    pns, pcs = [], []
    for s in seeds:
        if rows is None:
            pn, pc = oof(V, q, qf, cf, s, params, rounds)
        else:
            qm = q.sp == rows; vm = V.sp == rows if 'sp' in V else V.qi.isin(q.index[qm])
            pn = np.full(len(q), np.nan); pc = np.full(len(V), np.nan)
            pn_, pc_ = oof(V[vm.values], q[qm.values], qf, cf, s, params, rounds)
            pn[qm.values] = pn_; pc[vm.values] = pc_
        pns.append(pn); pcs.append(pc)
    return np.mean(pns, 0), np.mean(pcs, 0)


def score(res):
    lq = q.sp == 'leopard'
    s = pd.Series([ap(res[i], t) if i in res else np.nan for i, t in zip(q.index, q.truth)], index=q.index)
    return s[lq].groupby(q.split[lq]).mean()


def calibrate_q(p, y, fold):
    """isotonic calibration, fitted on the other folds' out-of-fold predictions"""
    out = np.zeros_like(p)
    for k in np.unique(fold):
        m = fold == k
        out[m] = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(p[~m], y[~m]).predict(p[m])
    return out


def decide_sort(pnd, pc, margin=0.05):
    """add the expected-AP-optimal list (all candidates + new sorted by probability) to v13's variants"""
    Vv = V.assign(pc=pc); res = {}
    for qi, g in Vv.groupby('qi'):
        p = pnd[qi]; s = g.pc.values; s = s / max(s.sum(), 1.)
        pk = dict(zip(g.cand, (1 - p) * s)); c = g.cand.values[np.argmax(s)]
        b = list(q.at[qi, 'before'])
        allp = {**{x: pk.get(x, 0.) for x in b if x != NEW}, **pk, NEW: p}
        vs = [b, ([c, NEW] + [x for x in b if x not in (c, NEW)])[:5], ([NEW] + [x for x in b if x != NEW])[:5],
              sorted(allp, key=lambda x: -allp[x])[:5]]
        e0 = exp_ap(b, p, pk); best, eb = b, e0
        for v in vs:
            e = exp_ap(v, p, pk)
            if e > eb: best, eb = v, e
        res[qi] = best if eb - e0 > margin else b
    return res


rows = []


def report(name, ps, full):
    d = ps - full
    rows.append((name, d.mean(), (d > 0).sum()))
    print(f'{name:34s} leopard {ps.mean():.4f}  vs v13 layer {d.mean():+.4f}  better {(d>0).sum()}/5  '
          f'worst {d.min():+.4f}', flush=True)


pn0, pc0 = run()
pnd0 = dict(zip(q.index, pn0))
full = score(decide(q, V, pnd0, pc0, 0.05))
print(f'seeds {SEEDS}: v13 layer leopard {full.mean():.4f}', flush=True)

# 1. probability calibration (the decision is an expected-AP comparison, so it relies on calibrated P)
y = (q.truth == NEW).astype(int).values
pn_cal = calibrate_q(pn0, y, q.fold.values)
report('MODIFY: calibrate P(new)', score(decide(q, V, dict(zip(q.index, pn_cal)), pc0, 0.05)), full)
yv = V.y.values.astype(int); kn = (V.truth != NEW).values
pc_cal = pc0.copy()
for k in np.unique(V.fold.values):
    m = V.fold.values == k
    pc_cal[m] = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(pc0[~m & kn], yv[~m & kn]).predict(pc0[m])
report('MODIFY: calibrate P(new) + P(animal)', score(decide(q, V, dict(zip(q.index, pn_cal)), pc_cal, 0.05)), full)

# 2. expected-AP-optimal re-sort as an extra variant
report('ADD: optimal re-sort variant', score(decide_sort(pnd0, pc0)), full)

# 3. margin chosen by nested selection (pick on 4 leopard splits, score the 5th)
M = [0.02, 0.03, 0.05, 0.08, 0.12]
per = {m: score(decide(q, V, pnd0, pc0, m)) for m in M}
for m in M: print(f'   margin {m:.2f}: leopard {per[m].mean():.4f} ({(per[m]-full).mean():+.4f})', flush=True)
sp = full.index; nested = pd.Series(index=sp, dtype=float)
for s in sp:
    others = [x for x in sp if x != s]
    mbest = max(M, key=lambda m: per[m][others].mean()); nested[s] = per[mbest][s]
report('MODIFY: margin by nested selection', nested, full)

# 4. leopard-only models instead of one joint hyena+leopard model
pnL, pcL = run(qf=[c for c in QF2 if c != 'is_hy'], cf=[c for c in CF2 if c != 'is_hy'], rows='leopard')
lm = (q.sp == 'leopard').values
pnd = dict(zip(q.index[lm], pnL[lm]))
qL = q[lm]; VL = V[V.qi.isin(qL.index)]
report('MODIFY: leopard-only training', score(decide(qL, VL, pnd, pcL[V.qi.isin(qL.index).values], 0.05)), full)

# 5. hyper-parameters (one step smaller / larger / slower)
for name, pp, rr in [('MODIFY: smaller trees', dict(P, num_leaves=15, min_data_in_leaf=80), R),
                     ('MODIFY: larger trees', dict(P, num_leaves=63, min_data_in_leaf=20), R),
                     ('MODIFY: lr 0.015 x 1000 rounds', dict(P, learning_rate=0.015), 1000)]:
    pn, pc = run(params=pp, rounds=rr)
    report(name, score(decide(q, V, dict(zip(q.index, pn)), pc, 0.05)), full)

# 6. more seeds (variance reduction only)
pnS, pcS = run(seeds=list(range(off, off + 10)))
report('MODIFY: 10 seeds instead of 3', score(decide(q, V, dict(zip(q.index, pnS)), pcS, 0.05)), full)
