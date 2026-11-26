"""Ablation on top of v30: remove one feature group at a time (both models), v30 rules, both species.
MAP@5 change per test-like split vs v30 on the same seeds. Usage: python exp_ablate30.py s0 [group ...]"""
import warnings; warnings.filterwarnings('ignore')
import sys, numpy as np, pandas as pd
import exp_ablate as A
import exp_improve2 as E
from exp_decision4 import oof, R
from decision import ap

V, q, QF2, CF2 = A.V, A.q, A.QF2, A.CF2
P30 = dict(E.P, num_leaves=15, min_data_in_leaf=80)
before = {i: list(b)[:5] for i, b in zip(q.index, q.before)}
isL = dict(zip(q.index, q.sp == 'leopard'))
s0 = int(sys.argv[1]); SEEDS = [s0, s0 + 1, s0 + 2]
groups = sys.argv[2:] or list(A.G)


def run(qf, cf):
    r = [oof(V, q, qf, cf, s, P30, R) for s in SEEDS]
    return np.mean([x[0] for x in r], 0), np.mean([x[1] for x in r], 0)


def build(pn, pc):
    lay = E.reorder_known(A.decide_opts(pn, pc, allow_new=False), pc); hy = E.reorder_known(before, pc)
    return {i: (lay[i] if isL[i] else hy[i]) for i in q.index}


def score(res, sp):
    d = q[q.sp == sp]
    return pd.Series([ap(res[i], t) for i, t in zip(d.index, d.truth)], index=d.index).groupby(d.split).mean()


ref = build(*run(QF2, CF2))
print(f'seeds {SEEDS}: v30 leopard {score(ref,"leopard").mean():.4f} hyena {score(ref,"hyena").mean():.4f}', flush=True)
for g in groups:
    drop = set(A.G[g])
    res = build(*run([c for c in QF2 if c not in drop], [c for c in CF2 if c not in drop]))
    out = []
    for sp in ('leopard', 'hyena'):
        d = score(res, sp) - score(ref, sp)
        out.append(f'{sp[:3]} {d.mean():+.4f} {(d>0).sum()}/5 w{d.min():+.4f}')
    print(f'   remove {g:16s} ' + ' | '.join(out), flush=True)
