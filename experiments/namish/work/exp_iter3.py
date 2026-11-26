"""Round 3: untried changes on top of v30, both species, MAP@5 per test-like split vs v30 on the same seeds.
v30 = P_V30 trees; leopards: layer without new-first + re-order known; hyenas: re-order known only."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import exp_ablate as A
import exp_improve2 as E
from decision import exp_ap, ap, NEW

V, q = A.V, A.q
P30 = dict(E.P, num_leaves=15, min_data_in_leaf=80)
before = {i: list(b)[:5] for i, b in zip(q.index, q.before)}
isL = dict(zip(q.index, q.sp == 'leopard'))


def score(res, sp):
    d = q[q.sp == sp]
    return pd.Series([ap(res[i], t) for i, t in zip(d.index, d.truth)], index=d.index).groupby(d.split).mean()


def decide_down(pn, pc, margin=0.05, allow_new=False):
    """v30's leopard layer plus one extra variant: move new_individual down one slot"""
    Vv = V.assign(pc=pc); res = {}; pnd = dict(zip(q.index, pn))
    for qi, g in Vv.groupby('qi'):
        p = pnd[qi]; s = g.pc.values; s = s / max(s.sum(), 1.)
        pk = dict(zip(g.cand, (1 - p) * s)); c = g.cand.values[np.argmax(s)]
        b = before[qi]; vs = [b, ([c, NEW] + [x for x in b if x not in (c, NEW)])[:5]]
        if NEW in b and b.index(NEW) < 4:
            j = b.index(NEW); d = list(b); d[j], d[j + 1] = d[j + 1], d[j]; vs.append(d)
        if allow_new: vs.append(([NEW] + [x for x in b if x != NEW])[:5])
        e0 = exp_ap(b, p, pk); best, eb = b, e0
        for v in vs:
            e = exp_ap(v, p, pk)
            if e > eb: best, eb = v, e
        res[qi] = best if eb - e0 > margin else b
    return res


def build(pn, pc, leo_margin=0.05, hy_rule=None, hy_margin=0.05, down=False):
    lay = E.reorder_known(decide_down(pn, pc, leo_margin) if down else A.decide_opts(pn, pc, allow_new=False, margin=leo_margin), pc)
    if hy_rule is None:
        hy = E.reorder_known(before, pc)
    else:
        hy = E.reorder_known(decide_down(pn, pc, hy_margin) if hy_rule == 'down' else A.decide_opts(pn, pc, allow_new=False, margin=hy_margin), pc)
    return {i: (lay[i] if isL[i] else hy[i]) for i in q.index}


def report(name, res, ref):
    out = []
    for sp in ('leopard', 'hyena'):
        d = score(res, sp) - score(ref, sp)
        out.append(f'{sp[:3]} {d.mean():+.4f} {(d>0).sum()}/5 w{d.min():+.4f}')
    print(f'   {name:46s} ' + ' | '.join(out), flush=True)


for seeds in ([0, 1, 2], [3, 4, 5]):
    pn, pc = E.run(P30, seeds); ref = build(pn, pc)
    print(f'seeds {seeds}: v30 leopard {score(ref,"leopard").mean():.4f} hyena {score(ref,"hyena").mean():.4f}', flush=True)
    # decision-rule changes (same models)
    for m in (0.03, 0.08):
        report(f'leopard margin {m}', build(pn, pc, leo_margin=m), ref)
    report('ADD move-new-down-one variant (leopards)', build(pn, pc, down=True), ref)
    for m in (0.10, 0.15, 0.20, 0.30):
        report(f'hyena known-first layer, margin {m}', build(pn, pc, hy_rule='nonew', hy_margin=m), ref)
    for m in (0.10, 0.20):
        report(f'hyena known-first + new-down, margin {m}', build(pn, pc, hy_rule='down', hy_margin=m), ref)
    # model changes
    for name, pp in (('trees 7 leaves / 160 per leaf', dict(P30, num_leaves=7, min_data_in_leaf=160)),
                     ('lambda_l2 5', dict(P30, lambda_l2=5.0)),
                     ('feature_fraction 0.6', dict(P30, feature_fraction=0.6))):
        pn2, pc2 = E.run(pp, seeds); report(name, build(pn2, pc2), ref)
    pnv, pcv = E.run(E.P, seeds)
    report('ensemble: average v13-trees and v30-trees models', build((pn + pnv) / 2, (pc + pcv) / 2), ref)
