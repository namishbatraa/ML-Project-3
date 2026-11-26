"""Hyena versions of the v29 changes. Hyena MAP@5 per test-like hyena split vs v13's hyenas (= V2's order).
H1 re-order known animals by P(animal|known), new_individual kept in V2's slot (no other decision)
H2 v13 layer without the new-first option, then H1's re-order
H3 full v13 layer, then re-order
each with v13's trees and smaller trees, joint (hyena+leopard) models and hyena-only models; seeds 0-2 and 3-5."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import exp_ablate as A
import exp_improve2 as E
from exp_decision4 import oof, P, R
from decision import decide, ap, NEW

V, q, QF2, CF2 = A.V, A.q, A.QF2, A.CF2
hq = q.sp == 'hyena'
hm = hq.values; vm = V.qi.isin(q.index[hm]).values
base = {i: list(b)[:5] for i, b in zip(q.index, q.before)}


def score(res):
    s = pd.Series([ap(res[i], t) for i, t in zip(q.index[hm], q.truth[hm])], index=q.index[hm])
    return s.groupby(q.split[hm]).mean()


def run(params, seeds, hy_only):
    if not hy_only:
        return E.run(params, seeds)
    pn = np.full(len(q), np.nan); pc = np.full(len(V), np.nan); r = []
    qf = [c for c in QF2 if c != 'is_hy']; cf = [c for c in CF2 if c != 'is_hy']
    for s in seeds:
        r.append(oof(V[vm], q[hm], qf, cf, s, params, R))
    pn[hm] = np.mean([x[0] for x in r], 0); pc[vm] = np.mean([x[1] for x in r], 0)
    return pn, pc


ref = score(base)
print(f'v13 hyenas (V2 order): {ref.mean():.4f}', flush=True)
for seeds in ([0, 1, 2], [3, 4, 5]):
    for hy_only in (False, True):
        for tname, pp in (('v13 trees', P), ('smaller trees', dict(P, num_leaves=15, min_data_in_leaf=80))):
            pn, pc = run(pp, seeds, hy_only)
            pnd = {i: p for i, p in zip(q.index, pn)}
            full = decide(q, V, pnd, pc, 0.05)
            nonew = A.decide_opts(pn, pc, allow_new=False)
            out = {'H1 reorder only': E.reorder_known(base, pc), 'H2 no-new-first layer + reorder': E.reorder_known(nonew, pc),
                   'H3 full layer + reorder': E.reorder_known(full, pc), 'H4 no-new-first layer only': nonew}
            for name, res in out.items():
                d = score(res) - ref
                t1 = np.mean([res[i][0] != base[i][0] for i in q.index[hm]])
                print(f'seeds {seeds} {"hyena-only" if hy_only else "joint":10s} {tname:13s} {name:32s} {d.mean():+.4f}  '
                      f'better {(d>0).sum()}/5  worst {d.min():+.4f}  top-1 changed {t1:.3f}', flush=True)
