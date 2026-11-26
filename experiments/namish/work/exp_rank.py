"""ADD a ranking model: LightGBM lambdarank (objective = ranking within each query, metric MAP@5), trained on
the same candidate rows/features/folds as v30's P(animal|known) model, used only to ORDER the known animals.
v30's decisions (P(new), P(animal|known), margin) are unchanged. MAP@5 per test-like split vs v30, both species.
Usage: python exp_rank.py s0"""
import warnings; warnings.filterwarnings('ignore')
import sys, numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import rankdata
import exp_ablate as A
import exp_improve2 as E
from exp_decision4 import oof, R
from decision import ap, NEW

V, q, QF2, CF2 = A.V, A.q, A.QF2, A.CF2
P30 = dict(E.P, num_leaves=15, min_data_in_leaf=80)
before = {i: list(b)[:5] for i, b in zip(q.index, q.before)}
isL = dict(zip(q.index, q.sp == 'leopard'))
s0 = int(sys.argv[1]); SEEDS = [s0, s0 + 1, s0 + 2]
kn = (V.truth != NEW).values
order = np.argsort(V.qi.values, kind='stable')          # lambdarank needs each query's rows contiguous


def rank_oof(seed, params):
    out = np.zeros(len(V)); Vs = V.iloc[order]; kns = kn[order]; f = Vs.fold.values
    for k in range(5):
        t = (f != k) & kns; e = f == k
        grp = Vs.qi.values[t]; sizes = np.diff(np.flatnonzero(np.r_[True, grp[1:] != grp[:-1], True]))
        m = lgb.train(dict(params, seed=seed, bagging_seed=seed, feature_fraction_seed=seed),
                      lgb.Dataset(Vs.loc[t, CF2], Vs.y.values[t], group=sizes), R)
        pred = np.zeros(len(Vs)); pred[e] = m.predict(Vs.loc[e, CF2]); out[order[e]] = pred[e]
    return out


def build(pn, pc, order_score):
    lay = E.reorder_known(A.decide_opts(pn, pc, allow_new=False), order_score); hy = E.reorder_known(before, order_score)
    return {i: (lay[i] if isL[i] else hy[i]) for i in q.index}


def score(res, sp):
    d = q[q.sp == sp]
    return pd.Series([ap(res[i], t) for i, t in zip(d.index, d.truth)], index=d.index).groupby(d.split).mean()


def report(name, res, ref):
    out = []
    for sp in ('leopard', 'hyena'):
        d = score(res, sp) - score(ref, sp)
        out.append(f'{sp[:3]} {d.mean():+.4f} {(d>0).sum()}/5 w{d.min():+.4f}')
    print(f'   {name:44s} ' + ' | '.join(out), flush=True)


r = [oof(V, q, QF2, CF2, s, P30, R) for s in SEEDS]
pn, pc = np.mean([x[0] for x in r], 0), np.mean([x[1] for x in r], 0)
ref = build(pn, pc, pc)
print(f'seeds {SEEDS}: v30 leopard {score(ref,"leopard").mean():.4f} hyena {score(ref,"hyena").mean():.4f}', flush=True)
LR = dict(objective='lambdarank', metric='map', eval_at=[5], learning_rate=0.03, num_leaves=15, min_data_in_leaf=80,
          feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=2)
rk = np.mean([rank_oof(s, LR) for s in SEEDS], 0)
report('order by lambdarank instead of P(animal|known)', build(pn, pc, rk), ref)
g = V.qi.values
rpc = pd.Series(pc).groupby(g).rank(pct=True).values; rrk = pd.Series(rk).groupby(g).rank(pct=True).values
report('order by average rank of both models', build(pn, pc, rpc + rrk), ref)
