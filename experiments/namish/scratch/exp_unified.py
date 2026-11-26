"""Unified (listwise-style) decision model: candidates and new_individual scored by ONE LightGBM.
Each query: its candidate rows (candidate + query features) + one NEW row (query features, is_new=1).
Scores normalised within the query -> distribution. Leak-free identity folds. Compared with S4 (separate models)."""
import warnings; warnings.filterwarnings('ignore')
import sys, pickle, numpy as np, pandas as pd, lightgbm as lgb
sys.path.append('/home/claude/work')
from evalver import load, rank5, report_anchor, PC, NR, SEEDS
from model3 import CFS4, QFS4
from train_eval import ap
from sbase import D, NEW


def rows(C, Q):
    QF = QFS4 + ['gfrac']; qf = Q.set_index(['split', 'qid'])[QF]
    A = C[['split', 'qid', 'cand', 'y', 'fold', 'sp'] + CFS4 + ['leo']].copy()
    A = A.join(qf, on=['split', 'qid'], rsuffix='_q'); A['is_new'] = 0.
    N = Q[['split', 'qid', 'fold', 'sp', 'leo'] + QF].copy(); N['cand'] = NEW; N['y'] = (Q.truth == NEW).astype(int).values; N['is_new'] = 1.
    R = pd.concat([A, N], ignore_index=True)
    return R, [c for c in R.columns if c not in ('split', 'qid', 'cand', 'y', 'fold', 'sp')]


def fit(R, F, RA=None):
    p = np.zeros(len(R)); pA = None if RA is None else np.zeros(len(RA))
    for k in range(5):
        t = R.fold.values != k; ms = [lgb.train(dict(PC, seed=s), lgb.Dataset(R.loc[t, F], R.y[t]), NR) for s in SEEDS]
        e = ~t; p[e] = np.mean([m.predict(R.loc[e, F]) for m in ms], 0)
        if RA is not None:
            e = RA.fold.values == k; pA[e] = np.mean([m.predict(RA.loc[e, F]) for m in ms], 0)
    return p, pA


def todists(R, p):
    R = R.assign(p=p); out = {}
    for k, g in R.groupby(['split', 'qid']):
        z = g.p.sum(); out[k] = dict(zip(g.cand, g.p / max(z, 1e-9)))
    return out


if __name__ == '__main__':
    W = pickle.load(open(f'{D}/s4_testlike_w.pkl', 'rb'))
    C7, Q7 = load('s4', 'cal'); C8, Q8 = load('s4', 'c88'); CA, QA = load('s4', 'anc')
    C = pd.concat([C7, C8], ignore_index=True); Q = pd.concat([Q7, Q8], ignore_index=True)
    R, F = rows(C, Q); RA, _ = rows(CA, QA)
    p, pA = fit(R, F, RA); Dd = todists(R, p); DA = todists(RA, pA)
    pickle.dump((Dd, DA), open(f'{D}/unified_dists.pkl', 'wb'))
    a = np.array([ap(rank5(Dd[(s, x)]), t) for s, x, t in zip(Q.split, Q.qid, Q.truth)])
    for lab, m in [('70%', Q.split.str.startswith('cal').values), ('88%', Q.split.str.startswith('c88').values)]:
        o = {sp: a[m & (Q.sp == sp).values].mean() for sp in ['hyena', 'leopard']}
        print(f'unified {lab}: hyena {o["hyena"]:.4f} leopard {o["leopard"]:.4f} combined {(o["hyena"]*1217+o["leopard"]*1574)/2791:.4f}', flush=True)
    o = {sp: np.average(a[(Q.sp == sp).values], weights=W.values[(Q.sp == sp).values]) for sp in ['hyena', 'leopard']}
    print(f'unified test-like weighted: hyena {o["hyena"]:.4f} leopard {o["leopard"]:.4f} combined {(o["hyena"]*1217+o["leopard"]*1574)/2791:.4f}  (S4: 0.8620)', flush=True)
    qv = pickle.load(open(f'{D}/v13val.pkl', 'rb')); WA = pickle.load(open(f'{D}/shiftw_A.pkl', 'rb'))
    report_anchor('unified', QA, {k: rank5(v) for k, v in DA.items()}, qv, WA)
