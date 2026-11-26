"""Leak-free validation of the v30 changes on V2's 10 test-like splits (5 per species).
Same decision dataset, identity-grouped folds and 3-seed averaging as build_v13.py / build_v30.py.
Compares V2's order, v13's rule (leopard layer only) and v30's rule, on seeds 0-2 and again on fresh seeds 3-5."""
from config import *
import warnings; warnings.filterwarnings('ignore')
from decision import *
from chainfeat import CHF
q, _, _, V = pickle.load(open(WORK + 'dec_oof2.pkl', 'rb'))
QF2 = QF + ['lk_n', 'lk_qmax', 'his1_lk', 'lk_max']; CF2 = CF + CHF
yq = (q.truth == NEW).astype(int).values; kn = (V.truth != NEW).values


def oof(params, seeds):
    pns, pcs = [], []
    for s in seeds:
        pp = dict(params, seed=s, bagging_seed=s, feature_fraction_seed=s); pn = np.zeros(len(q)); pc = np.zeros(len(V))
        for k in range(5):
            t = q.fold.values != k
            pn[~t] = lgb.train(pp, lgb.Dataset(q.loc[t, QF2], yq[t]), R).predict(q.loc[~t, QF2])
            tr_ = (V.fold.values != k) & kn; e = V.fold.values == k
            pc[e] = lgb.train(pp, lgb.Dataset(V.loc[tr_, CF2], V.y[tr_]), R).predict(V.loc[e, CF2])
        pns.append(pn); pcs.append(pc)
    return dict(zip(q.index, np.mean(pns, 0))), np.mean(pcs, 0)


def per_split(res, sp):
    d = q[q.sp == sp]
    return pd.Series([ap(res[i], t) for i, t in zip(d.index, d.truth)], index=d.index).groupby(d.split).mean()


before = {i: list(b)[:5] for i, b in zip(q.index, q.before)}
for seeds in ([0, 1, 2], [3, 4, 5]):
    pn13, pc13 = oof(P, seeds)
    v13 = {**before, **{i: r for i, r in decide(q, V, pn13, pc13, 0.05).items() if q.at[i, 'sp'] == 'leopard'}}
    pn30, pc30 = oof(P_V30, seeds)
    lay = reorder_known(decide(q, V, pn30, pc30, 0.05, new_first=False), V, pc30)
    hy = reorder_known(before, V, pc30)
    v30 = {i: (lay[i] if q.at[i, 'sp'] == 'leopard' else hy[i]) for i in q.index}
    for sp in ['leopard', 'hyena']:
        b, a, c = per_split(before, sp), per_split(v13, sp), per_split(v30, sp)
        d = c - a
        print(f'seeds {seeds} {sp:8s} V2 {b.mean():.4f}  v13 {a.mean():.4f}  v30 {c.mean():.4f}  '
              f'v30-v13 {d.mean():+.4f}  splits improved {(d > 0).sum()}/5  worst {d.min():+.4f}', flush=True)
