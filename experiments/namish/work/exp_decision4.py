"""Seed noise and seed averaging for the decision layer; regularised hyena config.
Feature tables are built once per variant (A: 6-links one-hop, C: 20-links + two-hop/component)."""
import warnings; warnings.filterwarnings('ignore')
import os
from exp_decision3 import *

SEEDS = [1, 2, 3]
PREG = dict(P, num_leaves=15, min_data_in_leaf=100, lambda_l2=5.0)


def tables(name, L, extra):
    f = f'/home/claude/data/dec4_tab_{name}.pkl'
    if os.path.exists(f):
        return pickle.load(open(f, 'rb'))
    V = add_chain(V0.copy(), L)
    if extra:
        V = add_chain2(V, L)
    q, qc = qfeats(q0.copy(), V, extra)
    V['fold'] = folds(tr.identity.values[V.qidx.values])
    out = (V, q, QF + qc, CF + CHF + (CH2 if extra else []))
    pickle.dump(out, open(f, 'wb'))
    return out


def oof(V, q, QF2, CF2, seed, params, rounds):
    p = dict(params, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
    yq = (q.truth == NEW).astype(int).values; pn = np.zeros(len(q)); pc = np.zeros(len(V)); kn = (V.truth != NEW).values
    for k in range(5):
        t = q.fold.values != k
        pn[~t] = lgb.train(p, lgb.Dataset(q.loc[t, QF2], yq[t]), rounds).predict(q.loc[~t, QF2])
        tr_ = (V.fold.values != k) & kn; e = V.fold.values == k
        pc[e] = lgb.train(p, lgb.Dataset(V.loc[tr_, CF2], V.y[tr_]), rounds).predict(V.loc[e, CF2])
    return pn, pc


def score(q, V, pn, pc, margin=0.05):
    res = decide(q, V, dict(zip(q.index, pn)), pc, margin)
    new = pd.Series([ap(res[i], t) for i, t in zip(q.index, q.truth)], index=q.index)
    base = pd.Series([ap(b, t) for b, t in zip(q.before, q.truth)], index=q.index)
    return {sp: (new[q.sp == sp].groupby(q.split[q.sp == sp]).mean(), base[q.sp == sp].groupby(q.split[q.sp == sp]).mean())
            for sp in ['hyena', 'leopard']}


if __name__ == '__main__':
    cfg = {'A': (L6, False), 'C': (L20, True)}
    preds = {}
    for name in ['A', 'C']:
        V, q, QF2, CF2 = tables(name, *cfg[name])
        for tag, params, rounds in [('std', P, R), ('reg', PREG, 300)]:
            pns, pcs = [], []
            for s in SEEDS:
                pn, pc = oof(V, q, QF2, CF2, s, params, rounds); pns.append(pn); pcs.append(pc)
                r = score(q, V, pn, pc)
                print(f'{name}-{tag} seed {s}: ' + '  '.join(f'{sp} {r[sp][0].mean()-r[sp][1].mean():+.4f}' for sp in r), flush=True)
            pn, pc = np.mean(pns, 0), np.mean(pcs, 0); preds[(name, tag)] = (pn, pc)
            r = score(q, V, pn, pc)
            for sp in r:
                d = r[sp][0] - r[sp][1]
                print(f'{name}-{tag} AVG {sp:8s} {r[sp][0].mean():.4f} ({d.mean():+.4f}) improved {(d>0).sum()}/5 worst {d.min():+.4f}', flush=True)
            pickle.dump((pn, pc), open(f'/home/claude/data/dec4_pred_{name}_{tag}.pkl', 'wb'))
