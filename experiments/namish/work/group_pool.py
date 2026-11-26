"""Transductive evidence pooling across test photos of (probably) the same animal.

1. Same-animal model: LightGBM on query-query pairs (each query's 20 nearest same-species queries by MiewID
   similarity, both directions). Features: similarity, rank a->b and b->a, mutual flag, gap to a's best
   neighbour, SIFT inliers, same viewpoint side. Leak-free: when scoring pairs whose identities fall in
   fold k, the model is trained only on pairs with neither identity in fold k.
2. Pooling: P'_m(x) = (P_m(x) + lam * sum_j w_mj P_j(x)) / (1 + lam * sum_j w_mj), w = P(same animal),
   where P_m is the decision layer's distribution over {new_individual} + candidates. Optional 2nd round.
3. Ranking: sort new_individual and all candidates (own + neighbours') by pooled probability, keep top 5."""
import numpy as np, pandas as pd, lightgbm as lgb, zlib
from sidefeat import QSIDE

PF = ['gsim', 'rk_ab', 'rk_ba', 'mutual', 'gap', 'rel5', 'inl', 'linl', 'same_side', 'a_top', 'b_top']
PP = dict(objective='binary', learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.9,
          bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=2)


def pair_table(L, key='seed'):
    L = L.copy()
    L['rk_ab'] = L.groupby([key, 'a']).gsim.rank(ascending=False, method='first')
    top = L.groupby([key, 'a']).gsim.transform('max'); fifth = L.groupby([key, 'a']).gsim.transform(lambda s: np.sort(s.values)[-5] if len(s) >= 5 else s.min())
    L['gap'] = top - L.gsim; L['rel5'] = L.gsim - fifth; L['a_top'] = top
    rev = L[[key, 'a', 'b', 'rk_ab', 'a_top']].rename(columns={'a': 'b', 'b': 'a', 'rk_ab': 'rk_ba', 'a_top': 'b_top'})
    L = L.merge(rev, on=[key, 'a', 'b'], how='left')
    L['mutual'] = L.rk_ba.notna().astype(float); L['rk_ba'] = L.rk_ba.fillna(21)
    bt = L.groupby([key, 'a']).a_top.first()
    L['b_top'] = [bt.get((s, b), np.nan) for s, b in zip(L[key], L.b)]
    L['linl'] = np.log1p(L.inl.clip(lower=0))
    L['same_side'] = [float(QSIDE[a] == QSIDE[b]) for a, b in zip(L.a, L.b)]
    return L


def crcfold(x, nf=5):
    return zlib.crc32(str(x).encode()) % nf


def oof_same(L, ident, nf=5, seeds=(1, 2, 3)):
    """Leak-free P(same animal) for every pair in L (validation)."""
    fa = np.array([crcfold(ident[a]) for a in L.a]); fb = np.array([crcfold(ident[b]) for b in L.b])
    y = np.array([ident[a] == ident[b] for a, b in zip(L.a, L.b)], dtype=int)
    p = np.zeros(len(L))
    for k in range(nf):
        trn = (fa != k) & (fb != k); ev = fa == k   # score each pair with the model that never saw the anchor's identity
        p[ev] = np.mean([lgb.train(dict(PP, seed=s), lgb.Dataset(L.loc[trn, PF], y[trn]), 300).predict(L.loc[ev, PF]) for s in seeds], 0)
    return p, y


def fit_same(L, ident, seeds=(1, 2, 3)):
    y = np.array([ident[a] == ident[b] for a, b in zip(L.a, L.b)], dtype=int)
    return [lgb.train(dict(PP, seed=s), lgb.Dataset(L[PF], y), 300) for s in seeds]


def distributions(q, V, pn, pc, NEW='new_individual'):
    V = V.assign(pc=pc); P = {}
    for qi, g in V.groupby('qi'):
        s = g.pc.values / max(g.pc.values.sum(), 1e-9)
        d = dict(zip(g.cand, (1 - pn[qi]) * s)); d[NEW] = pn[qi]; P[qi] = d
    for qi in q.index:
        P.setdefault(qi, {NEW: pn[qi]})
    return P


def pool(P, W, lam=1.0, rounds=1):
    """W: dict qi -> list of (qj, weight)."""
    cur = P
    for _ in range(rounds):
        nxt = {}
        for m, d in cur.items():
            nb = W.get(m, [])
            if not nb:
                nxt[m] = P[m]; continue
            tot = 1 + lam * sum(w for _, w in nb); acc = dict(P[m])
            for j, w in nb:
                for k, v in cur[j].items():
                    acc[k] = acc.get(k, 0) + lam * w * v
            nxt[m] = {k: v / tot for k, v in acc.items()}
        cur = nxt
    return cur


def rank5(d):
    return [k for k, _ in sorted(d.items(), key=lambda x: -x[1])][:5]
