"""S2 features = S1 (whitened cosine + LDA spaces, SIFT verification) + per-photo PLDA likelihood ratios as a third
evidence space and candidate source. SIFT results are cached across versions."""
import os, pickle, numpy as np, pandas as pd
from model import zw, lda_space, _space_feats, QSIDE, SIFTX, _m, CFS, QFS
from plda import PLDA
from sbase import POS, D, NEW, tr

CACHE_F = f'{D}/scratch_sift_cache.pkl'
CACHE = pickle.load(open(CACHE_F, 'rb')) if os.path.exists(CACHE_F) else {}


def sift_many(pairs, pool):
    need = [p for p in set(pairs) if p not in CACHE]
    if need:
        res = pool.map(_m, need, chunksize=256)
        CACHE.update(zip(need, res))
    return [CACHE[p] for p in pairs]


def save_cache():
    pickle.dump(CACHE, open(CACHE_F + '.tmp', 'wb')); os.replace(CACHE_F + '.tmp', CACHE_F)


def build2(qids, gids, glab, pool, K=15, KS=10, MS=4, d_plda=300):
    Zw = zw(); Zl = lda_space(gids, glab)
    uid, inv = np.unique(glab, return_inverse=True); gsize = np.bincount(inv).astype(np.float32)
    gside = pd.crosstab(pd.Series(inv), pd.Series([QSIDE[g] for g in gids]))
    Xg = Zw[[POS[i] for i in gids]]; Xq = Zw[[POS[i] for i in qids]]
    Sw = Xq @ Xg.T; Sl = Zl[[POS[i] for i in qids]] @ Zl[[POS[i] for i in gids]].T
    pl = PLDA(d=d_plda).fit(Xg, glab); u, mu, v = pl.prototypes(Xg, np.arange(len(gids))); Sp = pl.llr(Xq, (u, mu, v))
    fw = _space_feats(Sw, glab, uid, inv, 'w'); fl = _space_feats(Sl, glab, uid, inv, 'l'); fp = _space_feats(Sp, glab, uid, inv, 'p')
    rk = {k: np.argsort(np.argsort(-f[f'{k}_max'], 1), 1) for k, f in [('w', fw), ('l', fl), ('p', fp)]}
    rows, jobs = [], []
    for q in range(len(qids)):
        cand = np.unique(np.r_[np.argsort(-fw['w_max'][q])[:K], np.argsort(-fl['l_max'][q])[:K], np.argsort(-fp['p_max'][q])[:K]])
        comb = rk['w'][q, cand] + rk['l'][q, cand] + rk['p'][q, cand]; cand = cand[np.argsort(comb)]
        for r, c in enumerate(cand):
            rows.append((q, c, r))
            if r < KS:
                ph = np.where(inv == c)[0]; ph = ph[np.argsort(-Sw[q, ph])[:MS]]
                jobs += [(q, c, gids[j]) for j in ph]
    C = pd.DataFrame(rows, columns=['q', 'c', 'crank'])
    for k, vv in {**fw, **fl, **fp}.items():
        C[k] = vv[C.q.values, C.c.values]
    for k in rk:
        C[f'rk_{k}'] = rk[k][C.q.values, C.c.values]
    C['gsize'] = gsize[C.c.values]
    qs = np.array([QSIDE[qids[q]] for q in C.q.values])
    C['same_side_n'] = [gside.at[c, s] if s in gside.columns else 0 for c, s in zip(C.c.values, qs)]
    C['has_side'] = (C.same_side_n > 0).astype(np.float32)
    J = pd.DataFrame(jobs, columns=['q', 'c', 'g']); J['inl'] = sift_many([(qids[q], g) for q, g in zip(J.q, J.g)], pool)
    J['same'] = [QSIDE[qids[q]] == QSIDE[g] for q, g in zip(J.q, J.g)]
    agg = J.groupby(['q', 'c']).inl.agg(s_max='max', s_sum='sum', s_n8=lambda x: (x >= 8).sum())
    agg['s_2nd'] = J.groupby(['q', 'c']).inl.apply(lambda x: np.sort(x.values)[-2] if len(x) > 1 else 0)
    agg['s_same_max'] = J[J.same].groupby(['q', 'c']).inl.max()
    C = C.merge(agg.reset_index(), on=['q', 'c'], how='left')
    C['sifted'] = C.s_max.notna().astype(np.float32); C['s_gap'] = C.groupby('q').s_max.transform('max') - C.s_max
    C['qid'] = [qids[q] for q in C.q]; C['cand'] = uid[C.c.values]
    g = C.groupby('q')
    srt = lambda f: -np.sort(-f, 1)
    Qd = pd.DataFrame({'w1': fw['w_max'].max(1), 'l1': fl['l_max'].max(1), 'p1': fp['p_max'].max(1),
                       'w_gap12': srt(fw['w_max'])[:, 0] - srt(fw['w_max'])[:, 1], 'l_gap12': srt(fl['l_max'])[:, 0] - srt(fl['l_max'])[:, 1],
                       'p_gap12': srt(fp['p_max'])[:, 0] - srt(fp['p_max'])[:, 1],
                       'w_z1': fw['w_z'].max(1), 'l_z1': fl['l_z'].max(1), 'p_z1': fp['p_z'].max(1)}, index=range(len(qids)))
    Qd['s1'] = g.s_max.max(); Qd['s2'] = g.s_max.apply(lambda x: np.sort(x.dropna().values)[-2] if x.notna().sum() > 1 else 0)
    Qd['n_s8'] = g.s_n8.apply(lambda x: (x > 0).sum()); Qd['nkp'] = [len(SIFTX[i]) for i in qids]
    Qd['side'] = ['LRFBO'.index(QSIDE[i]) for i in qids]
    Qd['s1_has_side'] = C.loc[C.groupby('q').s_max.idxmax().dropna().astype(int)].set_index('q').has_side.reindex(Qd.index)
    Qd['qid'] = qids
    return C, Qd


CFS2 = CFS + ['p_max', 'p_top2', 'p_hits', 'p_gap', 'p_z', 'rk_p']
QFS2 = QFS + ['p1', 'p_gap12', 'p_z1']
