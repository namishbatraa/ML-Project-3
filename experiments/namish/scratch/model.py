"""Scratch model features. Allowed components only:
  PCA whitening (unsupervised, train+test descriptors), LDA projection (fit on gallery labels only),
  cosine k-NN retrieval, SIFT ratio test + RANSAC, per-(query, identity) and per-query feature tables."""
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sbase import *

QSIDE = {**dict(zip(tr.id, map(side, tr.viewpoint))), **dict(zip(te.id, map(side, te.viewpoint)))}
_ZW = None


def zw():
    global _ZW
    if _ZW is None:
        Z = l2n(X); _ZW = l2n(PCA(n_components=512, whiten=True, random_state=0).fit_transform(Z)).astype(np.float32)
    return _ZW


def lda_space(gids, glab):
    Z = zw(); lda = LinearDiscriminantAnalysis(solver='eigen', shrinkage='auto')
    lda.fit(Z[[POS[i] for i in gids]], glab)
    return l2n(lda.transform(Z)).astype(np.float32)


def _space_feats(S, glab, uid, inv, pre):
    """S: queries x gallery-photos similarity. Returns per-identity arrays (queries x identities)."""
    nq, nI = S.shape[0], len(uid)
    mx = np.full((nq, nI), -1., np.float32); sec = np.full((nq, nI), -1., np.float32)
    order = np.argsort(-S, 1)
    for q in range(nq):          # per-identity max and 2nd max via sorted order
        seen = np.zeros(nI, np.int8)
        for j in order[q]:
            c = inv[j]
            if seen[c] == 0:
                mx[q, c] = S[q, j]; seen[c] = 1
            elif seen[c] == 1:
                sec[q, c] = S[q, j]; seen[c] = 2
    top20 = order[:, :20]; hits = np.zeros((nq, nI), np.float32)
    for q in range(nq):
        np.add.at(hits[q], inv[top20[q]], 1)
    srt = -np.sort(-S, 1); mu = srt[:, :50].mean(1, keepdims=True); sd = srt[:, :50].std(1, keepdims=True) + 1e-6
    best = mx.max(1, keepdims=True)
    return {f'{pre}_max': mx, f'{pre}_top2': np.where(sec > -1, (mx + sec) / 2, mx), f'{pre}_hits': hits,
            f'{pre}_gap': best - mx, f'{pre}_z': (mx - mu) / sd}


def build(qids, gids, glab, pool, K=15, KS=10, MS=4):
    Zw = zw(); Zl = lda_space(gids, glab)
    uid, inv = np.unique(glab, return_inverse=True)
    gsize = np.bincount(inv).astype(np.float32)
    gside = pd.crosstab(pd.Series(inv), pd.Series([QSIDE[g] for g in gids]))
    Qw = Zw[[POS[i] for i in qids]]; Gw = Zw[[POS[i] for i in gids]]
    Ql = Zl[[POS[i] for i in qids]]; Gl = Zl[[POS[i] for i in gids]]
    Sw = Qw @ Gw.T; Sl = Ql @ Gl.T
    fw = _space_feats(Sw, glab, uid, inv, 'w'); fl = _space_feats(Sl, glab, uid, inv, 'l')
    rk_w = np.argsort(np.argsort(-fw['w_max'], 1), 1); rk_l = np.argsort(np.argsort(-fl['l_max'], 1), 1)
    rows = []; sift_jobs = []
    for q, qid in enumerate(qids):
        cand = np.unique(np.r_[np.argsort(-fw['w_max'][q])[:K], np.argsort(-fl['l_max'][q])[:K]])
        comb = rk_w[q, cand] + rk_l[q, cand]; cand = cand[np.argsort(comb)]
        for r, c in enumerate(cand):
            rows.append((q, c, r))
            if r < KS:   # SIFT on the MS closest gallery photos of this identity (whitened space)
                ph = np.where(inv == c)[0]; ph = ph[np.argsort(-Sw[q, ph])[:MS]]
                sift_jobs += [(q, c, gids[j]) for j in ph]
    C = pd.DataFrame(rows, columns=['q', 'c', 'crank'])
    for k, v in {**fw, **fl}.items():
        C[k] = v[C.q.values, C.c.values]
    C['rk_w'] = rk_w[C.q.values, C.c.values]; C['rk_l'] = rk_l[C.q.values, C.c.values]
    C['gsize'] = gsize[C.c.values]
    qs = np.array([QSIDE[qids[q]] for q in C.q.values])
    C['same_side_n'] = [gside.at[c, s] if s in gside.columns else 0 for c, s in zip(C.c.values, qs)]
    C['has_side'] = (C.same_side_n > 0).astype(np.float32)
    inl = pool.map(_m, [(qids[q], g) for q, c, g in sift_jobs], chunksize=256)
    J = pd.DataFrame(sift_jobs, columns=['q', 'c', 'g']); J['inl'] = inl
    J['same'] = [QSIDE[qids[q]] == QSIDE[g] for q, g in zip(J.q, J.g)]
    agg = J.groupby(['q', 'c']).inl.agg(s_max='max', s_sum='sum', s_n8=lambda x: (x >= 8).sum())
    agg['s_2nd'] = J.groupby(['q', 'c']).inl.apply(lambda x: np.sort(x.values)[-2] if len(x) > 1 else 0)
    agg['s_same_max'] = J[J.same].groupby(['q', 'c']).inl.max()
    C = C.merge(agg.reset_index(), on=['q', 'c'], how='left')
    C['sifted'] = C.s_max.notna().astype(np.float32)
    best_s = C.groupby('q').s_max.transform('max'); C['s_gap'] = best_s - C.s_max
    C['qid'] = [qids[q] for q in C.q]; C['cand'] = uid[C.c.values]
    # query-level novelty features
    g = C.groupby('q')
    Qd = pd.DataFrame({'w1': fw['w_max'].max(1), 'l1': fl['l_max'].max(1),
                       'w_gap12': -np.diff(-np.sort(-fw['w_max'], 1)[:, :2], axis=1).ravel(),
                       'l_gap12': -np.diff(-np.sort(-fl['l_max'], 1)[:, :2], axis=1).ravel(),
                       'w_z1': fw['w_z'].max(1), 'l_z1': fl['l_z'].max(1)}, index=range(len(qids)))
    Qd['s1'] = g.s_max.max(); Qd['s2'] = g.s_max.apply(lambda x: np.sort(x.dropna().values)[-2] if x.notna().sum() > 1 else 0)
    Qd['n_s8'] = g.s_n8.apply(lambda x: (x > 0).sum()); Qd['nkp'] = [len(SIFTX[i]) for i in qids]
    Qd['side'] = ['LRFBO'.index(QSIDE[i]) for i in qids]
    Qd['s1_has_side'] = C.loc[C.groupby('q').s_max.idxmax().dropna().astype(int)].set_index('q').has_side.reindex(Qd.index)
    Qd['qid'] = qids
    return C, Qd


def _m(p):
    return match2(p[0], p[1])[1]


import sift as _sift
SIFTX = {k: v[0] for k, v in _sift.SIFT.items()}   # reuse the already-loaded keypoints
CFS = ['crank', 'w_max', 'w_top2', 'w_hits', 'w_gap', 'w_z', 'l_max', 'l_top2', 'l_hits', 'l_gap', 'l_z', 'rk_w', 'rk_l',
       'gsize', 'same_side_n', 'has_side', 's_max', 's_sum', 's_n8', 's_2nd', 's_same_max', 'sifted', 's_gap']
QFS = ['w1', 'l1', 'w_gap12', 'l_gap12', 'w_z1', 'l_z1', 's1', 's2', 'n_s8', 'nkp', 'side', 's1_has_side']
