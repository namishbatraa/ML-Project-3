"""S4 features = S2/S3 features + k-reciprocal re-ranked distance space + scratch MLP identity-classifier space,
candidates additionally from LDA top-25."""
import numpy as np, pandas as pd
from sklearn.neural_network import MLPClassifier
from model import zw, lda_space, _space_feats, QSIDE, SIFTX, CFS, QFS
from model2 import sift_many
from plda import PLDA
from retr_bench import kreciprocal
from sbase import POS, NEW


def build3(qids, gids, glab, pool, K=15, KL=25, KS=10, MS=4):
    Zw = zw(); Zl = lda_space(gids, glab)
    uid, inv = np.unique(glab, return_inverse=True); nI = len(uid); gsize = np.bincount(inv).astype(np.float32)
    gside = pd.crosstab(pd.Series(inv), pd.Series([QSIDE[g] for g in gids]))
    Xg = Zw[[POS[i] for i in gids]]; Xq = Zw[[POS[i] for i in qids]]
    Sw = Xq @ Xg.T; Sl = Zl[[POS[i] for i in qids]] @ Zl[[POS[i] for i in gids]].T
    pl = PLDA(d=300).fit(Xg, glab); u, mu, v = pl.prototypes(Xg, np.arange(len(gids))); Sp = pl.llr(Xq, (u, mu, v))
    Sk = -kreciprocal(Xq, Xg)
    mlp = MLPClassifier(hidden_layer_sizes=(512,), alpha=1e-3, max_iter=200, random_state=0).fit(Xg, inv)
    Pm = np.zeros((len(qids), nI), np.float32); Pm[:, mlp.classes_] = mlp.predict_proba(Xq)
    F = {}
    for pre, S in [('w', Sw), ('l', Sl), ('p', Sp), ('k', Sk)]:
        F.update(_space_feats(S, glab, uid, inv, pre))
    F['m_prob'] = Pm; F['m_gap'] = Pm.max(1, keepdims=True) - Pm
    rk = {k: np.argsort(np.argsort(-F[f'{k}_max'], 1), 1) for k in ['w', 'l', 'p', 'k']}
    rk['m'] = np.argsort(np.argsort(-Pm, 1), 1)
    rows, jobs = [], []
    for q in range(len(qids)):
        cand = np.unique(np.r_[np.argsort(-F['w_max'][q])[:K], np.argsort(-F['l_max'][q])[:KL], np.argsort(-F['p_max'][q])[:K],
                               np.argsort(-F['k_max'][q])[:K], np.argsort(-Pm[q])[:K]])
        comb = sum(rk[k][q, cand] for k in rk); cand = cand[np.argsort(comb)]
        for r, c in enumerate(cand):
            rows.append((q, c, r))
            if r < KS:
                ph = np.where(inv == c)[0]; ph = ph[np.argsort(-Sw[q, ph])[:MS]]
                jobs += [(q, c, gids[j]) for j in ph]
    C = pd.DataFrame(rows, columns=['q', 'c', 'crank'])
    for k, vv in F.items():
        C[k] = vv[C.q.values, C.c.values]
    for k in rk:
        C[f'rk_{k}'] = rk[k][C.q.values, C.c.values]
    C['rk_sum'] = sum(C[f'rk_{k}'] for k in rk)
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
    g = C.groupby('q'); srt = lambda f: -np.sort(-f, 1)
    Qd = pd.DataFrame(index=range(len(qids)))
    for k in ['w', 'l', 'p', 'k']:
        s_ = srt(F[f'{k}_max']); Qd[f'{k}1'] = s_[:, 0]; Qd[f'{k}_gap12'] = s_[:, 0] - s_[:, 1]; Qd[f'{k}_z1'] = F[f'{k}_z'].max(1)
    sm = srt(Pm); Qd['m1'] = sm[:, 0]; Qd['m_gap12'] = sm[:, 0] - sm[:, 1]
    Qd['s1'] = g.s_max.max(); Qd['s2'] = g.s_max.apply(lambda x: np.sort(x.dropna().values)[-2] if x.notna().sum() > 1 else 0)
    Qd['n_s8'] = g.s_n8.apply(lambda x: (x > 0).sum()); Qd['nkp'] = [len(SIFTX[i]) for i in qids]
    Qd['side'] = ['LRFBO'.index(QSIDE[i]) for i in qids]
    Qd['s1_has_side'] = C.loc[C.groupby('q').s_max.idxmax().dropna().astype(int)].set_index('q').has_side.reindex(Qd.index)
    Qd['agree_top'] = [len({np.argmax(F[f'{k}_max'][q]) for k in ['w', 'l', 'p', 'k']} | {np.argmax(Pm[q])}) for q in range(len(qids))]
    Qd['qid'] = qids
    return C, Qd


SP4 = ['w', 'l', 'p', 'k']
CFS4 = ['crank'] + [f'{k}_{f}' for k in SP4 for f in ['max', 'top2', 'hits', 'gap', 'z']] + ['m_prob', 'm_gap'] + \
       [f'rk_{k}' for k in SP4 + ['m']] + ['rk_sum', 'gsize', 'same_side_n', 'has_side', 's_max', 's_sum', 's_n8', 's_2nd', 's_same_max', 'sifted', 's_gap']
QFS4 = [f'{k}{s}' for k in SP4 for s in ['1', '_gap12', '_z1']] + ['m1', 'm_gap12', 's1', 's2', 'n_s8', 'nkp', 'side', 's1_has_side', 'agree_top']
