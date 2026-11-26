"""Retrieval benchmark (known queries): recall@5 / recall@20 of the true identity per retrieval space.
Spaces: whitened cosine (max per identity), LDA, per-photo PLDA, k-reciprocal re-ranked whitened distance,
MLP identity classifier (scratch, sklearn), and rank fusion."""
import warnings; warnings.filterwarnings('ignore')
import sys, pickle, numpy as np, pandas as pd
sys.path.append('/home/claude/work')
from sklearn.neural_network import MLPClassifier
from model import zw, lda_space
from plda import PLDA
from sbase import POS, D, NEW, tr


def per_identity_max(S, inv, nI):
    out = np.full((S.shape[0], nI), -1e9, np.float32)
    for c in range(nI):
        m = inv == c
        out[:, c] = S[:, m].max(1)
    return out


def kreciprocal(Q, G, k1=20, k2=6, lam=0.3):
    """Zhong et al. 2017 k-reciprocal re-ranking on cosine distance; returns re-ranked distance queries x gallery."""
    X = np.vstack([Q, G]); nq = len(Q); N = len(X)
    dist = np.clip(2 - 2 * (X @ X.T), 0, None); dist = dist / dist.max(0, keepdims=True)
    V = np.zeros((N, N), np.float32); rank = np.argsort(dist, 1)
    for i in range(N):
        fwd = rank[i, :k1 + 1]; bwd = rank[fwd, :k1 + 1]; kr = fwd[np.where((bwd == i).any(1))[0]]
        ex = kr.copy()
        for c in kr:
            cf = rank[c, :int(round(k1 / 2)) + 1]; cb = rank[cf, :int(round(k1 / 2)) + 1]
            ckr = cf[np.where((cb == c).any(1))[0]]
            if len(np.intersect1d(ckr, kr)) > 2 / 3 * len(ckr):
                ex = np.append(ex, ckr)
        ex = np.unique(ex); w = np.exp(-dist[i, ex]); V[i, ex] = w / w.sum()
    if k2 > 1:
        V = np.vstack([V[rank[i, :k2]].mean(0) for i in range(N)])
    jac = np.zeros((nq, N - nq), np.float32)
    for i in range(nq):
        mn = np.minimum(V[i][None, :], V[nq:]).sum(1); jac[i] = 1 - mn / (2 - mn)
    return (1 - lam) * jac + lam * dist[:nq, nq:]


def bench(qids, truth, gids, glab, label):
    Z = zw(); uid, inv = np.unique(glab, return_inverse=True); nI = len(uid); kn = truth != NEW
    Q = Z[[POS[i] for i in qids]]; G = Z[[POS[i] for i in gids]]
    sp = {}
    sp['whitened'] = per_identity_max(Q @ G.T, inv, nI)
    Zl = lda_space(gids, glab); sp['lda'] = per_identity_max(Zl[[POS[i] for i in qids]] @ Zl[[POS[i] for i in gids]].T, inv, nI)
    pl = PLDA(d=300).fit(G, glab); u, mu, v = pl.prototypes(G, np.arange(len(gids))); sp['plda'] = per_identity_max(pl.llr(Q, (u, mu, v)), inv, nI)
    sp['k-reciprocal'] = per_identity_max(-kreciprocal(Q, G), inv, nI)
    mlp = MLPClassifier(hidden_layer_sizes=(512,), alpha=1e-3, max_iter=200, early_stopping=False, random_state=0).fit(G, inv)
    P = np.full((len(qids), nI), 0.); P[:, mlp.classes_] = mlp.predict_proba(Q); sp['mlp'] = P
    rk = {k: np.argsort(np.argsort(-v, 1), 1) for k, v in sp.items()}
    sp['fusion (w+l+p)'] = -(rk['whitened'] + rk['lda'] + rk['plda']).astype(float)
    sp['fusion (all 5)'] = -(rk['whitened'] + rk['lda'] + rk['plda'] + rk['k-reciprocal'] + rk['mlp']).astype(float)
    tidx = np.array([np.searchsorted(uid, t) if t in set(uid) else -1 for t in truth])
    res = {}
    for k, v in sp.items():
        r = np.argsort(np.argsort(-v, 1), 1)[np.arange(len(qids)), np.clip(tidx, 0, None)][kn]
        res[k] = (np.mean(r < 1), np.mean(r < 5), np.mean(r < 20))
    print(label + ' | ' + ' | '.join(f'{k}: @1 {a:.3f} @5 {b:.3f} @20 {c:.3f}' for k, (a, b, c) in res.items()), flush=True)


if __name__ == '__main__':
    from mkval_s import pool_def
    qv = pickle.load(open(f'{D}/v13val.pkl', 'rb'))
    for sp_, s in [('hyena', '51901'), ('leopard', '44291')]:
        g = qv[(qv.sp == sp_) & (qv.split == s)]; gi = pool_def(sp_, s)[1]
        bench(g.qid.values, g.truth.values, tr.id.values[gi], tr.identity.values[gi], f'ANCHOR {sp_} {s}')
    for sp_ in ['hyena', 'leopard']:
        _, Qd, gi, gl = pickle.load(open(f'{D}/scratch_split_{sp_}_1.pkl', 'rb'))
        bench(Qd.qid.values, Qd.truth.values, gi, gl, f'CALIBRATED {sp_} 1')
