"""Retrieval benchmark 2: query expansion (alpha-QE), database-side augmentation (DBA, plain and identity-aware),
and graph diffusion (Iscen et al.-style manifold ranking) on PCA-whitened MiewID, vs whitened cosine and k-reciprocal.
Known queries: recall@1/@5/@20 of the true identity."""
import warnings; warnings.filterwarnings('ignore')
import sys, pickle, numpy as np, scipy.sparse as sps
sys.path.append('/home/claude/work')
from model import zw
from retr_bench import per_identity_max, kreciprocal
from sbase import POS, D, NEW, tr, l2n


def dba(G, k=5, a=3.0, glab=None):
    S = G @ G.T
    if glab is not None:                      # identity-aware: neighbours only within the same animal
        g = np.asarray(glab, dtype=object); S = np.where(g[:, None] == g[None, :], S, -9)
    nn = np.argsort(-S, 1)[:, :k]; w = np.clip(np.take_along_axis(S, nn, 1), 0, None) ** a
    return l2n((G[nn] * w[..., None]).sum(1))


def aqe(Q, G, k=3, a=3.0):
    S = Q @ G.T; nn = np.argsort(-S, 1)[:, :k]; w = np.clip(np.take_along_axis(S, nn, 1), 0, None) ** a
    return l2n(Q + (G[nn] * w[..., None]).sum(1))


def diffusion(Q, G, k=30, gamma=3, alpha=0.9, iters=20):
    X = np.vstack([Q, G]); N = len(X); nq = len(Q); S = X @ X.T; np.fill_diagonal(S, -9)
    nn = np.argsort(-S, 1)[:, :k]; w = np.clip(np.take_along_axis(S, nn, 1), 0, None) ** gamma
    A = sps.csr_matrix((w.ravel(), (np.repeat(np.arange(N), k), nn.ravel())), shape=(N, N)); A = A.maximum(A.T)
    d = np.asarray(A.sum(1)).ravel() + 1e-9; Dm = sps.diags(1 / np.sqrt(d)); Sn = Dm @ A @ Dm
    Y = np.zeros((N, nq), np.float32); Y[np.arange(nq), np.arange(nq)] = 1; F = Y.copy()
    for _ in range(iters):
        F = alpha * (Sn @ F) + (1 - alpha) * Y
    return F[nq:].T                            # queries x gallery


def bench(qids, truth, gids, glab, label):
    glab = np.asarray(glab, dtype=object); Z = zw(); uid, inv = np.unique(glab, return_inverse=True); nI = len(uid); kn = truth != NEW
    Q = Z[[POS[i] for i in qids]]; G = Z[[POS[i] for i in gids]]
    sp = {'whitened': Q @ G.T, 'k-reciprocal': -kreciprocal(Q, G)}
    Gd = dba(G); sp['DBA'] = Q @ Gd.T
    Gi = dba(G, glab=glab); sp['DBA identity-aware'] = Q @ Gi.T
    sp['aQE + DBA'] = aqe(Q, Gd) @ Gd.T
    sp['aQE + DBA(id)'] = aqe(Q, Gi) @ Gi.T
    sp['diffusion'] = diffusion(Q, G)
    sp['diffusion + DBA(id)'] = diffusion(Q, Gi)
    tset = set(uid); tidx = np.array([np.searchsorted(uid, t) if t in tset else 0 for t in truth])
    out = []
    for k, S in sp.items():
        P = per_identity_max(S, inv, nI); r = np.argsort(np.argsort(-P, 1), 1)[np.arange(len(qids)), tidx][kn]
        out.append(f'{k}: @1 {np.mean(r < 1):.3f} @5 {np.mean(r < 5):.3f} @20 {np.mean(r < 20):.3f}')
    print(label + '\n    ' + '\n    '.join(out), flush=True)


if __name__ == '__main__':
    from mkval_s import pool_def
    qv = pickle.load(open(f'{D}/v13val.pkl', 'rb'))
    for sp_, s in [('hyena', '51901'), ('leopard', '44291')]:
        g = qv[(qv.sp == sp_) & (qv.split == s)]; gi = pool_def(sp_, s)[1]
        bench(g.qid.values, g.truth.values, tr.id.values[gi], tr.identity.values[gi], f'ANCHOR {sp_} {s}')
