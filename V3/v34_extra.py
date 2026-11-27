"""v34: extra global-descriptor similarity spaces, all fitted on the split's GALLERY only (labels of gallery photos),
  sw    full-dimensional (2152) within-identity covariance whitening, shrinkage 0.5
  lda   PCA(512) -> regularised LDA (shrinkage 0.3, 256 dims)
  hub   cosine minus 0.5 x the gallery photo's "hubness": mean top-10 cosine to photos of OTHER animals
  krec  k-reciprocal re-ranking (Zhong et al. 2017; unsupervised, uses query + gallery descriptors) on the sw space
Each returns a (n_query x n_gallery) similarity matrix."""
import numpy as np


def l2n(a): return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def sw_whiten(Xg, Xq, labels, gamma=0.5):
    g, q = l2n(Xg), l2n(Xq); m0 = g.mean(0)
    names, inv = np.unique(labels, return_inverse=True); cnt = np.bincount(inv); ok = cnt[inv] >= 2
    mu = np.zeros((len(names), g.shape[1])); np.add.at(mu, inv, g); mu /= np.maximum(cnt, 1)[:, None]
    R = (g[ok] - mu[inv[ok]]).astype(np.float64)
    ew, vw = np.linalg.eigh(R.T @ R / max(len(R), 1)); ew = np.maximum(ew, 0)
    sc = (1 / np.sqrt((1 - gamma) * ew + gamma * ew.mean())).astype(np.float32); vw = vw.astype(np.float32)
    return l2n(((q - m0) @ vw) * sc), l2n(((g - m0) @ vw) * sc)


def lda(Xg, Xq, labels, gamma=0.3, pca_d=512, d_out=256):
    g, q = l2n(Xg), l2n(Xq); mu = g.mean(0)
    _, _, Vt = np.linalg.svd(g - mu, full_matrices=False); Vp = Vt[:pca_d].T
    Y = (g - mu) @ Vp; Yq = (q - mu) @ Vp
    names, inv, cnt = np.unique(labels, return_inverse=True, return_counts=True)
    M = np.zeros((len(names), Y.shape[1])); np.add.at(M, inv, Y); M /= cnt[:, None]
    ok = cnt[inv] >= 2; R = Y[ok] - M[inv[ok]]
    Sw = R.T @ R / max(len(R) - 1, 1); Sw = (1 - gamma) * Sw + gamma * np.trace(Sw) / len(Sw) * np.eye(len(Sw))
    ew, Ew = np.linalg.eigh(Sw); Wh = Ew / np.sqrt(np.maximum(ew, 1e-12))
    Mb = (M - M.mean(0)) @ Wh; eb, Eb = np.linalg.eigh(Mb.T @ Mb)
    P = Wh @ Eb[:, ::-1][:, :d_out]
    return l2n((Yq @ P).astype(np.float32)), l2n((Y @ P).astype(np.float32))


def hub(Zq, Zg, labels, K=10, w=0.5):
    Sgg = Zg @ Zg.T; Sgg[labels[:, None] == labels[None, :]] = -np.inf
    rg = np.sort(Sgg, 1)[:, -K:]; rg = np.where(np.isfinite(rg), rg, np.nan)
    rg = np.nan_to_num(np.nanmean(rg, 1), nan=0.)
    return Zq @ Zg.T - w * rg[None, :]


def krec(Zq, Zg, k1=20, k2=6, lam=0.3):
    """k-reciprocal Jaccard re-ranking (Zhong et al. 2017); returns similarity"""
    nq, ng = len(Zq), len(Zg); Z = np.vstack([Zq, Zg]).astype(np.float32); N = len(Z)
    D = np.clip(2 - 2 * (Z @ Z.T), 0, 4); D = D / np.maximum(D.max(1, keepdims=True), 1e-6)
    rank = np.argpartition(D, k1 + 1, 1)[:, :k1 + 1]
    rank = np.take_along_axis(rank, np.argsort(np.take_along_axis(D, rank, 1), 1), 1).astype(np.int32)
    hk = int(round(k1 / 2)) + 1; Vm = np.zeros((N, N), np.float32)
    for i in range(N):
        fwd = rank[i]; kr = fwd[(rank[fwd] == i).any(1)]; ex = kr
        for c in kr:
            cf = rank[c, :hk]; cr = cf[(rank[cf, :hk] == c).any(1)]
            if len(np.intersect1d(cr, kr)) > 2 / 3 * len(cr): ex = np.append(ex, cr)
        ex = np.unique(ex); wv = np.exp(-D[i, ex]); Vm[i, ex] = wv / max(wv.sum(), 1e-6)
    if k2 > 1: Vm = np.stack([Vm[rank[i, :k2]].mean(0) for i in range(N)])
    Vq, Vg = Vm[:nq], Vm[nq:]; J = np.ones((nq, ng), np.float32)
    for i in range(nq):
        nz = np.nonzero(Vq[i])[0]
        if len(nz):
            mn = np.minimum(Vq[i, nz][None, :], Vg[:, nz]).sum(1); J[i] = 1 - mn / (2 - mn)
    return 1 - ((1 - lam) * J + lam * D[:nq, nq:])


def spaces(Xq, Xg, glab):
    """dict name -> (nq x ng) similarity"""
    glab = np.asarray(glab, dtype=object)
    swq, swg = sw_whiten(Xg, Xq, glab); ldq, ldg = lda(Xg, Xq, glab)
    return {'sw': swq @ swg.T, 'lda': ldq @ ldg.T, 'hub': hub(swq, swg, glab), 'krec': krec(swq, swg)}
