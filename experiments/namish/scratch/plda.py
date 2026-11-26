"""Two-covariance PLDA (Gaussian between/within-identity model) for open-set identification.
Fit on gallery labels only. Space: PCA of the whitened MiewID descriptors -> d dims -> length-normalised.
Simultaneous diagonalisation: A Sw A^T = I, A Sb A^T = diag(lam).  For a prototype with n photos and mean ybar:
   posterior mean mu = n lam/(n lam+1) ybar, posterior var s = lam/(n lam+1)
   predictive y ~ N(mu, 1+s);   new animal y ~ N(0, 1+lam)
   LLR = log N(y; mu, 1+s) - log N(y; 0, 1+lam)   (closed form, vectorised)"""
import numpy as np
from scipy.linalg import eigh
from sklearn.decomposition import PCA


class PLDA:
    def __init__(self, d=128, ridge=1e-3, shrink_b=0.1):
        self.d, self.ridge, self.shrink_b = d, ridge, shrink_b

    def _proj(self, X):
        Y = self.pca.transform(X); Y /= np.linalg.norm(Y, axis=1, keepdims=True) + 1e-9
        return (Y - self.mu) @ self.A.T

    def fit(self, X, labels):
        self.pca = PCA(n_components=self.d, random_state=0).fit(X)
        Y = self.pca.transform(X); Y /= np.linalg.norm(Y, axis=1, keepdims=True) + 1e-9
        self.mu = Y.mean(0); Y = Y - self.mu
        u, inv = np.unique(labels, return_inverse=True); K = len(u)
        M = np.zeros((K, self.d)); np.add.at(M, inv, Y); n = np.bincount(inv); M /= n[:, None]
        R = Y - M[inv]; multi = n[inv] > 1
        Sw = R[multi].T @ R[multi] / max(multi.sum() - (n > 1).sum(), 1)
        Sb = (M.T * n) @ M / n.sum()
        Sb = (1 - self.shrink_b) * Sb + self.shrink_b * np.diag(np.diag(Sb))       # shrink between-class towards diagonal
        Sw += self.ridge * np.trace(Sw) / self.d * np.eye(self.d)
        lam, V = eigh(Sb, Sw)                       # Sb v = lam Sw v, with V^T Sw V = I
        self.A = V.T; self.lam = np.clip(lam, 1e-6, None)
        return self

    def prototypes(self, X, groups):
        """Per-group sufficient statistics in the diagonal space."""
        Y = self._proj(X); u, inv = np.unique(groups, return_inverse=True)
        S = np.zeros((len(u), self.d)); np.add.at(S, inv, Y); n = np.bincount(inv).astype(float)
        ybar = S / n[:, None]; lam = self.lam[None, :]
        mu = (n[:, None] * lam) / (n[:, None] * lam + 1) * ybar; s = lam / (n[:, None] * lam + 1)
        return u, mu, 1 + s

    def llr(self, Xq, protos):
        u, mu, v = protos; Y = self._proj(Xq); iv = 1 / v
        quad = (Y ** 2) @ iv.T - 2 * Y @ (mu * iv).T + (mu ** 2 * iv).sum(1)[None, :]
        ll_c = -0.5 * (np.log(v).sum(1)[None, :] + quad)
        vn = 1 + self.lam; ll_new = -0.5 * (np.log(vn).sum() + (Y ** 2 / vn).sum(1))
        return ll_c - ll_new[:, None]
