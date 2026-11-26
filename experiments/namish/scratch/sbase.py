"""Scratch model: shared data loading and retrieval space.
Allowed tools only: PCA whitening (linear dimensionality reduction), cosine k-NN retrieval, SIFT ratio test + RANSAC."""
import numpy as np, pandas as pd, pickle, sys
from sklearn.decomposition import PCA
sys.path.append('/home/claude/work')
from sift import match2   # classical matcher: RootSIFT, ratio 0.8, one-to-one, similarity RANSAC, scale/spread checks

D = '/home/claude/data'
tr = pd.read_csv(f'{D}/train.csv'); te = pd.read_csv(f'{D}/test.csv')
ids = pd.read_csv(f'{D}/miewid_ids.csv').iloc[:, 0].values; POS = {i: k for k, i in enumerate(ids)}
X = np.load(f'{D}/miewid_features.npy').astype(np.float32)
NEW = 'new_individual'


def l2n(a):
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)


def whitened(n=512, fit_ids=None):
    """PCA whitening fitted on the given (train) ids only."""
    Z = l2n(X)
    fit = Z[[POS[i] for i in (fit_ids if fit_ids is not None else tr.id)]]
    p = PCA(n_components=n, whiten=True, random_state=0).fit(fit)
    return l2n(p.transform(Z)).astype(np.float32)


def side(v):
    if not isinstance(v, str):
        return 'O'
    return 'L' if 'left' in v else ('R' if 'right' in v else ('F' if 'front' in v else ('B' if 'back' in v else 'O')))


def map5(preds, truth):
    s = 0.
    for p, t in zip(preds, truth):
        for k, x in enumerate(p[:5]):
            if x == t:
                s += 1 / (k + 1); break
    return s / len(truth)
