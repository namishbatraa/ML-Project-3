"""Query-query neighbour pairs (20 nearest by whitened cosine, same split) with SIFT inliers, for the
calibrated sighting-held-out splits -- the same structure the real test set has."""
import warnings; warnings.filterwarnings('ignore')
import glob, os, pickle, numpy as np, pandas as pd
from multiprocessing import Pool
from model import zw, _m
from sbase import POS, D

if __name__ == '__main__':
    Z = zw(); pool = Pool(2)
    for f in sorted(glob.glob(f'{D}/scratch_split_*.pkl')):
        sp, seed = f.split('_')[-2], f.split('_')[-1][:-4]; out = f'{D}/scratch_qq_{sp}_{seed}.pkl'
        if os.path.exists(out):
            continue
        C, Qd, _, _ = pickle.load(open(f, 'rb')); q = Qd.qid.values
        Q = Z[[POS[i] for i in q]]; S = Q @ Q.T; np.fill_diagonal(S, -9); nn = np.argsort(-S, 1)[:, :20]
        a = np.repeat(q, 20); b = q[nn.ravel()]; gs = S[np.repeat(np.arange(len(q)), 20), nn.ravel()]
        L = pd.DataFrame({'a': a, 'b': b, 'gsim': gs}); L['inl'] = pool.map(_m, list(zip(L.a, L.b)), chunksize=256)
        L['seed'] = L['split'] = f'{sp}{seed}'; pickle.dump(L, open(out, 'wb')); print('qq', sp, seed, len(L), flush=True)
