"""SIFT inliers + whitened cosine for every pair of training photos of the same identity (sighting graph)."""
import numpy as np, pandas as pd, pickle, itertools
from multiprocessing import Pool
from sbase import *

def _m(p):
    return match2(p[0], p[1])[1]

if __name__ == '__main__':
    Zw = whitened()
    pairs = []
    for ident, g in tr.groupby('identity'):
        pairs += list(itertools.combinations(g.id.values, 2))
    P = pd.DataFrame(pairs, columns=['a', 'b'])
    P['cos'] = np.einsum('ij,ij->i', Zw[[POS[i] for i in P.a]], Zw[[POS[i] for i in P.b]])
    print('pairs', len(P), flush=True)
    out = []
    with Pool(2) as pool:
        for k in range(0, len(P), 50000):
            out += pool.map(_m, list(zip(P.a[k:k + 50000], P.b[k:k + 50000])), chunksize=512)
            print('matched', len(out), flush=True)
    P['inl'] = out
    pickle.dump(P, open(f'{D}/scratch_within_pairs.pkl', 'wb')); print('saved', flush=True)
