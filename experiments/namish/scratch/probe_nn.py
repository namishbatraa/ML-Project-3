"""Label-free look at train-vs-test structure: SIFT inliers between each photo and its 10 nearest
same-species TRAIN photos (excluding itself), for train photos and for test photos."""
import numpy as np, pandas as pd, pickle
from multiprocessing import Pool
from sbase import *

def _m(p):
    return match2(p[0], p[1])[1]

if __name__ == '__main__':
    Zw = whitened()
    rows = []
    for sp in ['hyena', 'leopard']:
        g = tr[tr.species == sp].id.values; G = Zw[[POS[i] for i in g]]
        for name, qids in [('train', g), ('test', te[te.species == sp].id.values)]:
            Q = Zw[[POS[i] for i in qids]]; S = Q @ G.T
            if name == 'train':
                np.fill_diagonal(S, -9)
            nn = np.argsort(-S, 1)[:, :10]
            for qi, row in zip(qids, nn):
                for r, j in enumerate(row):
                    rows.append((sp, name, qi, g[j], r))
    P = pd.DataFrame(rows, columns=['sp', 'set', 'a', 'b', 'rank'])
    P['cos'] = np.einsum('ij,ij->i', Zw[[POS[i] for i in P.a]], Zw[[POS[i] for i in P.b]])
    with Pool(2) as pool:
        P['inl'] = pool.map(_m, list(zip(P.a, P.b)), chunksize=256)
    ident = dict(zip(tr.id, tr.identity)); P['same'] = [ident.get(a) == ident[b] for a, b in zip(P.a, P.b)]
    pickle.dump(P, open(f'{D}/scratch_probe_nn.pkl', 'wb'))
    print('saved', len(P))
