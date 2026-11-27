"""Linked-photo pooling (from experiments/shashank/v3_variants): average P(new) and P(animal) over strongly linked
query photos (SIFT inliers >= 15 or MiewID cosine >= 0.5), own weight 1 and each neighbour 0.5."""
import glob, pickle, numpy as np, pandas as pd
def links_for(q, files):
    L = pd.concat([pickle.load(open(f, 'rb')).assign(sp=f.split('_')[-2]) for f in files]); L['split'] = L.seed.str[1:]
    key = {(str(s), sp, qid): i for i, s, sp, qid in zip(q.index, q.split, q.sp, q.qid)}
    L['ia'] = [key.get(k) for k in zip(L.split, L.sp, L.a)]; L['ib'] = [key.get(k) for k in zip(L.split, L.sp, L.b)]
    return L.dropna(subset=['ia', 'ib'])
def neighbours(L, T=15, G=0.5):
    d = L[(L.inl >= T) | (L.gsim >= G)]; nb = {}
    for x, y in zip(d.ia, d.ib): nb.setdefault(x, set()).add(y); nb.setdefault(y, set()).add(x)
    return nb
def pool(pn, pc, V, nb, a=0.5):
    pcd = dict(zip(zip(V.qi, V.cand), pc))
    pn2 = {i: (p + a * sum(pn[j] for j in nb.get(i, ()) if j in pn)) / (1 + a * len(nb.get(i, ()))) for i, p in pn.items()}
    pc2 = np.array([(pcd[(i, c)] + a * sum(pcd.get((j, c), 0.) for j in nb.get(i, ()))) / (1 + a * len(nb.get(i, ()))) for i, c in zip(V.qi, V.cand)])
    return pn2, pc2
