"""Linked-photo pooling: average v30's P(new) and P(animal) over photos joined by strong query-query links
(SIFT inliers >= T or MiewID cosine >= G; ~99% same animal), then apply the v30 rule."""
from exp_w import *
import glob
def links_val():
    L = pd.concat([pickle.load(open(f, 'rb')).assign(sp=f.split('_')[-2]) for f in glob.glob(WORK + 'qqS_*.pkl')]); L['split'] = L.seed.str[1:]
    key = {(s, sp, qid): i for i, s, sp, qid in zip(q.index, q.split.astype(str), q.sp, q.qid)}
    L['ia'] = [key.get(k) for k in zip(L.split, L.sp, L.a)]; L['ib'] = [key.get(k) for k in zip(L.split, L.sp, L.b)]
    return L.dropna(subset=['ia', 'ib'])
def smooth(pn, pc, Vt, L, T=15, G=0.5, a=1.0):
    d = L[(L.inl >= T) | (L.gsim >= G)]
    nb = {}
    for x, y in zip(d.ia, d.ib): nb.setdefault(x, set()).add(y); nb.setdefault(y, set()).add(x)
    pcd = dict(zip(zip(Vt.qi, Vt.cand), pc))
    pn2 = {}
    for i, p in pn.items():
        n = nb.get(i, ()); pn2[i] = (p + a * sum(pn[j] for j in n)) / (1 + a * len(n)) if n else p
    pc2 = np.array([(pcd[(i, c)] + a * sum(pcd.get((j, c), 0.) for j in nb.get(i, ()))) / (1 + a * len(nb.get(i, ()))) for i, c in zip(Vt.qi, Vt.cand)])
    return pn2, pc2
if __name__ == '__main__':
    pn0, pc0, _, _ = pickle.load(open(WORK + 'oof_w2_012.pkl', 'rb'))
    base = v30_rule(pn0, pc0); show('v30', base)
    L = links_val()
    for T, G, a in [(15, 0.5, 1.0), (8, 0.45, 1.0), (15, 0.5, 0.5), (30, 0.6, 1.0)]:
        pn2, pc2 = smooth(pn0, pc0, V, L, T, G, a)
        show(f'pooled T={T} G={G} a={a}', v30_rule(pn2, pc2), base)
        show(f'  pooled P(animal) only', v30_rule(pn0, pc2), base)
