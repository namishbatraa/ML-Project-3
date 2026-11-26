"""Richer same-animal features for query-query pairs.
Adds: agreement of the two photos' gallery evidence (same top candidate, overlap of probability vectors,
both look new), shared-neighbour (k-reciprocal) overlap, raw-MiewID cosine and viewpoint-pair type."""
import numpy as np, pandas as pd
from common import X, l2n
from sidefeat import QSIDE

POS = {i: k for k, i in enumerate(pd.read_csv('/home/claude/data/miewid_ids.csv').iloc[:, 0])}
NEW = 'new_individual'
SP = {s: k for k, s in enumerate(['LL', 'RR', 'FF', 'BB', 'LR', 'FL', 'FR', 'BL', 'BR', 'BF'])}


def side_pair(a, b):
    s = ''.join(sorted(QSIDE[a] + QSIDE[b], key=lambda c: 'BFLRO'.index(c)))
    return SP.get(s if s[::-1] != s else s, 10) if 'O' not in s else 11


def add_pair2(L, P, idx, key='split'):
    """L: pair table from group_pool.pair_table; P: qi -> {label: prob}; idx: (split, qid) -> qi."""
    Z = l2n(X).astype(np.float32)
    ia = np.array([POS[a] for a in L.a]); ib = np.array([POS[b] for b in L.b]); rc = np.empty(len(L), np.float32)
    for k in range(0, len(L), 20000):   # chunked: full gather would need ~4 GB
        rc[k:k + 20000] = np.einsum('ij,ij->i', Z[ia[k:k + 20000]], Z[ib[k:k + 20000]])
    L['raw_cos'] = rc
    nb = L.groupby([key, 'a']).b.apply(set).to_dict()
    sh = []; jac = []
    for s, a, b in zip(L[key], L.a, L.b):
        A = nb.get((s, a), set()); B = nb.get((s, b), set()); i = len(A & B); sh.append(i); jac.append(i / max(len(A | B), 1))
    L['shared_nb'] = sh; L['jac_nb'] = jac
    t1s, dot, cosv, pna, pnb, ov, rkb = [], [], [], [], [], [], []
    for s, a, b in zip(L[key], L.a, L.b):
        pa = P.get(idx.get((s, a)), {NEW: .5}); pb = P.get(idx.get((s, b)), {NEW: .5})
        ka = {k: v for k, v in pa.items() if k != NEW}; kb = {k: v for k, v in pb.items() if k != NEW}
        ta = max(ka, key=ka.get) if ka else None; tb = max(kb, key=kb.get) if kb else None
        t1s.append(float(ta is not None and ta == tb))
        common = set(ka) & set(kb); d = sum(ka[c] * kb[c] for c in common)
        na = np.sqrt(sum(v * v for v in ka.values())); nb_ = np.sqrt(sum(v * v for v in kb.values()))
        dot.append(d); cosv.append(d / max(na * nb_, 1e-9))
        pna.append(pa.get(NEW, .5)); pnb.append(pb.get(NEW, .5))
        ov.append(len(common) / max(len(set(ka) | set(kb)), 1))
        order = sorted(kb, key=lambda k: -kb[k]); rkb.append(order.index(ta) + 1 if ta in kb else 30)
    L['top1_same'] = t1s; L['pdot'] = dot; L['pcos'] = cosv; L['pn_min'] = np.minimum(pna, pnb); L['pn_max'] = np.maximum(pna, pnb)
    L['cand_ov'] = ov; L['rk_atop_in_b'] = rkb
    L['side_pair'] = [side_pair(a, b) for a, b in zip(L.a, L.b)]
    return L


PF2 = ['raw_cos', 'shared_nb', 'jac_nb', 'top1_same', 'pdot', 'pcos', 'pn_min', 'pn_max', 'cand_ov', 'rk_atop_in_b', 'side_pair']
HOLD = {'hyena': ['73991', '90131'], 'leopard': ['73991', '8881']}   # fixed before any G2 result was seen
