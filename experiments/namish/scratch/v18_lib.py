"""v18 building blocks: scratch-model distributions, pair features in ONE similarity space (scratch PCA-whitened),
same-animal model trained on the calibrated (test-like) splits, pooling, and the expected-AP override of a base ranking."""
import sys, numpy as np, pandas as pd, lightgbm as lgb
sys.path.append('/home/claude/work')
from model import zw
from sbase import POS, NEW
import group_pool as gp
from group_pool import pair_table, pool, rank5
from pairfeat2 import add_pair2, PF2

PFALL = gp.PF + PF2


def dists(C, Q, pc, pn, key=('split', 'qid')):
    C = C.assign(pc=pc); pnd = dict(zip(zip(Q[key[0]], Q[key[1]]), pn)); out = {}
    for k, g in C.groupby(list(key)):
        w = g.pc.values / max(g.pc.values.sum(), 1e-9); d = dict(zip(g.cand, (1 - pnd[k]) * w)); d[NEW] = pnd[k]; out[k] = d
    for k, p in pnd.items():
        out.setdefault(k, {NEW: p})
    return out


def pairs_features(L, Dk):
    """L: a, b, inl, split (pairs inside one query set). Recompute gsim in the scratch space, then all pair features."""
    Z = zw(); L = L[['a', 'b', 'inl', 'split']].copy()
    L['gsim'] = np.einsum('ij,ij->i', Z[[POS[x] for x in L.a]], Z[[POS[x] for x in L.b]]); L['seed'] = L.split
    keys = list(Dk); qi = {k: i for i, k in enumerate(keys)}; Pq = {qi[k]: Dk[k] for k in keys}
    L = pair_table(L); L = add_pair2(L, Pq, qi)
    return L, Pq, qi


def weights(L, qi, col='p2'):
    W = {}
    for s, a, b, p in zip(L.split, L.a, L.b, L[col]):
        i, j = qi.get((s, a)), qi.get((s, b))
        if i is not None and j is not None:
            W.setdefault(i, []).append((j, p))
    return W


def eap(r, d):
    return sum(d.get(x, 0) / (k + 1) for k, x in enumerate(r[:5]))


def override(base, Qd, margin=0.05):
    alt = rank5(Qd)
    return (alt if eap(alt, Qd) - eap(base, Qd) > margin else list(base)), alt
