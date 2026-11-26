"""Sighting-held-out validation splits, calibrated to look like the real test (label-free).
A sighting = connected component of an identity's photos linked by >= T_inl SIFT inliers or cosine >= T_cos."""
import numpy as np, pandas as pd, pickle, networkx as nx
from sbase import *

WP = None


def sightings(T_inl, T_cos):
    global WP
    if WP is None:
        WP = pickle.load(open(f'{D}/scratch_within_pairs.pkl', 'rb'))
    E = WP[(WP.inl >= T_inl) | (WP.cos >= T_cos)]
    G = nx.Graph(); G.add_nodes_from(tr.id); G.add_edges_from(zip(E.a, E.b))
    sid = {}
    for k, comp in enumerate(nx.connected_components(G)):
        for x in comp:
            sid[x] = k
    return sid


def make_split(sp, seed, sid, new_frac=0.25, q_frac=0.30, pi=0.0):
    rng = np.random.default_rng(seed)
    t = tr[tr.species == sp].copy(); t['sid'] = t.id.map(sid)
    nq = int(q_frac * len(t)); n_new = int(new_frac * nq)
    idents = np.array(t.identity.unique(), dtype=object); rng.shuffle(idents)   # object array: safe in-place shuffle
    cnt = t.identity.value_counts()
    new_ids, got = [], 0
    for i in idents:                       # whole animals -> new_individual
        if got >= n_new:
            break
        if cnt[i] <= 40:                   # avoid spending the new budget on one huge catalogue animal
            new_ids.append(i); got += cnt[i]
    rest = t[~t.identity.isin(new_ids)]
    S = rest.groupby(['identity', 'sid']).size().reset_index(name='n')
    S = S.sample(frac=1, random_state=seed)
    nsig = rest.groupby('identity').sid.nunique()
    left = nsig.to_dict(); q_known, need = [], nq - got
    single = set()
    if pi > 0:                             # a share pi of known queries: single photos (sighting partly in gallery)
        cnt_r = rest.identity.value_counts().to_dict(); budget = int(pi * need)
        for x, i in zip(*[a[rng.permutation(len(rest))] for a in (rest.id.values, rest.identity.values)]):
            if budget <= 0:
                break
            if cnt_r[i] > 1:
                single.add(x); cnt_r[i] -= 1; budget -= 1
        need -= len(single)
    for i, s, n in zip(S.identity, S.sid, S.n):  # whole sightings -> known queries, keep >= 1 sighting in gallery
        if need <= 0:
            break
        if left[i] > 1 and n <= max(need, 1) * 2:
            q_known.append((i, s)); left[i] -= 1; need -= n
    qk = set(q_known)
    isq = t.identity.isin(new_ids) | pd.Series([(i, s) in qk or x in single for x, i, s in zip(t.id, t.identity, t.sid)], index=t.index)
    q = t[isq]; g = t[~isq]
    truth = np.where(q.identity.isin(new_ids), NEW, q.identity)
    return q.id.values, truth, g.id.values, g.identity.values


def query_stats(qids, gids, Zw):
    """Label-free features of each query against a gallery (cosine only; cheap)."""
    Q = Zw[[POS[i] for i in qids]]; G = Zw[[POS[i] for i in gids]]; S = Q @ G.T
    top = -np.sort(-S, 1)[:, :10]
    return pd.DataFrame({'c1': top[:, 0], 'c2': top[:, 1], 'c10': top[:, 9], 'gap': top[:, 0] - top[:, 1], 'mean10': top.mean(1)})


def query_stats_sift(qids, gids, Zw, pool, k=5):
    """cosine stats + best SIFT inliers among the k cosine-nearest gallery photos (label-free)."""
    st = query_stats(qids, gids, Zw)
    Q = Zw[[POS[i] for i in qids]]; G = Zw[[POS[i] for i in gids]]; nn = np.argsort(-(Q @ G.T), 1)[:, :k]
    pairs = [(a, gids[j]) for a, row in zip(qids, nn) for j in row]
    inl = np.array(pool.map(_m, pairs, chunksize=256)).reshape(len(qids), k)
    st['inl1'] = np.log1p(inl.max(1)); st['inl_nn1'] = np.log1p(inl[:, 0])
    return st


def _m(p):
    return match2(p[0], p[1])[1]
