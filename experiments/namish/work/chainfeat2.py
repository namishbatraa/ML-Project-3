"""Two-hop verified chains and link-component votes.

For a query q and candidate identity c, evidence can reach q through other test queries
whose photos were matched to q by SIFT+RANSAC (a verified link). chainfeat.add_chain uses
one hop. This adds:
  lk2_inl  : best inliers to c among queries two hops away (q-b-d), path bottleneck >= thr
  lk2_min  : bottleneck of that best path, min(inl_qb, inl_bd, inl_dc)
  lk_vote  : number of 1-hop linked queries whose own best-inlier candidate is c
  cm_inl   : best inliers to c among all other members of q's link component (strong links)
  cm_vote  : fraction of component members whose best-inlier candidate is c
  cm_n     : component size
"""
import numpy as np, pandas as pd


def _components(edges, nodes):
    parent = {n: n for n in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return {n: find(n) for n in nodes}


def add_chain2(V, L, poolcol='split', thr=8, thr_comp=15, comp_cap=30):
    L = L[L.inl >= thr]
    inl_d = V.groupby([poolcol, 'qid', 'cand']).inl_max.max().to_dict()
    best = V.sort_values('inl_max', ascending=False).groupby([poolcol, 'qid']).head(1)
    bestc = {(p, q): (c if i >= thr else None) for p, q, c, i in zip(best[poolcol], best.qid, best.cand, best.inl_max)}
    nb = {}
    for p, a, b, i in zip(L[poolcol], L.a, L.b, L.inl):
        nb.setdefault((p, a), {})
        nb[(p, a)][b] = max(i, nb[(p, a)].get(b, 0))
        nb.setdefault((p, b), {})
        nb[(p, b)][a] = max(i, nb[(p, b)].get(a, 0))
    # components on strong links, per pool
    comp = {}
    Ls = L[L.inl >= thr_comp]
    for p, g in Ls.groupby(poolcol):
        nodes = set(g.a) | set(g.b)
        r = _components(zip(g.a, g.b), nodes)
        for n, root in r.items():
            comp[(p, n)] = (p, root)
    members = {}
    for k, root in comp.items():
        members.setdefault(root, []).append(k[1])

    n = len(V)
    lk2 = np.zeros(n, np.float32); lk2m = np.zeros(n, np.float32); vote = np.zeros(n, np.float32)
    cmi = np.zeros(n, np.float32); cmv = np.zeros(n, np.float32); cmn = np.zeros(n, np.float32)
    for r, (p, q, c) in enumerate(zip(V[poolcol], V.qid, V.cand)):
        n1 = nb.get((p, q), {})
        v = 0
        for b in n1:
            if bestc.get((p, b)) == c:
                v += 1
        vote[r] = v
        bi = 0.; bm = 0.
        for b, iqb in n1.items():
            for d, ibd in nb.get((p, b), {}).items():
                if d == q or d in n1:
                    continue
                x = inl_d.get((p, d, c))
                if x is None or x != x:
                    continue
                m = min(iqb, ibd, x)
                if m > bm or (m == bm and x > bi):
                    bm = m; bi = x
        lk2[r] = bi; lk2m[r] = bm
        root = comp.get((p, q))
        if root is not None:
            mem = [m for m in members[root] if m != q]
            cmn[r] = len(mem) + 1
            if 0 < len(mem) <= comp_cap:
                xs = [inl_d.get((p, m, c), 0) for m in mem]
                xs = [x for x in xs if x == x]
                cmi[r] = max(xs) if xs else 0
                cmv[r] = sum(bestc.get((p, m)) == c for m in mem) / len(mem)
    V['lk2_inl'] = lk2; V['lk2_min'] = lk2m; V['lk_vote'] = vote
    V['cm_inl'] = cmi; V['cm_vote'] = cmv; V['cm_n'] = cmn
    return V


CH2 = ['lk2_inl', 'lk2_min', 'lk_vote', 'cm_inl', 'cm_vote', 'cm_n']
