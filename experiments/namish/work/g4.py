"""G4: learned (stage-2) pooling. For each photo m and candidate c (own candidates + siblings' top candidates),
features combine m's own evidence with its likely siblings' evidence; LightGBM learns how much to trust each.
Leak-free: identity-grouped folds (same crc folds as stage 1), stage-1 and pair probabilities are OOF."""
import numpy as np, pandas as pd, lightgbm as lgb
from group_pool import pool, rank5, crcfold
NEW = 'new_individual'
CF4 = ['own_p', 'in_own', 'own_rank', 'pool05', 'pool_rank', 's_sum', 's_max', 's_cnt', 's_conf', 'inl_max', 'sh_brank',
       'pn_own', 'pn_pool', 'sum_w', 'n_conf']
QF4 = ['pn_own', 'pn_pool', 'sum_w', 'n_conf', 'conf_pn', 'mx_own_p', 'mx_pool', 'mx_smax', 'agree', 'inl_q_max']


def build(qidx, P, Wx, V, inl_q_max, topk_nb=3):
    Q = pool(P, Wx, 0.5, 1)
    vinl = V.groupby(['qi', 'cand']).inl_max.max().to_dict(); vbr = V.groupby(['qi', 'cand']).sh_brank.min().to_dict()
    rows, qrows = [], []
    for m in qidx:
        own = {k: v for k, v in P[m].items() if k != NEW}; ownr = {c: r + 1 for r, c in enumerate(sorted(own, key=lambda k: -own[k]))}
        pl = {k: v for k, v in Q[m].items() if k != NEW}; plr = {c: r + 1 for r, c in enumerate(sorted(pl, key=lambda k: -pl[k]))}
        nb = Wx.get(m, []); sw = sum(w for _, w in nb); conf = [j for j, w in nb if w > 0.9]
        cands = set(own)
        for j, w in nb:
            if w > 0.3:
                kj = {k: v for k, v in P[j].items() if k != NEW}
                cands |= set(sorted(kj, key=lambda k: -kj[k])[:topk_nb])
        top1 = {j: max((k for k in P[j] if k != NEW), key=lambda k: P[j][k], default=None) for j, _ in nb}
        best_pool = max(pl, key=pl.get) if pl else None
        smax_all = 0.
        for c in cands:
            ssum = sum(w * P[j].get(c, 0) for j, w in nb); smax = max([w * P[j].get(c, 0) for j, w in nb], default=0)
            scnt = sum(w for j, w in nb if top1[j] == c); sconf = np.mean([P[j].get(c, 0) for j in conf]) if conf else 0
            smax_all = max(smax_all, smax)
            rows.append((m, c, own.get(c, 0), float(c in own), ownr.get(c, 30), pl.get(c, 0), plr.get(c, 30), ssum, smax, scnt, sconf,
                         vinl.get((m, c), np.nan), vbr.get((m, c), 30), P[m][NEW], Q[m][NEW], sw, len(conf)))
        qrows.append((m, P[m][NEW], Q[m][NEW], sw, len(conf), np.mean([P[j][NEW] for j in conf]) if conf else np.nan,
                      max(own.values(), default=0), max(pl.values(), default=0), smax_all,
                      np.mean([top1[j] == best_pool for j in conf]) if conf else np.nan, inl_q_max.get(m, np.nan)))
    C = pd.DataFrame(rows, columns=['qi', 'cand'] + CF4)
    Qd = pd.DataFrame(qrows, columns=['qi'] + QF4).set_index('qi')
    return C, Qd


def rank_from(pnew, C, pc):
    C = C.assign(pc=pc); out = {}
    for m, g in C.groupby('qi'):
        s = g.pc.values / max(g.pc.values.sum(), 1e-9); d = dict(zip(g.cand, (1 - pnew[m]) * s)); d[NEW] = pnew[m]
        out[m] = d
    for m in pnew:
        out.setdefault(m, {NEW: pnew[m]})
    return out
