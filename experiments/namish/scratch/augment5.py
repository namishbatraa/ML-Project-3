"""S5 = S4 tables + same-side similarity, sighting diversity, hub correction, normalised SIFT."""
import warnings; warnings.filterwarnings('ignore')
import sys, glob, os, pickle, numpy as np, pandas as pd
sys.path.append('/home/claude/work')
from model import zw, lda_space, QSIDE, SIFTX
from splits import sightings, make_split
from sbase import D, NEW, tr, te, POS
CAL = {'hyena': (60, 0.25), 'leopard': (30, 0.5)}
SID = {sp: sightings(CAL[sp][0], 9) for sp in CAL}


def augment(C, Qd, qids, gids, glab, sp):
    Z = zw(); Zl = lda_space(gids, glab)
    Q = Z[[POS[i] for i in qids]]; G = Z[[POS[i] for i in gids]]; Sw = Q @ G.T
    Sl = Zl[[POS[i] for i in qids]] @ Zl[[POS[i] for i in gids]].T
    uid, inv = np.unique(glab, return_inverse=True); cidx = {u: k for k, u in enumerate(uid)}
    gs = np.array([QSIDE[g] for g in gids]); qs = np.array([QSIDE[q] for q in qids])
    gsid = np.array([f'{l}|{SID[sp].get(g, g)}' for g, l in zip(gids, glab)])
    nsight = pd.Series(gsid).groupby(inv).nunique().reindex(range(len(uid))).fillna(1).values
    top50 = np.argsort(-Sw, 1)[:, :50]
    qi = C.q.values; ci = np.array([cidx[c] for c in C.cand.values])
    w_ss = np.full(len(C), -1., np.float32); l_ss = np.full(len(C), -1., np.float32); sh = np.zeros(len(C), np.float32)
    by_c = {c: np.where(inv == c)[0] for c in range(len(uid))}
    for r, (q, c) in enumerate(zip(qi, ci)):
        ph = by_c[c]; same = ph[gs[ph] == qs[q]]
        if len(same):
            w_ss[r] = Sw[q, same].max(); l_ss[r] = Sl[q, same].max()
        hit = top50[q][inv[top50[q]] == c]; sh[r] = len(set(gsid[hit]))
    C = C.copy(); C['w_ss_max'] = w_ss; C['l_ss_max'] = l_ss; C['w_ss_gap'] = C.w_max - w_ss
    C['n_sight'] = nsight[ci]; C['sight_hits'] = sh
    # hub correction: share of queries in this set whose top candidate (by rank sum) is this identity
    top = C.loc[C.groupby('q').rk_sum.idxmin(), ['q', 'cand']]; share = top.cand.value_counts() / len(qids)
    C['hub_share'] = C.cand.map(share).fillna(0).values
    C['hub_w'] = C.cand.map(pd.Series(Sw.max(0)).groupby(glab).mean()).values if False else C.cand.map(
        pd.Series([np.mean(np.sort(Sw[:, inv == c].max(1))[-10:]) for c in range(len(uid))], index=uid)).values
    nk = np.array([len(SIFTX[q]) for q in qids])
    C['s_norm'] = C.s_max / np.maximum(nk[qi], 1)
    return C


if __name__ == '__main__':
    from mkval_s import pool_def
    qv = pickle.load(open(f'{D}/v13val.pkl', 'rb'))
    specs = []
    for f in sorted(glob.glob(f'{D}/scratch_split_*.pkl')):
        sp, seed = f.split('_')[-2], f.split('_')[-1][:-4]; _, Qd, gi, gl = pickle.load(open(f, 'rb'))
        specs.append(('cal', sp, seed, Qd.qid.values, gi, gl))
    for sp in ['hyena', 'leopard']:
        sid = sightings(CAL[sp][0], 9)
        for seed in range(11, 17):
            qi_, truth, gi, gl = make_split(sp, seed, sid, q_frac=0.12, pi=CAL[sp][1]); specs.append(('c88', sp, str(seed), qi_, gi, gl))
    for (sp, s), g in qv.groupby(['sp', 'split']):
        gi = pool_def(sp, s)[1]; specs.append(('anc', sp, s, g.qid.values, tr.id.values[gi], tr.identity.values[gi]))
    for kind, sp, s, qids, gids, glab in specs:
        out = f'{D}/s5_{kind}_{sp}_{s}.pkl'
        if os.path.exists(out):
            continue
        C, Qd = pickle.load(open(f'{D}/s4_{kind}_{sp}_{s}.pkl', 'rb'))
        assert list(Qd.qid) == list(qids)
        C = augment(C, Qd, qids, gids, glab, sp); pickle.dump((C, Qd), open(out, 'wb')); print('s5', kind, sp, s, flush=True)
