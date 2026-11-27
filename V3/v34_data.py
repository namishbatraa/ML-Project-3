"""v34 step 2: LNBNN evidence for the decision layer.
Starts from V3's decision datasets (dec_val.pkl on V2's 10 test-like splits, dec_test.pkl) and adds, per query:
  1. LNBNN scores (lnbnn.py) for every candidate row, with the split's gallery mask (query never in its own gallery);
  2. LNBNN candidate expansion: the top V34_LNB_CAND (default 5) identities by image-level LNBNN that are not already
     candidates become new rows (cosine / centroid / viewpoint features filled in, V2's posterior merged if it has one);
  3. LNBNN-guided SIFT with the camera-trap background check (sift_bg.py) for the candidates that matter
     (V2's top 3, LNBNN's top 3, our SIFT top 3, all expansion rows): 2 best LNBNN photos + 2 best cosine photos each.
No labels of the evaluated queries are used anywhere (truth/y are only attached for the later grouped CV).
Usage: python v34_data.py val ; python v34_data.py test     -> WORK/dec34_val.pkl, WORK/dec34_test.pkl"""
from config import *
import warnings; warnings.filterwarnings('ignore')
import os, sys, pickle, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from common import tr, te, pos, l2n, X
from v34_extra import spaces
from fusion import his_table
from lnbnn import Scorer, LNB_KEYS
from sift_bg import match_bg

NEW = 'new_individual'
LNB_CAND = int(os.environ.get('V34_LNB_CAND', 5))
GLOB_CAND = int(os.environ.get('V34_GLOB_CAND', 3))   # extra candidates from the sw and lda spaces
ESP = ('sw', 'lda', 'hub', 'krec')
IMG_LNB, IMG_COS, CHECK_TOP = 2, 2, 3
PROCS = int(os.environ.get('V34_PROCS', 2))
PAIRS = WORK + 'pairs34.pkl'
Z = np.load(WORK + 'Z1024tr.npy')
FID = pd.concat([tr, te], ignore_index=True).id.values
VP = dict(zip(pd.concat([tr, te]).id, pd.concat([tr, te]).viewpoint.fillna('na')))
QCOLS = ['qi', 'qid', 'seed', 'sp', 'qidx', 'truth', 'is_hy', 'split', 'sh_pnew', 'sh_pmaxk', 'sh_newpos',
         'top1', 'top2', 'qq_max', 'qq_nb_top', 'qq_gap', 'n_kp_q', 'n_cands', 'inl_q_max', 'inl_second']
from v34_feats import LF34, QF34


def side(v): return 'L' if 'left' in v else ('R' if 'right' in v else 'O')
def _m(p): return match_bg(*p)


def gallery(sp, split):
    """val: V2's gallery rule for that split (as mkval_s.pool_def); test: every training photo of the species"""
    rows = np.where(tr.species.values == sp)[0]
    if split == 'test': return rows
    z = np.load(f'{SH}/portfolio_forecast_cache/{sp}_{split}.npz', allow_pickle=True)
    q = set(z['query'].astype(int)); new_ids = set(z['groups'][~z['known']])
    return np.array([r for r in rows if r not in q and tr.identity.values[r] not in new_ids])


def top2(M):
    s = -np.sort(-M, 1)
    return s[:, 0], s[:, 0] - (s[:, 1] if M.shape[1] > 1 else 0)


def process(V, sp, split, scorers, cache, pool):
    t0 = time.time()
    g = gallery(sp, split); gids = tr.id.values[g]; glab = tr.identity.values[g]
    if sp not in scorers: scorers[sp] = Scorer(sp, tr.id.values, tr.identity.values)
    S = scorers[sp]; gm = S.mask(gids)
    present = np.isin(S.names, np.unique(glab))
    gidx = np.array([S.gpos[x] for x in gids])
    qids = pd.unique(V.qid); qrow = {q: i for i, q in enumerate(qids)}
    L = {k: np.zeros((len(qids), len(S.names)), np.float32) for k in LNB_KEYS}
    IMG = np.zeros((len(qids), len(gids)), np.float32)
    for i, q in enumerate(qids):
        sc = S.score(q, gm)
        for k in LNB_KEYS: L[k][i] = sc[k]
        IMG[i] = sc['img'][gidx]
    RK = {}
    for k in LNB_KEYS:
        M = np.where(present[None, :], L[k], -1.)
        RK[k] = np.argsort(np.argsort(-M, 1), 1)
        L[k] = np.where(present[None, :], L[k], 0.)
    # cosine (Z, the same space as feats6 'sim'), identity max / second / centroid, gallery photos per identity
    Qz = Z[[pos[x] for x in qids]]; Gz = Z[[pos[x] for x in gids]]; SC = Qz @ Gz.T
    ul, inv = np.unique(glab, return_inverse=True); cnt = np.bincount(inv)
    IDM = np.full((len(qids), len(ul)), -9, np.float32)
    for j in range(len(ul)): IDM[:, j] = SC[:, inv == j].max(1)
    cent = np.zeros((len(ul), Gz.shape[1]), np.float32); np.add.at(cent, inv, Gz); CEN = Qz @ l2n(cent).T
    IDRK = np.argsort(np.argsort(-IDM, 1), 1); umap = {c: j for j, c in enumerate(ul)}
    gl = {c: np.where(inv == j)[0] for j, c in enumerate(ul)}
    # extra gallery-fitted spaces (v34_extra.py): identity max, rank
    ES = spaces(X[[pos[x] for x in qids]], X[[pos[x] for x in gids]], glab); EM, ER = {}, {}
    for k, Sk in ES.items():
        M = np.full((len(qids), len(ul)), -9, np.float32)
        for j in range(len(ul)): M[:, j] = Sk[:, inv == j].max(1)
        EM[k] = M; ER[k] = np.argsort(np.argsort(-M, 1), 1)
    del ES
    # --- 2. expansion rows
    have = set(zip(V.qid, V.cand)); first = V.drop_duplicates('qid').set_index('qid')
    qc = [c for c in QCOLS if c in V.columns and c != 'qid']
    H, _ = his_table(sp, split, FID); Hd = H.set_index(['qid', 'cand'])[['sh_p', 'sh_prank', 'sh_brank']]
    add = []
    for q in qids:
        i = qrow[q]
        for j in np.argsort(-np.where(present, L['lnb_img'][i], -1.))[:LNB_CAND]:
            c = S.names[j]
            if L['lnb_img'][i, j] > 0 and (q, c) not in have: add.append((q, c)); have.add((q, c))
        for k in ('sw', 'lda'):
            for j in np.argsort(-EM[k][i])[:GLOB_CAND]:
                c = ul[j]
                if (q, c) not in have: add.append((q, c)); have.add((q, c))
    A = pd.DataFrame(add, columns=['qid', 'cand'])
    if len(A): A = A.merge(first[qc], left_on='qid', right_index=True, how='left').assign(is_lnb_exp=1)
    if len(A):
        A = A.merge(Hd, left_on=['qid', 'cand'], right_index=True, how='left')
        A['sh_p'] = A.sh_p.fillna(0); A['sh_prank'] = A.sh_prank.fillna(60); A['sh_brank'] = A.sh_brank.fillna(5)
        A['sh_p_rel'] = A.sh_p / (A.sh_pmaxk + 1e-6); A['sh_logit'] = np.log((A.sh_p + 1e-5) / (1 - A.sh_p + 1e-5))
        A['y'] = (A.cand == A.truth).astype(int) if split != 'test' else 0
        ii = A.qid.map(qrow).values; jj = A.cand.map(umap).values
        A['sim'] = IDM[ii, jj]; A['rank'] = IDRK[ii, jj]; A['gap'] = IDM[ii].max(1) - A.sim.values
        A['cent'] = CEN[ii, jj]; A['ngal'] = cnt[jj]
        s2, vs, vo = [], [], []
        for i, j in zip(ii, jj):
            gi = np.where(inv == j)[0]; s = np.sort(SC[i, gi])[::-1]; s2.append(s[1] if len(s) > 1 else -1)
            vq = side(VP[qids[i]]); vg = side(VP[gids[gi[np.argmax(SC[i, gi])]]])
            vs.append(int(vq == vg and vq != 'O')); vo.append(int({vq, vg} == {'L', 'R'}))
        A['sim2'] = s2; A['vp_same'] = vs; A['vp_opp'] = vo
        V = pd.concat([V.assign(is_lnb_exp=0), A], ignore_index=True)
    else:
        V = V.assign(is_lnb_exp=0)
    # --- 1. LNBNN features
    ii = V.qid.map(qrow).values; cc = np.searchsorted(S.names, V.cand.values)
    assert (S.names[np.minimum(cc, len(S.names) - 1)] == V.cand.values).all()
    for k in LNB_KEYS:
        mx, gp = top2(L[k]); v = L[k][ii, cc]
        V[k] = v; V[k + '_rel'] = np.where(mx[ii] > 0, v / np.maximum(mx[ii], 1e-9), 0.)
        V['q_' + k + '_max'] = mx[ii]; V['q_' + k + '_gap'] = gp[ii]
        if k in ('lnb', 'lnb_img', 'lnb_uimg'): V[k + '_rank'] = RK[k][ii, cc]
    V['lnb_img_share'] = np.where(V.lnb > 0, V.lnb_img / np.maximum(V.lnb, 1e-6), 0.)
    uu = V.cand.map(umap).values
    for k in ESP:
        srt = -np.sort(-EM[k], 1); v = EM[k][ii, uu]
        V[k + '_sim'] = v; V[k + '_rank'] = ER[k][ii, uu]; V[k + '_gap'] = srt[ii, 0] - v
        V['q_' + k + '_top1'] = srt[ii, 0]; V['q_' + k + '_gap12'] = (srt[:, 0] - srt[:, 1])[ii]
    # neighbour queries' LNBNN (transductive, no labels): best (cosine x relative image-LNBNN) among the 5 most
    # similar other queries with cosine > 0.5
    Sqq = Qz @ Qz.T; np.fill_diagonal(Sqq, -9); nbq = np.argsort(-Sqq, 1)[:, :5]
    Wq = np.where(np.take_along_axis(Sqq, nbq, 1) > 0.5, np.take_along_axis(Sqq, nbq, 1), 0.)
    Rl = L['lnb_img'] / np.maximum(L['lnb_img'].max(1, keepdims=True), 1e-9)
    V['nbq_lnb'] = np.max(Wq[ii] * Rl[nbq[ii], cc[:, None]], 1)
    # --- 3. LNBNN-guided SIFT with background check
    chk = ((V.sh_brank < CHECK_TOP) | (V.lnb_img_rank < CHECK_TOP) | (V.is_lnb_exp == 1)
           | (V.groupby('qid').inl_max.rank(ascending=False, method='first') <= CHECK_TOP)).values
    plan = {}
    for r in np.where(chk)[0]:
        q, c = V.qid.values[r], V.cand.values[r]; gi = gl.get(c)
        if gi is None: continue
        i = qrow[q]; sl = IMG[i, gi]
        bl = [x for x in gi[np.argsort(-sl)[:IMG_LNB]] if IMG[i, x] > 0]
        bc = list(gi[np.argsort(-SC[i, gi])[:IMG_COS]])
        plan[r] = (bl[0] if bl else None, list(dict.fromkeys(bl + bc)))
    need = list({(V.qid.values[r], gids[x]) for r, (_, xs) in plan.items() for x in xs} - cache.keys())
    if need: cache.update(zip(need, pool.map(_m, need, chunksize=64)))
    F = {k: (V[k].values.astype(float) if k in V else np.full(len(V), np.nan))
         for k in ['s4_checked', 's4_inl_max', 's4_clean_max', 's4_n6_clean', 's4_best_bg', 's4_inl_lnbimg',
                   'inl_max', 'inl_sum', 'inl_first', 'good_max', 'scale_best', 'inl_n8', 'n_checked']}
    for k in ['s4_checked', 's4_inl_max', 's4_clean_max', 's4_n6_clean', 's4_best_bg', 's4_inl_lnbimg']: F[k][:] = np.nan
    exp = V.is_lnb_exp.values == 1; qv = V.qid.values
    for r, (bl, xs) in plan.items():
        M = [cache[(qv[r], gids[x])] for x in xs]
        inl = np.array([m[1] for m in M]); cl = np.array([m[5] for m in M]); b = int(np.argmax(inl))
        F['s4_checked'][r] = len(xs); F['s4_inl_max'][r] = inl.max(); F['s4_clean_max'][r] = cl.max()
        F['s4_n6_clean'][r] = (cl >= 6).sum(); F['s4_best_bg'][r] = float(inl[b] > 0 and cl[b] == 0)
        F['s4_inl_lnbimg'][r] = cache[(qv[r], gids[bl])][1] if bl is not None else 0
        if exp[r]:                                # fill V3's own SIFT fields for the new rows
            F['inl_max'][r] = inl.max(); F['inl_sum'][r] = inl.sum(); F['inl_first'][r] = inl[0]
            F['good_max'][r] = max(m[0] for m in M); F['scale_best'][r] = M[b][2]
            F['inl_n8'][r] = (inl >= 8).sum(); F['n_checked'][r] = len(xs)
    for k, v in F.items(): V[k] = v
    # V3's per-query SIFT summaries stay as they were (so V3's own features are unchanged for the original rows);
    # new rows get their within-query share
    V.loc[exp, 'inl_frac'] = V.inl_max[exp] / (V.inl_q_max[exp] + 1)
    gq = V.groupby('qid').s4_clean_max
    V['q_s4_clean_max'] = gq.transform('max')
    V['q_s4_clean_second'] = gq.transform(lambda s: np.sort(s.fillna(0).values)[-2] if len(s) > 1 else 0)
    V['s4_clean_rank'] = gq.rank(ascending=False, method='first')
    V['s4_clean_minus_q'] = V.s4_clean_max - V.q_s4_clean_max
    print(f'{sp} {split}: {len(qids)} queries, +{len(A)} LNBNN rows, {len(need)} new SIFT pairs, '
          f'{time.time() - t0:.0f}s', flush=True)
    return V


if __name__ == '__main__':
    mode = sys.argv[1]; pool = Pool(PROCS)
    cache = pickle.load(open(PAIRS, 'rb')) if os.path.exists(PAIRS) else {}
    V = pickle.load(open(WORK + ('dec_val.pkl' if mode == 'val' else 'dec_test.pkl'), 'rb'))
    V = V.drop(columns=[c for c in V.columns if c in LF34 + QF34 or c.startswith('lk_')])
    scorers, out = {}, []
    for (sp, split), G in V.groupby(['sp', 'split'], sort=False):
        out.append(process(G.reset_index(drop=True), sp, str(split), scorers, cache, pool))
        pickle.dump(cache, open(PAIRS, 'wb'), protocol=4)
    V = pd.concat(out, ignore_index=True); V['is_hy'] = (V.sp == 'hyena').astype(int)
    if mode == 'val':
        known = V[V.truth != NEW]
        print('known-query recall (truth among candidates):',
              round(known[known.is_lnb_exp == 0].groupby('qi').y.max().reindex(known.qi.unique()).fillna(0).mean(), 4),
              '->', round(known.groupby('qi').y.max().mean(), 4), flush=True)
    pickle.dump(V, open(WORK + ('dec34_val.pkl' if mode == 'val' else 'dec34_test.pkl'), 'wb'), protocol=4)
    print('saved', len(V), 'rows', flush=True)
