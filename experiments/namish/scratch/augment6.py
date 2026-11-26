"""S6 = S4 tables with re-done SIFT verification: per candidate, the 2 most similar photos + the 2 most similar
photos from the query's side; leopards verify the top-15 candidates (hyenas top-10)."""
import warnings; warnings.filterwarnings('ignore')
import sys, glob, os, pickle, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.append('/home/claude/work')
from model import zw, QSIDE, SIFTX
from model2 import sift_many, save_cache
from splits import sightings, make_split
from sbase import D, NEW, tr, POS
CAL = {'hyena': (60, 0.25), 'leopard': (30, 0.5)}
SCOLS = ['s_max', 's_sum', 's_n8', 's_2nd', 's_same_max', 'sifted', 's_gap']


def resift(C, qids, gids, glab, sp, pool):
    Z = zw(); Sw = Z[[POS[i] for i in qids]] @ Z[[POS[i] for i in gids]].T
    uid, inv = np.unique(glab, return_inverse=True); cidx = {u: k for k, u in enumerate(uid)}
    gs = np.array([QSIDE[g] for g in gids]); KS = 15 if sp == 'leopard' else 10
    jobs = []
    for q, cand, cr in zip(C.q.values, C.cand.values, C.crank.values):
        if cr >= KS:
            continue
        ph = np.where(inv == cidx[cand])[0]; o = ph[np.argsort(-Sw[q, ph])]
        same = o[gs[o] == QSIDE[qids[q]]]
        sel = list(dict.fromkeys(list(o[:2]) + list(same[:2])))
        jobs += [(q, cand, gids[j], gs[j] == QSIDE[qids[q]]) for j in sel]
    J = pd.DataFrame(jobs, columns=['q', 'cand', 'g', 'same']); J['inl'] = sift_many([(qids[q], g) for q, g in zip(J.q, J.g)], pool)
    agg = J.groupby(['q', 'cand']).inl.agg(s_max='max', s_sum='sum', s_n8=lambda x: (x >= 8).sum())
    agg['s_2nd'] = J.groupby(['q', 'cand']).inl.apply(lambda x: np.sort(x.values)[-2] if len(x) > 1 else 0)
    ss = J[J.same].groupby(['q', 'cand']).inl
    agg['s_same_max'] = ss.max(); agg['s_ss_n8'] = ss.apply(lambda x: (x >= 8).sum()); agg['s_ss_cnt'] = ss.size()
    C = C.drop(columns=[c for c in SCOLS if c in C.columns]).merge(agg.reset_index(), on=['q', 'cand'], how='left')
    C['sifted'] = C.s_max.notna().astype(np.float32); C['s_gap'] = C.groupby('q').s_max.transform('max') - C.s_max
    C['s_ss_cnt'] = C.s_ss_cnt.fillna(0); C['s_ss_n8'] = C.s_ss_n8.fillna(0)
    return C


def requery(Qd, C):
    g = C.groupby('q'); Qd = Qd.copy()
    Qd['s1'] = g.s_max.max().reindex(Qd.index); Qd['s2'] = g.s_max.apply(lambda x: np.sort(x.dropna().values)[-2] if x.notna().sum() > 1 else 0).reindex(Qd.index)
    Qd['n_s8'] = g.s_n8.apply(lambda x: (x > 0).sum()).reindex(Qd.index)
    Qd['ss1'] = g.s_same_max.max().reindex(Qd.index)
    return Qd


if __name__ == '__main__':
    from mkval_s import pool_def
    pool = Pool(2); qv = pickle.load(open(f'{D}/v13val.pkl', 'rb')); specs = []
    for f in sorted(glob.glob(f'{D}/scratch_split_*.pkl')):
        sp, seed = f.split('_')[-2], f.split('_')[-1][:-4]; _, Qd, gi, gl = pickle.load(open(f, 'rb')); specs.append(('cal', sp, seed, Qd.qid.values, gi, gl))
    for sp in ['hyena', 'leopard']:
        sid = sightings(CAL[sp][0], 9)
        for seed in range(11, 17):
            qi_, truth, gi, gl = make_split(sp, seed, sid, q_frac=0.12, pi=CAL[sp][1]); specs.append(('c88', sp, str(seed), qi_, gi, gl))
    for (sp, s), g in qv.groupby(['sp', 'split']):
        gi = pool_def(sp, s)[1]; specs.append(('anc', sp, s, g.qid.values, tr.id.values[gi], tr.identity.values[gi]))
    for kind, sp, s, qids, gids, glab in specs:
        out = f'{D}/s6_{kind}_{sp}_{s}.pkl'
        if os.path.exists(out):
            continue
        C, Qd = pickle.load(open(f'{D}/s4_{kind}_{sp}_{s}.pkl', 'rb')); assert list(Qd.qid) == list(qids)
        C = resift(C, qids, gids, glab, sp, pool); Qd = requery(Qd, C); pickle.dump((C, Qd), open(out, 'wb')); save_cache()
        print('s6', kind, sp, s, flush=True)
