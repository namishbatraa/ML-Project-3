"""S12: MLP identity space trained with within-identity interpolation augmentation (pairs of photos of the same
animal, preferring different viewpoints): x = l2n(a*x_i + (1-a)*x_j), a ~ U(0.2, 0.8). Refreshes the MLP-derived
features of the S4 tables (candidate sets unchanged)."""
import warnings; warnings.filterwarnings('ignore')
import sys, glob, os, pickle, numpy as np, pandas as pd
sys.path.append('/home/claude/work')
from sklearn.neural_network import MLPClassifier
from model import zw, QSIDE
from splits import sightings, make_split
from sbase import D, NEW, tr, POS, l2n
CAL = {'hyena': (60, 0.25), 'leopard': (30, 0.5)}


def mlp_aug(Xg, inv, sides, seed=0):
    rng = np.random.default_rng(seed); A, y = [Xg], [inv]
    by = pd.Series(range(len(inv))).groupby(inv).apply(list)
    for c, idx in by.items():
        if len(idx) < 2:
            continue
        for _ in range(len(idx)):
            i = rng.choice(idx); diff = [j for j in idx if j != i and sides[j] != sides[i]]; same = [j for j in idx if j != i]
            j = rng.choice(diff if diff and rng.random() < 0.7 else same); a = rng.uniform(0.2, 0.8)
            A.append(l2n((a * Xg[i] + (1 - a) * Xg[j])[None, :])); y.append(np.array([c]))
    X = np.vstack(A); Y = np.concatenate(y)
    return MLPClassifier(hidden_layer_sizes=(512,), alpha=1e-3, max_iter=200, random_state=seed).fit(X, Y)


def refresh(C, Qd, qids, gids, glab):
    Z = zw(); uid, inv = np.unique(glab, return_inverse=True); nI = len(uid)
    Xg = Z[[POS[i] for i in gids]]; Xq = Z[[POS[i] for i in qids]]
    m = mlp_aug(Xg, inv, np.array([QSIDE[g] for g in gids]))
    Pm = np.zeros((len(qids), nI), np.float32); Pm[:, m.classes_] = m.predict_proba(Xq)
    cidx = {u: k for k, u in enumerate(uid)}; ci = np.array([cidx[c] for c in C.cand]); qi = C.q.values
    rkm = np.argsort(np.argsort(-Pm, 1), 1)
    C = C.copy(); C['m_prob'] = Pm[qi, ci]; C['m_gap'] = Pm.max(1)[qi] - Pm[qi, ci]
    C['rk_sum'] = C.rk_sum - C.rk_m + rkm[qi, ci]; C['rk_m'] = rkm[qi, ci]
    s = -np.sort(-Pm, 1); Qd = Qd.copy(); Qd['m1'] = s[:, 0]; Qd['m_gap12'] = s[:, 0] - s[:, 1]
    return C, Qd


if __name__ == '__main__':
    from mkval_s import pool_def
    qv = pickle.load(open(f'{D}/v13val.pkl', 'rb')); specs = []
    for f in sorted(glob.glob(f'{D}/scratch_split_*.pkl')):
        sp, seed = f.split('_')[-2], f.split('_')[-1][:-4]; _, Qd, gi, gl = pickle.load(open(f, 'rb')); specs.append(('cal', sp, seed, Qd.qid.values, gi, gl))
    for sp in ['hyena', 'leopard']:
        sid = sightings(CAL[sp][0], 9)
        for seed in list(range(11, 17)) + list(range(21, 27)):
            qi_, truth, gi, gl = make_split(sp, seed, sid, q_frac=0.12, pi=CAL[sp][1]); specs.append(('c88', sp, str(seed), qi_, gi, gl))
    for (sp, s), g in qv.groupby(['sp', 'split']):
        gi = pool_def(sp, s)[1]; specs.append(('anc', sp, s, g.qid.values, tr.id.values[gi], tr.identity.values[gi]))
    specs.append(('test', 'hyena', '0', None, None, None)); specs.append(('test', 'leopard', '0', None, None, None))
    for kind, sp, s, qids, gids, glab in specs:
        out = f'{D}/s12_{kind}_{sp}_{s}.pkl'
        if os.path.exists(out) or kind == 'test':
            continue
        C, Qd = pickle.load(open(f'{D}/s4_{kind}_{sp}_{s}.pkl', 'rb')); assert list(Qd.qid) == list(qids)
        C, Qd = refresh(C, Qd, qids, gids, glab); pickle.dump((C, Qd), open(out, 'wb')); print('s12', kind, sp, s, flush=True)
