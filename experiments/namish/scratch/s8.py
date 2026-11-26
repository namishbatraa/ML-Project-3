"""S8: learned pooling. Stage-2 unified LightGBM over {own candidates + siblings' top candidates + new_individual}
with features mixing a photo's own S7 probability and its likely siblings' probabilities."""
import warnings; warnings.filterwarnings('ignore')
import sys, glob, pickle, numpy as np, pandas as pd, lightgbm as lgb
sys.path.append('/home/claude/work')
from evalver import load, rank5, report_anchor, PC, NR, SEEDS
from v18_lib import pairs_features, weights, PFALL
from group_pool import pool as gpool, PP
from train_eval import fold_of, ident, ap
from sbase import D, NEW
F2 = ['own', 'pooled', 's_sum', 's_max', 's_vote', 's_conf', 'sum_w', 'n_conf', 'own_rank', 'pool_rank', 'is_new', 'own_new', 'pool_new', 'conf_new', 'leo']


def stage2_rows(keys, P, Wx, qi, leo):
    Qp = gpool({qi[k]: P[k] for k in keys}, Wx, 0.5, 1); rows = []
    inv = {i: k for k, i in qi.items()}
    for k in keys:
        i = qi[k]; own = P[k]; pl = Qp[i]; nb = Wx.get(i, []); sw = sum(w for _, w in nb)
        conf = [inv[j] for j, w in nb if w > 0.9]
        tops = {inv[j]: max(P[inv[j]], key=P[inv[j]].get) for j, _ in nb}
        cands = set(own)
        for j, w in nb:
            if w > 0.3:
                pj = P[inv[j]]; cands |= set(sorted(pj, key=pj.get, reverse=True)[:3])
        ro = {x: r for r, x in enumerate(sorted(own, key=own.get, reverse=True))}; rp = {x: r for r, x in enumerate(sorted(pl, key=pl.get, reverse=True))}
        cn = np.mean([P[c].get(NEW, 0) for c in conf]) if conf else np.nan
        for x in cands:
            s = [w * P[inv[j]].get(x, 0) for j, w in nb]
            rows.append((k[0], k[1], x, own.get(x, 0), pl.get(x, 0), sum(s), max(s, default=0), sum(w for j, w in nb if tops[inv[j]] == x),
                         np.mean([P[c].get(x, 0) for c in conf]) if conf else 0, sw, len(conf), ro.get(x, 40), rp.get(x, 40), float(x == NEW),
                         own.get(NEW, 0), pl.get(NEW, 0), cn, leo[k]))
    return pd.DataFrame(rows, columns=['split', 'qid', 'cand'] + F2)


def fit_eval(R, RA=None):
    p = np.zeros(len(R)); pA = None if RA is None else np.zeros(len(RA))
    for k in range(5):
        t = R.fold.values != k; ms = [lgb.train(dict(PC, seed=s), lgb.Dataset(R.loc[t, F2], R.y[t]), NR) for s in SEEDS]
        e = ~t; p[e] = np.mean([m.predict(R.loc[e, F2]) for m in ms], 0)
        if RA is not None:
            e = RA.fold.values == k; pA[e] = np.mean([m.predict(RA.loc[e, F2]) for m in ms], 0)
    return p, pA


def todist(R, p):
    R = R.assign(p=p); out = {}
    for k, g in R.groupby(['split', 'qid']):
        out[k] = dict(zip(g.cand, g.p / max(g.p.sum(), 1e-9)))
    return out


if __name__ == '__main__':
    Dd, DA = pickle.load(open(f'{D}/unified_dists.pkl', 'rb')); Lc, _ = pickle.load(open(f'{D}/s7_pool_state.pkl', 'rb'))
    W = pickle.load(open(f'{D}/s4_testlike_w.pkl', 'rb'))
    C7, Q7 = load('s4', 'cal'); C8, Q8 = load('s4', 'c88'); CA, QA = load('s4', 'anc'); Q = pd.concat([Q7, Q8], ignore_index=True)
    keys = list(Dd); qi = {k: i for i, k in enumerate(keys)}; leo = {k: float(k[0].split('|')[1] == 'leopard') for k in keys}
    R = stage2_rows(keys, Dd, weights(Lc, qi), qi, leo)
    tru = dict(zip(zip(Q.split, Q.qid), Q.truth)); R['y'] = [int(c == tru[(s, x)]) for s, x, c in zip(R.split, R.qid, R.cand)]
    R['fold'] = [fold_of(ident[x]) for x in R.qid]
    # anchor: pair scores from fold pair models trained on calibrated pairs
    La = []
    for f in glob.glob(f'{D}/qq20S_*.pkl'):
        sp, s = f.split('_')[-2], f.split('_')[-1][:-4]; x = pickle.load(open(f, 'rb')); x['split'] = f'anc|{sp}|{s}'; La.append(x)
    La = pd.concat(La, ignore_index=True); La = La[[(s, a) in DA and (s, b) in DA for s, a, b in zip(La.split, La.a, La.b)]]
    La, _, qia = pairs_features(La, DA)
    fa = np.array([fold_of(ident[x]) for x in Lc.a]); fb = np.array([fold_of(ident[x]) for x in Lc.b]); fl = np.array([fold_of(ident[x]) for x in La.a]); p2 = np.zeros(len(La))
    for k in range(5):
        t = (fa != k) & (fb != k); e = fl == k
        p2[e] = np.mean([lgb.train(dict(PP, seed=s), lgb.Dataset(Lc.loc[t, PFALL], Lc.y[t]), 300).predict(La.loc[e, PFALL]) for s in SEEDS], 0)
    La['p2'] = p2; keysA = list(DA); qiA = {k: i for i, k in enumerate(keysA)}
    RA = stage2_rows(keysA, DA, weights(La, qiA), qiA, {k: float(k[0].split('|')[1] == 'leopard') for k in keysA})
    RA['fold'] = [fold_of(ident[x]) for x in RA.qid]
    p, pA = fit_eval(R, RA); D2 = todist(R, p); D2A = todist(RA, pA)
    pickle.dump((D2, D2A, La), open(f'{D}/s8_state.pkl', 'wb'))
    a = np.array([ap(rank5(D2[(s, x)]), t) for s, x, t in zip(Q.split, Q.qid, Q.truth)])
    for lab, m in [('70%', Q.split.str.startswith('cal').values), ('88%', Q.split.str.startswith('c88').values)]:
        o = {sp: a[m & (Q.sp == sp).values].mean() for sp in ['hyena', 'leopard']}
        print(f'S8 {lab}: hyena {o["hyena"]:.4f} leopard {o["leopard"]:.4f} combined {(o["hyena"]*1217+o["leopard"]*1574)/2791:.4f}   (S7 pooled: 70% 0.8823, 88% 0.8908)', flush=True)
    o = {sp: np.average(a[(Q.sp == sp).values], weights=W.values[(Q.sp == sp).values]) for sp in ['hyena', 'leopard']}
    print(f'S8 test-like weighted: hyena {o["hyena"]:.4f} leopard {o["leopard"]:.4f} combined {(o["hyena"]*1217+o["leopard"]*1574)/2791:.4f}   (S7 pooled 0.8776)', flush=True)
    qv = pickle.load(open(f'{D}/v13val.pkl', 'rb')); WA = pickle.load(open(f'{D}/shiftw_A.pkl', 'rb'))
    report_anchor('S8', QA, {k: rank5(v) for k, v in D2A.items()}, qv, WA)
