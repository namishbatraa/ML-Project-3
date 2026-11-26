"""Evaluate a scratch version on both scorecards, with and without pooling.
   python evalver4.py s4
Training data: calibrated 70% (cal) + 88% (c88) splits, gallery-fraction feature; leak-free identity folds."""
import warnings; warnings.filterwarnings('ignore')
import sys, glob, pickle, numpy as np, pandas as pd, lightgbm as lgb
sys.path.append('/home/claude/work')
from sklearn.metrics import roc_auc_score
from evalver import load, fit_predict, dists, rank5, report_anchor, SEEDS
from v18_lib import pairs_features, weights, PFALL
from group_pool import pool as gpool, oof_same, PP
import group_pool as gp
from train_eval import fold_of, ident, ap
from sbase import D, NEW


def cal_report(Q, Dd, tag):
    a = np.array([ap(rank5(Dd[(s, x)]), t) for s, x, t in zip(Q.split, Q.qid, Q.truth)]); o = {}
    for sp in ['hyena', 'leopard']:
        m = (Q.sp == sp).values; o[sp] = a[m].mean()
    nf = np.mean([rank5(Dd[(s, x)])[0] == NEW for s, x in zip(Q.split, Q.qid)])
    print(f'  {tag:30s} hyena {o["hyena"]:.4f} leopard {o["leopard"]:.4f} combined {(o["hyena"]*1217+o["leopard"]*1574)/2791:.4f} | new-first {nf:.3f}', flush=True)


if __name__ == '__main__':
    ver = sys.argv[1]; mod = __import__('model3'); CF = mod.CFS4 + ['leo', 'gfrac']; QF = mod.QFS4 + ['gfrac']
    if ver == 's6':
        CF = CF + ['s_ss_n8', 's_ss_cnt']; QF = QF + ['ss1']
    if ver == 's5':
        CF = CF + ['w_ss_max', 'l_ss_max', 'w_ss_gap', 'n_sight', 'sight_hits', 'hub_share', 'hub_w', 's_norm']
    C7, Q7 = load(ver, 'cal'); C8, Q8 = load(ver, 'c88'); CA, QA = load(ver, 'anc')
    C = pd.concat([C7, C8], ignore_index=True); Q = pd.concat([Q7, Q8], ignore_index=True)
    pc, pn, pcA, pnA, QS, QAS = fit_predict(C, Q, CF, QF, CA, QA)
    pickle.dump((pc, pn, pcA, pnA), open(f'{D}/{ver}_preds.pkl', 'wb'))
    print(f'{ver}: novelty AUC calibrated {roc_auc_score(QS.truth == NEW, pn):.4f} anchor {roc_auc_score(QAS.truth == NEW, pnA):.4f}', flush=True)
    Dk = dists(C, QS, pc, pn); Da = dists(CA, QAS, pcA, pnA)
    m7 = QS.split.str.startswith('cal').values
    cal_report(QS[m7], Dk, 'calibrated 70% (no pool)'); cal_report(QS[~m7], Dk, 'calibrated 88% (no pool)')
    qv = pickle.load(open(f'{D}/v13val.pkl', 'rb')); W = pickle.load(open(f'{D}/shiftw_A.pkl', 'rb'))
    report_anchor('no pool', QAS, {k: rank5(v) for k, v in Da.items()}, qv, W)
    # pooling
    gp.PF = PFALL
    Lc = pd.concat([pickle.load(open(f, 'rb')) for f in glob.glob(f'{D}/scratch_qq_*.pkl')], ignore_index=True)
    Lc['split'] = [f'cal|{s[:-1]}|{s[-1]}' for s in Lc.split]
    L8 = pd.concat([pickle.load(open(f, 'rb')) for f in glob.glob(f'{D}/s2_c88qq_*.pkl')], ignore_index=True)
    L8['split'] = [s for s in L8.split]
    Lc = pd.concat([Lc[['a', 'b', 'inl', 'split']], L8[['a', 'b', 'inl', 'split']]], ignore_index=True)
    Lc = Lc[[(s, a) in Dk and (s, b) in Dk for s, a, b in zip(Lc.split, Lc.a, Lc.b)]]
    Lc, Pqc, qic = pairs_features(Lc, Dk); Lc['p2'], Lc['y'] = oof_same(Lc, ident)
    print(f'  pair model AUC (calibrated OOF) {roc_auc_score(Lc.y, Lc.p2):.4f}', flush=True)
    Qp = gpool(Pqc, weights(Lc, qic), 0.5, 1); Dp = {k: Qp[qic[k]] if k in qic else Dk[k] for k in Dk}
    cal_report(QS[m7], Dp, 'calibrated 70% (pooled)'); cal_report(QS[~m7], Dp, 'calibrated 88% (pooled)')
    La = []
    for f in glob.glob(f'{D}/qq20S_*.pkl'):
        sp, s = f.split('_')[-2], f.split('_')[-1][:-4]; x = pickle.load(open(f, 'rb')); x['split'] = f'anc|{sp}|{s}'; La.append(x)
    La = pd.concat(La, ignore_index=True); La = La[[(s, a) in Da and (s, b) in Da for s, a, b in zip(La.split, La.a, La.b)]]
    La, Pqa, qia = pairs_features(La, Da)
    fa = np.array([fold_of(ident[x]) for x in Lc.a]); fb = np.array([fold_of(ident[x]) for x in Lc.b]); fl = np.array([fold_of(ident[x]) for x in La.a])
    p2 = np.zeros(len(La))
    for k in range(5):
        t = (fa != k) & (fb != k); e = fl == k
        p2[e] = np.mean([lgb.train(dict(PP, seed=s), lgb.Dataset(Lc.loc[t, PFALL], Lc.y[t]), 300).predict(La.loc[e, PFALL]) for s in SEEDS], 0)
    La['p2'] = p2; Qa = gpool(Pqa, weights(La, qia), 0.5, 1)
    report_anchor('pooled', QAS, {k: rank5(Qa[qia[k]]) if k in qia else rank5(Da[k]) for k in Da}, qv, W)
    pickle.dump((C, QS, Dk, Dp, CA, QAS, Da, Lc), open(f'{D}/{ver}_state.pkl', 'wb'))
