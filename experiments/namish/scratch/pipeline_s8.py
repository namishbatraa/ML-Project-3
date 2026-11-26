"""Full S8 pipeline (unified stage-1 + learned pooling stage-2), leak-free evaluation on both scorecards.
   python pipeline_s8.py <tag> [extra88]   (extra88: also train on the extra 88% splits, seeds 21-26)
Evaluation is reported on the ORIGINAL 22 calibrated splits (cal 1-5, c88 11-16) so versions stay comparable."""
import warnings; warnings.filterwarnings('ignore')
import sys, glob, pickle, numpy as np, pandas as pd, lightgbm as lgb
sys.path.append('/home/claude/work')
from sklearn.metrics import roc_auc_score
from evalver import load, rank5, report_anchor, SEEDS
from exp_unified import rows, fit as fit_unified, todists
from s8 import stage2_rows, fit_eval, todist
from v18_lib import pairs_features, weights, PFALL
from group_pool import oof_same, PP
import group_pool as gp
from train_eval import fold_of, ident, ap
from sbase import D, NEW
gp.PF = PFALL


def load_all(extra):
    C7, Q7 = load('s4', 'cal'); C8, Q8 = load('s4', 'c88')
    if not extra:
        keep = lambda s: (not s.startswith('c88')) or int(s.split('|')[2]) < 20
        C8 = C8[C8.split.map(keep)]; Q8 = Q8[Q8.split.map(keep)]
    return pd.concat([C7, C8], ignore_index=True), pd.concat([Q7, Q8], ignore_index=True)


def cal_pairs(Dd):
    Lc = pd.concat([pickle.load(open(f, 'rb')) for f in glob.glob(f'{D}/scratch_qq_*.pkl')], ignore_index=True); Lc['split'] = [f'cal|{s[:-1]}|{s[-1]}' for s in Lc.split]
    L8 = pd.concat([pickle.load(open(f, 'rb')) for f in glob.glob(f'{D}/s2_c88qq_*.pkl')], ignore_index=True)
    Lc = pd.concat([Lc[['a', 'b', 'inl', 'split']], L8[['a', 'b', 'inl', 'split']]], ignore_index=True)
    return Lc[[(s, a) in Dd and (s, b) in Dd for s, a, b in zip(Lc.split, Lc.a, Lc.b)]]


def anc_pairs(DA):
    La = []
    for f in glob.glob(f'{D}/qq20S_*.pkl'):
        sp, s = f.split('_')[-2], f.split('_')[-1][:-4]; x = pickle.load(open(f, 'rb')); x['split'] = f'anc|{sp}|{s}'; La.append(x)
    La = pd.concat(La, ignore_index=True); return La[[(s, a) in DA and (s, b) in DA for s, a, b in zip(La.split, La.a, La.b)]]


def report(tag, Q, Dx, W, qv, WA, QA, DxA):
    orig = Q.split.map(lambda s: (not s.startswith('c88')) or int(s.split('|')[2]) < 20).values
    a = np.array([ap(rank5(Dx[(s, x)]), t) for s, x, t in zip(Q.split, Q.qid, Q.truth)]); res = []
    for lab, m in [('70%', Q.split.str.startswith('cal').values), ('88%', Q.split.str.startswith('c88').values & orig)]:
        o = {sp: a[m & (Q.sp == sp).values].mean() for sp in ['hyena', 'leopard']}; res.append(f'{lab} {(o["hyena"]*1217+o["leopard"]*1574)/2791:.4f}')
    Wt = pd.Series(W.values, index=pd.MultiIndex.from_arrays([W.index.map(lambda i: None), W.index])) if False else None
    w = np.array([WW.get((s, x), np.nan) for s, x in zip(Q.split, Q.qid)]); mm = ~np.isnan(w)
    o = {sp: np.average(a[mm & (Q.sp == sp).values], weights=w[mm & (Q.sp == sp).values]) for sp in ['hyena', 'leopard']}
    res.append(f'test-like {(o["hyena"]*1217+o["leopard"]*1574)/2791:.4f}')
    print(f'{tag}: ' + ' | '.join(res), flush=True)
    report_anchor(tag, QA, {k: rank5(v) for k, v in DxA.items()}, qv, WA)


if __name__ == '__main__':
    tag = sys.argv[1]; extra = 'extra88' in sys.argv
    C, Q = load_all(extra); CA, QA = load('s4', 'anc')
    W0 = pickle.load(open(f'{D}/s4_testlike_w.pkl', 'rb'))
    C7, Q7 = load('s4', 'cal'); C8o, Q8o = load_all(False); Qo = Q8o
    WW = dict(zip(zip(Qo.split, Qo.qid), W0.values))
    qv = pickle.load(open(f'{D}/v13val.pkl', 'rb')); WA = pickle.load(open(f'{D}/shiftw_A.pkl', 'rb'))
    # stage 1: unified
    R, F = rows(C, Q); RA, _ = rows(CA, QA); p, pA = fit_unified(R, F, RA); Dd = todists(R, p); DA = todists(RA, pA)
    globals()["WW"] = WW; report(f"{tag} stage-1", Q, Dd, W0, qv, WA, QA, DA)
    pickle.dump((Q, QA, Dd, DA, WW), open(f'{D}/pipe_{tag}_s1.pkl', 'wb')); print('stage-1 saved', flush=True)
    import os; os._exit(0)
    # pair model (OOF on calibrated, fold models for anchor)
    Lc, _, _ = pairs_features(cal_pairs(Dd), Dd); Lc['p2'], Lc['y'] = oof_same(Lc, ident)
    La, _, _ = pairs_features(anc_pairs(DA), DA)
    fa = np.array([fold_of(ident[x]) for x in Lc.a]); fb = np.array([fold_of(ident[x]) for x in Lc.b]); fl = np.array([fold_of(ident[x]) for x in La.a]); p2 = np.zeros(len(La))
    for k in range(5):
        t = (fa != k) & (fb != k); e = fl == k
        p2[e] = np.mean([lgb.train(dict(PP, seed=s), lgb.Dataset(Lc.loc[t, PFALL], Lc.y[t]), 300).predict(La.loc[e, PFALL]) for s in SEEDS], 0)
    La['p2'] = p2
    # stage 2
    tru = dict(zip(zip(Q.split, Q.qid), Q.truth)); keys = list(Dd); qi = {k: i for i, k in enumerate(keys)}; keysA = list(DA); qiA = {k: i for i, k in enumerate(keysA)}
    R2 = stage2_rows(keys, Dd, weights(Lc, qi), qi, {k: float(k[0].split('|')[1] == 'leopard') for k in keys})
    R2['y'] = [int(c == tru[(s, x)]) for s, x, c in zip(R2.split, R2.qid, R2.cand)]; R2['fold'] = [fold_of(ident[x]) for x in R2.qid]
    R2A = stage2_rows(keysA, DA, weights(La, qiA), qiA, {k: float(k[0].split('|')[1] == 'leopard') for k in keysA}); R2A['fold'] = [fold_of(ident[x]) for x in R2A.qid]
    q2, q2A = fit_eval(R2, R2A); D2 = todist(R2, q2); D2A = todist(R2A, q2A)
    report(f'{tag} stage-2', Q, D2, W0, qv, WA, QA, D2A)
    pickle.dump((C, Q, R, F, Dd, Lc, R2, D2, D2A), open(f'{D}/pipe_{tag}.pkl', 'wb'))
