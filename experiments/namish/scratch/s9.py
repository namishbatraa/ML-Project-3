"""S9: refine the same-animal pair model with S8 distributions, then stage-2 again.
 S9a: own evidence = S7, sibling weights from the refined pair model.  S9b: own evidence = S8 (second pass)."""
import warnings; warnings.filterwarnings('ignore')
import sys, glob, pickle, numpy as np, pandas as pd, lightgbm as lgb
sys.path.append('/home/claude/work')
from evalver import load, rank5, report_anchor, SEEDS
from s8 import stage2_rows, fit_eval, todist
from v18_lib import pairs_features, weights, PFALL
from group_pool import oof_same, PP
import group_pool as gp
from train_eval import fold_of, ident, ap
from sbase import D, NEW
gp.PF = PFALL
Dd, DA = pickle.load(open(f'{D}/unified_dists.pkl', 'rb')); D2, D2A, La0 = pickle.load(open(f'{D}/s8_state.pkl', 'rb'))
W = pickle.load(open(f'{D}/s4_testlike_w.pkl', 'rb'))
C7, Q7 = load('s4', 'cal'); C8, Q8 = load('s4', 'c88'); CA, QA = load('s4', 'anc'); Q = pd.concat([Q7, Q8], ignore_index=True)
Lc = pd.concat([pickle.load(open(f, 'rb')) for f in glob.glob(f'{D}/scratch_qq_*.pkl')], ignore_index=True); Lc['split'] = [f'cal|{s[:-1]}|{s[-1]}' for s in Lc.split]
L8 = pd.concat([pickle.load(open(f, 'rb')) for f in glob.glob(f'{D}/s2_c88qq_*.pkl')], ignore_index=True)
Lc = pd.concat([Lc[['a', 'b', 'inl', 'split']], L8[['a', 'b', 'inl', 'split']]], ignore_index=True); Lc = Lc[[(s, a) in D2 and (s, b) in D2 for s, a, b in zip(Lc.split, Lc.a, Lc.b)]]
Lc, _, _ = pairs_features(Lc, D2); Lc['p2'], Lc['y'] = oof_same(Lc, ident)
from sklearn.metrics import roc_auc_score
print(f'refined pair AUC {roc_auc_score(Lc.y, Lc.p2):.4f} (S7-based 0.9882)', flush=True)
La, _, _ = pairs_features(La0[['a', 'b', 'inl', 'split']].copy(), D2A)
fa = np.array([fold_of(ident[x]) for x in Lc.a]); fb = np.array([fold_of(ident[x]) for x in Lc.b]); fl = np.array([fold_of(ident[x]) for x in La.a]); p2 = np.zeros(len(La))
for k in range(5):
    t = (fa != k) & (fb != k); e = fl == k
    p2[e] = np.mean([lgb.train(dict(PP, seed=s), lgb.Dataset(Lc.loc[t, PFALL], Lc.y[t]), 300).predict(La.loc[e, PFALL]) for s in SEEDS], 0)
La['p2'] = p2
tru = dict(zip(zip(Q.split, Q.qid), Q.truth)); qv = pickle.load(open(f'{D}/v13val.pkl', 'rb')); WA = pickle.load(open(f'{D}/shiftw_A.pkl', 'rb'))
for name, P, PA in [('S9a (own=S7)', Dd, DA), ('S9b (own=S8)', D2, D2A)]:
    keys = list(P); qi = {k: i for i, k in enumerate(keys)}; keysA = list(PA); qiA = {k: i for i, k in enumerate(keysA)}
    R = stage2_rows(keys, P, weights(Lc, qi), qi, {k: float(k[0].split('|')[1] == 'leopard') for k in keys})
    R['y'] = [int(c == tru[(s, x)]) for s, x, c in zip(R.split, R.qid, R.cand)]; R['fold'] = [fold_of(ident[x]) for x in R.qid]
    RA = stage2_rows(keysA, PA, weights(La, qiA), qiA, {k: float(k[0].split('|')[1] == 'leopard') for k in keysA}); RA['fold'] = [fold_of(ident[x]) for x in RA.qid]
    p, pA = fit_eval(R, RA); Dx = todist(R, p); DxA = todist(RA, pA)
    a = np.array([ap(rank5(Dx[(s, x)]), t) for s, x, t in zip(Q.split, Q.qid, Q.truth)])
    res = []
    for lab, m in [('70%', Q.split.str.startswith('cal').values), ('88%', Q.split.str.startswith('c88').values)]:
        o = {sp: a[m & (Q.sp == sp).values].mean() for sp in ['hyena', 'leopard']}; res.append(f'{lab} {(o["hyena"]*1217+o["leopard"]*1574)/2791:.4f}')
    o = {sp: np.average(a[(Q.sp == sp).values], weights=W.values[(Q.sp == sp).values]) for sp in ['hyena', 'leopard']}
    res.append(f'test-like {(o["hyena"]*1217+o["leopard"]*1574)/2791:.4f}')
    print(f'{name}: ' + ' | '.join(res) + '   (S8: 70% 0.8887 | 88% 0.8996 | test-like 0.8834)', flush=True)
    report_anchor(name[:4], QA, {k: rank5(v) for k, v in DxA.items()}, qv, WA)
    pickle.dump((Dx, DxA, Lc, La), open(f'{D}/{name[:4]}_state.pkl', 'wb'))
