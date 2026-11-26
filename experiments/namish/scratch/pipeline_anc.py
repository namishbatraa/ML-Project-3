"""S15: S10 pipeline trained on calibrated splits + Shashank-style splits (anchor), leak-free identity folds.
Stage arg: 1 = unified stage-1 OOF (saves), 2 = pair model + learned pooling OOF (reports anchor and calibrated)."""
import warnings; warnings.filterwarnings('ignore')
import sys, pickle, os, numpy as np, pandas as pd, lightgbm as lgb
sys.path.append('/home/claude/work')
from evalver import load, rank5, report_anchor, SEEDS
from exp_unified import rows, fit as fit_unified, todists
from pipeline_s8 import load_all, cal_pairs, anc_pairs
from s8 import stage2_rows, fit_eval, todist
from v18_lib import pairs_features, weights, PFALL
from group_pool import oof_same
import group_pool as gp
from train_eval import fold_of, ident, ap
from sbase import D, NEW
gp.PF = PFALL; tag = sys.argv[1]; stage = sys.argv[2]
qv = pickle.load(open(f'{D}/v13val.pkl', 'rb')); WA = pickle.load(open(f'{D}/shiftw_A.pkl', 'rb'))
if stage == '1':
    C, Q = load_all(True); CA, QA = load('s4', 'anc'); CA['gfrac'] = QA['gfrac'] = 0.55
    C = pd.concat([C, CA], ignore_index=True); Q = pd.concat([Q, QA], ignore_index=True)
    R, F = rows(C, Q); p, _ = fit_unified(R, F); Dd = todists(R, p); del R, C
    pickle.dump((Q, Dd), open(f'{D}/pa_{tag}_s1.pkl', 'wb'))
    A = Q[Q.split.str.startswith('anc')]
    report_anchor(f'{tag} stage-1', A, {k: rank5(v) for k, v in Dd.items() if k[0].startswith('anc')}, qv, WA)
else:
    Q, Dd = pickle.load(open(f'{D}/pa_{tag}_s1.pkl', 'rb'))
    L = pd.concat([cal_pairs(Dd), anc_pairs(Dd)[['a', 'b', 'inl', 'split']]], ignore_index=True)
    L, _, _ = pairs_features(L, Dd); L['p2'], L['y'] = oof_same(L, ident)
    tru = dict(zip(zip(Q.split, Q.qid), Q.truth)); keys = list(Dd); qi = {k: i for i, k in enumerate(keys)}
    R2 = stage2_rows(keys, Dd, weights(L, qi), qi, {k: float(k[0].split('|')[1] == 'leopard') for k in keys})
    R2['y'] = [int(c == tru[(s, x)]) for s, x, c in zip(R2.split, R2.qid, R2.cand)]; R2['fold'] = [fold_of(ident[x]) for x in R2.qid]
    q2, _ = fit_eval(R2); D2 = todist(R2, q2)
    A = Q[Q.split.str.startswith('anc')]
    report_anchor(f'{tag} stage-2', A, {k: rank5(v) for k, v in D2.items() if k[0].startswith('anc')}, qv, WA)
    pickle.dump((L[['a', 'b', 'inl', 'split', 'y', 'p2']], R2, D2), open(f'{D}/pa_{tag}_s2.pkl', 'wb'))
