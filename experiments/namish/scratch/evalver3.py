"""S3 evaluation: train on calibrated splits with ~70% AND ~88% galleries (+ gallery-fraction feature).
Reports: 88%-gallery splits scored by a model trained only on 70% (extrapolation, = S2) vs by S3 (OOF);
70% splits; anchor; with and without pooling."""
import warnings; warnings.filterwarnings('ignore')
import sys, glob, pickle, numpy as np, pandas as pd, lightgbm as lgb
sys.path.append('/home/claude/work')
from sklearn.metrics import roc_auc_score
from evalver import load, fit_predict, dists, rank5, report_anchor, SEEDS, N_TEST
from model2 import CFS2, QFS2
from train_eval import fold_of, ident, ap
from sbase import D, NEW, tr


def gfr(C, Q, kind):
    if kind == 'cal':
        fr = {}
        for f in glob.glob(f'{D}/scratch_split_*.pkl'):
            sp, s = f.split('_')[-2], f.split('_')[-1][:-4]; gi = pickle.load(open(f, 'rb'))[2]; fr[f'cal|{sp}|{s}'] = len(gi) / (tr.species == sp).sum()
        C['gfrac'] = C.split.map(fr); Q['gfrac'] = Q.split.map(fr)
    elif kind == 'anc':
        C['gfrac'] = 0.55; Q['gfrac'] = 0.55
    return C, Q


def cal_map(Q, Dk, tag):
    a = np.array([ap(rank5(Dk[(s, x)]), t) for s, x, t in zip(Q.split, Q.qid, Q.truth)]); out = {}
    for sp in ['hyena', 'leopard']:
        m = (Q.sp == sp).values; out[sp] = a[m].mean()
    nf = np.mean([rank5(Dk[(s, x)])[0] == NEW for s, x in zip(Q.split, Q.qid)])
    print(f'  {tag:38s} hyena {out["hyena"]:.4f} leopard {out["leopard"]:.4f} combined {(out["hyena"]*1217+out["leopard"]*1574)/2791:.4f} | new-first {nf:.3f} (true {np.mean(Q.truth==NEW):.3f})', flush=True)
    return a


if __name__ == '__main__':
    C7, Q7 = load('s2', 'cal'); C7, Q7 = gfr(C7, Q7, 'cal')
    C8, Q8 = load('s2', 'c88')
    CA, QA = load('s2', 'anc'); CA, QA = gfr(CA, QA, 'anc')
    CF = CFS2 + ['leo']; QF = QFS2
    # (a) S2-style: trained on 70% only, applied to 88% splits
    pc, pn, pc8, pn8, _, Q8a = fit_predict(C7, Q7, CF, QF, C8, Q8)
    cal_map(Q8a, dists(C8, Q8a, pc8, pn8), 'S2 (train 70%) on 88%-gallery splits')
    # (b) S3: train on 70% + 88% with gallery-fraction feature; OOF everywhere; anchor by fold models
    C = pd.concat([C7, C8], ignore_index=True); Q = pd.concat([Q7, Q8], ignore_index=True)
    pcS, pnS, pcA, pnA, QS, QAS = fit_predict(C, Q, CF + ['gfrac'], QF + ['gfrac'], CA, QA)
    pickle.dump((pcS, pnS, pcA, pnA), open(f'{D}/s3_preds.pkl', 'wb'))
    Dk = dists(C, QS, pcS, pnS)
    m8 = QS.split.str.startswith('c88'); m7 = ~m8
    cal_map(QS[m8], Dk, 'S3 on 88%-gallery splits (OOF)')
    cal_map(QS[m7], Dk, 'S3 on 70%-gallery splits (OOF)')
    qv = pickle.load(open(f'{D}/v13val.pkl', 'rb')); W = pickle.load(open(f'{D}/shiftw_A.pkl', 'rb'))
    report_anchor('S3 no pool', QAS, {k: rank5(v) for k, v in dists(CA, QAS, pcA, pnA).items()}, qv, W)
    print(f'  novelty AUC S3: calibrated {roc_auc_score(QS.truth == NEW, pnS):.4f}', flush=True)
    pickle.dump((C, QS, Dk), open(f'{D}/s3_state.pkl', 'wb'))
