"""Scratch submission v19s = S4 + pooling (adds k-reciprocal and MLP identity spaces, LDA top-25 candidates).
 Retrieval: PCA-whitened MiewID cosine, LDA projection (catalogue labels), per-photo two-covariance PLDA.
 Verification: SIFT ratio test + RANSAC on the 4 closest photos of the top 10 candidates.
 Models: LightGBM candidate model + stacked LightGBM novelty model, trained on 22 calibrated sighting-held-out
 splits (70% and 88% galleries, gallery-fraction feature; test uses 1.0).
 Pooling: same-animal LightGBM on test-photo pairs (trained on calibrated query pairs), lam 0.5, probability ranking."""
import warnings; warnings.filterwarnings('ignore')
import sys, glob, pickle, numpy as np, pandas as pd, lightgbm as lgb
from multiprocessing import Pool
sys.path.append('/home/claude/work')
from evalver import load, conf_feats, dists, rank5, PC, NR, SEEDS
from evalver3 import gfr
from model2 import save_cache
from model3 import build3, CFS4, QFS4
from v18_lib import pairs_features, weights, PFALL
from group_pool import pool as gpool, oof_same, PP
import group_pool as gp
from train_eval import ident
from sbase import D, NEW, tr, te

if __name__ == '__main__':
    mp = Pool(2); gp.PF = PFALL
    C7, Q7 = load('s4', 'cal'); C8, Q8 = load('s4', 'c88')
    C = pd.concat([C7, C8], ignore_index=True); Q = pd.concat([Q7, Q8], ignore_index=True)
    CF = CFS4 + ['leo', 'gfrac']; QF = QFS4 + ['gfrac']
    # --- test features (full catalogue gallery per species)
    Ct, Qt = [], []
    for sp in ['hyena', 'leopard']:
        g = tr[tr.species == sp]; q = te[te.species == sp].id.values
        c, qd = build3(q, g.id.values, g.identity.values, mp); save_cache()
        c['split'] = qd['split'] = f'test|{sp}'; c['leo'] = qd['leo'] = float(sp == 'leopard'); c['sp'] = qd['sp'] = sp; c['gfrac'] = qd['gfrac'] = 1.0
        Ct.append(c); Qt.append(qd); print('test features', sp, len(q), flush=True)
    Ct = pd.concat(Ct, ignore_index=True); Qt = pd.concat(Qt, ignore_index=True)
    # --- final models on all calibrated data
    known = (C.truth != NEW).values
    mc = [lgb.train(dict(PC, seed=s), lgb.Dataset(C.loc[known, CF], C.y[known]), NR) for s in SEEDS]
    pct = np.mean([m.predict(Ct[CF]) for m in mc], 0)
    _, _, _, _, QS, _ = pickle.load(open(f'{D}/s3_state.pkl', 'rb')) if False else (None,) * 6
    pcS, pnS, _, _ = pickle.load(open(f'{D}/s4_preds.pkl', 'rb'))           # OOF candidate probs -> novelty training feats
    Qc = conf_feats(C, Q, pcS); QF2 = QF + ['leo', 'pc1', 'pc2', 'pc_sum', 'pc_gap']; yq = (Qc.truth == NEW).astype(int).values
    mn = [lgb.train(dict(PC, seed=s), lgb.Dataset(Qc[QF2], yq), NR) for s in SEEDS]
    Qt = conf_feats(Ct, Qt, pct); pnt = np.mean([m.predict(Qt[QF2]) for m in mn], 0)
    Dt = dists(Ct, Qt, pct, pnt)
    # --- pooling: pair model on all calibrated query pairs (features from OOF scratch distributions)
    Dk = dists(C, Qc, pcS, pnS)
    Lc = pd.concat([pickle.load(open(f, 'rb')) for f in glob.glob(f'{D}/scratch_qq_*.pkl')], ignore_index=True)
    Lc['split'] = [f'cal|{s[:-1]}|{s[-1]}' for s in Lc.split]
    L8 = pd.concat([pickle.load(open(f, 'rb')) for f in glob.glob(f'{D}/s2_c88qq_*.pkl')], ignore_index=True)
    Lc = pd.concat([Lc[['a', 'b', 'inl', 'split']], L8[['a', 'b', 'inl', 'split']]], ignore_index=True)
    Lc, _, _ = pairs_features(Lc, Dk); Lc['y'] = [int(ident[a] == ident[b]) for a, b in zip(Lc.a, Lc.b)]
    mpair = [lgb.train(dict(PP, seed=s), lgb.Dataset(Lc[PFALL], Lc.y), 300) for s in SEEDS]
    Lt = pickle.load(open(f'{D}/qq20_test.pkl', 'rb')); sp_of = dict(zip(te.id, te.species))
    Lt['split'] = [f'test|{sp_of[a]}' for a in Lt.a]
    Lt, Pq, qi = pairs_features(Lt, Dt); Lt['p2'] = np.mean([m.predict(Lt[PFALL]) for m in mpair], 0)
    print(f'test pairs: P(same)>0.5 share {np.mean(Lt.p2 > .5):.3f} | calibrated pairs {np.mean(Lc.y):.3f} positives', flush=True)
    Qp = gpool(Pq, weights(Lt, qi), 0.5, 1)
    spc = dict(zip(tr.identity, tr.species)); out = {}
    for k, i in qi.items():
        r = rank5(Qp[i]); extra = [x for x in rank5(Dt[k]) if x not in r]; out[k[1]] = (r + extra)[:5]
    for k in Dt:
        if k[1] not in out:
            out[k[1]] = rank5(Dt[k])
    sub = pd.DataFrame({'id': te.id.values, 'predictions': [' '.join(out[i]) for i in te.id]})
    for i, pr in zip(sub.id, sub.predictions):
        Ls = pr.split(); assert 1 <= len(Ls) <= 5 and len(set(Ls)) == len(Ls) and all(x == NEW or spc[x] == sp_of[i] for x in Ls), (i, pr)
    assert len(sub) == 2791 and list(sub.id) == list(te.id)
    v13 = pd.read_csv('/mnt/user-data/outputs/submission_v13.csv')
    for sp in ['hyena', 'leopard']:
        m = (te.species == sp).values; a = sub.predictions[m].str.split().str[0]; b = v13.predictions[m].str.split().str[0]
        nf_single = np.mean([rank5(Dt[(f'test|{sp}', x)])[0] == NEW for x in te.id[m]])
        print(f'{sp}: new-first {np.mean(a == NEW):.3f} (no pooling {nf_single:.3f}; v13 {np.mean(b == NEW):.3f}) | top-1 agrees with v13 {np.mean(a == b):.3f}', flush=True)
    sub.to_csv('/mnt/user-data/outputs/submission_v19s.csv', index=False)
    pickle.dump((Ct, Qt, pct, pnt, Lt, Qp, qi), open(f'{D}/v19s_state.pkl', 'wb')); print('saved', flush=True)
