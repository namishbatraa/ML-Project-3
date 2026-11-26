"""Anchor: score the scratch model on the SAME queries as Shashank's 10 splits, where the test-like weighted
scores of his model (0.857 ~ public 0.858) and v13 (0.865 ~ public 0.863) are known.
Leak-free: a query whose identity is in fold k is scored by models trained (on our calibrated splits) without fold k."""
import warnings; warnings.filterwarnings('ignore')
import sys, os, pickle, numpy as np, pandas as pd, lightgbm as lgb
from multiprocessing import Pool
sys.path.append('/home/claude/work')
from model import build, CFS, QFS
from train_eval import load, oof, PC, NR, fold_of, ident, ap, rankings
from sbase import tr, NEW, D

if __name__ == '__main__':
    from mkval_s import pool_def
    qv = pickle.load(open(f'{D}/v13val.pkl', 'rb')); Wq = pickle.load(open(f'{D}/shiftw_A.pkl', 'rb'))
    pool = Pool(2); Cs, Qs = [], []
    for (sp, s), g in qv.groupby(['sp', 'split']):
        f = f'{D}/scratch_anchor_{sp}_{s}.pkl'
        if os.path.exists(f):
            C, Qd = pickle.load(open(f, 'rb'))
        else:
            gi = pool_def(sp, s)[1]; gids = tr.id.values[gi]; glab = tr.identity.values[gi]
            qids = g.qid.values; truth = g.truth.values
            C, Qd = build(qids, gids, glab, pool); C['truth'] = truth[C.q.values]; Qd['truth'] = truth
            C['y'] = (C.cand == C.truth).astype(int); pickle.dump((C, Qd), open(f, 'wb'))
            print('anchor features', sp, s, len(qids), flush=True)
        key = f'A{sp}{s}'; C['split'] = key; Qd['split'] = key; C['leo'] = Qd['leo'] = float(sp == 'leopard'); C['sp'] = Qd['sp'] = sp
        Qd['old_qi'] = g.index.values; Cs.append(C); Qs.append(Qd)
    CA = pd.concat(Cs, ignore_index=True); QA = pd.concat(Qs, ignore_index=True)
    QA['fold'] = [fold_of(ident[x]) for x in QA.qid]; CA['fold'] = [fold_of(ident[x]) for x in CA.qid]
    # fold models trained on our calibrated splits
    C, Q = load(); pc_oof, pn_oof = pickle.load(open(f'{D}/scratch_oof.pkl', 'rb'))
    CF = CFS + ['leo']; known = (C.truth != NEW).values
    Cx = C.assign(pc=pc_oof); g = Cx.groupby(['split', 'qid']).pc; top = g.max(); srt = g.apply(lambda x: np.sort(x.values)[::-1]); tot = g.sum()
    k_ = list(zip(Q.split, Q.qid)); Q['pc1'] = [top[k] for k in k_]; Q['pc2'] = [srt[k][1] if len(srt[k]) > 1 else 0 for k in k_]
    Q['pc_sum'] = [tot[k] for k in k_]; Q['pc_gap'] = Q.pc1 - Q.pc2
    QF = QFS + ['leo', 'pc1', 'pc2', 'pc_sum', 'pc_gap']; yq = (Q.truth == NEW).astype(int).values
    pcA = np.zeros(len(CA)); pnA = np.zeros(len(QA))
    for k in range(5):
        trn = (C.fold.values != k) & known; ev = CA.fold.values == k
        pcA[ev] = np.mean([lgb.train(dict(PC, seed=s), lgb.Dataset(C.loc[trn, CF], C.y[trn]), NR).predict(CA.loc[ev, CF]) for s in (1, 2, 3)], 0)
    Ax = CA.assign(pc=pcA); g = Ax.groupby(['split', 'qid']).pc; top = g.max(); srt = g.apply(lambda x: np.sort(x.values)[::-1]); tot = g.sum()
    k_ = list(zip(QA.split, QA.qid)); QA['pc1'] = [top[k] for k in k_]; QA['pc2'] = [srt[k][1] if len(srt[k]) > 1 else 0 for k in k_]
    QA['pc_sum'] = [tot[k] for k in k_]; QA['pc_gap'] = QA.pc1 - QA.pc2
    for k in range(5):
        t = Q.fold.values != k; e = QA.fold.values == k
        pnA[e] = np.mean([lgb.train(dict(PC, seed=s), lgb.Dataset(Q.loc[t, QF], yq[t]), NR).predict(QA.loc[e, QF]) for s in (1, 2, 3)], 0)
    pickle.dump((CA, QA, pcA, pnA), open(f'{D}/scratch_anchor_scores.pkl', 'wb'))
    R = rankings(CA, QA, pcA, pnA)
    QA['ap_new'] = [ap(R[(s, x)], t) for s, x, t in zip(QA.split, QA.qid, QA.truth)]
    QA['ap_his'] = [ap(list(qv.at[i, 'before']), t) for i, t in zip(QA.old_qi, QA.truth)]
    QA['ap_v13'] = [ap(list(qv.at[i, 'v13']), t) for i, t in zip(QA.old_qi, QA.truth)]
    QA['w'] = Wq.reindex(QA.old_qi).values
    n = {'hyena': 1217, 'leopard': 1574}; res = {}
    for col in ['ap_his', 'ap_v13', 'ap_new']:
        res[col] = {sp: np.average(QA[QA.sp == sp][col], weights=QA[QA.sp == sp].w) for sp in n}
        comb = sum(res[col][sp] * n[sp] for sp in n) / sum(n.values())
        print(f'{col:7s} test-like weighted: hyena {res[col]["hyena"]:.4f} leopard {res[col]["leopard"]:.4f} combined {comb:.4f}', flush=True)
    print('public: his 0.85819, v13 0.86279')
