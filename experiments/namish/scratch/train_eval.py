"""Train + leak-free evaluate the scratch model on the calibrated sighting-held-out splits.
Identity-grouped 5-fold (crc32 of the query's true identity), joint model for both species with a species flag."""
import warnings; warnings.filterwarnings('ignore')
import pickle, zlib, glob, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sbase import tr, NEW, D
from model import CFS, QFS

PC = dict(objective='binary', learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8,
          bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=2)
NR = 500
ident = dict(zip(tr.id, tr.identity))
fold_of = lambda x: zlib.crc32(str(x).encode()) % 5


def load():
    Cs, Qs = [], []
    for f in sorted(glob.glob(f'{D}/scratch_split_*.pkl')):
        sp, seed = f.split('_')[-2], f.split('_')[-1][:-4]
        C, Qd, _, _ = pickle.load(open(f, 'rb')); key = f'{sp}{seed}'
        C['split'] = key; Qd['split'] = key; C['leo'] = Qd['leo'] = float(sp == 'leopard'); C['sp'] = Qd['sp'] = sp
        Cs.append(C); Qs.append(Qd)
    C = pd.concat(Cs, ignore_index=True); Q = pd.concat(Qs, ignore_index=True)
    Q['fold'] = [fold_of(ident[x]) for x in Q.qid]; C['fold'] = [fold_of(ident[x]) for x in C.qid]
    return C, Q


def add_conf(C, Q, pc):
    C = C.assign(pc=pc); g = C.groupby(['split', 'q']).pc
    top = g.max(); sec = g.apply(lambda x: np.sort(x.values)[-2] if len(x) > 1 else 0); tot = g.sum()
    k = list(zip(Q.split, Q.index.map(lambda i: Q.at[i, 'q'] if 'q' in Q else i)))
    return top, sec, tot


def rankings(C, Q, pc, pn):
    C = C.assign(pc=pc); out = {}
    pnd = dict(zip(zip(Q.split, Q.qid), pn))
    for (s, qid), g in C.groupby(['split', 'qid']):
        p = pnd[(s, qid)]; w = g.pc.values / max(g.pc.values.sum(), 1e-9)
        d = dict(zip(g.cand, (1 - p) * w)); d[NEW] = p
        out[(s, qid)] = [k for k, _ in sorted(d.items(), key=lambda x: -x[1])][:5]
    return out


def ap(p, t):
    return next((1 / (k + 1) for k, x in enumerate(p[:5]) if x == t), 0.)


def oof(C, Q, seeds=(1, 2, 3)):
    CF = CFS + ['leo']; known = (C.truth != NEW).values
    pc = np.zeros(len(C))
    for k in range(5):
        trn = (C.fold.values != k) & known; ev = C.fold.values == k
        pc[ev] = np.mean([lgb.train(dict(PC, seed=s), lgb.Dataset(C.loc[trn, CF], C.y[trn]), NR).predict(C.loc[ev, CF]) for s in seeds], 0)
    # stack candidate confidence into the novelty model (same folds -> still out-of-fold)
    Cx = C.assign(pc=pc); g = Cx.groupby(['split', 'qid']).pc
    top = g.max(); srt = g.apply(lambda x: np.sort(x.values)[::-1]); tot = g.sum()
    key = list(zip(Q.split, Q.qid))
    Q = Q.copy(); Q['pc1'] = [top[k] for k in key]; Q['pc2'] = [srt[k][1] if len(srt[k]) > 1 else 0 for k in key]
    Q['pc_sum'] = [tot[k] for k in key]; Q['pc_gap'] = Q.pc1 - Q.pc2
    QF = QFS + ['leo', 'pc1', 'pc2', 'pc_sum', 'pc_gap']; yq = (Q.truth == NEW).astype(int).values
    pn = np.zeros(len(Q))
    for k in range(5):
        t = Q.fold.values != k; e = ~t
        pn[e] = np.mean([lgb.train(dict(PC, seed=s), lgb.Dataset(Q.loc[t, QF], yq[t]), NR).predict(Q.loc[e, QF]) for s in seeds], 0)
    return pc, pn, Q


if __name__ == '__main__':
    C, Q = load()
    print('rows', len(C), 'queries', len(Q), flush=True)
    pc, pn, Q = oof(C, Q)
    pickle.dump((pc, pn), open(f'{D}/scratch_oof.pkl', 'wb'))
    R = rankings(C, Q, pc, pn)
    Q['ap'] = [ap(R[(s, x)], t) for s, x, t in zip(Q.split, Q.qid, Q.truth)]
    # simple baseline: rank by whitened max cosine, new_individual inserted 2nd
    base = {}
    for (s, qid), g in C.groupby(['split', 'qid']):
        o = list(g.sort_values('w_max', ascending=False).cand.values[:4]); base[(s, qid)] = o[:1] + [NEW] + o[1:4]
    Q['ap_knn'] = [ap(base[(s, x)], t) for s, x, t in zip(Q.split, Q.qid, Q.truth)]
    print(f'P(new) AUC {roc_auc_score(Q.truth == NEW, pn):.4f}')
    for sp in ['hyena', 'leopard']:
        d = Q[Q.sp == sp]; k = d[d.truth != NEW]
        top1 = np.mean([R[(s, x)][0] == t for s, x, t in zip(k.split, k.qid, k.truth)])
        print(f'{sp}: MAP@5 {d.ap.mean():.4f} (per split {d.groupby("split").ap.mean().round(4).tolist()}) | '
              f'kNN baseline {d.ap_knn.mean():.4f} | known top-1 {top1:.3f} | new-first rate {np.mean([R[(s,x)][0]==NEW for s,x in zip(d.split,d.qid)]):.3f} vs true new {np.mean(d.truth==NEW):.3f}')
