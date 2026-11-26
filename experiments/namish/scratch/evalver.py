"""Standard evaluation for every scratch version.
  python evalver.py <ver> [nopool]
Calibrated (test-like) splits: leak-free OOF (identity-grouped 5-fold).  Anchor (Shashank's splits): same fold models,
compared with his model and v13 on identical queries (test-like weights).  Then pooling across query photos."""
import warnings; warnings.filterwarnings('ignore')
import sys, glob, pickle, numpy as np, pandas as pd, lightgbm as lgb
sys.path.append('/home/claude/work')
from sklearn.metrics import roc_auc_score
from train_eval import fold_of, ident, ap
from sbase import D, NEW
import importlib

PC = dict(objective='binary', learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8,
          bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=2)
NR, SEEDS = 500, (1, 2, 3)
N_TEST = {'hyena': 1217, 'leopard': 1574}


def load(ver, kind):
    Cs, Qs = [], []
    for f in sorted(glob.glob(f'{D}/{ver}_{kind}_*.pkl')):
        sp, s = f.split('_')[-2], f.split('_')[-1][:-4]; C, Qd = pickle.load(open(f, 'rb'))
        key = f'{kind}|{sp}|{s}'; C['split'] = Qd['split'] = key; C['leo'] = Qd['leo'] = float(sp == 'leopard'); C['sp'] = Qd['sp'] = sp
        Cs.append(C); Qs.append(Qd)
    C = pd.concat(Cs, ignore_index=True); Q = pd.concat(Qs, ignore_index=True)
    C['fold'] = [fold_of(ident[x]) for x in C.qid]; Q['fold'] = [fold_of(ident[x]) for x in Q.qid]
    return C, Q


def conf_feats(C, Q, pc):
    g = C.assign(pc=pc).groupby(['split', 'qid']).pc
    top = g.max(); srt = g.apply(lambda x: np.sort(x.values)[::-1]); tot = g.sum(); k = list(zip(Q.split, Q.qid))
    Q = Q.copy(); Q['pc1'] = [top[x] for x in k]; Q['pc2'] = [srt[x][1] if len(srt[x]) > 1 else 0 for x in k]
    Q['pc_sum'] = [tot[x] for x in k]; Q['pc_gap'] = Q.pc1 - Q.pc2
    return Q


def fit_predict(C, Q, CF, QF, CA=None, QA=None):
    """OOF on (C,Q); if (CA,QA) given, also predict them with the fold models (by their identity fold)."""
    known = (C.truth != NEW).values; pc = np.zeros(len(C)); pcA = None if CA is None else np.zeros(len(CA))
    for k in range(5):
        trn = (C.fold.values != k) & known
        ms = [lgb.train(dict(PC, seed=s), lgb.Dataset(C.loc[trn, CF], C.y[trn]), NR) for s in SEEDS]
        ev = C.fold.values == k; pc[ev] = np.mean([m.predict(C.loc[ev, CF]) for m in ms], 0)
        if CA is not None:
            e = CA.fold.values == k; pcA[e] = np.mean([m.predict(CA.loc[e, CF]) for m in ms], 0)
    Q = conf_feats(C, Q, pc); QF2 = QF + ['leo', 'pc1', 'pc2', 'pc_sum', 'pc_gap']; yq = (Q.truth == NEW).astype(int).values
    pn = np.zeros(len(Q)); pnA = None
    if CA is not None:
        QA = conf_feats(CA, QA, pcA); pnA = np.zeros(len(QA))
    for k in range(5):
        t = Q.fold.values != k
        ms = [lgb.train(dict(PC, seed=s), lgb.Dataset(Q.loc[t, QF2], yq[t]), NR) for s in SEEDS]
        e = ~t; pn[e] = np.mean([m.predict(Q.loc[e, QF2]) for m in ms], 0)
        if CA is not None:
            e = QA.fold.values == k; pnA[e] = np.mean([m.predict(QA.loc[e, QF2]) for m in ms], 0)
    return pc, pn, pcA, pnA, Q, QA


def dists(C, Q, pc, pn):
    C = C.assign(pc=pc); pnd = dict(zip(zip(Q.split, Q.qid), pn)); out = {}
    for k, g in C.groupby(['split', 'qid']):
        w = g.pc.values / max(g.pc.values.sum(), 1e-9); d = dict(zip(g.cand, (1 - pnd[k]) * w)); d[NEW] = pnd[k]; out[k] = d
    for k, p in pnd.items():
        out.setdefault(k, {NEW: p})
    return out


def rank5(d):
    return [k for k, _ in sorted(d.items(), key=lambda x: -x[1])][:5]


def report_cal(name, Q, R):
    a = np.array([ap(R[(s, x)], t) for s, x, t in zip(Q.split, Q.qid, Q.truth)]); out = {}
    for sp in ['hyena', 'leopard']:
        m = (Q.sp == sp).values; out[sp] = a[m].mean()
        per = pd.Series(a[m]).groupby(Q.split.values[m]).mean().round(4).tolist()
        print(f'  [{name}] calibrated {sp:8s} {a[m].mean():.4f}  per-split {per}', flush=True)
    print(f'  [{name}] calibrated combined {(out["hyena"]*N_TEST["hyena"]+out["leopard"]*N_TEST["leopard"])/2791:.4f}', flush=True)
    return a


def report_anchor(name, QA, R, qv, W):
    keymap = {(f'anc|{r.sp}|{r.split}', r.qid): i for i, r in qv.iterrows()}
    rows = []
    for s, x, t in zip(QA.split, QA.qid, QA.truth):
        i = keymap[(s, x)]; rows.append((qv.at[i, 'sp'], ap(R[(s, x)], t), ap(list(qv.at[i, 'before']), t),
                                         ap(list(qv.at[i, 'v13']) if qv.at[i, 'sp'] == 'leopard' else list(qv.at[i, 'before']), t), W[i]))
    A = pd.DataFrame(rows, columns=['sp', 'new', 'his', 'v13', 'w']); out = {}
    for col in ['new', 'his', 'v13']:
        out[col] = {sp: np.average(A[A.sp == sp][col], weights=A[A.sp == sp].w) for sp in N_TEST}
    comb = lambda d: (d['hyena'] * N_TEST['hyena'] + d['leopard'] * N_TEST['leopard']) / 2791
    print(f'  [{name}] anchor (test-like weighted): scratch hy {out["new"]["hyena"]:.4f} leo {out["new"]["leopard"]:.4f} comb {comb(out["new"]):.4f} | '
          f'Shashank {comb(out["his"]):.4f} | real v13 {comb(out["v13"]):.4f}', flush=True)
    return A


def pooled(Dk, L, pc_fold_models=None):
    from v18_lib import pairs_features, weights
    from group_pool import pool
    L2, Pq, qi = pairs_features(L, Dk)
    return L2, Pq, qi


if __name__ == '__main__':
    ver = sys.argv[1]; dopool = 'nopool' not in sys.argv
    mod = importlib.import_module({'s1': 'model', 's2': 'model2'}.get(ver.split('_')[0], 'model2'))
    CF = getattr(mod, 'CFS2', None) or mod.CFS; QF = getattr(mod, 'QFS2', None) or mod.QFS
    if ver.startswith('s1'):
        CF, QF = mod.CFS, mod.QFS
    CF = CF + ['leo']
    C, Q = load(ver, 'cal'); CA, QA = load(ver, 'anc')
    pc, pn, pcA, pnA, Q, QA = fit_predict(C, Q, CF, QF, CA, QA)
    pickle.dump((pc, pn, pcA, pnA), open(f'{D}/{ver}_preds.pkl', 'wb'))
    print(f'{ver}: novelty AUC calibrated {roc_auc_score(Q.truth == NEW, pn):.4f} anchor {roc_auc_score(QA.truth == NEW, pnA):.4f}', flush=True)
    Dc = dists(C, Q, pc, pn); Da = dists(CA, QA, pcA, pnA)
    qv = pickle.load(open(f'{D}/v13val.pkl', 'rb')); W = pickle.load(open(f'{D}/shiftw_A.pkl', 'rb'))
    report_cal('no pool', Q, {k: rank5(v) for k, v in Dc.items()})
    report_anchor('no pool', QA, {k: rank5(v) for k, v in Da.items()}, qv, W)
    if dopool:
        from v18_lib import pairs_features, weights, PFALL
        from group_pool import pool, oof_same, PP
        import group_pool as gp; gp.PF = PFALL
        # calibrated query pairs
        Lc = pd.concat([pickle.load(open(f, 'rb')) for f in glob.glob(f'{D}/scratch_qq_*.pkl')], ignore_index=True)
        Lc['split'] = [f'cal|{s[:-1]}|{s[-1]}' for s in Lc.split]
        Lc, Pqc, qic = pairs_features(Lc, Dc); Lc['p2'], Lc['y'] = oof_same(Lc, ident)
        print(f'  pair model AUC (calibrated OOF) {roc_auc_score(Lc.y, Lc.p2):.4f}', flush=True)
        Qp = pool(Pqc, weights(Lc, qic), 0.5, 1)
        report_cal('pooled', Q, {k: rank5(Qp[qic[k]]) for k in Dc})
        # anchor pairs: Shashank-split query neighbours, pair model by identity fold trained on calibrated pairs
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
        La['p2'] = p2; Qa = pool(Pqa, weights(La, qia), 0.5, 1)
        report_anchor('pooled', QA, {k: rank5(Qa[qia[k]]) for k in Da}, qv, W)
        pickle.dump((Lc, La, Qp, Qa, qic, qia), open(f'{D}/{ver}_pooled.pkl', 'wb'))
