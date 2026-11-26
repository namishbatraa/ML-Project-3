"""Importance-weighted decision layer: validation queries weighted by how test-like they are
(shiftw.py, label-free features). Same leak-free identity-grouped 5-fold OOF, 3 seeds averaged.
Evaluates weighted and unweighted MAP@5 per split against the v13 configuration."""
import warnings; warnings.filterwarnings('ignore')
import sys
from exp_decision4 import *

W = pickle.load(open('/home/claude/data/shiftw_A.pkl', 'rb'))


def oof_w(V, q, QF2, CF2, seed, params, rounds, wq):
    p = dict(params, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
    yq = (q.truth == NEW).astype(int).values; pn = np.zeros(len(q)); pc = np.zeros(len(V)); kn = (V.truth != NEW).values
    wv = wq.reindex(V.qi).values; wqa = wq.reindex(q.index).values
    for k in range(5):
        t = q.fold.values != k
        pn[~t] = lgb.train(p, lgb.Dataset(q.loc[t, QF2], yq[t], weight=wqa[t]), rounds).predict(q.loc[~t, QF2])
        tr_ = (V.fold.values != k) & kn; e = V.fold.values == k
        pc[e] = lgb.train(p, lgb.Dataset(V.loc[tr_, CF2], V.y[tr_], weight=wv[tr_]), rounds).predict(V.loc[e, CF2])
    return pn, pc


def evalw(q, V, pn, pc, ref):
    res = decide(q, V, dict(zip(q.index, pn)), pc, 0.05)
    a = pd.Series([ap(res[i], t) for i, t in zip(q.index, q.truth)], index=q.index)
    out = {}
    for sp in ['hyena', 'leopard']:
        m = q.sp == sp; d = a[m] - ref[m]; w = W[q.index[m]]
        per = pd.Series({s: np.average(d[q.split[m] == s], weights=w[q.split[m] == s]) for s in sorted(q.split[m].unique())})
        out[sp] = (np.average(d, weights=w), d.mean(), (per > 0).sum(), per.min())
    return out, a


if __name__ == '__main__':
    VA, qA, _, _ = tables('A', L6, False)
    pa, pca = pickle.load(open('/home/claude/data/dec4_pred_A_std.pkl', 'rb'))
    r13 = decide(qA, VA, dict(zip(qA.index, pa)), pca, 0.05)
    ref = pd.Series([ap(r13[i], t) for i, t in zip(qA.index, qA.truth)], index=qA.index)
    cfg = {'Aw-std': ('A', L6, False, P, R), 'Cw-reg': ('C', L20, True, PREG, 300)}
    for name in (sys.argv[1:] or list(cfg)):
        tn, L, ex, params, rounds = cfg[name]
        V, q, QF2, CF2 = tables(tn, L, ex)
        pns, pcs = zip(*[oof_w(V, q, QF2, CF2, s, params, rounds, W) for s in SEEDS])
        pn, pc = np.mean(pns, 0), np.mean(pcs, 0)
        pickle.dump((pn, pc), open(f'/home/claude/data/decw_pred_{name}.pkl', 'wb'))
        out, _ = evalw(q, V, pn, pc, ref.reindex(q.index))
        for sp, (wg, ug, k, worst) in out.items():
            print(f'{name} {sp:8s} vs v13: weighted {wg:+.4f}  unweighted {ug:+.4f}  weighted splits better {k}/5  worst {worst:+.4f}', flush=True)
