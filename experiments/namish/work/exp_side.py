"""Decision layer + viewpoint-side coverage features. Leak-free identity-grouped OOF, 3 seeds averaged.
Compared with v13 (A-std) and, for hyenas, with v14's layer (C-reg), on the test-like yardstick."""
import warnings; warnings.filterwarnings('ignore')
import sys, os
from exp_w import *
from sidefeat import add_side, SCF, SQF


def side_tables(name, L, extra):
    f = f'/home/claude/data/side_tab_{name}.pkl'
    if os.path.exists(f):
        return pickle.load(open(f, 'rb'))
    V, q, QF2, CF2 = tables(name, L, extra)
    V, q = add_side(V.copy(), q.copy())
    out = (V, q, QF2 + SQF, CF2 + SCF)
    pickle.dump(out, open(f, 'wb'))
    return out


def per_split(q, a, b, sp):
    m = q.sp == sp; d = a[m] - b[m]; w = W[q.index[m]]
    per = pd.Series({s: np.average(d[q.split[m] == s], weights=w[q.split[m] == s]) for s in sorted(q.split[m].unique())})
    return np.average(d, weights=w), d.mean(), (per > 0).sum(), per.min()


if __name__ == '__main__':
    VA, qA, _, _ = tables('A', L6, False)
    pa, pca = pickle.load(open('/home/claude/data/dec4_pred_A_std.pkl', 'rb'))
    r13 = decide(qA, VA, dict(zip(qA.index, pa)), pca, 0.05)
    a13 = pd.Series([ap(r13[i], t) for i, t in zip(qA.index, qA.truth)], index=qA.index)
    VC, qC, _, _ = tables('C', L20, True)
    pcr, pccr = pickle.load(open('/home/claude/data/dec4_pred_C_reg.pkl', 'rb'))
    r14 = decide(qC, VC, dict(zip(qC.index, pcr)), pccr, 0.05)
    a14 = pd.Series([ap(r14[i], t) for i, t in zip(qC.index, qC.truth)], index=qC.index)
    cfg = {'AS-std': ('A', L6, False, P, R), 'CS-reg': ('C', L20, True, PREG, 300)}
    for name in (sys.argv[1:] or list(cfg)):
        tn, L, ex, params, rounds = cfg[name]
        V, q, QF2, CF2 = side_tables(tn, L, ex)
        pns, pcs = zip(*[oof(V, q, QF2, CF2, s, params, rounds) for s in SEEDS])
        pn, pc = np.mean(pns, 0), np.mean(pcs, 0)
        pickle.dump((pn, pc), open(f'/home/claude/data/side_pred_{name}.pkl', 'wb'))
        res = decide(q, V, dict(zip(q.index, pn)), pc, 0.05)
        a = pd.Series([ap(res[i], t) for i, t in zip(q.index, q.truth)], index=q.index)
        for sp in ['hyena', 'leopard']:
            wg, ug, k, worst = per_split(q, a, a13.reindex(q.index), sp)
            print(f'{name} {sp:8s} vs v13: weighted {wg:+.4f} unweighted {ug:+.4f} splits {k}/5 worst {worst:+.4f}', flush=True)
        wg, ug, k, worst = per_split(q, a, a14.reindex(q.index), 'hyena')
        print(f'{name} hyena    vs v14 layer: weighted {wg:+.4f} unweighted {ug:+.4f} splits {k}/5 worst {worst:+.4f}', flush=True)
