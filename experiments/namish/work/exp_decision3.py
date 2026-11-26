"""Decision layer with wider links (NB=20) and two-hop chain / component features.
Leak-free: identity-grouped 5-fold, evaluated on Shashank's 10 test-like splits.
Usage: python exp_decision3.py  -> prints per-variant, per-species gains and saves OOF predictions."""
import warnings; warnings.filterwarnings('ignore')
import glob, sys
from decision import *
from chainfeat import add_chain, CHF
from chainfeat2 import add_chain2, CH2
from sklearn.metrics import roc_auc_score

V0 = pickle.load(open('/home/claude/data/dec_val.pkl', 'rb'))
q0, _, _ = pickle.load(open('/home/claude/data/dec_oof.pkl', 'rb'))


def loadL(pat):
    L = pd.concat([pickle.load(open(f, 'rb')) for f in glob.glob(pat)])
    L['split'] = L.seed.str[1:]
    return L


L6 = loadL('/home/claude/data/qqS_*.pkl')
L20 = loadL('/home/claude/data/qq20S_*.pkl')
print('splits with 20-links:', sorted(L20.split.unique()), flush=True)


def qfeats(q, V, extra):
    q = q.join(V.groupby('qi')[['lk_n', 'lk_qmax']].first())
    top = V[V.sh_brank < 5].sort_values('sh_brank').groupby('qi').head(1).set_index('qi')
    q['his1_lk'] = top.lk_inl.reindex(q.index)
    q['lk_max'] = V.groupby('qi').lk_inl.max().reindex(q.index)
    cols = ['lk_n', 'lk_qmax', 'his1_lk', 'lk_max']
    if extra:
        for c in ['lk2_inl', 'lk_vote', 'cm_inl', 'cm_vote']:
            q['his1_' + c] = top[c].reindex(q.index)
            q['mx_' + c] = V.groupby('qi')[c].max().reindex(q.index)
            cols += ['his1_' + c, 'mx_' + c]
        q['cm_n'] = V.groupby('qi').cm_n.max().reindex(q.index); cols.append('cm_n')
    return q, cols


def run(name, L, extra, params=P, rounds=R):
    V = V0.copy()
    V = add_chain(V, L)
    if extra:
        V = add_chain2(V, L)
    q, qc = qfeats(q0.copy(), V, extra)
    QF2 = QF + qc; CF2 = CF + CHF + (CH2 if extra else [])
    V['fold'] = folds(tr.identity.values[V.qidx.values])
    yq = (q.truth == NEW).astype(int).values; pn = np.zeros(len(q)); pc = np.zeros(len(V)); kn = (V.truth != NEW).values
    for k in range(5):
        t = q.fold.values != k
        pn[~t] = lgb.train(params, lgb.Dataset(q.loc[t, QF2], yq[t]), rounds).predict(q.loc[~t, QF2])
        tr_ = (V.fold.values != k) & kn; e = V.fold.values == k
        pc[e] = lgb.train(params, lgb.Dataset(V.loc[tr_, CF2], V.y[tr_]), rounds).predict(V.loc[e, CF2])
    pnd = dict(zip(q.index, pn))
    q['base'] = [ap(b, t) for b, t in zip(q.before, q.truth)]
    res = decide(q, V, pnd, pc, 0.05)
    q['new'] = [ap(res[i], t) for i, t in zip(q.index, q.truth)]
    q['chg'] = [res[i] != b for i, b in zip(q.index, q.before)]
    print(f'{name}: P(new) AUC {roc_auc_score(yq, pn):.4f}', flush=True)
    out = {}
    for sp in ['hyena', 'leopard']:
        d = q[q.sp == sp]; per = d.groupby('split').apply(lambda x: x.new.mean() - x.base.mean())
        out[sp] = d.groupby('split').new.mean()
        print(f'  {sp:8s} his {d.base.mean():.4f} -> {d.new.mean():.4f} ({d.new.mean()-d.base.mean():+.4f}) '
              f'improved {(per>0).sum()}/5 worst {per.min():+.4f} changed {d.chg.sum()}', flush=True)
    pickle.dump((q, pnd, pc), open(f'/home/claude/data/dec3_{name}.pkl', 'wb'))
    return out, q


if __name__ == '__main__':
    which = sys.argv[1:] or ['A', 'B', 'C', 'D']
    allres = {}
    cfg = {'A': (L6, False), 'B': (L20, False), 'C': (L20, True), 'D': (L6, True)}
    for w in which:
        allres[w], _ = run(w, *cfg[w])
    if 'A' in allres:
        for w in allres:
            if w == 'A':
                continue
            for sp in ['hyena', 'leopard']:
                dlt = allres[w][sp] - allres['A'][sp]
                print(f'{w} vs A {sp:8s} mean {dlt.mean():+.4f} better on {(dlt>0).sum()}/5 splits  {dlt.round(4).to_dict()}')
