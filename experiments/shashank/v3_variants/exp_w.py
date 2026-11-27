"""v30 decision layer evaluated and re-trained under the test identity mix.
Same decision dataset, identity-grouped folds and seeds as exp_v30.py. Prints per-split MAP@5 both unweighted
(as in exp_v30) and weighted to the test mix (mixw.py)."""
from config import *
import warnings; warnings.filterwarnings('ignore')
import sys, pickle
from decision import *
from chainfeat import CHF
from mixw import query_weights
REF = os.environ.get('REF_CSV', OUT + 'submission_v30.csv')
q, _, _, V = pickle.load(open(WORK + 'dec_oof2.pkl', 'rb'))
QF2 = QF + ['lk_n', 'lk_qmax', 'his1_lk', 'lk_max']; CF2 = CF + CHF
yq = (q.truth == NEW).astype(int).values; kn = (V.truth != NEW).values
wq, cat = query_weights(q, REF)
q['w'] = wq; q['cat'] = cat
wrow = q.w.reindex(V.qi).values
SEEDS = [int(s) for s in os.environ.get('SEEDS', '0').split(',')]


def oof(params, weighted=False, seeds=SEEDS):
    pns, pcs = [], []
    for s in seeds:
        pp = dict(params, seed=s, bagging_seed=s, feature_fraction_seed=s); pn = np.zeros(len(q)); pc = np.zeros(len(V))
        for k in range(5):
            t = q.fold.values != k
            dq = lgb.Dataset(q.loc[t, QF2], yq[t], weight=q.w.values[t] if weighted else None)
            pn[~t] = lgb.train(pp, dq, R).predict(q.loc[~t, QF2])
            tr_ = (V.fold.values != k) & kn; e = V.fold.values == k
            dc = lgb.Dataset(V.loc[tr_, CF2], V.y[tr_], weight=wrow[tr_] if weighted else None)
            pc[e] = lgb.train(pp, dc, R).predict(V.loc[e, CF2])
        pns.append(pn); pcs.append(pc)
    return dict(zip(q.index, np.mean(pns, 0))), np.mean(pcs, 0)


def score(res, sp):
    d = q[q.sp == sp]
    a = pd.Series([ap(res[i], t) for i, t in zip(d.index, d.truth)], index=d.index)
    un = a.groupby(d.split).mean()
    wt = (a * d.w).groupby(d.split).sum() / d.w.groupby(d.split).sum()
    return un, wt


def v30_rule(pn, pc, hyena_layer=False, new_first=False, margin=0.05):
    before = {i: list(b)[:5] for i, b in zip(q.index, q.before)}
    lay = reorder_known(decide(q, V, pn, pc, margin, new_first=new_first), V, pc)
    hy = lay if hyena_layer else reorder_known(before, V, pc)
    return {i: (lay[i] if q.at[i, 'sp'] == 'leopard' else hy[i]) for i in q.index}


def show(name, res, ref=None):
    for sp in ['leopard', 'hyena']:
        un, wt = score(res, sp)
        line = f'{name:38s} {sp:8s} unweighted {un.mean():.4f}  test-mix {wt.mean():.4f}'
        if ref is not None:
            u0, w0 = score(ref, sp); d = wt - w0; du = un - u0
            line += f'  d_unw {du.mean():+.4f} ({(du > 0).sum()}/5)  d_mix {d.mean():+.4f} ({(d > 0).sum()}/5, worst {d.min():+.4f})'
        print(line, flush=True)


SIZE = V.cand.map(tr.identity.value_counts()).fillna(1).values


def prior_pc(pc, alpha, cap=52.):
    """identity prior of the test: an animal contributes at most ~20 test photos (saturates near 52 training
    photos), while validation queries are ~30% of every animal's photos."""
    return pc * np.minimum(1., cap / SIZE) ** alpha


if __name__ == '__main__':
    before = {i: list(b)[:5] for i, b in zip(q.index, q.before)}
    show('V2 order', before)
    pn, pc = oof(P_V30)
    base = v30_rule(pn, pc); show('v30', base, before)
    pickle.dump((pn, pc), open(WORK + f'oof_v30_s{"".join(map(str, SEEDS))}.pkl', 'wb'))
    pnw, pcw = oof(P_V30, weighted=True)
    pickle.dump((pnw, pcw), open(WORK + f'oof_v30w_s{"".join(map(str, SEEDS))}.pkl', 'wb'))
    show('v30 trained on test-mix weights', v30_rule(pnw, pcw), base)
    show('v30w + hyena layer', v30_rule(pnw, pcw, hyena_layer=True), base)
    show('v30w + new-first option', v30_rule(pnw, pcw, new_first=True), base)
    for a in [0.25, 0.5, 1.0]:
        show(f'v30 + identity prior a={a}', v30_rule(pn, prior_pc(pc, a)), base)
        show(f'v30w + identity prior a={a}', v30_rule(pnw, prior_pc(pcw, a)), base)
    for mg in [0.02, 0.1]:
        show(f'v30w margin {mg}', v30_rule(pnw, pcw, margin=mg), base)
