"""v34 step 3: leak-free validation of the LNBNN evidence on V2's 10 test-like splits (5 per species).
Same protocol as exp_v30.py: identity-grouped 5-fold CV (animals evaluated never in training), 3-seed averaging,
results reported per split, and a second, fresh seed set as a check.
  baseline = v30 exactly (original candidate rows, v30 features, v30 rules)
  v34      = v30 features + LNBNN / background-checked SIFT features + LNBNN candidate rows, with three rules per species
             ('v30' re-order only, 'layer' = expected-AP layer without new-first moves, 'layer_nf' = with them).
Acceptance rule (fixed before running): per species, take the rule with the best mean gain over v30 among those that
improve the mean on EVERY seed set and improve at least 4 of 5 splits on every seed set; if none qualifies, keep v30.
The choice is written to WORK/v34_choice.json and read by build_v34.py (no hand editing)."""
from config import *
import warnings; warnings.filterwarnings('ignore')
import glob, json
from v34_feats import *
from fusion import his_table
from common import tr, te

SEEDSETS = [[int(x) for x in s.split(',')] for s in os.environ.get('V34_SEEDSETS', '0,1,2;3,4,5').split(';')]
RULES = ['v30', 'layer', 'layer_nf']
FID = pd.concat([tr, te], ignore_index=True).id.values


def prepare(V):
    L = pd.concat([pickle.load(open(f, 'rb')) for f in glob.glob(WORK + 'qqS_*.pkl')]); L['split'] = L.seed.str[1:]
    V = add_chain(V.drop(columns=[c for c in V.columns if c.startswith('lk_')]).reset_index(drop=True), L)
    V['fold'] = folds(tr.identity.values[V.qidx.values.astype(int)])
    q = qtable(V); q['fold'] = folds(tr.identity.values[q.qidx.values.astype(int)])
    bef = {}
    for sp in ['hyena', 'leopard']:
        for seed in V[V.sp == sp].split.unique():
            _, Q = his_table(sp, seed, FID)
            for qid, b in zip(Q.qid, Q.sh_before): bef[(seed, qid)] = list(b)
    q['before'] = [bef[(s, i)] for s, i in zip(q.split, q.qid)]
    return qfeatures(V, q), V


def oof(q, V, QFs, CFs, params, seeds):
    yq = (q.truth == NEW).astype(int).values; kn = (V.truth != NEW).values; pns, pcs = [], []
    for s in seeds:
        pp = dict(params, seed=s, bagging_seed=s, feature_fraction_seed=s); pn = np.zeros(len(q)); pc = np.zeros(len(V))
        for k in range(5):
            t = q.fold.values != k
            pn[~t] = lgb.train(pp, lgb.Dataset(q.loc[t, QFs], yq[t]), R).predict(q.loc[~t, QFs])
            tr_ = (V.fold.values != k) & kn; e = V.fold.values == k
            pc[e] = lgb.train(pp, lgb.Dataset(V.loc[tr_, CFs], V.y[tr_]), R).predict(V.loc[e, CFs])
        pns.append(pn); pcs.append(pc)
    return dict(zip(q.index, np.mean(pns, 0))), np.mean(pcs, 0)


def per_split(q, res, sp):
    d = q[q.sp == sp]
    return pd.Series([ap(res[i], t) for i, t in zip(d.index, d.truth)], index=d.index).groupby(d.split).mean()


if __name__ == '__main__':
    from sklearn.metrics import roc_auc_score
    Vall = pickle.load(open(WORK + 'dec34_val.pkl', 'rb'))
    q0, V0 = prepare(Vall[Vall.is_lnb_exp == 0].copy())
    q3, V3 = prepare(Vall.copy())
    assert list(q0.index) == list(q3.index)
    known = V3[V3.truth != NEW]
    print('known-query recall:', round(known[known.is_lnb_exp == 0].groupby('qi').y.max().reindex(known.qi.unique())
                                       .fillna(0).mean(), 4), '->', round(known.groupby('qi').y.max().mean(), 4))
    gains = {sp: {r: [] for r in RULES} for sp in ['leopard', 'hyena']}
    yq = (q3.truth == NEW).astype(int).values
    for seeds in SEEDSETS:
        pn0, pc0 = oof(q0, V0, QF2, CF2, P34, seeds)
        b0 = {i: list(b)[:5] for i, b in zip(q0.index, q0.before)}
        lay0 = apply_rule('layer', q0, V0, pn0, pc0, b0); hy0 = apply_rule('v30', q0, V0, pn0, pc0, b0)
        v30 = {i: (lay0[i] if q0.at[i, 'sp'] == 'leopard' else hy0[i]) for i in q0.index}
        pn3, pc3 = oof(q3, V3, QF3, CF3, P34, seeds)
        b3 = {i: list(b)[:5] for i, b in zip(q3.index, q3.before)}
        print(f'seeds {seeds}: P(new) AUC v30 {roc_auc_score(yq, [pn0[i] for i in q0.index]):.4f}  '
              f'v34 {roc_auc_score(yq, [pn3[i] for i in q3.index]):.4f}', flush=True)
        for rule in RULES:
            res = apply_rule(rule, q3, V3, pn3, pc3, b3)
            for sp in ['leopard', 'hyena']:
                a, c, v2 = per_split(q0, v30, sp), per_split(q3, res, sp), per_split(q0, b0, sp)
                d = c - a; gains[sp][rule].append(d)
                print(f'  {sp:8s} rule {rule:9s} V2 {v2.mean():.4f}  v30 {a.mean():.4f}  v34 {c.mean():.4f}  '
                      f'v34-v30 {d.mean():+.4f}  splits improved {(d > 0).sum()}/{len(d)}  worst {d.min():+.4f}', flush=True)
    choice = {}
    for sp in ['leopard', 'hyena']:
        ok = {r: float(np.mean([d.mean() for d in ds])) for r, ds in gains[sp].items()
              if all(d.mean() > 0 and (d > 0).sum() >= 4 for d in ds)}
        choice[sp] = max(ok, key=ok.get) if ok else 'keep_v30'
        print(f'{sp}: qualifying rules {ok} -> {choice[sp]}')
    json.dump(choice, open(WORK + 'v34_choice.json', 'w')); print('saved', WORK + 'v34_choice.json')
