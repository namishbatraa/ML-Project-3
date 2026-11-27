"""v34 step 4: test predictions. Models trained on all validation rows of dec34_val.pkl (3 seeds), applied to
dec34_test.pkl; the rule per species comes from exp_v34.py (WORK/v34_choice.json). A species marked 'keep_v30'
is rebuilt exactly as build_v30.py does (v30 features, original candidate rows), so v34 never falls below v30's
validated behaviour. Writes submission_v34.csv (format-checked) and prints the changes against submission_v30.csv."""
from config import *
import warnings; warnings.filterwarnings('ignore')
import json
from v34_feats import *
from exp_v34 import prepare
from common import tr, te

choice = json.load(open(WORK + 'v34_choice.json')); print('rules:', choice)
Vall = pickle.load(open(WORK + 'dec34_val.pkl', 'rb'))
Tall = pickle.load(open(WORK + 'dec34_test.pkl', 'rb'))
Lt = pickle.load(open(WORK + 'qq_test.pkl', 'rb')); Lt['split'] = 'test'
base = pd.read_csv(V2_SUBMISSION).set_index('id').loc[te.id]


def fit_predict(Vv, Tt, QFs, CFs):
    q, V = prepare(Vv)
    yq = (q.truth == NEW).astype(int).values; kn = (V.truth != NEW).values
    seeds = [dict(P34, seed=s, bagging_seed=s, feature_fraction_seed=s) for s in range(3)]
    mn = [lgb.train(p, lgb.Dataset(q[QFs], yq), R) for p in seeds]
    mc = [lgb.train(p, lgb.Dataset(V.loc[kn, CFs], V.y[kn]), R) for p in seeds]
    T = add_chain(Tt.drop(columns=[c for c in Tt.columns if c.startswith('lk_')]).reset_index(drop=True), Lt)
    qt = qfeatures(T, qtable(T)); qt['before'] = [base.predictions[i].split() for i in qt.qid]
    pn = dict(zip(qt.index, np.mean([m.predict(qt[QFs]) for m in mn], 0)))
    pc = np.mean([m.predict(T[CFs]) for m in mc], 0)
    return qt, T, pn, pc


spq = dict(zip(te.id, te.species)); spc = dict(zip(tr.identity, tr.species)); out = {}
need30 = any(r == 'keep_v30' for r in choice.values())
runs = {'v34': fit_predict(Vall.copy(), Tall.copy(), QF3, CF3)}
if need30:
    runs['v30'] = fit_predict(Vall[Vall.is_lnb_exp == 0].copy(), Tall[Tall.is_lnb_exp == 0].copy(), QF2, CF2)
for sp in ['leopard', 'hyena']:
    r = choice[sp]
    if r == 'keep_v30': qt, T, pn, pc = runs['v30']; r = 'layer' if sp == 'leopard' else 'v30'
    else: qt, T, pn, pc = runs['v34']
    b = {i: list(x)[:5] for i, x in zip(qt.index, qt.before)}
    res = apply_rule(r, qt, T, pn, pc, b)
    for qi, qid in zip(qt.index, qt.qid):
        if spq[qid] == sp: out[qid] = res[qi]
sub = pd.DataFrame({'id': te.id.values, 'predictions': [' '.join(out[i]) for i in te.id]})
for i, pr in zip(sub.id, sub.predictions):
    Ls = pr.split(); assert len(Ls) == 5 and len(set(Ls)) == 5 and all(x == NEW or spc[x] == spq[i] for x in Ls)
assert len(sub) == 2791 and list(sub.id) == list(te.id)
if os.path.exists(OUT + 'submission_v30.csv'):
    v30 = pd.read_csv(OUT + 'submission_v30.csv').set_index('id').predictions
    for sp in ['leopard', 'hyena']:
        s = sub[sub.id.map(spq) == sp]
        f1 = (s.predictions.str.split().str[0] != s.id.map(v30).str.split().str[0]).sum()
        print(f'{sp}: rows changed vs v30 {(s.predictions != s.id.map(v30)).sum()} of {len(s)}, first answer changed {f1}')
sub.to_csv(OUT + 'submission_v34.csv', index=False); print('saved submission_v34.csv')
