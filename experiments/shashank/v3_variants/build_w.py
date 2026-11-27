"""Test-time builder for the test-mix-weighted decision layer (see mixw.py, exp_w.py).
Identical to build_v30.py except that both LightGBM models are trained with test-mix query weights.
Usage: python build_w.py OUT.csv [hyena_layer(0/1)]"""
from config import *
import warnings; warnings.filterwarnings('ignore')
import sys
from decision import *
from chainfeat import add_chain, CHF
from common import te
from mixw import query_weights
REF = os.environ.get('REF_CSV', OUT + 'submission_v30.csv')
out_csv = sys.argv[1]; hyena_layer = len(sys.argv) > 2 and sys.argv[2] == '1'
NEW_FIRST = os.environ.get('NEW_FIRST', '0') == '1'; PRIOR = float(os.environ.get('PRIOR', '0'))
q, _, _, V = pickle.load(open(WORK + 'dec_oof2.pkl', 'rb'))
QF2 = QF + ['lk_n', 'lk_qmax', 'his1_lk', 'lk_max']; CF2 = CF + CHF
wq, _ = query_weights(q, REF); q['w'] = wq; wrow = q.w.reindex(V.qi).values
yq = (q.truth == NEW).astype(int).values; kn = (V.truth != NEW).values
mn = [lgb.train(dict(P_V30, seed=s, bagging_seed=s, feature_fraction_seed=s), lgb.Dataset(q[QF2], yq, weight=q.w.values), R) for s in range(3)]
mc = [lgb.train(dict(P_V30, seed=s, bagging_seed=s, feature_fraction_seed=s), lgb.Dataset(V.loc[kn, CF2], V.y[kn], weight=wrow[kn]), R) for s in range(3)]
T = pickle.load(open(WORK + 'dec_test.pkl', 'rb'))
L = pickle.load(open(WORK + 'qq_test.pkl', 'rb')); L['split'] = 'test'
T = add_chain(T, L)
qt = qtable(T); qt = qt.join(T.groupby('qi')[['lk_n', 'lk_qmax']].first())
qt['his1_lk'] = T[T.sh_brank < 5].sort_values('sh_brank').groupby('qi').head(1).set_index('qi').lk_inl.reindex(qt.index)
qt['lk_max'] = T.groupby('qi').lk_inl.max().reindex(qt.index)
base = pd.read_csv(V2_SUBMISSION).set_index('id').loc[te.id]
qt['before'] = [base.predictions[i].split() for i in qt.qid]
pn = dict(zip(qt.index, np.mean([m.predict(qt[QF2]) for m in mn], 0)))
pc = np.mean([m.predict(T[CF2]) for m in mc], 0)
if PRIOR > 0:   # test identity prior, as prior_pc in exp_w.py
    pc = pc * np.minimum(1., 52. / T.cand.map(tr.identity.value_counts()).fillna(1).values) ** PRIOR
pickle.dump((qt, T, pn, pc), open(WORK + 'test_w_probs.pkl', 'wb'))
res_l = reorder_known(decide(qt, T, pn, pc, 0.05, new_first=NEW_FIRST), T, pc)
res_h = res_l if hyena_layer else reorder_known({qi: list(b)[:5] for qi, b in zip(qt.index, qt.before)}, T, pc)
spc = dict(zip(tr.identity, tr.species)); spq = dict(zip(te.id, te.species))
out = {qid: (res_l[qi] if spq[qid] == 'leopard' else res_h[qi]) for qi, qid in zip(qt.index, qt.qid)}
sub = pd.DataFrame({'id': te.id.values, 'predictions': [' '.join(out[i]) for i in te.id]})
for i, pr in zip(sub.id, sub.predictions):
    Ls = pr.split(); assert len(Ls) == 5 and len(set(Ls)) == 5 and all(x == NEW or spc[x] == spq[i] for x in Ls)
assert len(sub) == 2791 and list(sub.id) == list(te.id)
sub.to_csv(out_csv, index=False); print('saved', out_csv)
