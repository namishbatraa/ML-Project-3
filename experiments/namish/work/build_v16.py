"""v16 = v14 for HYENAS (unchanged) + new LEOPARD decision layer + exhaustive-SIFT rule.
Leopard layer: expected-AP decision on Shashank's ranking with
  - viewpoint-side coverage features: does each candidate's gallery show the query's side (count, fraction),
    side-covered vs uncovered best similarity / inliers, and the query side's coverage relative to the other
    sides in the same gallery (scale-free, so validation and test values match),
  - verified SIFT chains through test photos (20 neighbours, one-hop + two-hop + link components),
  - regularised LightGBM (num_leaves 15, min_data_in_leaf 100, lambda_l2 5, 300 rounds), seeds 1-3 averaged,
  - margin 0.05 (fixed in advance).
Exhaustive-SIFT rule (>=8 inliers and >=3x the second animal) for leopards still ranked new-first.
Validation (leak-free, identity-grouped 5-fold, Shashank's 5 leopard splits, test-like weighting that reproduces
public scores): +0.0033 vs v13, 5/5 splits, worst +0.0016; fresh seeds 4-6: +0.0028..+0.0036, >=4/5 splits."""
import warnings; warnings.filterwarnings('ignore')
from exp_side3 import *
from common import te

V, q, QF2, CF2 = side_tables('C', L20, True); V, q = add_rel(V, q)
QF3 = [c if c != 'q_side_cov' else 'q_side_rel' for c in QF2]; CF3 = [c if c != 'q_side_cov' else 'q_side_rel' for c in CF2]
yq = (q.truth == NEW).astype(int).values; kn = (V.truth != NEW).values
ps = [dict(PREG, seed=s, bagging_seed=s, feature_fraction_seed=s) for s in SEEDS]
mn = [lgb.train(p, lgb.Dataset(q[QF3], yq), 300) for p in ps]
mc = [lgb.train(p, lgb.Dataset(V.loc[kn, CF3], V.y[kn]), 300) for p in ps]

T = pickle.load(open('/home/claude/data/dec_test.pkl', 'rb'))
Lt = pickle.load(open('/home/claude/data/qq20_test.pkl', 'rb')); Lt['split'] = 'test'; T['split'] = 'test'
T = add_chain(T, Lt); T = add_chain2(T, Lt)
qt = qtable(T); qt, _ = qfeats(qt, T, True); T, qt = add_side(T, qt, test=True); T, qt = add_rel(T, qt, test=True)
assert all(c in qt.columns for c in QF3) and all(c in T.columns for c in CF3)

base = pd.read_csv('/mnt/user-data/uploads/Downloads/projectwild3/submission_joint_specialists_leopard.csv').set_index('id').loc[te.id]
qt['before'] = [base.predictions[i].split() for i in qt.qid]
pn = dict(zip(qt.index, np.mean([m.predict(qt[QF3]) for m in mn], 0)))
pc = np.mean([m.predict(T[CF3]) for m in mc], 0)
res = decide(qt, T, pn, pc, 0.05)

spq = dict(zip(te.id, te.species)); spc = dict(zip(tr.identity, tr.species))
v14 = pd.read_csv('/mnt/user-data/outputs/submission_v14.csv').set_index('id').loc[te.id]
out = {i: v14.predictions[i].split() for i in te.id}
for qi, qid in zip(qt.index, qt.qid):
    if spq[qid] == 'leopard':
        out[qid] = res[qi]
D = pickle.load(open('/home/claude/data/exh2_test.pkl', 'rb')); sift_fired = []
for i, per in D.items():
    if spq[i] == 'leopard' and out[i][0] == NEW and len(per) > 1 and per.values[0] >= 8 and per.values[1] * 3 <= per.values[0]:
        top = per.index[0]; out[i] = ([top, NEW] + [x for x in out[i] if x not in (top, NEW)])[:5]; sift_fired.append(i)

sub = pd.DataFrame({'id': te.id.values, 'predictions': [' '.join(out[i]) for i in te.id]})
for i, pr in zip(sub.id, sub.predictions):
    L = pr.split(); assert len(L) == 5 and len(set(L)) == 5 and all(x == NEW or spc[x] == spq[i] for x in L)
assert len(sub) == 2791 and list(sub.id) == list(te.id) and sub.predictions.notna().all()
hy = te.id[te.species == 'hyena']
assert (sub.set_index('id').predictions[hy] == v14.predictions[hy]).all(), 'hyena rows must equal v14'
v13 = pd.read_csv('/mnt/user-data/outputs/submission_v13.csv')
for sp in ['hyena', 'leopard']:
    m = (te.species == sp).values; ch = (sub.predictions != v13.predictions)[m]
    print(f'{sp}: rows changed vs v13 {ch.sum()} of {m.sum()} ({ch.mean():.1%}) | new-first v13 '
          f'{v13.predictions[m].str.startswith(NEW).mean():.3f} -> v16 {sub.predictions[m].str.startswith(NEW).mean():.3f}')
lm = (te.species == 'leopard').values
C = pd.DataFrame({'a': v13.predictions[lm].str.split().str[0], 'b': sub.predictions[lm].str.split().str[0]})
C = C[v13.predictions[lm].values != sub.predictions[lm].values]
print('leopard top-1 changes: known->new', ((C.a != NEW) & (C.b == NEW)).sum(), ' new->known', ((C.a == NEW) & (C.b != NEW)).sum(),
      ' known->other known', ((C.a != NEW) & (C.b != NEW) & (C.a != C.b)).sum(), ' same top-1 (order below changed)', (C.a == C.b).sum())
print('exhaustive-SIFT rule applied to', sift_fired)
sub.to_csv('/mnt/user-data/outputs/submission_v16.csv', index=False); print('saved')
