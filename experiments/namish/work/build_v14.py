"""v14 = v13 for leopards (unchanged); for HYENAS, the expected-AP decision layer with
regularised LightGBM (num_leaves 15, min_data_in_leaf 100, lambda_l2 5, 300 rounds, 3 seeds averaged)
and wider verified chains (20 query neighbours, one-hop + two-hop + link-component votes).
Validation (leak-free, identity-grouped 5-fold, Shashank's 5 hyena splits):
  vs his ranking +0.0040, better on 5/5 splits (worst +0.0019); vs v13 config +0.0022, 4/5.
Leopards: same layer was +0.0018 over v13 (5/5) - below the +0.002 bar fixed in advance, so not used."""
import warnings; warnings.filterwarnings('ignore')
from exp_decision4 import *
from common import te

V, q, QF2, CF2 = tables('C', L20, True)
yq = (q.truth == NEW).astype(int).values; kn = (V.truth != NEW).values
ps = [dict(PREG, seed=s, bagging_seed=s, feature_fraction_seed=s) for s in SEEDS]
mn = [lgb.train(p, lgb.Dataset(q[QF2], yq), 300) for p in ps]
mc = [lgb.train(p, lgb.Dataset(V.loc[kn, CF2], V.y[kn]), 300) for p in ps]

T = pickle.load(open('/home/claude/data/dec_test.pkl', 'rb'))
Lt = pickle.load(open('/home/claude/data/qq20_test.pkl', 'rb')); Lt['split'] = 'test'
T['split'] = 'test'
T = add_chain(T, Lt); T = add_chain2(T, Lt)
qt = qtable(T); qt, _ = qfeats(qt, T, True)
assert all(c in qt.columns for c in QF2) and all(c in T.columns for c in CF2)
v13 = pd.read_csv('/mnt/user-data/outputs/submission_v13.csv').set_index('id').loc[te.id]
qt['before'] = [v13.predictions[i].split() for i in qt.qid]
pn = dict(zip(qt.index, np.mean([m.predict(qt[QF2]) for m in mn], 0)))
pc = np.mean([m.predict(T[CF2]) for m in mc], 0)
res = decide(qt, T, pn, pc, 0.05)

spc = dict(zip(tr.identity, tr.species)); spq = dict(zip(te.id, te.species))
out = dict(zip(v13.index, v13.predictions)); chg = []
for qi, qid in zip(qt.index, qt.qid):
    if spq[qid] != 'hyena':
        continue
    b = qt.at[qi, 'before']; r = res[qi]
    if r != b:
        chg.append((qid, ' '.join(b[:2]), ' '.join(r[:2])))
    out[qid] = ' '.join(r)
sub = pd.DataFrame({'id': te.id.values, 'predictions': [out[i] for i in te.id]})
for i, pr in zip(sub.id, sub.predictions):
    Ls = pr.split(); assert len(Ls) == 5 and len(set(Ls)) == 5 and all(x == NEW or spc[x] == spq[i] for x in Ls)
assert len(sub) == 2791 and list(sub.id) == list(te.id)
lp = te.id[te.species == 'leopard']
assert (sub.set_index('id').predictions[lp] == v13.predictions[lp]).all(), 'leopard rows must equal v13'
C = pd.DataFrame(chg, columns=['id', 'v13_top2', 'v14_top2'])
print('hyena test rows', (te.species == 'hyena').sum(), 'changed', len(C))
print('  known -> new first :', (C.v14_top2.str.startswith(NEW) & ~C.v13_top2.str.startswith(NEW)).sum())
print('  new -> known first :', (~C.v14_top2.str.startswith(NEW) & C.v13_top2.str.startswith(NEW)).sum())
print('  known -> other known:', (~C.v14_top2.str.startswith(NEW) & ~C.v13_top2.str.startswith(NEW)).sum())
sub.to_csv('/mnt/user-data/outputs/submission_v14.csv', index=False); print('saved')
