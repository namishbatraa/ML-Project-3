"""v29 = v13 with three changes to the leopard decision layer (hyenas unchanged = v13):
 1. MODIFY LightGBM: num_leaves 31 -> 15, min_data_in_leaf 40 -> 80 (more regularised)
 2. REMOVE the variant that moves new_individual to first place
 3. ADD re-ordering of the known animals by P(animal | known), keeping new_individual in its slot
Validation (leopards, 5 test-like splits, vs v13 layer): seeds 0-2 +0.0031 (5/5, worst +0.0019);
fresh seeds 3-5 +0.0039 (5/5, worst +0.0018)."""
import warnings; warnings.filterwarnings('ignore')
from decision import *
from chainfeat import add_chain, CHF
from common import te
def decide_no_newfirst(q, V, pn, pc, margin):
    """v13's decide() without the variant that puts new_individual first"""
    V = V.assign(pc=pc); res = {}
    for qi, g in V.groupby('qi'):
        p = pn[qi]; s = g.pc.values; s = s / max(s.sum(), 1.)
        pk = dict(zip(g.cand, (1 - p) * s)); c = g.cand.values[np.argmax(s)] if len(g) else None
        b = list(q.at[qi, 'before']); vs = [b]
        if c is not None:
            vs.append(([c, NEW] + [x for x in b if x not in (c, NEW)])[:5])
        e0 = exp_ap(b, p, pk); best, eb = b, e0
        for v in vs:
            e = exp_ap(v, p, pk)
            if e > eb: best, eb = v, e
        res[qi] = best if eb - e0 > margin else b
    return res

P2 = dict(P, num_leaves=15, min_data_in_leaf=80)
q, _, _, V = pickle.load(open('/home/claude/data/dec_oof2.pkl', 'rb'))
QF2 = QF + ['lk_n', 'lk_qmax', 'his1_lk', 'lk_max']; CF2 = CF + CHF
yq = (q.truth == NEW).astype(int).values; kn = (V.truth != NEW).values
mn = [lgb.train(dict(P2, seed=s, bagging_seed=s, feature_fraction_seed=s), lgb.Dataset(q[QF2], yq), R) for s in range(3)]
mc = [lgb.train(dict(P2, seed=s, bagging_seed=s, feature_fraction_seed=s), lgb.Dataset(V.loc[kn, CF2], V.y[kn]), R) for s in range(3)]
T = pickle.load(open('/home/claude/data/dec_test.pkl', 'rb'))
L = pickle.load(open('/home/claude/data/qq_test.pkl', 'rb')); L['split'] = 'test'
T = add_chain(T, L)
qt = qtable(T); qt = qt.join(T.groupby('qi')[['lk_n', 'lk_qmax']].first())
qt['his1_lk'] = T[T.sh_brank < 5].sort_values('sh_brank').groupby('qi').head(1).set_index('qi').lk_inl.reindex(qt.index)
qt['lk_max'] = T.groupby('qi').lk_inl.max().reindex(qt.index)
base = pd.read_csv('/mnt/user-data/uploads/Downloads/projectwild3/submission_joint_specialists_leopard.csv').set_index('id').loc[te.id]
qt['before'] = [base.predictions[i].split() for i in qt.qid]
pn = dict(zip(qt.index, np.mean([m.predict(qt[QF2]) for m in mn], 0)))
pc = np.mean([m.predict(T[CF2]) for m in mc], 0)
res = decide_no_newfirst(qt, T, pn, pc, 0.05)
Tv = T.assign(pc=pc)
for qi, g in Tv.groupby('qi'):
    l = res[qi]; k = list(dict.fromkeys(list(g.sort_values('pc', ascending=False).cand) + [x for x in l if x != NEW]))
    k = [x for x in k if x != NEW]; it = iter(k)
    res[qi] = [NEW if x == NEW else next(it) for x in l[:5]]
v13 = pd.read_csv('/home/claude/ml-project-3/V3/submission_v13.csv').set_index('id')
spc = dict(zip(tr.identity, tr.species)); spq = dict(zip(te.id, te.species))
out = {qid: (' '.join(res[qi]) if spq[qid] == 'leopard' else v13.predictions[qid]) for qi, qid in zip(qt.index, qt.qid)}
sub = pd.DataFrame({'id': te.id.values, 'predictions': [out[i] for i in te.id]})
for i, pr in zip(sub.id, sub.predictions):
    Ls = pr.split(); assert len(Ls) == 5 and len(set(Ls)) == 5 and all(x == NEW or spc[x] == spq[i] for x in Ls)
assert len(sub) == 2791 and list(sub.id) == list(te.id)
s = sub.set_index('id'); lp = [i for i in te.id if spq[i] == 'leopard']
f = lambda x: x.split()[0]
ch = [i for i in lp if s.predictions[i] != v13.predictions[i]]
print('leopard rows changed vs v13:', len(ch), 'of', len(lp), '| top-1 changed:', sum(f(s.predictions[i]) != f(v13.predictions[i]) for i in lp),
      '| new-first rate v13 %.4f -> v29 %.4f' % (np.mean([f(v13.predictions[i]) == NEW for i in lp]), np.mean([f(s.predictions[i]) == NEW for i in lp])),
      '| hyena rows changed:', sum(s.predictions[i] != v13.predictions[i] for i in te.id if spq[i] == 'hyena'))
sub.to_csv('/mnt/user-data/outputs/submission_v29.csv', index=False); print('saved')
