"""v28 = V3.1 with one option removed from the leopard decision layer.
The layer may still move a verified known animal ahead of new_individual (and reorder known candidates),
but it may no longer move new_individual to first place. On the 10 test-like splits those 'known -> new first'
changes were net harmful (121 changes: 33 helped, 55 hurt; only 27% were truly new animals), and removing the
option improved leopards on 4/5 splits (+0.0010). Hyenas are taken unchanged from V3.1
(submission_v3_hyena_confidence.csv). Training data, features, seeds and the 0.05 margin are exactly v13's."""
import warnings; warnings.filterwarnings('ignore')
from decision import *
from chainfeat import add_chain, CHF
from common import te

def decide_no_newfirst(q, V, pn, pc, margin):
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

q, _, _, V = pickle.load(open('/home/claude/data/dec_oof2.pkl', 'rb'))
QF2 = QF + ['lk_n', 'lk_qmax', 'his1_lk', 'lk_max']; CF2 = CF + CHF
yq = (q.truth == NEW).astype(int).values; kn = (V.truth != NEW).values
mn = [lgb.train(dict(P, seed=s, bagging_seed=s, feature_fraction_seed=s), lgb.Dataset(q[QF2], yq), R) for s in range(3)]
mc = [lgb.train(dict(P, seed=s, bagging_seed=s, feature_fraction_seed=s), lgb.Dataset(V.loc[kn, CF2], V.y[kn]), R) for s in range(3)]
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
full = decide(qt, T, pn, pc, 0.05)            # v13's rule, to check we reproduce v13 exactly
res = decide_no_newfirst(qt, T, pn, pc, 0.05)
v13 = pd.read_csv('/home/claude/ml-project-3/V3/submission_v13.csv').set_index('id')
v31 = pd.read_csv('/home/claude/ml-project-3/V3/submission_v3_hyena_confidence.csv').set_index('id')
spc = dict(zip(tr.identity, tr.species)); spq = dict(zip(te.id, te.species))
rep = sum(' '.join(full[qi]) != v13.predictions[qid] for qi, qid in zip(qt.index, qt.qid) if spq[qid] == 'leopard')
print('leopard rows where re-run v13 rule differs from submission_v13.csv:', rep)
out = {}
for qi, qid in zip(qt.index, qt.qid):
    out[qid] = ' '.join(res[qi]) if spq[qid] == 'leopard' else v31.predictions[qid]
sub = pd.DataFrame({'id': te.id.values, 'predictions': [out[i] for i in te.id]})
for i, pr in zip(sub.id, sub.predictions):
    Ls = pr.split(); assert len(Ls) == 5 and len(set(Ls)) == 5 and all(x == NEW or spc[x] == spq[i] for x in Ls)
assert len(sub) == 2791 and list(sub.id) == list(te.id)
s = sub.set_index('id')
d = s.join(v31, rsuffix='_31'); d = d[d.predictions != d.predictions_31]
print('rows changed vs V3.1:', len(d), '| species:', pd.Series([spq[i] for i in d.index]).value_counts().to_dict())
print('  of which V3.1 had new first and v28 has a known animal first:',
      sum(a.split()[0] == NEW and b.split()[0] != NEW for a, b in zip(d.predictions_31, d.predictions)))
print('  v28 new-first rate (leopard):', np.mean([out[i].split()[0] == NEW for i in te.id if spq[i] == 'leopard']).round(4),
      '| V3.1:', np.mean([v31.predictions[i].split()[0] == NEW for i in te.id if spq[i] == 'leopard']).round(4))
sub.to_csv('/mnt/user-data/outputs/submission_v28.csv', index=False); print('saved')
