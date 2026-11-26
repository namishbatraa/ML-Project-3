"""v17: transductive evidence pooling across test photos of the same animal.
 1. Per-photo distribution over {new_individual} + candidates from the v13 decision layer (A config: P(new) and
    P(animal | known) LightGBM, seeds 1-3, trained on Shashank's 10 test-like splits).
 2. Same-animal model on test-photo pairs (each photo's 20 nearest same-species test photos): LightGBM on MiewID
    similarity (whitened + raw), ranks both ways, mutual flag, shared neighbours, SIFT inliers, viewpoint pair, and
    agreement of the two photos' gallery evidence. Validation AUC 0.992 (leak-free, identity-grouped).
 3. Pooling: P'_m = (P_m + 0.5 * sum_j P(same)_mj P_j) / (1 + 0.5 * sum_j P(same)_mj)   (lam, weights chosen on
    3 dev splits per species, confirmed on 2 held-out splits per species).
 4. Leopards: ranking by pooled probability. Hyenas: keep the decision-layer ranking unless the pooled ranking's
    expected AP under the pooled posterior is higher by > 0.05 (v13's margin).
 Validation vs v13 config (test-like weighted): leopard +0.0112 (5/5 splits; held-out +0.0086),
 hyena +0.0043 (4/5; held-out +0.0041)."""
import warnings; warnings.filterwarnings('ignore')
from exp_w import *
from group_pool import *
from pairfeat2 import add_pair2, PF2
from common import te
ident = dict(zip(tr.id, tr.identity)); spq = dict(zip(te.id, te.species)); spc = dict(zip(tr.identity, tr.species))

# 1. decision layer, test probabilities
V, q, QF2, CF2 = tables('A', L6, False)
yq = (q.truth == NEW).astype(int).values; kn = (V.truth != NEW).values
ps = [dict(P, seed=s, bagging_seed=s, feature_fraction_seed=s) for s in SEEDS]
mn = [lgb.train(p, lgb.Dataset(q[QF2], yq), R) for p in ps]
mc = [lgb.train(p, lgb.Dataset(V.loc[kn, CF2], V.y[kn]), R) for p in ps]
T = pickle.load(open('/home/claude/data/dec_test.pkl', 'rb'))
Lt6 = pickle.load(open('/home/claude/data/qq_test.pkl', 'rb')); Lt6['split'] = 'test'; T['split'] = 'test'
T = add_chain(T, Lt6); qt = qtable(T); qt, _ = qfeats(qt, T, False)
base = pd.read_csv('/mnt/user-data/uploads/Downloads/projectwild3/submission_joint_specialists_leopard.csv').set_index('id').loc[te.id]
qt['before'] = [base.predictions[i].split() for i in qt.qid]
pn_t = dict(zip(qt.index, np.mean([m.predict(qt[QF2]) for m in mn], 0)))
pc_t = np.mean([m.predict(T[CF2]) for m in mc], 0)
r13 = decide(qt, T, pn_t, pc_t, 0.05)
v13 = pd.read_csv('/mnt/user-data/outputs/submission_v13.csv').set_index('id')
lq = [i for i in qt.index if spq[qt.at[i, 'qid']] == 'leopard']
print('check: leopard decision-layer rows equal to submitted v13:', np.mean([' '.join(r13[i]) == v13.predictions[qt.at[i, 'qid']] for i in lq]).round(4))
Pt = distributions(qt, T, pn_t, pc_t)

# 2. same-animal model on test pairs
Lv = pickle.load(open('/home/claude/data/g2_pairs.pkl', 'rb'))
PFall = PF + PF2
mp = [lgb.train(dict(PP, seed=s), lgb.Dataset(Lv[PFall], Lv.y), 300) for s in (1, 2, 3)]
Lt = pickle.load(open('/home/claude/data/qq20_test.pkl', 'rb')); Lt['seed'] = 'test'; Lt['split'] = 'test'
Lt = pair_table(Lt); idx = {('test', x): i for i, x in zip(qt.index, qt.qid)}
Lt = add_pair2(Lt, Pt, idx)
Lt['p2'] = np.mean([m.predict(Lt[PFall]) for m in mp], 0)
for c in ['gsim', 'inl', 'shared_nb', 'top1_same', 'p2']:
    print(f'  pair feature {c:10s} val mean {Lv[c].mean():.3f}  test mean {Lt[c].mean():.3f}')
print(f'  pairs with P(same)>0.5: val {np.mean(Lv.p2 > .5):.3f}  test {np.mean(Lt.p2 > .5):.3f}')

# 3-4. pool and rank
Wt = {}
for a, b, p in zip(Lt.a, Lt.b, Lt.p2):
    i, j = idx.get(('test', a)), idx.get(('test', b))
    if i is not None and j is not None:
        Wt.setdefault(i, []).append((j, p))
Q = pool(Pt, Wt, 0.5, 1)
eap = lambda r, d: sum(d.get(x, 0) / (k + 1) for k, x in enumerate(r[:5]))
out = {}
for i, qid in zip(qt.index, qt.qid):
    alt = rank5(Q[i])
    if spq[qid] == 'leopard':
        out[qid] = alt
    else:
        b = list(r13[i]); out[qid] = alt if eap(alt, Q[i]) - eap(b, Q[i]) > 0.05 else b
# rank5 can return fewer than 5 labels when a photo has < 4 candidates: pad with the decision-layer ranking
for qid in out:
    r = out[qid]
    if len(r) < 5:
        extra = [x for x in r13[qt.index[qt.qid == qid][0]] if x not in r]
        out[qid] = (r + extra)[:5]
sub = pd.DataFrame({'id': te.id.values, 'predictions': [' '.join(out[i]) for i in te.id]})
for i, pr in zip(sub.id, sub.predictions):
    L = pr.split(); assert len(L) == 5 and len(set(L)) == 5 and all(x == NEW or spc[x] == spq[i] for x in L), (i, pr)
assert len(sub) == 2791 and list(sub.id) == list(te.id)
for sp in ['hyena', 'leopard']:
    m = (te.species == sp).values; v = v13.loc[te.id[m]].predictions.values; s = sub.predictions.values[m]
    t1 = np.mean([a.split()[0] != b.split()[0] for a, b in zip(v, s)])
    print(f'{sp}: rows differing from v13 {np.mean(v != s):.1%} | top-1 changed {t1:.1%} | new-first v13 '
          f'{np.mean([x.startswith(NEW) for x in v]):.3f} -> v17 {np.mean([x.startswith(NEW) for x in s]):.3f}')
pickle.dump((Pt, Q, Lt, r13), open('/home/claude/data/v17_test_state.pkl', 'wb'))
sub.to_csv('/mnt/user-data/outputs/submission_v17.csv', index=False); print('saved')
