"""v5 submission = official V3 v30 + linked-photo pooling + narrowed test-mix rescues (validated in exp_pool2.py).
1. v30's LightGBM P(new) and P(animal|known) (3 seeds, unweighted) and the test-mix-weighted pair (3 seeds) on test.
2. Both pooled over strong test-test links (SIFT inliers >= 15 or MiewID cosine >= 0.5, neighbour weight 0.5).
3. Leopards: v30 rule on the pooled probabilities, then the expected-AP list of the pooled weighted probabilities
   only where it keeps the first answer, or rescues new_individual -> known with P(top animal) - P(new) > 0.1. Hyenas: V2's list with known animals
   re-ordered by pooled P(animal|known).
4. Changes are transplanted onto the official v30 file where this rebuild of v30 makes the same decision
   (same first answer and new_individual slot; the rebuild differs from the official file only in LightGBM noise
   on ranks 2-5).
Usage: python build_pool.py OFFICIAL_V30.csv OUT.csv"""
from config import *
import warnings; warnings.filterwarnings('ignore')
import sys
from decision import *
from chainfeat import add_chain, CHF
from common import te
from mixw import query_weights
v30f, out_csv = sys.argv[1:3]
TL, GL, AL = 15, 0.5, 0.5
MARGIN = float(os.environ.get('RESCUE_MARGIN', '0.1'))   # rescue only if P(top animal) - P(new) > MARGIN
q, _, _, V = pickle.load(open(WORK + 'dec_oof2.pkl', 'rb'))
QF2 = QF + ['lk_n', 'lk_qmax', 'his1_lk', 'lk_max']; CF2 = CF + CHF
yq = (q.truth == NEW).astype(int).values; kn = (V.truth != NEW).values
wq, _ = query_weights(q, v30f); wrow = pd.Series(wq, index=q.index).reindex(V.qi).values
ps = lambda s: dict(P_V30, seed=s, bagging_seed=s, feature_fraction_seed=s)
mn = [lgb.train(ps(s), lgb.Dataset(q[QF2], yq), R) for s in range(3)]
mc = [lgb.train(ps(s), lgb.Dataset(V.loc[kn, CF2], V.y[kn]), R) for s in range(3)]
mnw = [lgb.train(ps(s), lgb.Dataset(q[QF2], yq, weight=wq), R) for s in range(3)]
mcw = [lgb.train(ps(s), lgb.Dataset(V.loc[kn, CF2], V.y[kn], weight=wrow[kn]), R) for s in range(3)]
T = pickle.load(open(WORK + 'dec_test.pkl', 'rb'))
L = pickle.load(open(WORK + 'qq_test.pkl', 'rb')); L['split'] = 'test'
T = add_chain(T, L)
qt = qtable(T); qt = qt.join(T.groupby('qi')[['lk_n', 'lk_qmax']].first())
qt['his1_lk'] = T[T.sh_brank < 5].sort_values('sh_brank').groupby('qi').head(1).set_index('qi').lk_inl.reindex(qt.index)
qt['lk_max'] = T.groupby('qi').lk_inl.max().reindex(qt.index)
base = pd.read_csv(V2_SUBMISSION).set_index('id').loc[te.id]
qt['before'] = [base.predictions[i].split() for i in qt.qid]
pred = lambda ms, X: np.mean([m.predict(X) for m in ms], 0)
pn = dict(zip(qt.index, pred(mn, qt[QF2]))); pc = pred(mc, T[CF2])
pnw = dict(zip(qt.index, pred(mnw, qt[QF2]))); pcw = pred(mcw, T[CF2])
# linked-photo pooling over test-test links
spq = dict(zip(te.id, te.species)); qi_of = dict(zip(qt.qid, qt.index))
L = L[[spq[a] == spq[b] for a, b in zip(L.a, L.b)]]
L['ia'] = L.a.map(qi_of); L['ib'] = L.b.map(qi_of); L = L.dropna(subset=['ia', 'ib'])
d = L[(L.inl >= TL) | (L.gsim >= GL)]; nb = {}
for x, y in zip(d.ia, d.ib): nb.setdefault(x, set()).add(y); nb.setdefault(y, set()).add(x)
def pool(pn, pc):
    pcd = dict(zip(zip(T.qi, T.cand), pc))
    pn2 = {i: (p + AL * sum(pn[j] for j in nb.get(i, ()))) / (1 + AL * len(nb.get(i, ()))) for i, p in pn.items()}
    pc2 = np.array([(pcd[(i, c)] + AL * sum(pcd.get((j, c), 0.) for j in nb.get(i, ()))) / (1 + AL * len(nb.get(i, ()))) for i, c in zip(T.qi, T.cand)])
    return pn2, pc2
pn_s, pc_s = pool(pn, pc); pnw_s, pcw_s = pool(pnw, pcw)
print('test queries with >=1 strong link:', sum(1 for i in qt.index if nb.get(i)), 'of', len(qt))
gap = {}
def full_order(pn, pc):
    Tv = T.assign(pc=pc); out = {}
    for qi, g in Tv.groupby('qi'):
        s = g.pc.values; s = s / max(s.sum(), 1.); p = pn[qi]; gap[qi] = (1 - p) * s.max() - p
        items = sorted([(p, NEW)] + list(zip((1 - p) * s, g.cand.values)), key=lambda x: -x[0])
        lst = list(dict.fromkeys(x for _, x in items)); out[qi] = (lst + [x for x in qt.at[qi, 'before'] if x not in lst])[:5]
    return out
def v30_lists(pn, pc):
    rl = reorder_known(decide(qt, T, pn, pc, 0.05, new_first=False), T, pc)
    rh = reorder_known({qi: list(b)[:5] for qi, b in zip(qt.index, qt.before)}, T, pc)
    return {qid: (rl[qi] if spq[qid] == 'leopard' else rh[qi]) for qi, qid in zip(qt.index, qt.qid)}
rebuilt = v30_lists(pn, pc)
pooled = v30_lists(pn_s, pc_s); fo = full_order(pnw_s, pcw_s)
new = {}
for qi, qid in zip(qt.index, qt.qid):
    a = pooled[qid]
    if spq[qid] == 'leopard':
        b = fo[qi]; a = b if (a[0] == b[0] or (a[0] == NEW and b[0] != NEW and gap[qi] > MARGIN)) else a
    new[qid] = a[:5]
off = pd.read_csv(v30f).set_index('id').loc[te.id].predictions.str.split().to_dict()
npos = lambda l: l.index(NEW) if NEW in l[:5] else 5
same_dec = lambda a, b: a[0] == b[0] and npos(a) == npos(b)
out = {}; skip = 0
for i in te.id:
    if new[i] == rebuilt[i] or not same_dec(rebuilt[i], off[i]):
        skip += new[i] != rebuilt[i]; out[i] = off[i]
    else: out[i] = new[i]
print('rebuild makes the same decision as official v30 on', sum(same_dec(rebuilt[i], off[i]) for i in te.id), 'of 2791 rows; changes dropped where it does not:', skip)
spc = dict(zip(tr.identity, tr.species))
sub = pd.DataFrame({'id': te.id.values, 'predictions': [' '.join(out[i][:5]) for i in te.id]})
for i, pr in zip(sub.id, sub.predictions):
    Ls = pr.split(); assert len(Ls) == 5 and len(set(Ls)) == 5 and all(x == NEW or spc[x] == spq[i] for x in Ls)
assert len(sub) == 2791 and list(sub.id) == list(te.id)
for sp in ['leopard', 'hyena']:
    ids = [i for i in te.id if spq[i] == sp]
    ch = sum(out[i][:5] != off[i][:5] for i in ids); t1 = sum(out[i][0] != off[i][0] for i in ids)
    n2k = sum(off[i][0] == NEW and out[i][0] != NEW for i in ids); k2n = sum(off[i][0] != NEW and out[i][0] == NEW for i in ids)
    print(f'{sp}: rows changed vs v30 {ch} of {len(ids)}, first answer changed {t1} (new->known {n2k}, known->new {k2n})')
sub.to_csv(out_csv, index=False); print('saved', out_csv)
