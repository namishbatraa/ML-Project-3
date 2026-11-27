"""v34p = official submission_v34.csv + viewpoint coverage (VP=1) and/or linked-photo pooling (POOL=1), with v34's
per-species rules (leopard 'layer', hyena 'layer_nf'). Rows are taken from this build only where a rebuild of v34
makes the same decision as the official v34 file (first answer and new_individual slot).
Usage: VP=1 POOL=1 python build_v34p.py OFFICIAL_V34.csv OUT.csv"""
from config import *
import warnings; warnings.filterwarnings('ignore')
import sys
from v34_feats import *
from exp_v34 import prepare
from exp_v34p import add_vp_val, RULE
from vpfeat import add_vp, finish_q, VCF, VQF
from pool34 import neighbours, pool
from common import tr, te
v34f, out_csv = sys.argv[1:3]; VPON = os.environ.get('VP', '1') == '1'; POOLON = os.environ.get('POOL', '1') == '1'
Vall = pickle.load(open(WORK + 'dec34_val.pkl', 'rb')); Tall = pickle.load(open(WORK + 'dec34_test.pkl', 'rb'))
Lt = pickle.load(open(WORK + 'qq_test.pkl', 'rb')); Lt['split'] = 'test'
base = pd.read_csv(V2_SUBMISSION).set_index('id').loc[te.id]
spq = dict(zip(te.id, te.species)); spc = dict(zip(tr.identity, tr.species))
q, V = prepare(Vall.copy())
T = add_chain(Tall.drop(columns=[c for c in Tall.columns if c.startswith('lk_')]).reset_index(drop=True), Lt)
qt = qfeatures(T, qtable(T)); qt['before'] = [base.predictions[i].split() for i in qt.qid]
if VPON:
    q, V = add_vp_val(q, V)
    tvp = dict(zip(qt.index, qt.qid.map(dict(zip(te.id, te.viewpoint))))); tsp = T.qid.map(spq)
    F = pd.concat([add_vp(qt, T[tsp.values == sp], tvp, tr.identity.values[tr.species.values == sp],
                          tr.viewpoint.values[tr.species.values == sp]) for sp in ['leopard', 'hyena']]).reindex(T.index)
    for c in VCF: T[c] = F[c].values
    qt = finish_q(qt, T, tvp)
yq = (q.truth == NEW).astype(int).values; kn = (V.truth != NEW).values
def fit(QFs, CFs):
    ps = [dict(P34, seed=s, bagging_seed=s, feature_fraction_seed=s) for s in range(3)]
    mn = [lgb.train(p, lgb.Dataset(q[QFs], yq), R) for p in ps]; mc = [lgb.train(p, lgb.Dataset(V.loc[kn, CFs], V.y[kn]), R) for p in ps]
    return dict(zip(qt.index, np.mean([m.predict(qt[QFs]) for m in mn], 0))), np.mean([m.predict(T[CFs]) for m in mc], 0)
def lists(pn, pc):
    b = {i: list(x)[:5] for i, x in zip(qt.index, qt.before)}; out = {}
    for sp, r in RULE.items():
        res = apply_rule(r, qt, T, pn, pc, b)
        out.update({qid: res[qi][:5] for qi, qid in zip(qt.index, qt.qid) if spq[qid] == sp})
    return out
rebuilt = lists(*fit(QF3, CF3))
pn, pc = fit(QF3 + (VQF if VPON else []), CF3 + (VCF if VPON else []))
if POOLON:
    qi_of = dict(zip(qt.qid, qt.index)); L = Lt[[spq[a] == spq[b] for a, b in zip(Lt.a, Lt.b)]].copy()
    L['ia'] = L.a.map(qi_of); L['ib'] = L.b.map(qi_of); L = L.dropna(subset=['ia', 'ib'])
    pn, pc = pool(pn, pc, T, neighbours(L))
new = lists(pn, pc)
off = pd.read_csv(v34f).set_index('id').loc[te.id].predictions.str.split().to_dict()
npos = lambda l: l.index(NEW) if NEW in l[:5] else 5
dec = lambda l: (l[0], npos(l))
same = {i: dec(rebuilt[i]) == dec(off[i]) for i in te.id}
print('v34 rebuild makes the official decision on', sum(same.values()), 'of 2791 rows')
out = {i: (new[i] if same[i] else off[i][:5]) for i in te.id}
sub = pd.DataFrame({'id': te.id.values, 'predictions': [' '.join(out[i]) for i in te.id]})
for i, pr in zip(sub.id, sub.predictions):
    Ls = pr.split(); assert len(Ls) == 5 and len(set(Ls)) == 5 and all(x == NEW or spc[x] == spq[i] for x in Ls)
assert len(sub) == 2791 and list(sub.id) == list(te.id)
for sp in ['leopard', 'hyena']:
    ids = [i for i in te.id if spq[i] == sp]
    t1 = sum(out[i][0] != off[i][0] for i in ids); ch = sum(out[i] != off[i][:5] for i in ids)
    n2k = sum(off[i][0] == NEW and out[i][0] != NEW for i in ids); k2n = sum(off[i][0] != NEW and out[i][0] == NEW for i in ids)
    print(f'{sp}: rows changed vs official v34 {ch}, first answer changed {t1} (new->known {n2k}, known->new {k2n})')
sub.to_csv(out_csv, index=False); print('saved', out_csv)
