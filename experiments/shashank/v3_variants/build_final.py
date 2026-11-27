"""V4 submission = V3 v30 with a test-mix decision layer for leopards.
Leopards: LightGBM P(new) and P(animal | known) trained with test-mix query weights (mixw.py), the test identity
prior (alpha 0.25) and the expected-AP optimal order of new_individual and all candidates (exp_w3.full_order).
Hyenas: v30 unchanged, plus the hyena transport decisions of the v13 -> v8 line on rows where v30 kept v13's
decision (14 rows). Requires build_w.py (PRIOR=0.25) to have written test_w_probs.pkl.
Usage: python build_final.py V30_OFFICIAL.csv V13.csv V8.csv OUT.csv"""
from config import *
import os
import sys, pickle, numpy as np, pandas as pd
from common import tr, te
NEW = 'new_individual'
v30f, v13f, v8f, out_csv = sys.argv[1:5]
qt, T, pn, pc = pickle.load(open(WORK + 'test_w_probs.pkl', 'rb'))
load = lambda f: pd.read_csv(f).set_index('id').loc[te.id].predictions.str.split().to_dict()
v30, v13, v8 = load(v30f), load(v13f), load(v8f)
spq = dict(zip(te.id, te.species)); spc = dict(zip(tr.identity, tr.species))
out = dict(v30)
# leopards: expected-AP optimal order under the test-mix models
Tv = T.assign(pc=pc)
for qi, g in Tv.groupby('qi'):
    qid = qt.at[qi, 'qid']
    if spq[qid] != 'leopard': continue
    s = g.pc.values; s = s / max(s.sum(), 1.); p = pn[qi]
    items = sorted([(p, NEW)] + list(zip((1 - p) * s, g.cand.values)), key=lambda x: -x[0])
    lst = list(dict.fromkeys(x for _, x in items))
    new = (lst + [x for x in v30[qid] if x not in lst])[:5]
    old = v30[qid]
    # NARROW=1: only rescues (new_individual first -> known first) and lists with the same first answer
    if os.environ.get('NARROW', '0') == '1' and not (new[0] == old[0] or (old[0] == NEW and new[0] != NEW)): continue
    out[qid] = new
# hyenas: merge the transport decisions that v30 never received
npos = lambda l: l.index(NEW) if NEW in l else 5
merged = 0
for qid in te.id:
    if spq[qid] != 'hyena': continue
    a, b, c = v13[qid], v30[qid], v8[qid]
    sh = a[0] != c[0] or npos(a) != npos(c); na = a[0] != b[0] or npos(a) != npos(b)
    if sh and not na: out[qid] = c; merged += 1
sub = pd.DataFrame({'id': te.id.values, 'predictions': [' '.join(out[i][:5]) for i in te.id]})
for i, pr in zip(sub.id, sub.predictions):
    Ls = pr.split(); assert len(Ls) == 5 and len(set(Ls)) == 5 and all(x == NEW or spc[x] == spq[i] for x in Ls)
assert len(sub) == 2791 and list(sub.id) == list(te.id)
for sp in ['leopard', 'hyena']:
    ids = [i for i in te.id if spq[i] == sp]
    ch = sum(out[i][:5] != v30[i][:5] for i in ids); t1 = sum(out[i][0] != v30[i][0] for i in ids)
    n2k = sum(v30[i][0] == NEW and out[i][0] != NEW for i in ids); k2n = sum(v30[i][0] != NEW and out[i][0] == NEW for i in ids)
    print(f'{sp}: rows changed vs v30 {ch} of {len(ids)}, first answer changed {t1} (new->known {n2k}, known->new {k2n})')
print('hyena transport rows merged', merged)
sub.to_csv(out_csv, index=False); print('saved', out_csv)
