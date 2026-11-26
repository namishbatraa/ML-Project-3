"""v15 = v14 + exhaustive SIFT for leopards that v14 ranks new_individual first.
Each such test leopard was matched (RootSIFT + RANSAC, match2) against every train leopard photo.
Rule (fixed before validation): best animal >= 8 inliers and >= 3x the second-best animal ->
that animal first, new_individual second, then the rest of the v14 order.
Validation (200 random new-first leopards on Shashank's splits): 3 fires, 3 correct, 0 false alarms,
+0.0075 AP per sampled query (~+0.0014 overall). Earlier independent probe: 13/100 fires on known
animals called new with 0 wrong, 0/60 fires on truly new animals."""
import pickle, numpy as np, pandas as pd
from common import tr, te
NEW = 'new_individual'
v14 = pd.read_csv('/mnt/user-data/outputs/submission_v14.csv')
D = pickle.load(open('/home/claude/data/exh2_test.pkl', 'rb'))
spq = dict(zip(te.id, te.species)); spc = dict(zip(tr.identity, tr.species))
T = v14[(v14.id.map(spq) == 'leopard') & v14.predictions.str.startswith(NEW)]
missing = set(T.id) - set(D)
assert not missing, f'{len(missing)} test leopards not matched yet'
out = dict(zip(v14.id, v14.predictions)); fired = []
for i in T.id:
    per = D[i]; top, ti = per.index[0], per.values[0]; sec = per.values[1] if len(per) > 1 else 0
    if ti >= 8 and sec * 3 <= ti:
        old = out[i].split()
        out[i] = ' '.join(([top, NEW] + [x for x in old if x not in (top, NEW)])[:5]); fired.append((i, top, ti, sec))
sub = pd.DataFrame({'id': te.id.values, 'predictions': [out[i] for i in te.id]})
for i, pr in zip(sub.id, sub.predictions):
    L = pr.split(); assert len(L) == 5 and len(set(L)) == 5 and all(x == NEW or spc[x] == spq[i] for x in L)
assert len(sub) == 2791 and list(sub.id) == list(te.id)
assert (sub.predictions != v14.predictions).sum() == len(fired)
print('new-first test leopards', len(T), ' rule fired', len(fired), f'({len(fired)/len(T):.1%}; val sample 1.5%)')
print(pd.DataFrame(fired, columns=['id', 'animal', 'inliers', 'second']).to_string(index=False))
sub.to_csv('/mnt/user-data/outputs/submission_v15.csv', index=False); print('saved')
