"""v5c = v5b + the decisions of Shashank's line (v13 -> v16, public 0.86279 -> 0.86349) on rows where v5b kept
v13's decision (first answer and new_individual slot). Usage: python make_v5c.py V13 V16 V5B TEST TRAIN OUT"""
import sys, pandas as pd
v13f, v16f, v5bf, tef, trf, out = sys.argv[1:7]
te = pd.read_csv(tef); tr = pd.read_csv(trf); NEW = 'new_individual'
L = lambda f: pd.read_csv(f).set_index('id').loc[te.id].predictions.str.split().to_dict()
a, s, b = L(v13f), L(v16f), L(v5bf)
dec = lambda l: (l[0], l.index(NEW) if NEW in l[:5] else 5)
o = {}; n = {'leopard': 0, 'hyena': 0}; spq = dict(zip(te.id, te.species))
for i in te.id:
    if dec(s[i]) != dec(a[i]) and dec(b[i]) == dec(a[i]): o[i] = s[i][:5]; n[spq[i]] += 1
    else: o[i] = b[i][:5]
spc = dict(zip(tr.identity, tr.species))
for i in te.id: assert len(o[i]) == 5 and len(set(o[i])) == 5 and all(x == NEW or spc[x] == spq[i] for x in o[i])
print('rows taken from Shashank line:', n)
for i in te.id:
    if o[i] != b[i][:5]: print(' ', spq[i], i, 'v5b', ' '.join(b[i][:3]), '-> ', ' '.join(o[i][:3]))
pd.DataFrame({'id': te.id, 'predictions': [' '.join(o[i]) for i in te.id]}).to_csv(out, index=False); print('saved', out)
