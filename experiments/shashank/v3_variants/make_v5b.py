"""v5b = official v30, with v5's list only on rows where v5 changes the decision (first answer or new_individual slot).
Removes the rank 2-5 differences that come from rebuilding v30's LightGBM models.
Usage: python make_v5b.py V30.csv V5.csv TEST.csv TRAIN.csv OUT.csv"""
import sys, pandas as pd
v30f, v5f, tef, trf, out = sys.argv[1:6]
te = pd.read_csv(tef); tr = pd.read_csv(trf); NEW = 'new_individual'
L = lambda f: pd.read_csv(f).set_index('id').loc[te.id].predictions.str.split().to_dict()
a, b = L(v30f), L(v5f)
npos = lambda l: l.index(NEW) if NEW in l[:5] else 5
o = {i: (b[i] if (a[i][0] != b[i][0] or npos(a[i]) != npos(b[i])) else a[i]) for i in te.id}
spc = dict(zip(tr.identity, tr.species)); spq = dict(zip(te.id, te.species))
for i in te.id: assert len(o[i]) == 5 and len(set(o[i])) == 5 and all(x == NEW or spc[x] == spq[i] for x in o[i])
for sp in ['leopard', 'hyena']:
    ids = [i for i in te.id if spq[i] == sp]
    print(sp, 'rows changed vs v30:', sum(o[i] != a[i] for i in ids), '| first answer changed:', sum(o[i][0] != a[i][0] for i in ids),
          '| new->known', sum(a[i][0] == NEW and o[i][0] != NEW for i in ids), '| known->new', sum(a[i][0] != NEW and o[i][0] == NEW for i in ids))
pd.DataFrame({'id': te.id, 'predictions': [' '.join(o[i]) for i in te.id]}).to_csv(out, index=False); print('saved', out)
