"""v34p: how often each type of first-answer change (animal -> new, new -> animal, animal -> other animal) is right on
validation, and the full v34p lists vs changing only first answers / new_individual slots. Reads WORK/oof34p_012.pkl
written by exp_v34p.py."""
from exp_v34p import *
Vall = pickle.load(open(WORK + 'dec34_val.pkl', 'rb'))
q3, V3 = prepare(Vall.copy())
nb = neighbours(links_for(q3, glob.glob(WORK + 'qqS_*.pkl')))
pn0, pc0, pn3, pc3, pnv, pcv = pickle.load(open(WORK + 'oof34p_012.pkl', 'rb'))
old = lists(q3, V3, pn3, pc3); new = lists(q3, V3, *pool(pnv, pcv, V3, nb))
npos = lambda l: l.index(NEW) if NEW in l[:5] else 5
dec_only = {i: (new[i] if (new[i][0] != old[i][0] or npos(new[i]) != npos(old[i])) else old[i]) for i in q3.index}
for sp in ['leopard', 'hyena']:
    a = per_split(q3, old, sp); b = per_split(q3, new, sp); c = per_split(q3, dec_only, sp)
    print(f'{sp}: full {(b - a).mean():+.4f} ({((b - a) > 0).sum()}/5) | decisions only {(c - a).mean():+.4f} ({((c - a) > 0).sum()}/5)')
    d = q3[q3.sp == sp]; n = len(d)
    for name, f in [('animal->new', lambda i: old[i][0] != NEW and new[i][0] == NEW), ('new->animal', lambda i: old[i][0] == NEW and new[i][0] != NEW),
                    ('animal->animal', lambda i: old[i][0] != NEW and new[i][0] != NEW and old[i][0] != new[i][0])]:
        ids = [i for i in d.index if f(i)]
        if ids: print(f'   {name:15s} {len(ids)/n:.3f} of queries: new right {np.mean([new[i][0] == q3.at[i, "truth"] for i in ids]):.2f}, old right {np.mean([old[i][0] == q3.at[i, "truth"] for i in ids]):.2f}')
