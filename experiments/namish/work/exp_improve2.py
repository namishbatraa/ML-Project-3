"""Check the changes that looked positive, on seeds 0-2 and fresh seeds 3-5: smaller trees, re-ordering the known
animals by P(animal | known) while keeping new_individual where v13 puts it, removing the new-first option,
and their combination. Leopard MAP@5 per test-like split vs the unchanged v13 layer on the same seeds."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import exp_ablate as A
from exp_decision4 import oof, P, R
from decision import decide, ap, NEW

V, q, QF2, CF2 = A.V, A.q, A.QF2, A.CF2
grp = {qi: g for qi, g in V.groupby('qi')}
lq = q.sp == 'leopard'


def run(params, seeds):
    r = [oof(V, q, QF2, CF2, s, params, R) for s in seeds]
    return np.mean([x[0] for x in r], 0), np.mean([x[1] for x in r], 0)


def score(res):
    s = pd.Series([ap(res[i], t) for i, t in zip(q.index, q.truth)], index=q.index)
    return s[lq].groupby(q.split[lq]).mean()


def reorder_known(res, pc):
    """keep new_individual's slot; fill the other slots with known animals in order of P(animal | known)"""
    Vv = V.assign(pc=pc); out = {}
    for qi, g in Vv.groupby('qi'):
        l = res[qi]; k = list(dict.fromkeys(list(g.sort_values('pc', ascending=False).cand) + [x for x in l if x != NEW]))
        k = [x for x in k if x != NEW]; it = iter(k)
        out[qi] = [NEW if x == NEW else next(it) for x in l[:5]]
    return out


def variants(pn, pc):
    pnd = dict(zip(q.index, pn))
    base = decide(q, V, pnd, pc, 0.05)
    nonew = A.decide_opts(pn, pc, allow_new=False)
    return {'v13 layer': base, 'remove new-first': nonew, 'reorder known': reorder_known(base, pc),
            'remove new-first + reorder known': reorder_known(nonew, pc)}


for seeds in (([0, 1, 2], [3, 4, 5]) if __name__ == "__main__" else ()):
    std = variants(*run(P, seeds)); small = variants(*run(dict(P, num_leaves=15, min_data_in_leaf=80), seeds))
    ref = score(std['v13 layer'])
    print(f'seeds {seeds}: v13 layer {ref.mean():.4f}', flush=True)
    for tag, vs in (('', std), ('smaller trees + ', small)):
        for name, res in vs.items():
            if not tag and name == 'v13 layer': continue
            d = score(res) - ref
            print(f'   {tag+name:44s} {d.mean():+.4f}  better {(d>0).sum()}/5  worst {d.min():+.4f}', flush=True)
