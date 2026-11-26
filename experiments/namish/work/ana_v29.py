"""Does the test behave like validation under v29? Share of leopard rows changed, top-1 changed, new-first rate."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import exp_improve2 as E
from decision import NEW
pn, pc = E.run(dict(E.P, num_leaves=15, min_data_in_leaf=80), [3, 4, 5])
vs = E.variants(pn, pc)
lq = E.q.index[E.lq]; b = E.q.before
for name in ['remove new-first', 'remove new-first + reorder known']:
    r = vs[name]
    ch = np.mean([list(r[i]) != list(b[i])[:5] for i in lq]); t1 = np.mean([r[i][0] != b[i][0] for i in lq])
    nf0 = np.mean([b[i][0] == NEW for i in lq]); nf1 = np.mean([r[i][0] == NEW for i in lq])
    print(f'validation, smaller trees + {name:32s}: rows changed {ch:.3f}, top-1 changed {t1:.4f}, new-first {nf0:.4f} -> {nf1:.4f}')
