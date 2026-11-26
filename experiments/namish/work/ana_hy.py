import warnings; warnings.filterwarnings('ignore')
import numpy as np
import exp_ablate as A, exp_improve2 as E
from decision import NEW
q = A.q; hi = q.index[q.sp == 'hyena']; base = {i: list(b)[:5] for i, b in zip(q.index, q.before)}
pn, pc = E.run(dict(E.P, num_leaves=15, min_data_in_leaf=80), [3, 4, 5])
for name, res in (('H1 (v30)', E.reorder_known(base, pc)), ('H2 (v31)', E.reorder_known(A.decide_opts(pn, pc, allow_new=False), pc))):
    print(f"validation {name}: rows changed {np.mean([res[i] != base[i] for i in hi]):.3f}, top-1 changed "
          f"{np.mean([res[i][0] != base[i][0] for i in hi]):.4f}, new-first {np.mean([base[i][0] == NEW for i in hi]):.4f} -> "
          f"{np.mean([res[i][0] == NEW for i in hi]):.4f}")
