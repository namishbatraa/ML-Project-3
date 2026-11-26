"""Confirmation on fresh seeds (3,4,5): the two removals that looked positive, alone and together."""
import warnings; warnings.filterwarnings('ignore')
import exp_ablate as A
from decision import decide
A.SEEDS=[3,4,5]
pn0,pc0=A.run(A.QF2,A.CF2)
full=A.per_split(decide(A.q,A.V,dict(zip(A.q.index,pn0)),pc0,0.05)); A.full=full
print(f'fresh seeds: full v13 layer {full.mean():.4f}',flush=True)
A.report('option:new_first',A.per_split(A.decide_opts(pn0,pc0,allow_new=False)))
drop=set(A.G['space_mlp'])
pn,pc=A.run([c for c in A.QF2 if c not in drop],[c for c in A.CF2 if c not in drop])
A.report('space_mlp',A.per_split(decide(A.q,A.V,dict(zip(A.q.index,pn)),pc,0.05)))
A.report('both',A.per_split(A.decide_opts(pn,pc,allow_new=False)))
