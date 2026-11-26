"""v32 = v30 with leopards scored by models trained without the base-retrieval features
(rank, sim, sim2, gap, top1, top2, cent, ngal, best_rank, n_cands, his1_sim); hyenas exactly as v30.
v30 = v13's decision layer with three changes, validated in exp_v30.py:
  1. more regularised LightGBM (P_V30: num_leaves 15, min_data_in_leaf 80)
  2. leopards: the option that moves new_individual to first place is removed
  3. leopards and hyenas: known animals re-ordered by P(animal | known), new_individual kept in its slot
     (hyenas: V2's order otherwise unchanged; no new/known decision is made for hyenas)."""
from config import *
import warnings; warnings.filterwarnings('ignore')
from decision import *
from chainfeat import add_chain, CHF
from common import te
q,_,_,V=pickle.load(open(WORK+'dec_oof2.pkl','rb'))
QF2=QF+['lk_n','lk_qmax','his1_lk','lk_max']; CF2=CF+CHF
yq=(q.truth==NEW).astype(int).values; kn=(V.truth!=NEW).values
mn=[lgb.train(dict(P_V30,seed=s,bagging_seed=s,feature_fraction_seed=s),lgb.Dataset(q[QF2],yq),R) for s in range(3)]
mc=[lgb.train(dict(P_V30,seed=s,bagging_seed=s,feature_fraction_seed=s),lgb.Dataset(V.loc[kn,CF2],V.y[kn]),R) for s in range(3)]
BASE={'rank','sim','sim2','gap','top1','top2','cent','ngal','best_rank','n_cands','his1_sim'}
QFL=[c for c in QF2 if c not in BASE]; CFL=[c for c in CF2 if c not in BASE]
mnL=[lgb.train(dict(P_V30,seed=s,bagging_seed=s,feature_fraction_seed=s),lgb.Dataset(q[QFL],yq),R) for s in range(3)]
mcL=[lgb.train(dict(P_V30,seed=s,bagging_seed=s,feature_fraction_seed=s),lgb.Dataset(V.loc[kn,CFL],V.y[kn]),R) for s in range(3)]
T=pickle.load(open(WORK+'dec_test.pkl','rb'))
L=pickle.load(open(WORK+'qq_test.pkl','rb')); L['split']='test'
T=add_chain(T,L)
qt=qtable(T); qt=qt.join(T.groupby('qi')[['lk_n','lk_qmax']].first())
qt['his1_lk']=T[T.sh_brank<5].sort_values('sh_brank').groupby('qi').head(1).set_index('qi').lk_inl.reindex(qt.index)
qt['lk_max']=T.groupby('qi').lk_inl.max().reindex(qt.index)
base=pd.read_csv(V2_SUBMISSION).set_index('id').loc[te.id]
qt['before']=[base.predictions[i].split() for i in qt.qid]
pn=dict(zip(qt.index,np.mean([m.predict(qt[QF2]) for m in mn],0)))
pc=np.mean([m.predict(T[CF2]) for m in mc],0)
pnL=dict(zip(qt.index,np.mean([m.predict(qt[QFL]) for m in mnL],0)))
pcL=np.mean([m.predict(T[CFL]) for m in mcL],0)
res_l=reorder_known(decide(qt,T,pnL,pcL,0.05,new_first=False),T,pcL)
res_h=reorder_known({qi:list(b)[:5] for qi,b in zip(qt.index,qt.before)},T,pc)
spc=dict(zip(tr.identity,tr.species)); spq=dict(zip(te.id,te.species))
out={};chg=[]
for qi,qid in zip(qt.index,qt.qid):
    b=list(qt.at[qi,'before'])[:5]; r=res_l[qi] if spq[qid]=='leopard' else res_h[qi]
    if r!=b: chg.append((qid,' '.join(b[:2]),' '.join(r[:2])))
    out[qid]=r
sub=pd.DataFrame({'id':te.id.values,'predictions':[' '.join(out[i]) for i in te.id]})
for i,pr in zip(sub.id,sub.predictions):
    Ls=pr.split(); assert len(Ls)==5 and len(set(Ls))==5 and all(x==NEW or spc[x]==spq[i] for x in Ls)
assert len(sub)==2791 and list(sub.id)==list(te.id)
C=pd.DataFrame(chg,columns=['id','his_top2','new_top2'])
f=lambda s:s.split()[0]
for sp in ['leopard','hyena']:
    ids=set(te.id[te.species==sp]); c=C[C.id.isin(ids)]
    print(f'{sp}: rows changed {len(c)} of {len(ids)}, first answer changed {(c.his_top2.map(f)!=c.new_top2.map(f)).sum()}')
sub.to_csv(OUT+'submission_v32.csv',index=False); print('saved')
