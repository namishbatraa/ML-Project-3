"""v13 = Shashank's 0.858 predictions; for LEOPARDS only, an expected-AP decision layer (P(new) + P(animal|known),
LightGBM, trained on his 5+5 test-like splits) using both models' evidence incl. verified SIFT chains through
linked test photos. Changes his order only when expected AP improves by > 0.05 (margin fixed in advance).
Validation (leak-free, identity-grouped): leopards +0.0095, 5/5 splits improved; hyenas left unchanged."""
import warnings; warnings.filterwarnings('ignore')
from decision import *
from chainfeat import add_chain, CHF
from common import te
q,_,_,V=pickle.load(open('/home/claude/data/dec_oof2.pkl','rb'))
QF2=QF+['lk_n','lk_qmax','his1_lk','lk_max']; CF2=CF+CHF
yq=(q.truth==NEW).astype(int).values; kn=(V.truth!=NEW).values
mn=[lgb.train(dict(P,seed=s,bagging_seed=s,feature_fraction_seed=s),lgb.Dataset(q[QF2],yq),R) for s in range(3)]
mc=[lgb.train(dict(P,seed=s,bagging_seed=s,feature_fraction_seed=s),lgb.Dataset(V.loc[kn,CF2],V.y[kn]),R) for s in range(3)]
T=pickle.load(open('/home/claude/data/dec_test.pkl','rb'))
L=pickle.load(open('/home/claude/data/qq_test.pkl','rb')); L['split']='test'
T=add_chain(T,L)
qt=qtable(T); qt=qt.join(T.groupby('qi')[['lk_n','lk_qmax']].first())
qt['his1_lk']=T[T.sh_brank<5].sort_values('sh_brank').groupby('qi').head(1).set_index('qi').lk_inl.reindex(qt.index)
qt['lk_max']=T.groupby('qi').lk_inl.max().reindex(qt.index)
base=pd.read_csv('/mnt/user-data/uploads/Downloads/projectwild3/submission_joint_specialists_leopard.csv').set_index('id').loc[te.id]
qt['before']=[base.predictions[i].split() for i in qt.qid]
pn=dict(zip(qt.index,np.mean([m.predict(qt[QF2]) for m in mn],0)))
pc=np.mean([m.predict(T[CF2]) for m in mc],0)
res=decide(qt,T,pn,pc,0.05)
spc=dict(zip(tr.identity,tr.species)); spq=dict(zip(te.id,te.species))
out={};chg=[]
for qi,qid in zip(qt.index,qt.qid):
    b=qt.at[qi,'before']; r=res[qi] if spq[qid]=='leopard' else b
    if r!=b: chg.append((qid,' '.join(b[:2]),' '.join(r[:2])))
    out[qid]=r
sub=pd.DataFrame({'id':te.id.values,'predictions':[' '.join(out[i]) for i in te.id]})
for i,pr in zip(sub.id,sub.predictions):
    Ls=pr.split(); assert len(Ls)==5 and len(set(Ls))==5 and all(x==NEW or spc[x]==spq[i] for x in Ls)
assert len(sub)==2791 and list(sub.id)==list(te.id)
C=pd.DataFrame(chg,columns=['id','his_top2','new_top2'])
print('changed leopard rows:',len(C),'of',(te.species=='leopard').sum())
print('  known -> new first :',(C.new_top2.str.startswith(NEW)&~C.his_top2.str.startswith(NEW)).sum())
print('  new -> known first :',(~C.new_top2.str.startswith(NEW)&C.his_top2.str.startswith(NEW)).sum())
print('  known -> other known:',(~C.new_top2.str.startswith(NEW)&~C.his_top2.str.startswith(NEW)).sum())
v12=pd.read_csv('/mnt/user-data/outputs/submission_v12.csv').set_index('id')
d12=set(v12.index[v12.predictions!=base.predictions]); print('v12 changes also made by v13:',len(d12&set(C.id)),'/',len(d12))
sub.to_csv('/mnt/user-data/outputs/submission_v13.csv',index=False); print('saved')
