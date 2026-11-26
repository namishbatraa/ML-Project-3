import warnings; warnings.filterwarnings('ignore')
import pickle, sys, numpy as np, pandas as pd, lightgbm as lgb
from common import *
from tune import *
from oof import oof, lists, P
from stage2 import link_feats
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
V=pickle.load(open('/home/claude/data/valfeats4L.pkl','rb'))
F1=['rank','sim','sim2','gap','top1','top2','is_hy','cent','qq_max','qq_agree','qq_nb_top','qq_gap','ngal','vp_same','vp_opp',
    'inl_max','inl_sum','inl_first','good_max','n_kp_q','inl_q_max','inl_rank','inl_frac','inl_second','scale_best','inl_n8','mlp_p','mlp_rank']+\
   [k+x for k in ['s_wccn','s_cop','s_copfull'] for x in ['','_rk','_gap']]
LF=['ln_n','ln_pmax','ln_pw','ln_topmax','ln_inl','ln_agree','ln_pmax_rel']
PP=dict(P,num_leaves=63,min_data_in_leaf=80); R=800; SEEDS=range(3)
# thresholds from out-of-fold stage-2 predictions
C,T,truth,_=lists(V,oof(V,F1+LF,R,PP)); score,(A,B)=tune_new(C,T,truth)
print(f'OOF MAP@5 {score:.4f}  a={A:.3f} b={B:.3f}',flush=True)
# ---- test features
Tt=pickle.load(open('/home/claude/data/testfeats4s.pkl','rb')); Tt['is_hy']=(Tt.sp=='hyena').astype(int)
for k in ['s_wccn','s_cop','s_copfull']:
    Tt[k+'_rk']=Tt.groupby('qid')[k].rank(ascending=False); Tt[k+'_gap']=Tt.groupby('qid')[k].transform('max')-Tt[k]
Xr=l2n(Xtr); Xq=l2n(Xte); tpos={k:i for i,k in enumerate(te.id)}; mp=np.zeros(len(Tt))
for sp in ['hyena','leopard']:
    gs=np.where(tr.species.values==sp)[0]; qs=np.where(te.species.values==sp)[0]
    sc=StandardScaler().fit(Xr[gs]); m=MLPClassifier((512,),alpha=1e-3,max_iter=200,random_state=0,batch_size=128).fit(sc.transform(Xr[gs]),tr.identity.values[gs])
    pr=m.predict_proba(sc.transform(Xq[qs])); ci={c:i for i,c in enumerate(m.classes_)}; qp={v:i for i,v in enumerate(qs)}
    rows=np.where(Tt.sp==sp)[0]; mp[rows]=[pr[qp[tpos[a]],ci[b]] for a,b in zip(Tt.qid.values[rows],Tt.cand.values[rows])]
Tt['mlp_p']=mp; Tt['mlp_rank']=Tt.groupby('qid').mlp_p.rank(ascending=False)
def fit_pred(F,X): return np.mean([lgb.train(dict(PP,seed=k,bagging_seed=k,feature_fraction_seed=k),lgb.Dataset(V[F],V.y),R).predict(X[F]) for k in SEEDS],0)
p1=fit_pred(F1,Tt)
L=pickle.load(open('/home/claude/data/qq_test.pkl','rb'))
Tt=pd.concat([Tt,link_feats(Tt,p1,L,[])],axis=1); Tt['ln_pmax_rel']=Tt.ln_pmax-Tt.groupby('qid').ln_pmax.transform('max')
Tt['p']=fit_pred(F1+LF,Tt)
rows=[]
for qid,g in Tt.sort_values(['qid','p'],ascending=[True,False]).groupby('qid'):
    c=list(g.cand.values[:5]); p0=g.p.values[0]; k=0 if p0<A else (1 if p0<B else 5)
    c.insert(k,NEW); rows.append((qid,' '.join(c[:5]),p0))
sub=pd.DataFrame(rows,columns=['id','predictions','p0']).set_index('id').loc[te.id].reset_index()
spc=dict(zip(tr.identity,tr.species)); spq=dict(zip(te.id,te.species))
assert len(sub)==2791 and sub.id.is_unique and list(sub.id)==list(te.id)
for i,pr in zip(sub.id,sub.predictions):
    Ls=pr.split(); assert len(Ls)==5 and len(set(Ls))==5 and all(x==NEW or spc[x]==spq[i] for x in Ls)
print('test new@1',(sub.p0<A).mean().round(3),' new@2',((sub.p0>=A)&(sub.p0<B)).mean().round(3),' linked queries',(Tt.groupby('qid').ln_n.max()>0).mean().round(3))
for f in ['submission_v2.csv','submission_v3.csv']:
    o=pd.read_csv('/mnt/user-data/outputs/'+f).set_index('id').loc[te.id]
    print('top1 agreement with',f,(o.predictions.str.split().str[0].values==sub.predictions.str.split().str[0].values).mean().round(3))
sub[['id','predictions']].to_csv(sys.argv[1],index=False)
pickle.dump(Tt,open('/home/claude/data/test_final.pkl','wb')); pickle.dump((A,B),open('/home/claude/data/thr.pkl','wb'))
