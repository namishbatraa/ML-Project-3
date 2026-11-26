"""v5 pipeline: deeper SIFT features (feats5) + all v4 features; evaluate and/or write submission"""
import warnings; warnings.filterwarnings('ignore')
import pickle, sys, numpy as np, pandas as pd, lightgbm as lgb
from common import *
from tune import *
from oof import oof, lists, P
from stage2 import link_feats
from hardeval import report
SIFTCOLS=['inl_max','inl_sum','inl_first','good_max','n_kp_q','inl_q_max','inl_rank','inl_frac','inl_second','scale_best','inl_n8','n_checked','inl_top5img']
KEEP=['mlp_p','mlp_rank']+[k+x for k in ['s_wccn','s_cop','s_copfull'] for x in ['','_rk','_gap']]
F1=['rank','sim','sim2','gap','top1','top2','is_hy','cent','qq_max','qq_agree','qq_nb_top','qq_gap','ngal','vp_same','vp_opp']+SIFTCOLS+KEEP
LF=['ln_n','ln_pmax','ln_pw','ln_topmax','ln_inl','ln_agree','ln_pmax_rel']
PP=dict(P,num_leaves=63,min_data_in_leaf=80); R=800
def load_val():
    v5=pickle.load(open('/home/claude/data/valfeats5.pkl','rb'))
    v4=pickle.load(open('/home/claude/data/valfeats4s.pkl','rb'))
    v5=v5.merge(v4[['seed','qidx','cand']+KEEP],on=['seed','qidx','cand'],how='left')
    v5['is_hy']=(v5.sp=='hyena').astype(int)
    assert v5[KEEP].notna().all().all(), 'candidate sets differ'
    return v5
def add_links(d,p1,L,key):
    d=pd.concat([d,link_feats(d,p1,L,key)],axis=1); grp='qi' if key else 'qid'
    d['ln_pmax_rel']=d.ln_pmax-d.groupby(grp).ln_pmax.transform('max'); return d
if __name__=='__main__':
    V=load_val(); Lv=pickle.load(open('/home/claude/data/qq_val.pkl','rb'))
    p1=oof(V,F1,R,PP); report('v5 stage1',V,p1)
    V=add_links(V,p1,Lv,['seed']); p2=oof(V,F1+LF,R,PP); report('v5 stage2',V,p2)
    pickle.dump(V,open('/home/claude/data/valfeats5L.pkl','wb'))
    if len(sys.argv)>1:
        C,T,truth,_=lists(V,p2); score,(A,B)=tune_new(C,T,truth); print(f'thresholds a={A:.3f} b={B:.3f}')
        Tt=pickle.load(open('/home/claude/data/testfeats5.pkl','rb')); T4=pickle.load(open('/home/claude/data/test_final.pkl','rb'))
        Tt=Tt.merge(T4[['qid','cand']+KEEP],on=['qid','cand'],how='left'); Tt['is_hy']=(Tt.sp=='hyena').astype(int)
        assert Tt[KEEP].notna().all().all()
        fp=lambda F,X: np.mean([lgb.train(dict(PP,seed=k,bagging_seed=k,feature_fraction_seed=k),lgb.Dataset(V[F],V.y),R).predict(X[F]) for k in range(3)],0)
        Tt=add_links(Tt,fp(F1,Tt),pickle.load(open('/home/claude/data/qq_test.pkl','rb')),[]); Tt['p']=fp(F1+LF,Tt)
        rows=[]
        for qid,g in Tt.sort_values(['qid','p'],ascending=[True,False]).groupby('qid'):
            c=list(g.cand.values[:5]); p0=g.p.values[0]; k=0 if p0<A else (1 if p0<B else 5); c.insert(k,NEW); rows.append((qid,' '.join(c[:5]),p0))
        sub=pd.DataFrame(rows,columns=['id','predictions','p0']).set_index('id').loc[te.id].reset_index()
        spc=dict(zip(tr.identity,tr.species)); spq=dict(zip(te.id,te.species))
        assert len(sub)==2791 and list(sub.id)==list(te.id)
        for i,pr in zip(sub.id,sub.predictions):
            Ls=pr.split(); assert len(Ls)==5 and len(set(Ls))==5 and all(x==NEW or spc[x]==spq[i] for x in Ls)
        o=pd.read_csv('/mnt/user-data/outputs/submission_v4.csv').set_index('id').loc[te.id]
        print('test new@1',(sub.p0<A).mean().round(3),' top1 agreement with v4',(o.predictions.str.split().str[0].values==sub.predictions.str.split().str[0].values).mean().round(3))
        sub[['id','predictions']].to_csv(sys.argv[1],index=False); pickle.dump(Tt,open('/home/claude/data/test_final5.pkl','wb'))
