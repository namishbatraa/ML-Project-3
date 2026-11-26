"""Expected-AP decision layer on top of Shashank's ranking, using both models' evidence."""
from config import *
import warnings; warnings.filterwarnings('ignore')
import pickle, sys, zlib, numpy as np, pandas as pd, lightgbm as lgb
from common import tr
from pipeline7 import F1
from fusion import SHF
NEW='new_individual'
P=dict(objective='binary',learning_rate=0.03,num_leaves=31,min_data_in_leaf=40,feature_fraction=0.8,bagging_fraction=0.8,bagging_freq=1,lambda_l2=1.0,verbose=-1,num_threads=2)
R=500
# v30: more regularised trees (validated on the test-like splits, see exp_v30.py)
P_V30=dict(P,num_leaves=15,min_data_in_leaf=80)
CF=[c for c in F1 if c not in ('qq_agree',)]+SHF
def qtable(V):
    g=V.groupby('qi'); q=g.agg(split=('split','first'),qid=('qid','first'),sp=('sp','first'),truth=('truth','first'),qidx=('qidx','first'),
        sh_pnew=('sh_pnew','first'),sh_pmaxk=('sh_pmaxk','first'),sh_newpos=('sh_newpos','first'),is_hy=('is_hy','first'),
        top1=('top1','max'),top2=('top2','max'),qq_max=('qq_max','max'),qq_gap=('qq_gap','max'),qq_nb_top=('qq_nb_top','max'),n_kp_q=('n_kp_q','max'),
        inl_q_max=('inl_q_max','max'),inl_second=('inl_second','max'),n_cands=('n_cands','max'),
        mx_wccn=('s_wccn','max'),mx_cop=('s_cop','max'),mx_copf=('s_copfull','max'),mx_mlp=('mlp_p','max'))
    first=V[V.sh_brank==0].set_index('qi'); hb=V[(V.sh_brank<5)].sort_values('sh_brank').groupby('qi').head(1).set_index('qi')
    for c in ['inl_max','sim','s_cop','mlp_p','sh_p']: q['his1_'+c]=hb[c].reindex(q.index)
    q['his_top_is_new']=(q.sh_newpos==0).astype(int)
    return q
QF=['sh_pnew','sh_pmaxk','sh_newpos','is_hy','top1','top2','qq_max','qq_gap','qq_nb_top','n_kp_q','inl_q_max','inl_second','n_cands',
    'mx_wccn','mx_cop','mx_copf','mx_mlp','his1_inl_max','his1_sim','his1_s_cop','his1_mlp_p','his1_sh_p','his_top_is_new']
def folds(ident,nf=5): return np.array([zlib.crc32(str(s).encode())%nf for s in ident])
def exp_ap(lst,pn,pk):
    return sum((pn if x==NEW else pk.get(x,0.))/(j+1) for j,x in enumerate(lst[:5]))
def variants(b,cstar,new_first=True):
    out=[list(b)]
    known=[x for x in b if x!=NEW]
    if cstar is not None:
        out.append([cstar,NEW]+[x for x in b if x not in (cstar,NEW)])
    if new_first:   # v13 only; v30 drops this option (on validation these moves were right only 27% of the time)
        out.append([NEW]+[x for x in b if x!=NEW])
    return [v[:5] for v in out]
def decide(q,V,pn,pc,margin,new_first=True):
    """q: query table (index qi), pn: P(new) per query, pc: P(c|known) per row of V."""
    V=V.assign(pc=pc); res={}
    for qi,g in V.groupby('qi'):
        pnq=pn[qi]; s=g.pc.values; s=s/max(s.sum(),1.)
        pk=dict(zip(g.cand,(1-pnq)*s)); cstar=g.cand.values[np.argmax(s)] if len(g) else None
        b=list(q.at[qi,'before'])
        best=b; e0=exp_ap(b,pnq,pk); eb=e0
        for v in variants(b,cstar,new_first):
            e=exp_ap(v,pnq,pk)
            if e>eb: best,eb=v,e
        res[qi]=best if eb-e0>margin else b
    return res
def reorder_known(res,V,pc):
    """v30: keep new_individual in its slot and fill the other slots with known animals in order of
    P(animal | known); candidates outside the current five can enter."""
    V=V.assign(pc=pc); out={}
    for qi,g in V.groupby('qi'):
        l=res[qi]
        k=[x for x in dict.fromkeys(list(g.sort_values('pc',ascending=False).cand)+[x for x in l if x!=NEW]) if x!=NEW]
        it=iter(k); out[qi]=[NEW if x==NEW else next(it) for x in l[:5]]
    return out
def ap(p,t): return next((1/(k+1) for k,x in enumerate(p[:5]) if x==t),0)
