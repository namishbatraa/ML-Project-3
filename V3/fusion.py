"""Fuse Shashank's portfolio forecasts with our candidate features; evaluate on his test-like splits."""
from config import *
import warnings; warnings.filterwarnings('ignore')
import pickle, glob, numpy as np, pandas as pd
from common import tr, te
NEW='new_individual'
SH=SH
def his_table(sp,seed,frame_ids):
    """long table: (qid, cand) -> his posterior, rank in his final list; plus per-query new prob"""
    base=np.load(f'{SH}/portfolio_forecast_cache/{sp}_{seed}.npz',allow_pickle=True)
    lat=f'{SH}/latest_portfolio_forecast_cache/{sp}_{seed}.npz'
    import os
    before=np.load(lat,allow_pickle=True)['before'] if os.path.exists(lat) else base['before']
    span=base['span']; names=base['names']; post=base['posterior']; q=base['query']
    rows=[]; qrows=[]
    for i in range(len(q)):
        n=names[span[i]:span[i+1]]; p=post[span[i]:span[i+1]]; qid=frame_ids[q[i]]
        pnew=float(p[n==NEW].sum()) if (n==NEW).any() else 0.
        order=np.argsort(-p); prk={n[j]:r for r,j in enumerate(order)}
        b=list(before[i]); brk={x:r for r,x in enumerate(b)}
        for nm,pp in zip(n,p):
            if nm==NEW: continue
            rows.append((qid,nm,float(pp),prk[nm],brk.get(nm,5)))
        known_p=p[n!=NEW]
        qrows.append((qid,pnew,float(known_p.max()) if len(known_p) else 0.,brk.get(NEW,5),b))
    H=pd.DataFrame(rows,columns=['qid','cand','sh_p','sh_prank','sh_brank'])
    Q=pd.DataFrame(qrows,columns=['qid','sh_pnew','sh_pmaxk','sh_newpos','sh_before'])
    return H,Q
def attach(V,H,Q):
    """merge his features into our candidate rows; add rows for his top-5 candidates we missed"""
    top5=H[H.sh_brank<5][['qid','cand']]
    have=V[['qid','cand']]; miss=top5.merge(have,how='left',indicator=True); miss=miss[miss._merge=='left_only'][['qid','cand']]
    if len(miss):
        meta=V.drop_duplicates('qid')[['qid','qi','seed','sp','qidx','truth']+(['is_hy'] if 'is_hy' in V else [])]
        add=miss.merge(meta,on='qid'); add['y']=(add.cand==add.truth).astype(int)
        V=pd.concat([V,add],ignore_index=True)
    V=V.merge(H,on=['qid','cand'],how='left').merge(Q.drop(columns='sh_before'),on='qid',how='left')
    V['sh_p']=V.sh_p.fillna(0); V['sh_prank']=V.sh_prank.fillna(60); V['sh_brank']=V.sh_brank.fillna(5)
    V['sh_p_rel']=V.sh_p/(V.sh_pmaxk+1e-6); V['sh_logit']=np.log((V.sh_p+1e-5)/(1-V.sh_p+1e-5))
    return V,len(miss)
SHF=['sh_p','sh_prank','sh_brank','sh_pnew','sh_pmaxk','sh_newpos','sh_p_rel','sh_logit']
