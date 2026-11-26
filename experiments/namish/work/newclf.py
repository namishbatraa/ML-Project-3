"""Query-level 'is this a new individual?' classifier and expected-AP placement of new_individual."""
import numpy as np, pandas as pd, lightgbm as lgb
NEW='new_individual'
SPACES=['sim','s_wccn','s_cop','s_copfull','mlp_p']
def query_table(d, pcol='p2'):
    """d: candidate rows with a probability column; returns one row per query with aggregate features."""
    d=d.sort_values(['qi',pcol],ascending=[True,False])
    g=d.groupby('qi',sort=False)
    f=pd.DataFrame({'p0':g[pcol].nth(0).values})
    f.index=g.size().index
    f['p1']=g[pcol].nth(1).reindex(f.index).fillna(0).values if False else g[pcol].apply(lambda s: s.values[1] if len(s)>1 else 0).values
    f['psum5']=g[pcol].apply(lambda s: s.values[:5].sum()).values
    f['psum']=g[pcol].sum().values
    f['pgap']=f.p0-f.p1
    top=g.head(1).set_index('qi')
    for c in ['top1','top2','qq_max','qq_gap','qq_nb_top','n_kp_q','inl_q_max','inl_second','n_cands','is_hy',
              'ln_n','ln_inl','ln_topmax','ln_agree']:
        f[c]=top[c].reindex(f.index).values
    for c in ['inl_max','scale_best','sim','cent','vp_same','vp_opp','ngal','best_rank','s_wccn','s_cop','s_copfull','mlp_p']:
        f['t_'+c]=top[c].reindex(f.index).values                   # features of the model's top candidate
    for c in ['s_wccn','s_cop','s_copfull','mlp_p']:
        f['max_'+c]=g[c].max().reindex(f.index).values
    f['n_rank0']=sum((top[k+'_rk' if k!='mlp_p' else 'mlp_rank'].reindex(f.index).values==0).astype(int) for k in ['s_wccn','s_cop','s_copfull','mlp_p'])+(top['rank'].reindex(f.index).values==0)
    f['sim_z']=(f.top1-g.sim.mean().reindex(f.index).values)/(g.sim.std().reindex(f.index).values+1e-6)
    f['gap12']=f.top1-f.top2
    f['inl_ratio']=f.inl_q_max/(f.inl_second+1)
    return f
NF=None
def link_new(qt, L, key_of, newp, thr=8):
    """mean/max/min of linked queries' newness. key_of: qi->(pool,qid); L links with a,b,inl (+seed)."""
    rev={v:k for k,v in key_of.items()}
    nb={}
    for r in L[L.inl>=thr].itertuples():
        pool=getattr(r,'seed',0); nb.setdefault((pool,r.a),[]).append(((pool,r.b),r.inl))
    out=np.zeros((len(qt),4),np.float32); out[:,1:]=np.nan
    for i,qi in enumerate(qt.index):
        lst=[newp.get(rev.get(k)) for k,_ in nb.get(key_of[qi],[])]; lst=[x for x in lst if x is not None]
        if lst: out[i]=[len(lst),np.mean(lst),np.max(lst),np.min(lst)]
    return pd.DataFrame(out,index=qt.index,columns=['lnew_n','lnew_mean','lnew_max','lnew_min'])
def expected_ap_lists(cands, pc, qnew):
    """cands: top candidate lists; pc: their probabilities (relative, any scale); qnew: P(new).
    Picks the new_individual position (0..4 or absent) maximising expected AP."""
    out=[]
    for c,p,q in zip(cands,pc,qnew):
        c=list(c)[:5]; p=np.asarray(p[:5],float)
        pk=p/max(p.sum(),1e-9)*(1-q) if p.sum()>0 else np.zeros_like(p)
        # pk: probability each candidate is the answer (known), scaled by 1-q (missing mass = not in list)
        best=None
        for k in range(6):
            lst=c[:]; 
            if k<5: lst.insert(k,NEW)
            lst=lst[:5]
            e=sum((q if x==NEW else pk[c.index(x)])/(j+1) for j,x in enumerate(lst))
            if best is None or e>best[0]: best=(e,lst)
        out.append(best[1])
    return out
