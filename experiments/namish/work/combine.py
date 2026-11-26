import numpy as np
NEW='new_individual'
def apply_rules(base, ev, T=15, ratio=3, p_new=0.02, use_A=True, use_B=True):
    """base: list of 5-label lists. ev: per query dict(best_inl_cand, best_inl, second_inl, p0). returns new lists, counts"""
    out=[];nA=nB=0
    for L,e in zip(base,ev):
        L=list(L)
        if use_A and e['inl']>=T and e['second']*ratio<=e['inl'] and L[0]!=e['cand']:
            L=[e['cand']]+[x for x in L if x!=e['cand']]; nA+=1
        elif use_B and e['p0']<p_new and (NEW not in L[:2]):
            L=[x for x in L if x!=NEW]; L.insert(1,NEW); nB+=1
        out.append(L[:5])
    return out,nA,nB
def evidence(d):
    """d: candidate rows for one pool with columns qid,cand,inl_max,p"""
    ev={}
    for q,g in d.groupby('qid',sort=False):
        gi=g.sort_values('inl_max',ascending=False)
        ev[q]=dict(cand=gi.cand.values[0],inl=gi.inl_max.values[0],second=gi.inl_max.values[1] if len(gi)>1 else 0,p0=g.p.max())
    return ev
