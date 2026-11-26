from common import *
NEW='new_individual'
def id_scores(Q,G,glab):
    """returns per query: sorted list of (identity, score) using max sim per identity"""
    S=Q@G.T
    ul,inv=np.unique(glab,return_inverse=True)
    M=np.full((len(Q),len(ul)),-9.0,dtype=np.float32)
    for j in range(len(ul)):
        M[:,j]=S[:,inv==j].max(1)
    return M,ul
def rank_preds(M,ul,th):
    # th: thresholds t1>=t2>=..>=t5 on top score: new inserted at first k where top < t_k
    out=[]
    order=np.argsort(-M,1)[:,:5]
    for i in range(len(M)):
        ids=list(ul[order[i]]); top=M[i,order[i,0]]
        pos=5
        for k,t in enumerate(th):
            if top<t: pos=k; break
        ids.insert(pos,NEW); out.append(ids[:5])
    return out
def tune(Mtops_preds_fn, truth, grid):
    pass
