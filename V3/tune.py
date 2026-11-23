from config import *
import numpy as np
from common import map5
NEW='new_individual'
def build_preds(cands, top, a, b):
    P=[]
    for c,s in zip(cands,top):
        pos=0 if s<a else (1 if s<b else 5)
        l=list(c[:5]); l.insert(pos,NEW); P.append(l[:5])
    return P
def tune_new(cands, top, truth):
    """grid over quantiles of the top score; new at pos0 if top<a, pos1 if top<b"""
    qs=np.unique(np.quantile(top,np.linspace(0,1,41)))
    best=(-1,None)
    for i,a in enumerate(qs):
        for b in qs[i:]:
            s=map5(build_preds(cands,top,a,b),truth)
            if s>best[0]: best=(s,(a,b))
    return best
