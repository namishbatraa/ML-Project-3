import warnings; warnings.filterwarnings('ignore')
from exp_group import *   # reruns quickly from cache
y=dict(zip(zip(Lp.split,Lp.a,Lp.b),Lp.y))
def W_from(cond,weight):
    Wx={}
    for s,a,b,p,yy in zip(Lp.split,Lp.a,Lp.b,Lp.p,Lp.y):
        i,j=idx.get((s,a)),idx.get((s,b))
        if i is None or j is None or not cond(p,yy): continue
        Wx.setdefault(i,[]).append((j,weight(p)))
    return Wx
for name,c,wf,lam in [('true nbrs w=1',lambda p,y:y==1,lambda p:1.0,1.0),
                      ('true nbrs w=p',lambda p,y:y==1,lambda p:p,1.0),
                      ('p>0.5',lambda p,y:p>0.5,lambda p:p,1.0),
                      ('p>0.8',lambda p,y:p>0.8,lambda p:p,1.0),
                      ('p>0.9',lambda p,y:p>0.9,lambda p:p,1.0),
                      ('all lam .2',lambda p,y:True,lambda p:p,0.2)]:
    Q=pool(P,W_from(c,wf),lam,1); evaluate(name,{i:rank5(Q[i]) for i in q.index})
