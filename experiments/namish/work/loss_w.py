import warnings; warnings.filterwarnings('ignore')
from exp_decision4 import *
w=pickle.load(open('/home/claude/data/shiftw_A.pkl','rb'))
V,q,_,_=tables('A',L6,False); pn,pc=pickle.load(open('/home/claude/data/dec4_pred_A_std.pkl','rb'))
res=decide(q,V,dict(zip(q.index,pn)),pc,0.05)
q['p']=[res[i] for i in q.index]; q['a']=[ap(res[i],t) for i,t in zip(q.index,q.truth)]; q['w']=w
cand=V.groupby('qi').cand.apply(set)
def kind(r):
    known=r.truth!=NEW
    if not known: return 'new: new not 1st' if r.p[0]!=NEW else 'new: ok'
    if r.p[0]==r.truth: return 'known: ok'
    if r.p[0]==NEW: return 'known: called new (true in pool)' if r.truth in cand.get(r.name,set()) else 'known: called new (true NOT in pool)'
    return 'known: wrong animal 1st'
q['k']=q.apply(kind,axis=1)
for sp in ['hyena','leopard']:
    d=q[q.sp==sp]; W=d.w.sum()
    t=d.groupby('k').apply(lambda x:pd.Series({'share':x.w.sum()/W,'loss':(x.w*(1-x.a)).sum()/W}))
    print(f'\n{sp}: weighted MAP {np.average(d.a,weights=d.w):.4f}'); print(t.round(4).sort_values('loss',ascending=False))
