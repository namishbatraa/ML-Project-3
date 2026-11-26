import warnings; warnings.filterwarnings('ignore')
from exp_w import *
from group_pool import *
V,q,_,_=tables('A',L6,False); pn,pc=pickle.load(open('/home/claude/data/dec4_pred_A_std.pkl','rb'))
P=distributions(q,V,dict(zip(q.index,pn)),pc); idx={(s,x):i for i,s,x in zip(q.index,q.split,q.qid)}
Lv=pickle.load(open('/home/claude/data/g2_pairs.pkl','rb'))
ident=dict(zip(tr.id,tr.identity)); fold=lambda x:crcfold(x)
rows=[]
for s,a,b,p,y in zip(Lv.split,Lv.a,Lv.b,Lv.p2,Lv.y):
    if y: continue
    i,j=idx.get((s,a)),idx.get((s,b)); t=q.at[i,'truth']
    if t==NEW: continue
    rows.append((fold(ident[a])==fold(ident[b]),P[j].get(t,0.),p))
D=pd.DataFrame(rows,columns=['same_fold','pj_truth','p2'])
print(D.groupby('same_fold').agg(n=('pj_truth','size'),mean_pj_truth=('pj_truth','mean'),frac_pos=('pj_truth',lambda x:(x>0).mean()),mean_p2=('p2','mean')).round(4))
for lo,hi in [(0,.2),(.2,.5),(.5,1)]:
    d=D[(D.p2>lo)&(D.p2<=hi)]; print(f'P(same) in ({lo},{hi}]:',d.groupby('same_fold').pj_truth.mean().round(4).to_dict(),' n',d.groupby('same_fold').size().to_dict())
