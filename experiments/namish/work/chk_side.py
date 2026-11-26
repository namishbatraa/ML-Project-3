import warnings; warnings.filterwarnings('ignore')
from exp_w import *
from mkval_s import pool_def
VA,qA,_,_=tables('A',L6,False); pa,pca=pickle.load(open('/home/claude/data/dec4_pred_A_std.pkl','rb'))
r=decide(qA,VA,dict(zip(qA.index,pa)),pca,0.05); q=qA.copy(); q['p1']=[r[i][0] for i in q.index]; q['w']=W
vp=dict(zip(tr.id,tr.viewpoint)); side=lambda v:'missing' if not isinstance(v,str) else ('left' if 'left' in v else ('right' if 'right' in v else v))
gal={}
for sp in ['hyena','leopard']:
    for s in q[q.sp==sp].split.unique():
        g=pool_def(sp,s)[1]; d=pd.DataFrame({'identity':tr.identity.values[g],'side':[side(vp[i]) for i in tr.id.values[g]]})
        gal[(sp,s)]=d.groupby('identity').side.apply(set).to_dict()
K=q[q.truth!=NEW].copy()
K['covered']=[side(vp[x]) in gal[(sp,s)].get(t,set()) for x,sp,s,t in zip(K.qid,K.sp,K.split,K.truth)]
K['called_new']=K.p1==NEW
for sp,d in K.groupby('sp'):
    f=lambda m:np.average(m,weights=d.w)
    a=d[d.called_new]; b=d[~d.called_new]
    print(f'{sp}: known queries whose side is NOT in the gallery for that animal: {f(~d.covered):.2f} overall')
    print(f'   among known-called-new: {np.average(~a.covered,weights=a.w):.2f}   among the rest: {np.average(~b.covered,weights=b.w):.2f}')
    c=d[~d.covered]; print(f'   when side is missing, v13 calls it new {np.average(c.called_new,weights=c.w):.2f} of the time; when present {np.average(d[d.covered].called_new,weights=d[d.covered].w):.2f}')
