import warnings; warnings.filterwarnings('ignore')
from splits import *
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
Zw=whitened()
TS={sp:query_stats(te[te.species==sp].id.values,tr[tr.species==sp].id.values,Zw) for sp in ['hyena','leopard']}
F=['c1','c2','c10','gap','mean10']
def adv(a,b):
    Xa=np.vstack([a[F].values,b[F].values]); y=np.r_[np.zeros(len(a)),np.ones(len(b))]
    p=cross_val_predict(LogisticRegression(max_iter=2000),Xa,y,cv=5,method='predict_proba')[:,1]; return roc_auc_score(y,p)
print('test c1 median: hyena %.3f leopard %.3f'%(TS['hyena'].c1.median(),TS['leopard'].c1.median()))
for T_inl,T_cos in [(10**9,9),(60,9),(30,9),(15,9),(30,0.7),(30,0.6),(15,0.6),(15,0.5),(8,0.5),(8,0.4)]:
    sid=sightings(T_inl,T_cos); out=[]
    for sp in ['hyena','leopard']:
        aucs=[];c1=[];nq=[];nf=[]
        for seed in [1,2,3]:
            qi,truth,gi,gl=make_split(sp,seed,sid); s=query_stats(qi,gi,Zw)
            aucs.append(adv(s,TS[sp])); c1.append(s.c1.median()); nq.append(len(qi)); nf.append(np.mean(truth==NEW))
        out.append(f'{sp} AUC {np.mean(aucs):.3f} c1 {np.mean(c1):.3f} q {int(np.mean(nq))} new {np.mean(nf):.2f}')
    ns=pd.Series(sid).groupby(tr.set_index('id').identity).nunique().mean() if False else len(set(sid.values()))
    print(f'T_inl {T_inl if T_inl<1e8 else "-":>4} T_cos {T_cos if T_cos<9 else "-":>4} sightings {ns:5d} | '+' | '.join(out),flush=True)
