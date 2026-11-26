import warnings; warnings.filterwarnings('ignore')
from splits import *
from multiprocessing import Pool
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
F=['c1','c2','c10','gap','mean10','inl1','inl_nn1']
def adv(a,b):
    Xa=np.vstack([a[F].values,b[F].values]); y=np.r_[np.zeros(len(a)),np.ones(len(b))]
    p=cross_val_predict(LogisticRegression(max_iter=3000),Xa,y,cv=5,method='predict_proba')[:,1]; return roc_auc_score(y,p)
if __name__=='__main__':
    Zw=whitened(); pool=Pool(2); rng=np.random.default_rng(0); TS={}
    for sp in ['hyena','leopard']:
        g=tr[tr.species==sp].id.values; g70=g[rng.random(len(g))<0.70]     # same gallery size as validation
        TS[sp]=query_stats_sift(te[te.species==sp].id.values,g70,Zw,pool)
        print(f'test {sp}: c1 med {TS[sp].c1.median():.3f}  best-of-5 inliers med {np.expm1(TS[sp].inl1).median():.0f}',flush=True)
    for T,pi in [(60,0.0),(60,0.25),(60,0.5),(120,0.0),(120,0.25),(30,0.25),(30,0.5)]:
        sid=sightings(T,9); out=[]
        for sp in ['hyena','leopard']:
            a=[];c=[];iq=[]
            for seed in [1,2]:
                qi,truth,gi,gl=make_split(sp,seed,sid,pi=pi); s=query_stats_sift(qi,gi,Zw,pool)
                a.append(adv(s,TS[sp])); c.append(s.c1.median()); iq.append(np.expm1(s.inl1).median())
            out.append(f'{sp} AUC {np.mean(a):.3f} c1 {np.mean(c):.3f} inl {np.mean(iq):.0f}')
        print(f'T_inl {T:4d} pi {pi:.2f} | '+' | '.join(out),flush=True)
