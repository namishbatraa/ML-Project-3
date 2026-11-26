import warnings; warnings.filterwarnings('ignore')
from common import *
from tune import *
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import time, sys
Z=np.load('/home/claude/data/Z1024tr.npy'); Ztr=Z[[pos[i] for i in tr.id]]
Xr=l2n(Xtr)
def knn(F):
    def f(gs,qs):
        S=F[qs]@F[gs].T; lab=tr.identity.values[gs]; ul,inv=np.unique(lab,return_inverse=True)
        M=np.full((len(qs),len(ul)),-9.0)
        for j in range(len(ul)): M[:,j]=S[:,inv==j].max(1)
        return M,ul
    return f
def mlp(F,hidden=(512,),alpha=1e-3):
    def f(gs,qs):
        sc=StandardScaler().fit(F[gs])
        m=MLPClassifier(hidden,alpha=alpha,max_iter=200,early_stopping=False,random_state=0,learning_rate_init=1e-3,batch_size=128)
        m.fit(sc.transform(F[gs]),tr.identity.values[gs])
        return m.predict_proba(sc.transform(F[qs])),m.classes_
    return f
def evaluate(name,fn):
    res=[];t0=time.time()
    for s in range(3):
        q=np.load(f'/home/claude/data/split3_{s}.npy'); g=np.setdiff1d(np.arange(len(tr)),q)
        C=[];T=[];truth=[]
        for sp in ['hyena','leopard']:
            gs=g[tr.species.values[g]==sp]; qs=q[tr.species.values[q]==sp]
            M,ul=fn(gs,qs); o=np.argsort(-M,1)[:,:5]
            C+=[list(ul[r]) for r in o]; T+=list(M[np.arange(len(M)),o[:,0]])
            known=set(ul); truth+=[x if x in known else NEW for x in tr.identity.values[qs]]
        res.append(tune_new(C,np.array(T),truth)[0])
    print(f'{name:28s} MAP@5 {np.mean(res):.4f}  per-split {np.round(res,4)}  ({time.time()-t0:.0f}s)',flush=True)
evaluate('kNN raw cosine',knn(Xr))
evaluate('kNN PCA-whitened',knn(Ztr))
evaluate('MLP raw 512',mlp(Xr))
evaluate('MLP PCA 512',mlp(Ztr))
evaluate('MLP raw 1024-512',mlp(Xr,(1024,512)))
evaluate('MLP raw 512 alpha1e-2',mlp(Xr,(512,),1e-2))
