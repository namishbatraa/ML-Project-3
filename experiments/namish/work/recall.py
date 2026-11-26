import warnings; warnings.filterwarnings('ignore')
import numpy as np, pickle
from common import *
from spaces import wccn, copula
from hardeval import hardness
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
Z=np.load('/home/claude/data/Z1024tr.npy'); Ztr=Z[[pos[i] for i in tr.id]]; H=hardness()
def idrank(S,lab,truth):
    ul,inv=np.unique(lab,return_inverse=True); M=np.full((S.shape[0],len(ul)),-9.0)
    for j in range(len(ul)): M[:,j]=S[:,inv==j].max(1)
    order=np.argsort(-M,1); pos_={u:i for i,u in enumerate(ul)}
    return np.array([np.where(order[i]==pos_[t])[0][0] for i,t in enumerate(truth)])
R={k:[] for k in ['Z','wccn','cop','copfull','mlp']}; HH=[]
for s in range(3):
    q=np.load(f'/home/claude/data/split3_{s}.npy'); g=np.setdiff1d(np.arange(len(tr)),q)
    for sp in ['hyena','leopard']:
        gs=g[tr.species.values[g]==sp]; qs=q[tr.species.values[q]==sp]; lab=tr.identity.values[gs]
        kq=qs[np.isin(tr.identity.values[qs],lab)]; t=tr.identity.values[kq]
        R['Z'].append(idrank(Ztr[kq]@Ztr[gs].T,lab,t))
        a,b=wccn(Xtr[gs],Xtr[kq],lab); R['wccn'].append(idrank(b@a.T,lab,t))
        (Q1,G1),(Q2,G2)=copula(Xtr[gs],Xtr[kq],lab); R['copfull'].append(idrank(Q1@G1.T,lab,t)); R['cop'].append(idrank(Q2@G2.T,lab,t))
        Xn=l2n(Xtr); sc=StandardScaler().fit(Xn[gs]); m=MLPClassifier((512,),alpha=1e-3,max_iter=200,random_state=0,batch_size=128).fit(sc.transform(Xn[gs]),lab)
        P=m.predict_proba(sc.transform(Xn[kq])); R['mlp'].append(idrank(np.log(P+1e-12)[:,np.searchsorted(m.classes_,lab)],lab,t))
        HH.append([H[(s,tr.id.values[i])] for i in kq])
    print('split',s,flush=True)
R={k:np.concatenate(v) for k,v in R.items()}; HH=np.concatenate(HH)
pickle.dump((R,HH),open('/home/claude/data/recall_ranks.pkl','wb'))
for nm,m in [('all known',HH>-9),('very hard',HH<.35)]:
    print(nm,'n',m.sum())
    for k in R: print(f'   {k:8s} top15 {np.mean(R[k][m]<15):.3f}  top30 {np.mean(R[k][m]<30):.3f}')
    for combo,ks in [('Z15 + others top5',[('Z',15),('wccn',5),('cop',5),('copfull',5),('mlp',5)]),('Z15 + others top10',[('Z',15),('wccn',10),('cop',10),('copfull',10),('mlp',10)]),('Z25',[('Z',25)])]:
        hit=np.zeros(m.sum(),bool)
        for k,n in ks: hit|=R[k][m]<n
        print(f'   {combo:20s} recall {hit.mean():.3f}')
