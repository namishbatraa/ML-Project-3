from ev import *
from sift import match
import time
from sklearn.decomposition import PCA
Z=l2n(PCA(1024,whiten=True,random_state=0).fit(l2n(X)).transform(l2n(X)))
np.save('/home/claude/data/Z1024.npy',Z)
Ztr=Z[[pos[i] for i in tr.id]]
g,q=make_split2(0)
rows=[];t0=time.time()
for sp in ['hyena','leopard']:
    gs=g[tr.species.values[g]==sp]; qs=q[tr.species.values[q]==sp][:400]
    S=Ztr[qs]@Ztr[gs].T
    for i,qi in enumerate(qs):
        j=np.argmax(S[i]); gid=gs[j]
        ng,ni=match(tr.id[qi],tr.id[gid])
        rows.append((sp,S[i,j],ng,ni,tr.identity[qi]==tr.identity[gid], tr.identity[qi] in set(tr.identity.values[gs])))
print('time',time.time()-t0)
import pandas as pd
r=pd.DataFrame(rows,columns=['sp','sim','good','inl','correct','known'])
print(r.groupby(['known','correct'])[['sim','good','inl']].describe(percentiles=[.1,.5,.9]).T.round(2).to_string())
