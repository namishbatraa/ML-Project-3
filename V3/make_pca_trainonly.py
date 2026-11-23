from config import *
from common import *
from sklearn.decomposition import PCA
p=PCA(1024,whiten=True,random_state=0).fit(l2n(Xtr))   # fitted on train descriptors only
np.save(WORK+'Z1024tr.npy', l2n(p.transform(l2n(X))))
