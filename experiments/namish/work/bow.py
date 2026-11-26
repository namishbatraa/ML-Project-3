"""Bag-of-visual-words on RootSIFT: codebook from train descriptors, tf-idf, per-image L2-normalised vectors."""
import numpy as np, faiss, pickle, time
from scipy import sparse
from sift import RS
from common import tr, te
KW=1024
if __name__=='__main__':
    t0=time.time(); rng=np.random.default_rng(0)
    ids=list(tr.id)+list(te.id)
    samp=np.concatenate([RS[i][1][rng.choice(len(RS[i][1]),min(60,len(RS[i][1])),replace=False)] for i in rng.choice(tr.id.values,4000,replace=False) if len(RS[i][1])])
    km=faiss.Kmeans(128,KW,niter=20,seed=0,verbose=False); km.train(samp.astype(np.float32)); print('codebook',len(samp),round(time.time()-t0),flush=True)
    index=faiss.IndexFlatL2(128); index.add(km.centroids)
    rows=[];cols=[];vals=[]
    for r,i in enumerate(ids):
        d=RS[i][1]
        if len(d)==0: continue
        _,a=index.search(d.astype(np.float32),1); w=np.bincount(a.ravel(),minlength=KW)
        nz=np.nonzero(w)[0]; rows+= [r]*len(nz); cols+=list(nz); vals+=list(w[nz])
        if r%2000==0: print(r,round(time.time()-t0),flush=True)
    H=sparse.csr_matrix((np.array(vals,np.float32),(rows,cols)),shape=(len(ids),KW))
    df=np.asarray((H[:len(tr)]>0).sum(0)).ravel(); idf=np.log(len(tr)/(df+1)).astype(np.float32)
    H.data=np.sqrt(H.data)                               # burstiness damping
    H=H.multiply(idf).tocsr(); n=np.sqrt(np.asarray(H.multiply(H).sum(1)).ravel())+1e-9
    H=sparse.diags(1/n)@H
    pickle.dump((ids,H.astype(np.float32).tocsr()),open('/home/claude/data/bow.pkl','wb')); print('done',round(time.time()-t0),flush=True)
