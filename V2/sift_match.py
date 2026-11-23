"""Cache classical SIFT ratio tests and affine geometric verification."""
from wildlife import *
import cv2
import time
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)

def run():
    train,test,frame,x=load()
    n=len(train); pairs=set()
    raw=np.load(ROOT/'cosine.npy',mmap_mode='r')
    for species in ['hyena','leopard']:
        idx=np.flatnonzero(frame.species.to_numpy()==species)
        gi=idx[idx<n]
        transformed=np.load(ROOT/f'sim_{species}_0.5.npy',mmap_mode='r')
        for local,i in enumerate(idx):
            # Candidate unions preserve both original and transformed neighbours.
            for vals,k in [(raw[i,gi],20),(transformed[local,:len(gi)],30)]:
                for j in gi[np.argpartition(-vals,k)[:k]]:
                    if i!=j:pairs.add((min(int(i),int(j)),max(int(i),int(j))))
    pairs=np.array(sorted(pairs),dtype=np.int32)
    print('Candidate pairs',len(pairs),flush=True)
    desc=[]; xy=[]
    for i,row in frame.iterrows():
        folder=DATA/('sift_features_train.npz' if i<n else 'sift_features_test.npz')
        desc.append(np.load(folder/f'{row.id}_desc.npy'))
        xy.append(np.load(folder/f'{row.id}_xy.npy'))
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    def match(pair):
        i,j=pair;a,b=desc[i],desc[j]
        if len(a)<2 or len(b)<2:return np.zeros(8,dtype=np.float32)
        matches=matcher.knnMatch(a,b,k=2)
        good=[m for m,n in matches if m.distance < .8*n.distance]
        counts=[sum(m.distance<r*n.distance for m,n in matches) for r in [.6,.7,.8,.9]]
        if len(good)<4:return np.array(counts+[0,0,0,0],dtype=np.float32)
        src=np.float32([xy[i][m.queryIdx] for m in good]);dst=np.float32([xy[j][m.trainIdx] for m in good])
        _,mask=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=5,maxIters=500,confidence=.99)
        inliers=int(mask.sum()) if mask is not None else 0
        _,mask2=cv2.findHomography(src,dst,cv2.RANSAC,5,maxIters=500,confidence=.99)
        inliers2=int(mask2.sum()) if mask2 is not None else 0
        return np.array(counts+[inliers,inliers2,inliers/max(len(good),1),min(len(a),len(b))],dtype=np.float32)
    out=ROOT/'sift_cache';out.mkdir(exist_ok=True)
    start=time.time()
    with ThreadPoolExecutor(max_workers=6) as pool:
        for offset in range(0,len(pairs),5000):
            path=out/f'{offset:07d}.npz'
            if path.exists():continue
            chunk=pairs[offset:offset+5000]
            values=np.array(list(pool.map(match,chunk)))
            np.savez_compressed(path,pairs=chunk,values=values)
            print(offset+len(chunk),'/',len(pairs),'seconds',round(time.time()-start),flush=True)

if __name__=='__main__':run()
