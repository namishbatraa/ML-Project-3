from config import *
import numpy as np, pickle, cv2
SIFT=pickle.load(open(WORK+'sift.pkl','rb'))
def root(d):
    d=d.astype(np.float32); d/= (d.sum(1,keepdims=True)+1e-7); return np.sqrt(d)
RS={k:(xy,root(d)) for k,(xy,d) in SIFT.items()}
bf=cv2.BFMatcher(cv2.NORM_L2)
def match(a,b,ratio=0.8):
    xa,da=RS[a]; xb,db=RS[b]
    if len(da)<5 or len(db)<5: return 0,0
    m=bf.knnMatch(da,db,k=2)
    good=[x[0] for x in m if len(x)==2 and x[0].distance<ratio*x[1].distance]
    if len(good)<6: return len(good),0
    p=np.float32([xa[g.queryIdx] for g in good]); q=np.float32([xb[g.trainIdx] for g in good])
    H,mask=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=8.0)
    # also allow mirrored? (left/right not same pattern) keep simple
    return len(good), int(mask.sum()) if mask is not None else 0

def match2(a,b,ratio=0.8):
    """ratio test + one-to-one + RANSAC similarity with sane scale. returns (good, inliers, scale)"""
    xa,da=RS[a]; xb,db=RS[b]
    if len(da)<5 or len(db)<5: return 0,0,0.
    m=bf.knnMatch(da,db,k=2)
    good=[x[0] for x in m if len(x)==2 and x[0].distance<ratio*x[1].distance]
    best={}
    for g in good:                       # keep the best match per gallery keypoint
        if g.trainIdx not in best or g.distance<best[g.trainIdx].distance: best[g.trainIdx]=g
    good=list(best.values())
    if len(good)<6: return len(good),0,0.
    p=np.float32([xa[g.queryIdx] for g in good]); q=np.float32([xb[g.trainIdx] for g in good])
    H,mask=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=8.0,maxIters=2000)
    if H is None: return len(good),0,0.
    s=float(np.sqrt(abs(np.linalg.det(H[:,:2]))))
    if not (0.33<s<3.0): return len(good),0,s
    inl=mask.ravel()==1
    # inliers must also be spread out (not one tiny clump)
    if inl.sum()>=3 and np.ptp(p[inl],0).max()<10: return len(good),0,s
    return len(good),int(inl.sum()),s
