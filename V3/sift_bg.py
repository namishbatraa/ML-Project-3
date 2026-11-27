"""v34: SIFT geometric verification with a camera-trap background check.
Same matcher as sift.match2 (RootSIFT, ratio 0.8, one-to-one, RANSAC similarity, sane scale, no tiny clumps), plus
the rotation of the fitted transform and the spread of the inliers (as a fraction of each photo's keypoint extent).
A match with almost no rotation (< 0.5 deg) whose inliers cover a small patch (< 0.25) in either photo is typical of
static scenery / overlays shared by two photos from the same camera trap, not of the animal: its inliers are
counted as 0 in the 'clean' value (rule: abs_rot < 0.50 and spread_min < 0.25)."""
from config import *
import numpy as np, cv2
from sift import RS, bf

EXT = {k: np.maximum(xy.max(0), 1.0) if len(xy) else np.ones(2, np.float32) for k, (xy, _) in RS.items()}


def match_bg(a, b, ratio=0.8):
    """returns (good, inliers, scale, abs_rot_deg, spread_min, inliers_clean)"""
    xa, da = RS[a]; xb, db = RS[b]
    if len(da) < 5 or len(db) < 5: return 0, 0, 0., 99., 0., 0
    m = bf.knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < ratio * x[1].distance]
    best = {}
    for g in good:
        if g.trainIdx not in best or g.distance < best[g.trainIdx].distance: best[g.trainIdx] = g
    good = list(best.values())
    if len(good) < 6: return len(good), 0, 0., 99., 0., 0
    p = np.float32([xa[g.queryIdx] for g in good]); q = np.float32([xb[g.trainIdx] for g in good])
    H, mask = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=8.0, maxIters=2000)
    if H is None: return len(good), 0, 0., 99., 0., 0
    s = float(np.sqrt(abs(np.linalg.det(H[:, :2]))))
    if not (0.33 < s < 3.0): return len(good), 0, s, 99., 0., 0
    inl = mask.ravel() == 1
    if inl.sum() >= 3 and np.ptp(p[inl], 0).max() < 10: return len(good), 0, s, 99., 0., 0
    n = int(inl.sum())
    if n < 3: return len(good), n, s, 99., 0., n
    rot = abs(float(np.degrees(np.arctan2(H[1, 0], H[0, 0]))))
    pa = p[inl] / EXT[a]; pb = q[inl] / EXT[b]
    spread = min(float(np.sqrt(max(np.ptp(pa, 0).prod(), 0.))), float(np.sqrt(max(np.ptp(pb, 0).prod(), 0.))))
    clean = 0 if (rot < 0.5 and spread < 0.25) else n
    return len(good), n, s, rot, spread, clean
