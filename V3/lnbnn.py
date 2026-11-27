"""v34: LNBNN scoring from the neighbour lists of lnbnn_build.py (HotSpotter one-vs-many matching).
For a query image and a gallery mask (the split's gallery; the query itself is always excluded), every query descriptor
votes for gallery images / identities among its K nearest gallery descriptors with weight max(0, d_bg - d), where d_bg
is the distance of the (K+1)-th neighbour (the "background" distance). Five scores per identity:
  lnb      identity-level, K=10, one vote per (descriptor, identity)
  lnb_img  image-level, K=10, max over the identity's gallery images        (best single-photo agreement)
  lnb_k3   identity-level, strict K=3
  lnb_uimg background-suppressed: margin to the nearest DIFFERENT identity (keypoints shared by several animals,
           e.g. static camera-trap scenery, get ~0)
  lnb_rimg strict cross-identity Lowe ratio (d < 0.85 * d_other_identity)
plus the per-gallery-image score (used to pick which photos to verify with SIFT/RANSAC).
All five scores are computed in a single pass over the neighbour lists."""
from config import *
import json
import numpy as np

K = 10
LNB_KEYS = ('lnb', 'lnb_img', 'lnb_k3', 'lnb_uimg', 'lnb_rimg')


class Scorer:
    def __init__(self, sp, train_ids, train_labels, d=None):
        d = d or (WORK + 'lnbnn/')
        m = json.load(open(d + f'{sp}_meta.json'))
        self.gal = np.array(m['gallery']); self.qpos = {q: i for i, q in enumerate(m['queries'])}
        self.qoff = np.array(m['qoff'], np.int64)
        self.NB = np.load(d + f'{sp}_nb.npy', mmap_mode='r'); self.DI = np.load(d + f'{sp}_d.npy', mmap_mode='r')
        lab = dict(zip(train_ids, train_labels))
        self.names, self.lab = np.unique([lab[g] for g in self.gal], return_inverse=True)
        self.gpos = {g: i for i, g in enumerate(self.gal)}

    def mask(self, gallery_ids):
        return np.isin(self.gal, np.asarray(gallery_ids))

    def score(self, qid, gmask, ratio=0.85):
        """dict of identity-score arrays (len(names)) for LNB_KEYS, plus 'img' (len(gal))."""
        n_id, n_gal = len(self.names), len(self.gal)
        out = {k: np.zeros(n_id, np.float32) for k in LNB_KEYS}; img = np.zeros(n_gal, np.float32)
        out['img'] = img
        if qid not in self.qpos:
            return out
        i = self.qpos[qid]; a, b = self.qoff[i], self.qoff[i + 1]
        if b == a:
            return out
        nb = np.asarray(self.NB[a:b]); d = np.asarray(self.DI[a:b], np.float32)
        ok = (nb >= 0) & gmask[np.maximum(nb, 0)]
        if qid in self.gpos:
            ok &= nb != self.gpos[qid]
        rows = np.arange(len(d)); dmax = d.max(1)
        rank = np.cumsum(ok, 1)
        lab = self.lab[np.maximum(nb, 0)]

        def bgdist(k):
            has = rank[:, -1] >= k + 1
            return np.where(has, d[rows, np.argmax(rank >= k + 1, 1)], dmax)

        # identity-level K=10 and image-level K=10
        bg10 = bgdist(K)
        r, c = np.nonzero(ok & (rank <= K))
        if len(r):
            w = np.maximum(bg10[r] - d[r, c], 0)
            _, f = np.unique(r.astype(np.int64) * n_id + lab[r, c], return_index=True)
            np.add.at(out['lnb'], lab[r[f], c[f]], w[f])
            g = nb[r, c]
            _, f = np.unique(r.astype(np.int64) * n_gal + g, return_index=True)
            np.add.at(img, g[f], w[f])
            np.maximum.at(out['lnb_img'], self.lab, img)
        # strict K=3
        bg3 = bgdist(3)
        r, c = np.nonzero(ok & (rank <= 3))
        if len(r):
            _, f = np.unique(r.astype(np.int64) * n_id + lab[r, c], return_index=True)
            r, c = r[f], c[f]
            np.add.at(out['lnb_k3'], lab[r, c], np.maximum(bg3[r] - d[r, c], 0))
        # background-suppressed (margin to nearest different identity) and strict cross-identity ratio
        has1 = ok.any(1)
        id1 = np.where(has1, lab[rows, np.argmax(ok, 1)], -1)
        okd = ok & (lab != id1[:, None]); has2 = okd.any(1)
        d2 = np.where(has2, d[rows, np.argmax(okd, 1)], dmax)
        same = ok & (lab == id1[:, None])
        for key, cond in (('lnb_uimg', same & (d < d2[:, None])),
                          ('lnb_rimg', same & (d < ratio * d2[:, None]) & has2[:, None])):
            r, c = np.nonzero(cond)
            if len(r):
                g = nb[r, c]
                _, f = np.unique(r.astype(np.int64) * n_gal + g, return_index=True)
                im = np.zeros(n_gal, np.float32)
                np.add.at(im, g[f], np.maximum(d2[r[f]] - d[r[f], c[f]], 0))
                np.maximum.at(out[key], self.lab, im)
        return out
