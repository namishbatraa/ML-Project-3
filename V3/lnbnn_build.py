"""v34 step 1: LNBNN neighbour lists (HotSpotter-style one-vs-many keypoint matching of the PROVIDED SIFT descriptors;
LNBNN: McCann & Lowe 2012, HotSpotter: Crall et al. 2013). For every train and test image, each RootSIFT descriptor gets its KNN nearest TRAINING descriptors of the same
species (faiss-cpu IVF index, classical nearest-neighbour search, no labels used here).
Validation stays honest because the scorer (lnbnn.py) masks every image outside the split's gallery, and the query
itself, at scoring time.
Output: WORK/lnbnn/{species}_nb.npy (int32, gallery image index), _d.npy (float16 distance), _meta.json.
Usage: python lnbnn_build.py            (after pack.py; env LNBNN_NPROBE, default 16 as used for v34)"""
from config import *
import json, os, pickle, time
import numpy as np, pandas as pd
import faiss

KNN = 50
NPROBE = int(os.environ.get('LNBNN_NPROBE', 16))
OUTD = WORK + 'lnbnn/'


def rootsift(d):
    d = np.asarray(d, np.float32).reshape(-1, 128)
    return np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-7))


def main():
    os.makedirs(OUTD, exist_ok=True)
    SIFT = pickle.load(open(WORK + 'sift.pkl', 'rb'))
    tr = pd.read_csv(DATA + 'train.csv'); te = pd.read_csv(DATA + 'test.csv')
    for sp in ('hyena', 'leopard'):
        t0 = time.time()
        gids = tr.id[tr.species == sp].values
        qids = np.r_[gids, te.id[te.species == sp].values]
        X = [rootsift(SIFT[g][1]) for g in gids]
        owner = np.repeat(np.arange(len(gids)), [len(x) for x in X]).astype(np.int32)
        X = np.ascontiguousarray(np.concatenate(X))
        nlist = int(min(4096, max(256, len(X) // 400)))
        index = faiss.IndexIVFFlat(faiss.IndexFlatL2(128), 128, nlist)
        index.train(X[np.random.RandomState(0).choice(len(X), min(len(X), 300000), replace=False)])
        index.add(X); index.nprobe = NPROBE
        qlen = [len(SIFT[q][1]) for q in qids]; qoff = np.r_[0, np.cumsum(qlen)].astype(np.int64)
        NB = np.lib.format.open_memmap(OUTD + f'{sp}_nb.npy', 'w+', np.int32, (int(qoff[-1]), KNN))
        DI = np.lib.format.open_memmap(OUTD + f'{sp}_d.npy', 'w+', np.float16, (int(qoff[-1]), KNN))
        for b in range(0, len(qids), 300):
            e = min(b + 300, len(qids))
            if qoff[e] == qoff[b]:
                continue
            Q = np.ascontiguousarray(np.concatenate([rootsift(SIFT[q][1]) for q in qids[b:e] if len(SIFT[q][1])]))
            d, i = index.search(Q, KNN)
            NB[qoff[b]:qoff[e]] = np.where(i >= 0, owner[np.maximum(i, 0)], -1)
            DI[qoff[b]:qoff[e]] = np.sqrt(np.maximum(d, 0))
            if b % 3000 == 0:
                print(f'  {sp}: {e}/{len(qids)} images, {time.time() - t0:.0f}s', flush=True)
        NB.flush(); DI.flush(); del NB, DI
        json.dump({'gallery': gids.tolist(), 'queries': qids.tolist(), 'qoff': qoff.tolist(), 'nprobe': NPROBE},
                  open(OUTD + f'{sp}_meta.json', 'w'))
        print(f'{sp}: {len(X)} gallery descriptors, {len(qids)} query images, nlist {nlist}, nprobe {NPROBE}, '
              f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
