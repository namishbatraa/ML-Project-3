"""Diffusion (manifold ranking) features for every (query, candidate) of v13's decision tables:
Shashank's 10 splits (his galleries) and the test set (full catalogue). Graph over queries + gallery photos of one
species, k=30 neighbours, weights cos^3, alpha 0.9, 20 iterations (settings fixed from the retrieval benchmark)."""
import warnings; warnings.filterwarnings('ignore')
import sys, pickle, numpy as np, pandas as pd
sys.path.append('/home/claude/work')
from retr_bench2 import diffusion
from model import zw
from sbase import POS, D, tr, te


def feats(qids, gids, glab):
    Z = zw(); glab = np.asarray(glab, dtype=object); uid, inv = np.unique(glab, return_inverse=True)
    F = diffusion(Z[[POS[i] for i in qids]], Z[[POS[i] for i in gids]])
    mx = np.full((len(qids), len(uid)), 0., np.float32); s2 = np.zeros_like(mx)
    for c in range(len(uid)):
        cols = F[:, inv == c]; srt = -np.sort(-cols, 1)
        mx[:, c] = srt[:, 0]; s2[:, c] = srt[:, :2].mean(1)
    rk = np.argsort(np.argsort(-mx, 1), 1); top = -np.sort(-mx, 1)
    out = {}
    for q, x in enumerate(qids):
        out[x] = ({u: (mx[q, c], s2[q, c], rk[q, c]) for c, u in enumerate(uid)}, (top[q, 0], top[q, 0] - top[q, 1]))
    return out


if __name__ == '__main__':
    from mkval_s import pool_def
    qv = pickle.load(open(f'{D}/v13val.pkl', 'rb')); res = {}
    for (sp, s), g in qv.groupby(['sp', 'split']):
        gi = pool_def(sp, s)[1]; res[(sp, s)] = feats(g.qid.values, tr.id.values[gi], tr.identity.values[gi]); print('diffusion', sp, s, flush=True)
    for sp in ['hyena', 'leopard']:
        g = tr[tr.species == sp]; res[(sp, 'test')] = feats(te[te.species == sp].id.values, g.id.values, g.identity.values); print('diffusion', sp, 'test', flush=True)
    pickle.dump(res, open(f'{D}/diff_feats.pkl', 'wb')); print('saved')
