"""Exhaustive SIFT for leopards that v13 ranks as new_individual first.
Each such query is matched (RootSIFT + RANSAC, match2) against EVERY catalogue photo of its species.
Rule (fixed before running, same as the earlier probe): if the best animal has >= 8 inliers and at least
3x the inliers of the second-best animal, put that animal first and new_individual second.
  val  : random 200 of v13's new-first leopards on Shashank's 5 splits (gallery as in each split)
  test : all of v13's new-first test leopards (gallery = all train leopards)
Resumable: per-query results are appended to pickles."""
import warnings; warnings.filterwarnings('ignore')
import os, sys, pickle, time, numpy as np, pandas as pd
from multiprocessing import Pool
from common import tr, te
from sift import match2
from mkval_s import pool_def
NEW = 'new_individual'


def _m(p):
    return match2(*p)[1]


def per_identity(pool, qid, gid, glab):
    inl = np.array(pool.map(_m, [(qid, x) for x in gid], chunksize=128))
    return pd.Series(inl).groupby(glab).max().sort_values(ascending=False)


def run(items, galleries, out, pool):
    done = pickle.load(open(out, 'rb')) if os.path.exists(out) else {}
    t0 = time.time()
    for k, (key, qid, gkey) in enumerate(items):
        if key in done:
            continue
        gid, glab = galleries[gkey]
        per = per_identity(pool, qid, gid, glab)
        done[key] = per.head(10)
        if len(done) % 10 == 0:
            pickle.dump(done, open(out, 'wb'))
            print(out.split('/')[-1], len(done), '/', len(items), round(time.time() - t0), 's', flush=True)
    pickle.dump(done, open(out, 'wb'))
    return done


if __name__ == '__main__':
    pool = Pool(2)
    q = pickle.load(open('/home/claude/data/v13val.pkl', 'rb'))
    L = q[(q.sp == 'leopard') & np.array([r[0] == NEW for r in q.v13])]
    S = L.sample(200, random_state=1)
    gal = {}
    for s in S.split.unique():
        g = pool_def('leopard', s)[1]; gal[s] = (tr.id.values[g], tr.identity.values[g])
    run([(i, r.qid, r.split) for i, r in S.iterrows()], gal, '/home/claude/data/exh2_val.pkl', pool)
    print('VAL DONE', flush=True)
    v13 = pd.read_csv('/mnt/user-data/outputs/submission_v13.csv'); v13['sp'] = te.species.values
    T = v13[(v13.sp == 'leopard') & v13.predictions.str.startswith(NEW)]
    g = tr[tr.species == 'leopard']
    run([(i, i, 'all') for i in T.id], {'all': (g.id.values, g.identity.values)}, '/home/claude/data/exh2_test.pkl', pool)
    print('TEST DONE', flush=True)
