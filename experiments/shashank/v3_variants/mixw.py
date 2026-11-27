"""Test-mix weights: the official test queries come from a much flatter identity distribution than the
simulated validation queries (validation samples ~30% of every animal's photos, so animals with >50 photos
dominate; on test they are rare). Weights re-balance validation queries to the test mix of
(new animal | known animal with 1-4 / 5-9 / 10-20 / 21-50 / >50 training photos), estimated per species from the
first predictions of the current best submission (no labels)."""
from config import *
import numpy as np, pandas as pd
from common import tr, te
NEW = 'new_individual'
VC = tr.identity.value_counts()
BINS = [0, 4, 9, 20, 50, 100, 200, 10 ** 6]; LAB = ['1-4', '5-9', '10-20', '21-50', '51-100', '101-200', '>200']


def size_bin(ident):
    return LAB[np.searchsorted(BINS, VC[ident], side='left') - 1]


def test_mix(ref_csv):
    sub = pd.read_csv(ref_csv).set_index('id').loc[te.id]
    top = sub.predictions.str.split().str[0].values
    out = {}
    for sp in ['hyena', 'leopard']:
        m = (te.species == sp).values
        out[sp] = pd.Series(['new' if t == NEW else size_bin(t) for t in top[m]]).value_counts(normalize=True)
    return out


def query_weights(q, ref_csv, power=1.0):
    """q: query table with columns sp, split, truth, qidx. Returns weights normalised to mean 1 within each split."""
    mix = test_mix(ref_csv)
    cat = np.array(['new' if t == NEW else size_bin(tr.identity.values[int(i)]) for t, i in zip(q.truth, q.qidx)])
    w = np.ones(len(q))
    for (sp, s), idx in q.groupby(['sp', 'split']).indices.items():
        vm = pd.Series(cat[idx]).value_counts(normalize=True)
        w[idx] = [(mix[sp].get(c, 0) / vm[c]) ** power for c in cat[idx]]
        w[idx] /= w[idx].mean()
    return w, cat
