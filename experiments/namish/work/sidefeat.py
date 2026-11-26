"""Viewpoint-side coverage features for the decision layer.
Motivation (measured on Shashank's splits, test-like weighted): 44% of known animals that v13 calls new
were photographed on a side (left/right/front/back) that the gallery has no photo of for that animal.
Features only use the provided viewpoint labels of the query and of the gallery photos."""
import numpy as np, pandas as pd
from common import tr, te
from mkval_s import pool_def

SIDES = ['L', 'R', 'F', 'B', 'O']


def side(v):
    if not isinstance(v, str):
        return 'O'
    return 'L' if 'left' in v else ('R' if 'right' in v else ('F' if 'front' in v else ('B' if 'back' in v else 'O')))


QSIDE = {**dict(zip(tr.id, map(side, tr.viewpoint))), **dict(zip(te.id, map(side, te.viewpoint)))}
TRS = np.array([side(v) for v in tr.viewpoint])


def side_table(rows):
    G = pd.DataFrame({'identity': tr.identity.values[rows], 'side': TRS[rows]})
    t = pd.crosstab(G.identity, G.side)
    for c in SIDES:
        if c not in t:
            t[c] = 0
    t['tot'] = t[SIDES].sum(1)
    return t


def gallery_tables(V, test=False):
    out = {}
    for (sp, s) in V[['sp', 'split']].drop_duplicates().itertuples(index=False):
        rows = np.where(tr.species.values == sp)[0] if test else pool_def(sp, s)[1]
        out[(sp, s)] = side_table(rows)
    return out


def add_side(V, q, test=False):
    tabs = gallery_tables(V, test)
    qs = V.qid.map(QSIDE).values
    same = np.zeros(len(V), np.float32); tot = np.zeros(len(V), np.float32); cov = np.zeros(len(V), np.float32)
    for (sp, s), t in tabs.items():
        m = ((V.sp == sp) & (V.split == s)).values
        T = t.reindex(V.cand.values[m])
        qq = qs[m]
        same[m] = np.nan_to_num(np.array([T[c].values[i] for i, c in enumerate(qq)], dtype=float))
        tot[m] = np.nan_to_num(T.tot.values.astype(float))
        frac = {c: (t[c] > 0).mean() for c in SIDES}
        cov[m] = [frac[c] for c in qq]
    V['c_same'] = same; V['c_has_same'] = (same > 0).astype(np.float32)
    V['c_same_frac'] = same / np.maximum(tot, 1); V['c_tot'] = tot; V['q_side_cov'] = cov
    for c in SIDES:
        V['q_' + c] = (qs == c).astype(np.float32)
    g = V.groupby('qi')
    top = V[V.sh_brank < 5].sort_values('sh_brank').groupby('qi').head(1).set_index('qi')
    q['q_side_cov'] = g.q_side_cov.first().reindex(q.index)
    for c in SIDES:
        q['q_' + c] = g['q_' + c].first().reindex(q.index)
    q['his1_has_same'] = top.c_has_same.reindex(q.index)
    q['top5_has_same'] = V[V.sh_brank < 5].groupby('qi').c_has_same.sum().reindex(q.index)
    for col in ['sim', 'inl_max']:
        q[f'mx_{col}_same'] = V[V.c_has_same == 1].groupby('qi')[col].max().reindex(q.index).fillna(-1)
        q[f'mx_{col}_nosame'] = V[V.c_has_same == 0].groupby('qi')[col].max().reindex(q.index).fillna(-1)
    return V, q


SCF = ['c_same', 'c_has_same', 'c_same_frac', 'c_tot', 'q_side_cov'] + ['q_' + c for c in SIDES]
SQF = ['q_side_cov'] + ['q_' + c for c in SIDES] + ['his1_has_same', 'top5_has_same',
                                                     'mx_sim_same', 'mx_sim_nosame', 'mx_inl_max_same', 'mx_inl_max_nosame']
