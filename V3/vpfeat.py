"""Viewpoint coverage: does a candidate animal's gallery contain photos of the query's viewpoint / flank?"""
import numpy as np, pandas as pd
NEW = 'new_individual'
SIDE = {'left': 'L', 'frontleft': 'L', 'backleft': 'L', 'right': 'R', 'frontright': 'R', 'backright': 'R'}
VCF = ['vc_same', 'vc_side', 'vc_opp', 'vc_frac_side', 'vc_unseen', 'vc_ngal']
VQF = ['qv_side', 'qv_top_unseen', 'qv_frac_unseen', 'qv_vp']
VPCODE = {v: i for i, v in enumerate(['left', 'right', 'back', 'front', 'down', 'up', 'frontleft', 'frontright', 'backleft', 'backright'])}
def add_vp(qt, Vt, qvp, g_lab, g_vp, keycol=None):
    """qvp: qi -> query viewpoint; g_lab/g_vp: gallery identity / viewpoint arrays (for one gallery), Vt rows of that gallery."""
    g = pd.DataFrame({'c': g_lab, 'vp': g_vp}); g['side'] = g.vp.map(SIDE).fillna('O')
    nvp = g.groupby(['c', 'vp']).size().to_dict(); nside = g.groupby(['c', 'side']).size().to_dict(); ng = g.groupby('c').size().to_dict()
    v = np.array([qvp[i] for i in Vt.qi]); s = np.array([SIDE.get(x, 'O') for x in v]); opp = np.where(s == 'L', 'R', np.where(s == 'R', 'L', 'X'))
    c = Vt.cand.values
    out = pd.DataFrame(index=Vt.index)
    out['vc_same'] = [nvp.get((a, b), 0) for a, b in zip(c, v)]
    out['vc_side'] = [nside.get((a, b), 0) if b != 'O' else np.nan for a, b in zip(c, s)]
    out['vc_opp'] = [nside.get((a, b), 0) if b != 'X' else np.nan for a, b in zip(c, opp)]
    out['vc_ngal'] = [ng.get(a, 0) for a in c]
    out['vc_frac_side'] = out.vc_side / out.vc_ngal.clip(lower=1)
    out['vc_unseen'] = ((s != 'O') & (out.vc_side.fillna(1) == 0)).astype(float)
    return out
def finish_q(qt, Vt, qvp):
    qt = qt.copy(); qt['qv_vp'] = [VPCODE.get(qvp[i], -1) for i in qt.index]
    qt['qv_side'] = [{'L': 0, 'R': 1}.get(SIDE.get(qvp[i], 'O'), 2) for i in qt.index]
    v2top = {i: next((x for x in b if x != NEW), None) for i, b in zip(qt.index, qt.before)}
    t = Vt[[c == v2top.get(i) for i, c in zip(Vt.qi, Vt.cand)]].groupby('qi').vc_unseen.max()
    qt['qv_top_unseen'] = t.reindex(qt.index).fillna(0).values
    qt['qv_frac_unseen'] = Vt.groupby('qi').vc_unseen.mean().reindex(qt.index).fillna(0).values
    return qt
