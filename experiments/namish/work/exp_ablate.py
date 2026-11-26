"""Ablation of the v13 leopard decision layer: remove one feature group (or one decision option) at a time.
Same data, folds (identity-grouped 5-fold), params and 3-seed averaging as v13 (config A, std).
Scored on Shashank's 10 test-like splits (5 per species). Reports leopard change vs full v13 layer per split."""
import warnings; warnings.filterwarnings('ignore')
import sys, pickle, numpy as np, pandas as pd
from exp_decision4 import tables, oof, P, R
from decision import decide, ap, exp_ap, NEW

V, q, QF2, CF2 = tables('A', None, False)  # cached table of v13's config
G = {
    'chains': ['lk_inl', 'lk_min', 'lk_n', 'lk_qmax', 'his1_lk', 'lk_max'],
    'sift': ['inl_max', 'inl_sum', 'inl_first', 'good_max', 'n_kp_q', 'inl_q_max', 'inl_rank', 'inl_frac', 'inl_second',
             'scale_best', 'inl_n8', 'n_checked', 'inl_top5img', 'his1_inl_max'],
    'test_links': ['qq_max', 'qq_nb_top', 'qq_gap'],
    'v2_evidence': ['sh_p', 'sh_prank', 'sh_brank', 'sh_pnew', 'sh_pmaxk', 'sh_newpos', 'sh_p_rel', 'sh_logit', 'his1_sh_p', 'his_top_is_new'],
    'space_wccn': ['s_wccn', 's_wccn_rk', 's_wccn_gap', 'mx_wccn'],
    'space_cop': ['s_cop', 's_cop_rk', 's_cop_gap', 'mx_cop', 'his1_s_cop'],
    'space_copfull': ['s_copfull', 's_copfull_rk', 's_copfull_gap', 'mx_copf'],
    'space_mlp': ['mlp_p', 'mlp_rank', 'mlp_p_gap', 'mx_mlp', 'his1_mlp_p'],
    'viewpoint': ['vp_same', 'vp_opp'],
    'base_retrieval': ['rank', 'sim', 'sim2', 'gap', 'top1', 'top2', 'cent', 'ngal', 'best_rank', 'n_cands', 'his1_sim'],
}
SEEDS = [0, 1, 2]
lq = q.sp == 'leopard'


def run(qf, cf):
    pns, pcs = [], []
    for s in SEEDS:
        pn, pc = oof(V, q, qf, cf, s, P, R); pns.append(pn); pcs.append(pc)
    return np.mean(pns, 0), np.mean(pcs, 0)


def per_split(res):
    new = pd.Series([ap(res[i], t) for i, t in zip(q.index, q.truth)], index=q.index)
    return new[lq].groupby(q.split[lq]).mean()


def decide_opts(pn, pc, allow_known=True, allow_new=True, keep_rest=False, margin=0.05):
    Vv = V.assign(pc=pc); res = {}; pnd = dict(zip(q.index, pn))
    for qi, g in Vv.groupby('qi'):
        p = pnd[qi]; s = g.pc.values; s = s / max(s.sum(), 1.)
        pk = dict(zip(g.cand, (1 - p) * s)); c = g.cand.values[np.argmax(s)] if len(g) else None
        b = list(q.at[qi, 'before']); vs = [b]
        if allow_known and c is not None:
            vs.append(([c] + [x for x in b if x != c]) if keep_rest else ([c, NEW] + [x for x in b if x not in (c, NEW)]))
        if allow_new:
            vs.append([NEW] + [x for x in b if x != NEW])
        e0 = exp_ap(b, p, pk); best, eb = b, e0
        for v in vs:
            v = v[:5]; e = exp_ap(v, p, pk)
            if e > eb: best, eb = v, e
        res[qi] = best if eb - e0 > margin else b
    return res


base = pd.Series([ap(b, t) for b, t in zip(q.before, q.truth)], index=q.index)[lq].groupby(q.split[lq]).mean()
rows = []
full = None


def report(name, ps):
    d = ps - full
    rows.append((name, ps.mean(), d.mean(), (d > 0).sum(), d.min(), d.max()))
    print(f'remove {name:16s} {ps.mean():.4f}  vs full {d.mean():+.4f}  better on {(d>0).sum()}/5  '
          f'worst {d.min():+.4f}  best {d.max():+.4f}', flush=True)


if __name__ == "__main__":
    pn0, pc0 = run(QF2, CF2)
    full = per_split(decide(q, V, dict(zip(q.index, pn0)), pc0, 0.05))
    print(f'V2 alone {base.mean():.4f} | full v13 layer {full.mean():.4f} ({full.mean()-base.mean():+.4f}, '
          f'{((full-base)>0).sum()}/5)', flush=True)
    for name, opts in [('known_first', dict(allow_known=False)), ('new_first', dict(allow_new=False)),
                       ('reorder_rest', dict(keep_rest=True))]:
        report('option:' + name, per_split(decide_opts(pn0, pc0, **opts)))
    for name in (sys.argv[1:] or G):
        drop = set(G[name])
        pn, pc = run([c for c in QF2 if c not in drop], [c for c in CF2 if c not in drop])
        report(name, per_split(decide(q, V, dict(zip(q.index, pn)), pc, 0.05)))
    pickle.dump(rows, open('/home/claude/data/ablate_rows.pkl', 'wb'))
