"""v34 + viewpoint coverage (vpfeat.py) + linked-photo pooling (pool34.py), validated with exp_v34.py's protocol.
Rules fixed to v34's choice (leopard 'layer', hyena 'layer_nf'); every variant compared with v30 and v34, per split."""
from exp_v34 import *
from vpfeat import add_vp, finish_q, VCF, VQF
from mkval_s import pool_def
from pool34 import links_for, neighbours, pool
RULE = {'leopard': 'layer', 'hyena': 'layer_nf'}
def add_vp_val(q, V):
    qvp = dict(zip(q.index, q.qid.map(dict(zip(tr.id, tr.viewpoint)))))
    parts = []
    for (sp, split), g in V.groupby(['sp', 'split']):
        qi_, gi_, z_ = pool_def(sp, str(split)); parts.append(add_vp(q, g, qvp, tr.identity.values[gi_], tr.viewpoint.values[gi_]))
    F = pd.concat(parts).reindex(V.index)
    for c in VCF: V[c] = F[c].values
    return finish_q(q, V, qvp), V
def lists(q, V, pn, pc):
    b = {i: list(x)[:5] for i, x in zip(q.index, q.before)}
    out = {}
    for sp, r in RULE.items():
        res = apply_rule(r, q, V, pn, pc, b)
        out.update({i: res[i] for i in q.index if q.at[i, 'sp'] == sp})
    return out
if __name__ == '__main__':
    Vall = pickle.load(open(WORK + 'dec34_val.pkl', 'rb'))
    q0, V0 = prepare(Vall[Vall.is_lnb_exp == 0].copy()); q3, V3 = prepare(Vall.copy())
    q3, V3 = add_vp_val(q3, V3)
    nb = neighbours(links_for(q3, glob.glob(WORK + 'qqS_*.pkl')))
    print('queries with a strong link:', sum(1 for i in q3.index if nb.get(i)), 'of', len(q3), flush=True)
    for seeds in SEEDSETS:
        tag = ''.join(map(str, seeds))
        pn0, pc0 = oof(q0, V0, QF2, CF2, P34, seeds)
        b0 = {i: list(b)[:5] for i, b in zip(q0.index, q0.before)}
        lay0 = apply_rule('layer', q0, V0, pn0, pc0, b0); hy0 = apply_rule('v30', q0, V0, pn0, pc0, b0)
        v30 = {i: (lay0[i] if q0.at[i, 'sp'] == 'leopard' else hy0[i]) for i in q0.index}
        pn3, pc3 = oof(q3, V3, QF3, CF3, P34, seeds)
        pnv, pcv = oof(q3, V3, QF3 + VQF, CF3 + VCF, P34, seeds)
        pickle.dump((pn0, pc0, pn3, pc3, pnv, pcv), open(WORK + f'oof34p_{tag}.pkl', 'wb'))
        variants = {'v34': lists(q3, V3, pn3, pc3)}
        variants['v34 + pooling'] = lists(q3, V3, *pool(pn3, pc3, V3, nb))
        variants['v34 + viewpoint'] = lists(q3, V3, pnv, pcv)
        variants['v34 + viewpoint + pooling'] = lists(q3, V3, *pool(pnv, pcv, V3, nb))
        print(f'--- seeds {seeds}', flush=True)
        for sp in ['leopard', 'hyena']:
            a = per_split(q0, v30, sp); r34 = per_split(q3, variants['v34'], sp)
            for name, res in variants.items():
                c = per_split(q3, res, sp); d = c - a; d34 = c - r34
                print(f'  {sp:8s} {name:28s} {c.mean():.4f}  vs v30 {d.mean():+.4f} ({(d > 0).sum()}/5)  vs v34 {d34.mean():+.4f} ({(d34 > 0).sum()}/5, worst {d34.min():+.4f})', flush=True)
