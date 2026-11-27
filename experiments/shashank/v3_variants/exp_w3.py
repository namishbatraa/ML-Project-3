"""Further leopard variants on the cached 3-seed OOF probabilities (exp_w2.py), scored under the test mix."""
from exp_w import *


def full_order(pn, pc, k_new=1.0):
    """expected-AP optimal list: new_individual with P(new), each candidate with (1-P(new)) * P(c|known)."""
    Vv = V.assign(pc=pc); out = {}
    for qi, g in Vv.groupby('qi'):
        s = g.pc.values; s = s / max(s.sum(), 1.); p = pn[qi] * k_new
        items = [(p, NEW)] + list(zip((1 - pn[qi]) * s, g.cand.values))
        items.sort(key=lambda x: -x[0]); lst = list(dict.fromkeys(x for _, x in items))
        b = [x for x in q.at[qi, 'before'] if x not in lst]
        out[qi] = (lst + b)[:5]
    return out


if __name__ == '__main__':
    for tag in ['012', '345']:
        pn, pc, pnw, pcw = pickle.load(open(WORK + f'oof_w2_{tag}.pkl', 'rb'))
        base = v30_rule(pn, pc)
        print(f'--- seeds {tag}', flush=True)
        show('C new-first + prior .25', v30_rule(pnw, prior_pc(pcw, .25), new_first=True), base)
        for a in [0.1, 0.5]:
            show(f'C with prior {a}', v30_rule(pnw, prior_pc(pcw, a), new_first=True), base)
        show('C margin 0.03', v30_rule(pnw, prior_pc(pcw, .25), new_first=True, margin=0.03), base)
        show('C margin 0.08', v30_rule(pnw, prior_pc(pcw, .25), new_first=True, margin=0.08), base)
        fo = full_order(pnw, prior_pc(pcw, .25))
        show('E full posterior order (w, prior .25)', {i: (fo[i] if q.at[i, 'sp'] == 'leopard' else base[i]) for i in q.index}, base)
