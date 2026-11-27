"""Narrowed variant: v30 + the full-order list only where it rescues a known animal (new->known first answer) or
keeps the first answer (ranks 2-5); v30 elsewhere. Per-split check on both metrics."""
from exp_w3 import *


def narrow(base, fo):
    out = {}
    for i in q.index:
        a, b = base[i], fo[i]
        if q.at[i, 'sp'] != 'leopard': out[i] = a; continue
        keep = (a[0] == b[0]) or (a[0] == NEW and b[0] != NEW)
        out[i] = b if keep else a
    return out


if __name__ == '__main__':
    for tag in ['012', '345']:
        pn, pc, pnw, pcw = pickle.load(open(WORK + f'oof_w2_{tag}.pkl', 'rb'))
        base = v30_rule(pn, pc); print(f'--- seeds {tag}', flush=True)
        for a in [0.25, 0.0]:
            show(f'narrow, prior {a}', narrow(base, full_order(pnw, prior_pc(pcw, a))), base)
