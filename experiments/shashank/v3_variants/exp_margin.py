from exp_w6 import *
from exp_smooth import links_val, smooth
L = links_val()
def top_known(pn, pc):
    Vv = V.assign(pc=pc); out = {}
    for qi, g in Vv.groupby('qi'):
        s = g.pc.values; s = s / max(s.sum(), 1.); out[qi] = (1 - pn[qi]) * s.max() - pn[qi] if len(s) else -1
    return out
def narrow_m(base, fo, gap, m):
    out = {}
    for i in q.index:
        a, b = base[i], fo[i]
        if q.at[i, 'sp'] != 'leopard': out[i] = a; continue
        keep = (a[0] == b[0]) or (a[0] == NEW and b[0] != NEW and gap[i] > m)
        out[i] = b if keep else a
    return out
for tag in ['012', '345']:
    pn, pc, pnw, pcw = pickle.load(open(WORK + f'oof_w2_{tag}.pkl', 'rb'))
    base = v30_rule(pn, pc); print(f'--- seeds {tag}')
    pn2, pc2 = smooth(pn, pc, V, L, 15, 0.5, 0.5); pw2, cw2 = smooth(pnw, pcw, V, L, 15, 0.5, 0.5)
    bp = v30_rule(pn2, pc2); fo = full_order(pw2, cw2); gap = top_known(pw2, cw2)
    pickle.dump(gap, open(WORK + f'gap_{tag}.pkl', 'wb'))
    for m in [0.0, 0.05, 0.1, 0.2]:
        r = narrow_m(bp, fo, gap, m)
        d = q[q.sp == 'leopard']; n2k = [i for i in d.index if bp[i][0] == NEW and r[i][0] != NEW]
        print(f'margin {m}: rescues {len(n2k)} ({len(n2k)/len(d):.3f}), right {np.mean([r[i][0] == q.at[i, "truth"] for i in n2k]):.2f}, truth new {np.mean([q.at[i, "truth"] == NEW for i in n2k]):.2f}')
        show(f'  pool + narrow, rescue margin {m}', r, base)
