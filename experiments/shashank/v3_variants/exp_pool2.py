from exp_w6 import *
from exp_smooth import links_val, smooth
L = links_val()
for tag in ['012', '345']:
    pn, pc, pnw, pcw = pickle.load(open(WORK + f'oof_w2_{tag}.pkl', 'rb'))
    base = v30_rule(pn, pc); print(f'--- seeds {tag}', flush=True)
    for T, G, a in [(15, 0.5, 0.3), (15, 0.5, 0.5), (15, 0.5, 0.7), (8, 0.45, 0.5), (20, 0.55, 0.5)]:
        pn2, pc2 = smooth(pn, pc, V, L, T, G, a)
        show(f'pool T={T} G={G} a={a}', v30_rule(pn2, pc2), base)
    show('v4b narrow (prior 0)', narrow(base, full_order(pnw, pcw)), base)
    pn2, pc2 = smooth(pn, pc, V, L, 15, 0.5, 0.5); pw2, cw2 = smooth(pnw, pcw, V, L, 15, 0.5, 0.5)
    bp = v30_rule(pn2, pc2)
    show('pool + v4b narrow', narrow(bp, full_order(pw2, cw2)), base)
