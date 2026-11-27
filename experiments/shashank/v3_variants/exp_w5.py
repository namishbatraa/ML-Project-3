"""Where does the main variant's validation gain come from? Split leopard changes vs v30 by type."""
from exp_w3 import *
if __name__ == '__main__':
    d = q[q.sp == 'leopard']
    for tag in ['012', '345']:
        pn, pc, pnw, pcw = pickle.load(open(WORK + f'oof_w2_{tag}.pkl', 'rb'))
        base = v30_rule(pn, pc); fo = full_order(pnw, prior_pc(pcw, .25))
        rows = []
        for i, t, w, s in zip(d.index, d.truth, d.w, d.split):
            a, b = base[i], fo[i]
            if a[0] != b[0]:
                ty = 'n->k' if a[0] == NEW else ('k->n' if b[0] == NEW else 'k->k')
            elif a != b: ty = 'rank2-5'
            else: continue
            rows.append((ty, s, w, ap(b, t) - ap(a, t), (ap(b, t) - ap(a, t)) * w))
        R = pd.DataFrame(rows, columns=['type', 'split', 'w', 'd', 'dw'])
        n = d.groupby('split').w.sum()
        print(f'--- seeds {tag}: per type, changes per split, test-mix MAP gain, unweighted gain, splits positive (test-mix)')
        for ty, g in R.groupby('type'):
            per = g.groupby('split').dw.sum() / n
            print(f'  {ty:8s} n/split {len(g)/5:6.1f}  d_mix {per.sum()/5:+.4f}  d_unw {g.groupby("split").d.sum().div(d.groupby("split").size()).sum()/5:+.4f}  pos {(per>0).sum()}/5  helped {(g.d>0).sum()} hurt {(g.d<0).sum()}')
