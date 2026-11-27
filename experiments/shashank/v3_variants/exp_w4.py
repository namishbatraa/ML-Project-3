from exp_w3 import *
if __name__ == '__main__':
    for tag in ['012', '345']:
        pn, pc, pnw, pcw = pickle.load(open(WORK + f'oof_w2_{tag}.pkl', 'rb'))
        base = v30_rule(pn, pc); print(f'--- seeds {tag}', flush=True)
        for a, kn_ in [(0.25, 1.0), (0.5, 1.0), (0.0, 1.0), (0.25, 0.85), (0.25, 1.15)]:
            fo = full_order(pnw, prior_pc(pcw, a), k_new=kn_)
            show(f'E prior {a} k_new {kn_}', {i: (fo[i] if q.at[i, 'sp'] == 'leopard' else base[i]) for i in q.index}, base)
        fo = full_order(pn, prior_pc(pc, .25))
        show('E unweighted models, prior .25', {i: (fo[i] if q.at[i, 'sp'] == 'leopard' else base[i]) for i in q.index}, base)
