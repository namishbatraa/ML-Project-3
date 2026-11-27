"""Robustness check of the test-mix variants with 3-seed averaging (as in production), on seeds 0-2 and fresh 3-5."""
from exp_w import *

if __name__ == '__main__':
    for seeds in ([0, 1, 2], [3, 4, 5]):
        pn, pc = oof(P_V30, seeds=seeds)
        pnw, pcw = oof(P_V30, weighted=True, seeds=seeds)
        pickle.dump((pn, pc, pnw, pcw), open(WORK + f'oof_w2_{"".join(map(str, seeds))}.pkl', 'wb'))
        base = v30_rule(pn, pc)
        print(f'--- seeds {seeds}', flush=True)
        show('v30', base)
        show('A v30w', v30_rule(pnw, pcw), base)
        show('B v30w + new-first', v30_rule(pnw, pcw, new_first=True), base)
        show('C v30w + new-first + prior .25', v30_rule(pnw, prior_pc(pcw, .25), new_first=True), base)
        show('D v30w + prior .25', v30_rule(pnw, prior_pc(pcw, .25)), base)
