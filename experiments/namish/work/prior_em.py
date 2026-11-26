"""Label-free estimate of the test new-individual rate: EM prior-shift adjustment (Saerens et al. 2002)
of the P(new) model, checked first on validation splits where the truth is known."""
import pickle, numpy as np, pandas as pd
q,qt=pickle.load(open('/home/claude/data/diag_pn.pkl','rb')); w=pickle.load(open('/home/claude/data/shiftw_A.pkl','rb'))
def em(p,pi_s,it=200):
    pt=pi_s
    for _ in range(it):
        a=pt/pi_s*p; b=(1-pt)/(1-pi_s)*(1-p); pt=np.mean(a/(a+b))
    return pt
for sp in ['hyena','leopard']:
    a=q[q.sp==sp]; b=qt[qt.sp==sp]; pi_s=(a.truth=='new_individual').mean()
    print(f'\n{sp}: train-side new rate {pi_s:.3f} | mean P(new) val {a.pn.mean():.3f} test {b.pn.mean():.3f} | EM test estimate {em(b.pn.clip(1e-4,1-1e-4).values,pi_s):.3f}')
    for s,g in a.groupby('split'):   # sanity: does EM recover each split's true rate from the other splits' prior?
        print(f'   split {s}: true {(g.truth=="new_individual").mean():.3f}  mean P {g.pn.mean():.3f}  EM {em(g.pn.clip(1e-4,1-1e-4).values,pi_s):.3f}')
    print(f'   weighted true rate (test-like val) {np.average(a.truth=="new_individual",weights=w[a.index]):.3f}')
