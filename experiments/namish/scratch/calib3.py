import warnings; warnings.filterwarnings('ignore')
from calib2 import *
if __name__=='__main__':
    Zw=whitened(); pool=Pool(2); rng=np.random.default_rng(0); TS={}
    for sp in ['hyena','leopard']:
        g=tr[tr.species==sp].id.values; g70=g[rng.random(len(g))<0.70]; TS[sp]=query_stats_sift(te[te.species==sp].id.values,g70,Zw,pool)
    for sp,(T,pi) in {'hyena':(60,0.25),'leopard':(30,0.5)}.items():
        sid=sightings(T,9); a=[]; nf=[]
        for seed in [1,2,3]:
            qi,truth,gi,gl=make_split(sp,seed,sid,pi=pi); s=query_stats_sift(qi,gi,Zw,pool); a.append(adv(s,TS[sp])); nf.append(np.mean(truth==NEW))
            assert len(set(qi))==len(qi)
        print(f'{sp} T {T} pi {pi}: adversary AUC {np.mean(a):.3f} (per seed {np.round(a,3).tolist()}) new frac {np.mean(nf):.2f}',flush=True)
