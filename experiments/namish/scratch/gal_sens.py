"""Gallery-size sensitivity: same calibrated queries, gallery randomly cut to 55% of the catalogue (Shashank's
level) vs the usual ~70%. Scored with the S2 fold models (each query by the model that never saw its identity)."""
import warnings; warnings.filterwarnings('ignore')
import sys, pickle, numpy as np, pandas as pd, lightgbm as lgb
from multiprocessing import Pool
sys.path.append('/home/claude/work')
from model2 import build2, save_cache, CFS2, QFS2
from evalver import load, fit_predict, dists, rank5, PC, NR, SEEDS, conf_feats, N_TEST
from train_eval import fold_of, ident, ap
from sbase import D, NEW, tr
if __name__=='__main__':
    pool=Pool(2); C,Q=load('s2','cal'); rows=[]
    for sp,seed in [('hyena','1'),('hyena','2'),('leopard','1'),('leopard','2')]:
        _,Qd,gi,gl=pickle.load(open(f'{D}/scratch_split_{sp}_{seed}.pkl','rb'))
        n_cat=(tr.species==sp).sum(); keep=int(0.55*n_cat); rng=np.random.default_rng(int(seed))
        # keep >=1 photo per gallery identity, then random fill to 55% of the catalogue
        df=pd.DataFrame({'g':gi,'l':gl}); first=df.groupby('l').head(1); rest=df.drop(first.index).sample(frac=1,random_state=int(seed))
        sub=pd.concat([first,rest.head(max(keep-len(first),0))])
        Cx,Qx=build2(Qd.qid.values,sub.g.values,sub.l.values,pool); t=Qd.truth.values; Cx['truth']=t[Cx.q.values]; Qx['truth']=t; Cx['y']=(Cx.cand==Cx.truth).astype(int)
        Cx['split']=Qx['split']=f'g55|{sp}|{seed}'; Cx['leo']=Qx['leo']=float(sp=='leopard'); Cx['sp']=Qx['sp']=sp
        Cx['fold']=[fold_of(ident[x]) for x in Cx.qid]; Qx['fold']=[fold_of(ident[x]) for x in Qx.qid]
        rows.append((Cx,Qx,len(gi)/n_cat,len(sub)/n_cat)); save_cache(); print('built',sp,seed,flush=True)
    CA=pd.concat([r[0] for r in rows],ignore_index=True); QA=pd.concat([r[1] for r in rows],ignore_index=True)
    pc,pn,pcA,pnA,Q2,QA2=fit_predict(C,Q,CFS2+['leo'],QFS2,CA,QA)
    Dc=dists(C,Q,pc,pn); Da=dists(CA,QA,pcA,pnA)
    for (Cx,Qx,f70,f55) in rows:
        s=Qx.split.iloc[0]; sp,seed=s.split('|')[1],s.split('|')[2]; k70=f'cal|{sp}|{seed}'
        m70=Q.split==k70; a70=np.mean([ap(rank5(Dc[(k70,x)]),t) for x,t in zip(Q.qid[m70],Q.truth[m70])])
        a55=np.mean([ap(rank5(Da[(s,x)]),t) for x,t in zip(Qx.qid,Qx.truth)])
        nf70=np.mean([rank5(Dc[(k70,x)])[0]==NEW for x in Q.qid[m70]]); nf55=np.mean([rank5(Da[(s,x)])[0]==NEW for x in Qx.qid])
        print(f'{sp} split {seed}: gallery {f70:.0%} -> MAP {a70:.4f} (new-first {nf70:.3f}) | gallery {f55:.0%} -> MAP {a55:.4f} (new-first {nf55:.3f}) | true new {np.mean(Qx.truth==NEW):.3f}',flush=True)
