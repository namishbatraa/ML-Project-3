"""Shift-robust variants of S4 (drop features inflated by same-sighting near-duplicates), judged by the
test-like weighted MAP (no pooling) on calibrated splits, plus unweighted and anchor."""
import warnings; warnings.filterwarnings('ignore')
import sys, pickle, numpy as np, pandas as pd
sys.path.append('/home/claude/work')
from evalver import load, fit_predict, dists, rank5, report_anchor
from model3 import CFS4, QFS4
from train_eval import ap
from sbase import D, NEW
W=pickle.load(open(f'{D}/s4_testlike_w.pkl','rb'))
C7,Q7=load('s4','cal'); C8,Q8=load('s4','c88'); CA,QA=load('s4','anc')
C=pd.concat([C7,C8],ignore_index=True); Q=pd.concat([Q7,Q8],ignore_index=True)
qv=pickle.load(open(f'{D}/v13val.pkl','rb')); WA=pickle.load(open(f'{D}/shiftw_A.pkl','rb'))
MLPc=['m_prob','m_gap','rk_m']; MLPq=['m1','m_gap12']
variants={'S4 (all features)':([],[]),'R1: no MLP features':(MLPc,MLPq),'R2: R1 + no PLDA gap':(MLPc,MLPq+['p_gap12']),'R3: no MLP in novelty only':([],MLPq)}
for name,(dc,dq) in variants.items():
    CF=[c for c in CFS4 if c not in dc]+['leo','gfrac']; QF=[c for c in QFS4 if c not in dq]+['gfrac']
    pc,pn,pcA,pnA,QS,QAS=fit_predict(C,Q,CF,QF,CA,QA); Dk=dists(C,QS,pc,pn)
    a=np.array([ap(rank5(Dk[(s,x)]),t) for s,x,t in zip(QS.split,QS.qid,QS.truth)]); o={}
    for sp in ['hyena','leopard']:
        m=(QS.sp==sp).values; o[sp]=(a[m].mean(),np.average(a[m],weights=W[m]))
    comb=lambda i:(o['hyena'][i]*1217+o['leopard'][i]*1574)/2791
    print(f'{name:28s} unweighted {comb(0):.4f} | test-like weighted hy {o["hyena"][1]:.4f} leo {o["leopard"][1]:.4f} comb {comb(1):.4f}',flush=True)
    report_anchor(name[:12],QAS,{k:rank5(v) for k,v in dists(CA,QAS,pcA,pnA).items()},qv,WA)
    pickle.dump((pc,pn,pcA,pnA),open(f'{D}/robust_{name[:2]}_preds.pkl','wb'))
