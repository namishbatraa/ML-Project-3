import warnings; warnings.filterwarnings('ignore')
import sys, pickle, numpy as np, pandas as pd
sys.path.append('/home/claude/work')
from evalver import load, dists, rank5
from evalver3 import gfr
from sbase import D, NEW
pcS,pnS,pcA,pnA=pickle.load(open(f'{D}/s3_preds.pkl','rb'))
C,QS,Dk=pickle.load(open(f'{D}/s3_state.pkl','rb'))
CA,QA=load('s2','anc'); CA,QA=gfr(CA,QA,'anc'); Da=dists(CA,QA,pcA,pnA)
qv=pickle.load(open(f'{D}/v13val.pkl','rb'))
def breakdown(Q,Dd,label):
    for sp in ['hyena','leopard']:
        d=Q[(Q.sp==sp)&(Q.truth!=NEW)]; cnt={'correct':0,'true #1 known but NEW above it':0,'true ranked 2-5 among known':0,'true below 5 / not in list':0}
        for s,x,t in zip(d.split,d.qid,d.truth):
            dd=Dd[(s,x)]; known=sorted([k for k in dd if k!=NEW],key=lambda k:-dd[k]); r=rank5(dd)
            if r[0]==t: cnt['correct']+=1
            elif known and known[0]==t: cnt['true #1 known but NEW above it']+=1
            elif t in known[:5]: cnt['true ranked 2-5 among known']+=1
            else: cnt['true below 5 / not in list']+=1
        n=len(d); print(f'{label} {sp:8s} known n={n}: '+' | '.join(f'{k} {v/n:.3f}' for k,v in cnt.items()))
breakdown(QS[QS.split.str.startswith('cal')],Dk,'calibrated')
breakdown(QA,Da,'anchor    ')
# Shashank on anchor
for sp in ['hyena','leopard']:
    d=qv[(qv.sp==sp)&(qv.truth!=NEW)]
    print(f'Shashank anchor {sp}: correct {np.mean([b[0]==t for b,t in zip(d.before,d.truth)]):.3f} | new first {np.mean([b[0]==NEW for b in d.before]):.3f} | true in his top-5 {np.mean([t in b[:5] for b,t in zip(d.before,d.truth)]):.3f}')
