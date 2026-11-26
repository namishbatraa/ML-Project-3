import warnings; warnings.filterwarnings('ignore')
import sys, pickle, numpy as np, pandas as pd
sys.path.append('/home/claude/work')
from evalver import load, dists, rank5
from evalver3 import gfr
from sbase import D, NEW
pcS,pnS,pcA,pnA=pickle.load(open(f'{D}/s3_preds.pkl','rb'))
CA,QA=load('s2','anc'); CA,QA=gfr(CA,QA,'anc'); CA=CA.assign(pc=pcA); Da=dists(CA,QA,pcA,pnA)
T=CA[CA.y==1].set_index(['split','qid'])
for sp in ['hyena','leopard']:
    d=QA[(QA.sp==sp)&(QA.truth!=NEW)]; rows=[]
    for s,x,t in zip(d.split,d.qid,d.truth):
        dd=Da[(s,x)]; known=sorted([k for k in dd if k!=NEW],key=lambda k:-dd[k])
        if t in known[:5]: continue
        if (s,x) not in T.index: rows.append(('not in candidates',np.nan,np.nan,np.nan)); continue
        r=T.loc[(s,x)]; rows.append(('in list',r.crank,r.rk_w,r.s_max))
    M=pd.DataFrame(rows,columns=['where','crank','rk_w','s_max'])
    print(f'{sp}: missed known {len(M)} of {len(d)} | not in candidates {np.mean(M["where"]=="not in candidates"):.2f}')
    m=M[M["where"]=="in list"]
    print('   candidate-list position of the true animal:',pd.cut(m.crank,[-1,4,9,14,19,60]).value_counts(normalize=True).sort_index().round(2).to_dict())
    print('   whitened-cosine rank:',pd.cut(m.rk_w,[-1,4,9,19,49,1000]).value_counts(normalize=True).sort_index().round(2).to_dict())
    print(f'   SIFT-checked {m.s_max.notna().mean():.2f}; of those, inliers>=8: {np.mean(m.s_max.dropna()>=8):.2f}')
