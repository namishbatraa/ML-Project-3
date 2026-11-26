import warnings; warnings.filterwarnings('ignore')
import sys, pickle, numpy as np, pandas as pd
sys.path.append('/home/claude/work')
import pipeline_s8 as P8
from evalver import rank5, report_anchor
from sbase import D
_,_,A10,A10a=pickle.load(open(f'{D}/pipe_s10_s2.pkl','rb')); _,_,A12,A12a=pickle.load(open(f'{D}/pipe_s12_s2.pkl','rb'))
Q,QA,_,_,WW=pickle.load(open(f'{D}/pipe_s10_s1.pkl','rb')); P8.WW=WW
W0=pickle.load(open(f'{D}/s4_testlike_w.pkl','rb')); qv=pickle.load(open(f'{D}/v13val.pkl','rb')); WA=pickle.load(open(f'{D}/shiftw_A.pkl','rb'))
avg=lambda a,b:{x:0.5*a.get(x,0)+0.5*b.get(x,0) for x in set(a)|set(b)}
E={k:avg(A10[k],A12[k]) for k in A10}; EA={k:avg(A10a[k],A12a[k]) for k in A10a}
P8.report('S10+S12 ensemble',Q,E,W0,qv,WA,QA,EA)
pickle.dump((E,EA),open(f'{D}/ens_s10s12.pkl','wb'))
