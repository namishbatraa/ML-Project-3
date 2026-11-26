"""If the test new rate were X (validation rate pi), how much does a Bayes prior-shift of P(new) gain over v13?
Simulated by re-weighting validation queries: new ones by X/pi, known ones by (1-X)/(1-pi)."""
import warnings; warnings.filterwarnings('ignore')
from exp_w import *
VA,qA,_,_=tables('A',L6,False); pn,pc=pickle.load(open('/home/claude/data/dec4_pred_A_std.pkl','rb'))
def shift(p,r): a=r*p; return a/(a+(1-p))
base=decide(qA,VA,dict(zip(qA.index,pn)),pc,0.05); b=pd.Series([ap(base[i],t) for i,t in zip(qA.index,qA.truth)],index=qA.index)
isnew=(qA.truth==NEW).values
cache={}
for X in [0.15,0.20,0.25,0.30,0.35,0.40]:
    line=f'X={X:.2f}:'
    for sp in ['hyena','leopard']:
        m=(qA.sp==sp).values; pi=isnew[m].mean(); wt=np.where(isnew,X/pi,(1-X)/(1-pi))*W.reindex(qA.index).values
        odds=(X/(1-X))/(pi/(1-pi))
        if (sp,odds) not in cache:
            r=decide(qA,VA,dict(zip(qA.index,shift(pn,odds))),pc,0.05); cache[(sp,odds)]=pd.Series([ap(r[i],t) for i,t in zip(qA.index,qA.truth)],index=qA.index)
        a=cache[(sp,odds)]
        line+=f'  {sp} v13 {np.average(b[m],weights=wt[m]):.4f} recal {np.average(a[m],weights=wt[m]):.4f} ({np.average(a[m]-b[m],weights=wt[m]):+.4f})'
    print(line,flush=True)
