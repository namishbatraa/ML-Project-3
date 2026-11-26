"""Blend real v13 with S15 (scratch, trained incl. Shashank-style splits; leak-free OOF on his queries).
score = a * rr13 + (1-a) * P_S15; a chosen on DEV splits, confirmed on HOLD-OUT splits (fixed earlier)."""
import warnings; warnings.filterwarnings('ignore')
import sys, pickle, numpy as np, pandas as pd
sys.path.append('/home/claude/work')
from evalver import rank5
from train_eval import ap
from sbase import D, NEW
HOLD={'hyena':['73991','90131'],'leopard':['73991','8881']}
_,_,D2=pickle.load(open(f'{D}/pa_s15_s2.pkl','rb'))
qv=pickle.load(open(f'{D}/v13val.pkl','rb')); W=pickle.load(open(f'{D}/shiftw_A.pkl','rb'))
rows=[]
for i,r in qv.iterrows():
    k=(f'anc|{r.sp}|{r.split}',r.qid); base=list(r.v13) if r.sp=='leopard' else list(r.before)
    rr={x:1/(j+1) for j,x in enumerate(base)}; z=sum(rr.values()); rr={x:v/z for x,v in rr.items()}
    rows.append((r.sp,r.split,r.truth,base,rr,D2[k],W[i]))
R=pd.DataFrame(rows,columns=['sp','split','truth','base','rr','ps','w'])
bl=lambda rr,ps,a:rank5({x:a*rr.get(x,0)+(1-a)*ps.get(x,0) for x in set(rr)|set(ps)})
tot={}
for sp in ['hyena','leopard']:
    d=R[R.sp==sp]; dev=~d.split.isin(HOLD[sp]).values; w=d.w.values
    base=np.array([ap(b,t) for b,t in zip(d.base,d.truth)]); scr=np.array([ap(rank5(p),t) for p,t in zip(d.ps,d.truth)])
    print(f'{sp}: v13 dev {np.average(base[dev],weights=w[dev]):.4f} hold {np.average(base[~dev],weights=w[~dev]):.4f} | S15 alone dev {np.average(scr[dev],weights=w[dev]):.4f} hold {np.average(scr[~dev],weights=w[~dev]):.4f}',flush=True)
    res={}
    for a in [0.3,0.4,0.5,0.6,0.7,0.8]:
        x=np.array([ap(bl(rr,ps,a),t) for rr,ps,t in zip(d.rr,d.ps,d.truth)]); res[a]=x
        print(f'   a={a}: dev {np.average(x[dev]-base[dev],weights=w[dev]):+.4f} | hold {np.average(x[~dev]-base[~dev],weights=w[~dev]):+.4f}',flush=True)
    best=max(res,key=lambda a:np.average(res[a][dev]-base[dev],weights=w[dev])); x=res[best]
    per={s:np.average(x[d.split.values==s]-base[d.split.values==s],weights=w[d.split.values==s]) for s in sorted(d.split.unique())}
    print(f'   chosen on dev a={best} -> HOLD-OUT {np.average(x[~dev]-base[~dev],weights=w[~dev]):+.4f} | all splits {np.average(x-base,weights=w):+.4f} | per split {dict((k,round(v,4)) for k,v in per.items())}',flush=True)
    tot[sp]=(best,np.average(x-base,weights=w))
print('combined gain over real v13 (all splits, test mix):',round((tot['hyena'][1]*1217+tot['leopard'][1]*1574)/2791,4))
