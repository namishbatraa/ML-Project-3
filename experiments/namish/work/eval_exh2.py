import warnings; warnings.filterwarnings('ignore')
import pickle, numpy as np, pandas as pd
NEW='new_individual'
q=pickle.load(open('/home/claude/data/v13val.pkl','rb')); w=pickle.load(open('/home/claude/data/shiftw_A.pkl','rb'))
D=pickle.load(open('/home/claude/data/exh2_val.pkl','rb'))
def ap(p,t): return next((1/(k+1) for k,x in enumerate(p[:5]) if x==t),0)
rows=[]
for qi,per in D.items():
    r=q.loc[qi]; top,ti=per.index[0],per.values[0]; sec=per.values[1] if len(per)>1 else 0
    fire=(ti>=8)and(sec*3<=ti)
    new=[top,NEW]+[x for x in r.v13 if x not in (top,NEW)] if fire else list(r.v13)
    rows.append(dict(qi=qi,truth=r.truth,fire=fire,top=top,ti=ti,old=ap(r.v13,r.truth),new=ap(new[:5],r.truth),w=w[qi]))
R=pd.DataFrame(rows); f=R[R.fire]
print('sampled',len(R),'fires',len(f),'| correct animal',(f.top==f.truth).sum(),' truly new',(f.truth==NEW).sum(),' wrong known',((f.top!=f.truth)&(f.truth!=NEW)).sum())
d=R.new-R.old; print('mean AP change per sampled query',round(d.mean(),4),' weighted',round(np.average(d,weights=R.w),4))
print('implied overall test gain (504 new-first test leopards / 2791):',round(d.mean()*504/2791,4))
