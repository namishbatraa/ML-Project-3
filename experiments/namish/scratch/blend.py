"""Blend real v13 ranking with scratch S3-pooled probabilities on Shashank's split queries.
score(x) = a * rr13(x) + (1-a) * P_scratch(x), rr13 = normalised 1/(rank+1) of v13's list.
a chosen on DEV splits, confirmed on HOLD-OUT splits (fixed earlier: hyena 73991,90131; leopard 73991,8881)."""
import warnings; warnings.filterwarnings('ignore')
import sys, glob, pickle, numpy as np, pandas as pd, lightgbm as lgb
sys.path.append('/home/claude/work')
from evalver import load, dists, rank5, SEEDS
from evalver3 import gfr
from v18_lib import pairs_features, weights, PFALL
from group_pool import pool as gpool, PP
from train_eval import fold_of, ident, ap
from sbase import D, NEW
HOLD={'hyena':['73991','90131'],'leopard':['73991','8881']}
CA,QA=load('s2','anc'); CA,QA=gfr(CA,QA,'anc'); pcS,pnS,pcA,pnA=pickle.load(open(f'{D}/s3_preds.pkl','rb'))
from evalver import conf_feats
Da=dists(CA,QA,pcA,pnA)
# S3 pooled on anchor: pair model by identity fold, trained on calibrated pairs (with S3 OOF distributions)
C,QS,Dk=pickle.load(open(f'{D}/s3_state.pkl','rb'))
Lc=pd.concat([pickle.load(open(f,'rb')) for f in glob.glob(f'{D}/scratch_qq_*.pkl')],ignore_index=True); Lc['split']=[f'cal|{s[:-1]}|{s[-1]}' for s in Lc.split]
L8=pd.concat([pickle.load(open(f,'rb')) for f in glob.glob(f'{D}/s2_c88qq_*.pkl')],ignore_index=True)
Lc=pd.concat([Lc[['a','b','inl','split']],L8[['a','b','inl','split']]],ignore_index=True); Lc,_,_=pairs_features(Lc,Dk); Lc['y']=[int(ident[a]==ident[b]) for a,b in zip(Lc.a,Lc.b)]
La=[]
for f in glob.glob(f'{D}/qq20S_*.pkl'):
    sp,s=f.split('_')[-2],f.split('_')[-1][:-4]; x=pickle.load(open(f,'rb')); x['split']=f'anc|{sp}|{s}'; La.append(x)
La=pd.concat(La,ignore_index=True); La=La[[(s,a) in Da and (s,b) in Da for s,a,b in zip(La.split,La.a,La.b)]]
La,Pqa,qia=pairs_features(La,Da)
fa=np.array([fold_of(ident[x]) for x in Lc.a]); fb=np.array([fold_of(ident[x]) for x in Lc.b]); fl=np.array([fold_of(ident[x]) for x in La.a]); p2=np.zeros(len(La))
for k in range(5):
    t=(fa!=k)&(fb!=k); e=fl==k
    p2[e]=np.mean([lgb.train(dict(PP,seed=s),lgb.Dataset(Lc.loc[t,PFALL],Lc.y[t]),300).predict(La.loc[e,PFALL]) for s in SEEDS],0)
La['p2']=p2; Qa=gpool(Pqa,weights(La,qia),0.5,1)
pickle.dump((Da,Qa,qia),open(f'{D}/s3_anchor_pooled.pkl','wb'))
qv=pickle.load(open(f'{D}/v13val.pkl','rb')); W=pickle.load(open(f'{D}/shiftw_A.pkl','rb'))
rows=[]
for i,r in qv.iterrows():
    k=(f'anc|{r.sp}|{r.split}',r.qid); base=list(r.v13) if r.sp=='leopard' else list(r.before)
    rr={x:1/(j+1) for j,x in enumerate(base)}; z=sum(rr.values()); rr={x:v/z for x,v in rr.items()}
    ps=Qa[qia[k]] if k in qia else Da[k]
    rows.append((r.sp,r.split,r.truth,base,rr,ps,W[i]))
R=pd.DataFrame(rows,columns=['sp','split','truth','base','rr','ps','w'])
def blend(rr,ps,a):
    keys=set(rr)|set(ps); return rank5({x:a*rr.get(x,0)+(1-a)*ps.get(x,0) for x in keys})
for sp in ['hyena','leopard']:
    d=R[R.sp==sp]; dev=~d.split.isin(HOLD[sp]); res={}
    base=np.array([ap(b,t) for b,t in zip(d.base,d.truth)]); scr=np.array([ap(rank5(p),t) for p,t in zip(d.ps,d.truth)])
    print(f'{sp}: v13 dev {np.average(base[dev],weights=d.w[dev]):.4f} hold {np.average(base[~dev],weights=d.w[~dev]):.4f} | scratch alone dev {np.average(scr[dev],weights=d.w[dev]):.4f}',flush=True)
    for a in [0.3,0.4,0.5,0.6,0.7,0.8,0.9]:
        x=np.array([ap(blend(rr,ps,a),t) for rr,ps,t in zip(d.rr,d.ps,d.truth)]); res[a]=x
        print(f'   a={a}: dev {np.average(x[dev]-base[dev],weights=d.w[dev]):+.4f} | hold {np.average(x[~dev]-base[~dev],weights=d.w[~dev]):+.4f}',flush=True)
    best=max(res,key=lambda a:np.average(res[a][dev]-base[dev],weights=d.w[dev]))
    per=pd.Series(res[best]-base).groupby(d.split.values).apply(lambda s:s.mean())
    print(f'   chosen on dev a={best} -> HOLD-OUT {np.average(res[best][~dev]-base[~dev],weights=d.w[~dev]):+.4f}; per-split (unweighted) {per.round(4).to_dict()}',flush=True)
pickle.dump(R,open(f'{D}/blend_rows.pkl','wb'))
