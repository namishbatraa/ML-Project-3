import warnings; warnings.filterwarnings('ignore')
from exp_w import *
VA,qA,_,_=tables('A',L6,False); pa,pca=pickle.load(open('/home/claude/data/dec4_pred_A_std.pkl','rb'))
r13=decide(qA,VA,dict(zip(qA.index,pa)),pca,0.05); ref=pd.Series([ap(r13[i],t) for i,t in zip(qA.index,qA.truth)],index=qA.index)
for n,t in [('A','reg'),('C','std'),('C','reg')]:
    V,q,_,_=tables(n,L6 if n=='A' else L20,n=='C'); pn,pc=pickle.load(open(f'/home/claude/data/dec4_pred_{n}_{t}.pkl','rb'))
    out,_=evalw(q,V,pn,pc,ref.reindex(q.index))
    for sp,(wg,ug,k,worst) in out.items(): print(f'{n}-{t} {sp:8s} weighted {wg:+.4f} unweighted {ug:+.4f} splits {k}/5 worst {worst:+.4f}')
