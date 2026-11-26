import warnings; warnings.filterwarnings('ignore')
from exp_decision4 import *
V,q,_,_=tables('C',L20,True); pn,pc=pickle.load(open('/home/claude/data/dec4_pred_C_reg.pkl','rb'))
res=decide(q,V,dict(zip(q.index,pn)),pc,0.05)
h=q[q.sp=='hyena']; ch=[qi for qi in h.index if res[qi]!=list(h.at[qi,'before'])]
print('val hyena queries',len(h),'changed',len(ch),f'{len(ch)/len(h):.3%}')
sub=[(q.at[i,'before'][0]==NEW, res[i][0]==NEW) for i in ch]
print(' new->known',sum(a and not b for a,b in sub),' known->new',sum(b and not a for a,b in sub))
g=pd.Series({i:ap(res[i],q.at[i,'truth'])-ap(q.at[i,'before'],q.at[i,'truth']) for i in ch})
print(' changed rows: helped',(g>0).sum(),'hurt',(g<0).sum(),'net AP',round(g.sum(),2))
