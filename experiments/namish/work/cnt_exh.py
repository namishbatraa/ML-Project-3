import warnings; warnings.filterwarnings('ignore')
from exp_decision4 import *
from common import te
V,q,_,_=tables('A',L6,False); pn,pc=pickle.load(open('/home/claude/data/dec4_pred_A_std.pkl','rb'))
res=decide(q,V,dict(zip(q.index,pn)),pc,0.05)
q['v13']=[res[i] for i in q.index]
L=q[q.sp=='leopard']; nf=L[[r[0]==NEW for r in L.v13]]
print('val leopards',len(L),'v13 says new first',len(nf),' of which truly new',(nf.truth==NEW).mean().round(3))
pickle.dump(q[['split','qid','sp','truth','before','v13']],open('/home/claude/data/v13val.pkl','wb'))
v13=pd.read_csv('/mnt/user-data/outputs/submission_v13.csv'); v13['sp']=te.species.values
t=v13[(v13.sp=='leopard')&v13.predictions.str.startswith(NEW)]; print('test leopards new-first',len(t))
