import warnings; warnings.filterwarnings('ignore')
import pickle, glob, os, numpy as np, pandas as pd, lightgbm as lgb
from multiprocessing import Pool
from common import *
from tune import *
from oof import P, lists
from pipeline7 import F1, LF, GF, stage2_feats
from leakfree import oof_id
from fusion import his_table, attach, SHF
import qq
PP=dict(P,num_leaves=63,min_data_in_leaf=80,num_threads=2); R=800
FID=pd.concat([tr,te],ignore_index=True).id.values
def ap(p,t): return next((1/(k+1) for k,x in enumerate(p[:5]) if x==t),0)
if __name__=='__main__':
    files=sorted(glob.glob('/home/claude/data/valS_'+os.environ.get('SPF','')+'*.pkl'))
    Vs=[];Qs={};miss=0;links=[]
    pool=Pool(2)
    for f in files:
        sp,seed=f.split('_')[1],f.split('_')[2][:-4]
        V=pickle.load(open(f,'rb')); H,Q=his_table(sp,seed,FID); V,m=attach(V,H,Q); miss+=m; Vs.append(V); Qs[(sp,seed)]=Q
        lf=f'/home/claude/data/qqS_{sp}_{seed}.pkl'
        if not os.path.exists(lf):
            L=qq.links(V.drop_duplicates('qid').qid.values,pool); L['seed']=f'S{seed}'; pickle.dump(L,open(lf,'wb'))
        links.append(pickle.load(open(lf,'rb')))
    V=pd.concat(Vs,ignore_index=True); V['is_hy']=(V.sp=='hyena').astype(int); L=pd.concat(links)
    fc=V.select_dtypes('float64').columns; V[fc]=V[fc].astype('float32')
    print('pools',len(files),'queries',V.qi.nunique(),'his top-5 cands we lacked:',miss,flush=True)
    # his own ranking, scored directly
    tq=V.drop_duplicates('qi').set_index(['seed','qid']).truth
    his=[]
    for (sp,seed),Q in Qs.items():
        for qid,b in zip(Q.qid,Q.sh_before): his.append((sp,ap(list(b),tq.loc[(f'S{seed}',qid)])))
    his=pd.DataFrame(his,columns=['sp','ap'])
    print(f"Shashank's model alone        all {his.ap.mean():.4f}   hyena {his[his.sp=='hyena'].ap.mean():.4f}  leopard {his[his.sp=='leopard'].ap.mean():.4f}",flush=True)
    def score(name,p):
        C,T,truth,sp=lists(V,p); s,(a,b)=tune_new(C,T,truth); P_=build_preds(C,T,a,b)
        aps=np.array([ap(x,t) for x,t in zip(P_,truth)])
        print(f'{name:30s} all {aps.mean():.4f}   hyena {aps[sp=="hyena"].mean():.4f}  leopard {aps[sp=="leopard"].mean():.4f}   (a={a:.2f},b={b:.2f})',flush=True)
    for name,F in [('our model (his splits)',F1),('fusion: ours + his',F1+SHF)]:
        p1=oof_id(V,F,PP,R); score(name+' stage1',p1)
        V2=stage2_feats(V,p1,L,['seed'],['seed','sp'])
        p2=oof_id(V2,F+LF+GF,PP,R); score(name+' stage2',p2)
        pickle.dump((V2,p2),open(f'/home/claude/data/fusion_{"ours" if F==F1 else "fused"}.pkl','wb'))
