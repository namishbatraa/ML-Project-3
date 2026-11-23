"""v6 candidates: union over 5 similarity spaces + SIFT verification + all per-space similarities as features."""
from config import *
import numpy as np, pandas as pd
from common import *
from sift import match2, SIFT
from spaces import wccn, copula
from multiprocessing import Pool
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
Z=np.load(WORK+'Z1024tr.npy')
meta=pd.concat([tr.assign(split='tr'),te.assign(split='te',identity=None)],ignore_index=True)
VP=dict(zip(meta.id,meta.viewpoint.fillna('na')))
def side(v): return 'L' if 'left' in v else ('R' if 'right' in v else 'O')
NEW='new_individual'
NZ=15; NO=10; K=5; KDEEP=20; DEEP_RANK=5
def _m(p): return match2(*p)
def idmax(S,inv,n):
    M=np.full((S.shape[0],n),-9,np.float32)
    for j in range(n): M[:,j]=S[:,inv==j].max(1)
    return M
def build(q_ids,g_ids,g_lab,Xq,Xg,pool):
    ul,inv=np.unique(g_lab,return_inverse=True); nid=len(ul); cnt=np.bincount(inv)
    Q=Z[[pos[i] for i in q_ids]]; G=Z[[pos[i] for i in g_ids]]; S=Q@G.T
    a,b=wccn(Xg,Xq,g_lab); (Q1,G1),(Q2,G2)=copula(Xg,Xq,g_lab)
    sc=StandardScaler().fit(l2n(Xg)); mlp=MLPClassifier((512,),alpha=1e-3,max_iter=200,random_state=0,batch_size=128).fit(sc.transform(l2n(Xg)),g_lab)
    PM=mlp.predict_proba(sc.transform(l2n(Xq)))[:,np.searchsorted(mlp.classes_,ul)]
    SP={'sim':idmax(S,inv,nid),'s_wccn':idmax(b@a.T,inv,nid),'s_cop':idmax(Q2@G2.T,inv,nid),'s_copfull':idmax(Q1@G1.T,inv,nid),'mlp_p':PM}
    RK={k:np.argsort(np.argsort(-M,1),1) for k,M in SP.items()}          # rank of every identity in every space
    cent=np.zeros((nid,G.shape[1]),np.float32); np.add.at(cent,inv,G); cent=l2n(cent); SC=Q@cent.T
    SQ=Q@Q.T; np.fill_diagonal(SQ,-9); nb=np.argsort(-SQ,1)[:,:5]; top_id=SP['sim'].argmax(1); top_s=SP['sim'].max(1)
    cands=[];pairs=[]
    for i in range(len(Q)):
        cs=set(np.where(RK['sim'][i]<NZ)[0])
        for k in ['s_wccn','s_cop','s_copfull','mlp_p']: cs|=set(np.where(RK[k][i]<NO)[0])
        vq=side(VP[q_ids[i]])
        for j in cs:
            gi=np.where(inv==j)[0]
            deep=min(RK[k][i,j] for k in RK)<DEEP_RANK
            if deep:
                ss=np.array([side(VP[g_ids[x]])==vq and vq!='O' for x in gi]); best=gi[np.lexsort((-S[i,gi],~ss))][:KDEEP]
            else: best=gi[np.argsort(-S[i,gi])[:K]]
            best=best[np.argsort(-S[i,best])]
            for x in best: pairs.append((q_ids[i],g_ids[x]))
            cands.append((i,j,best))
    res=dict(zip(pairs,pool.map(_m,pairs,chunksize=64)))
    rows=[]
    for i,j,best in cands:
        qid=q_ids[i]; mm=[res[(qid,g_ids[x])] for x in best]; inl=[m[1] for m in mm]; good=[m[0] for m in mm]; scl=[m[2] for m in mm]
        vq=side(VP[qid]); vg=side(VP[g_ids[best[0]]]); sims=S[i,best]
        r=dict(qi=i,qid=qid,cand=ul[j],rank=RK['sim'][i,j],sim=sims[0],sim2=sims[1] if len(sims)>1 else -1,
               gap=SP['sim'][i].max()-SP['sim'][i,j],top1=SP['sim'][i].max(),top2=np.sort(SP['sim'][i])[-2],
               inl_max=max(inl),inl_sum=sum(inl),inl_first=inl[0],good_max=max(good),n_kp_q=len(SIFT[qid][0]),
               vp_same=int(vq==vg and vq!='O'),vp_opp=int({vq,vg}=={'L','R'}),ngal=cnt[j],
               scale_best=scl[int(np.argmax(inl))],inl_n8=sum(x>=8 for x in inl),n_checked=len(best),inl_top5img=max(inl[:5]),
               cent=SC[i,j],qq_max=SQ[i].max(),qq_nb_top=top_s[nb[i,0]],qq_gap=SQ[i].max()-SP['sim'][i].max(),
               qq_agree=float((np.clip(SQ[i,nb[i]],0,None)*(top_id[nb[i]]==j)).sum()),
               best_rank=min(RK[k][i,j] for k in RK))
        for k in ['s_wccn','s_cop','s_copfull','mlp_p']:
            r[k]=SP[k][i,j]; r[k+'_rk']=RK[k][i,j]; r[k+'_gap']=SP[k][i].max()-SP[k][i,j]
        rows.append(r)
    df=pd.DataFrame(rows); df=df.rename(columns={'mlp_p_rk':'mlp_rank'})
    g=df.groupby('qi')
    df['inl_q_max']=g.inl_max.transform('max'); df['inl_rank']=g.inl_max.rank(ascending=False,method='first')
    df['inl_frac']=df.inl_max/(df.inl_q_max+1)
    df['inl_second']=g.inl_max.transform(lambda s: np.sort(s.values)[-2] if len(s)>1 else 0)
    df['n_cands']=g.cand.transform('size')
    return df
