"""Cross-fit pairwise rankings from gallery residuals of raw descriptor amplitude and shape."""
import argparse
import json
from pathlib import Path
import zlib

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from identity_likelihood import viewpoint_groups
from sift_query_links import catalog_split
from v8_evaluation import SUBMITTED, check_official, paired, v7_reference
from wildlife import ROOT, load, normalize

NEW='new_individual'
STRESS={73991,69761,8881}


def signatures(x):
    high=x-np.mean(x,axis=1,keepdims=True)
    var=np.maximum(np.mean(high**2,axis=1),1.e-8)
    quant=np.quantile(x,[.02,.10,.50,.85,.97,.995],axis=1).T
    return np.column_stack([np.log(np.linalg.norm(x,axis=1)),x.mean(1),np.log(var),
                            (x<0).mean(1),np.mean(high**3,axis=1)/var**1.5,quant])


def whiten(g,q):
    mu=g.mean(0)
    sigma=np.cov(g,rowvar=False)
    d,v=np.linalg.eigh(sigma)
    rotate=v/np.sqrt(.2*d.mean()+np.maximum(d,0))
    return np.clip((g-mu)@rotate,-6,6),np.clip((q-mu)@rotate,-6,6)


def pose_adjust(raw,gv,qv,gal,query):
    g,q=raw[gal].copy(),raw[query].copy()
    mid=np.median(g,axis=0)
    for side in np.unique(np.r_[gv,qv]):
        selected=(gv==side)
        loc=(selected.sum()*np.median(g[selected],axis=0)+15*mid)/(selected.sum()+15) if selected.any() else mid
        q[qv==side]-=loc
        g[selected]-=loc
    spread=np.maximum(np.quantile(g,.75,axis=0)-np.quantile(g,.25,axis=0),1e-6)
    return whiten((g/spread).clip(-6,6),(q/spread).clip(-6,6))


def weighted_local(scores,indices,shape):
    sub=scores[np.arange(len(scores))[:,None],indices]
    weights=np.exp(10*(sub-sub.max(1,keepdims=True)))
    return np.einsum('ij,ijk->ik',weights,shape[indices])/weights.sum(1,keepdims=True)


def gallery_stats(shape,group_indices):
    stats=[]
    for i in group_indices:
        n=len(i)
        if not n:
            stats.append(None)
            continue
        x=shape[i]
        mu=x.sum(0)/(n+5)
        # Positive pseudo-observations at a unit noise scale stabilize sparse animals.
        variance=(np.sum((x-mu)**2,axis=0)+5+5*mu**2)/(5+n)
        stats.append((mu, np.clip(variance,.25,3.)))
    return stats


def evidence(raw,x,frame,g,query,orders):
    ids,owner=np.unique(frame.identity.to_numpy()[g],return_inverse=True)
    classes=np.arange(len(ids)); members=[np.flatnonzero(owner==k) for k in classes]
    view=viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    gv,qv=view[g],view[query]
    gsig,qsig=pose_adjust(raw,gv,qv,g,query)
    zg=normalize(x[g]); center=zg.mean(0)
    zg,zq=normalize(zg-center),normalize(normalize(x[query])-center)
    gram=zg@zg.T
    gram[owner[:,None]==owner[None,:]]=-2.
    nearest=np.argpartition(-gram,19,axis=1)[:,:20]
    residual_g=gsig-weighted_local(gram,nearest,gsig)
    sim=zq@zg.T
    # Excluding the entire candidate identity from the query's neighborhood
    # prevents the catalog hypothesis from predicting its own amplitude residual.
    rank=np.argsort(-sim,axis=1,kind='stable')
    rcenter=residual_g.mean(0)
    d,v=np.linalg.eigh(np.cov(residual_g,rowvar=False))
    rotate=v/np.sqrt(.20*d.mean()+np.maximum(d,0))
    res_g=np.clip((residual_g-rcenter)@rotate,-6,6)
    stats=gallery_stats(res_g,members)
    posed={}
    for side in np.unique(qv):
        lists=[i[gv[i]==side] for i in members]
        posed[side]=gallery_stats(res_g,lists)
    candidate_names=pd.Index(ids)
    target=candidate_names.get_indexer(orders.ravel()).reshape(orders.shape)
    assert np.array_equal(target<0,orders==NEW)
    poolsize=orders.shape[1]
    geom=np.zeros((len(query),poolsize,8),dtype=np.float32)
    amp=np.zeros((len(query),poolsize,13),dtype=np.float32)
    for j,vec in enumerate(qsig):
        for slot,k in enumerate(target[j]):
            if k<0:
                continue
            neighbors=rank[j][owner[rank[j]]!=k][:20]
            w=np.exp(10*(sim[j,neighbors]-sim[j,neighbors].max()))
            loc=w@gsig[neighbors]/w.sum()
            z=np.clip((vec-loc-rcenter)@rotate,-6,6)
            ix=members[k]
            sx=ix[np.argsort(-sim[j,ix],kind='stable')]
            same=sx[gv[sx]==qv[j]]
            opp=sx[gv[sx]!=qv[j]]
            feat=[]
            for param in (stats[k],posed[qv[j]][k]):
                if param is None:
                    feat.extend([0.,0.])
                else:
                    mu,var=param
                    score=-.5*np.mean((z-mu)**2/var+np.log(var)-z*z)
                    feat.extend([score,np.mean((z-mu)**2)])
            for sample in (sx,same,opp):
                if len(sample):
                    best=sample[0]
                    delta=z-res_g[best]
                    feat.extend([np.mean(delta**2),np.linalg.norm(vec-gsig[best]),abs(raw[query[j],0]-raw[g[best],0])])
                else:
                    feat.extend([0.,0.,0.])
            amp[j,slot]=feat
            geom[j,slot]=[np.log1p(len(sx)),np.log1p(len(same)),sim[j,sx[0]],
                           sim[j,sx[min(1,len(sx)-1)]],sim[j,sx[:3]].mean(),
                           sim[j,same[0]] if len(same) else 0,sim[j,opp[0]] if len(opp) else 0,
                           gv[sx[0]]==qv[j]]
    return geom,amp,np.c_[np.log1p(np.linalg.norm(qsig,axis=1)),raw[query,0],raw[query,3]]


def prepare(cache):
    ref=v7_reference()
    train,test,frame,x=load()
    sig=signatures(x)
    sub=pd.read_csv(SUBMITTED)
    assert test.id.equals(sub.id)
    orders=np.array(sub.predictions.str.split().tolist())
    meta=[]; base=[]; plus=[]
    for live,ranks in [(False,ref['predictions']),(True,orders)]:
        head='official' if live else 'oof'
        table='dec_test.pkl' if live else 'dec_val.pkl'
        with np.load(ROOT/f'v7_hyena_head_{head}.npz') as h:
            pn=pd.Series(h['pn'],index=h['qi'])
            pc=pd.Series(h['pc'],index=pd.MultiIndex.from_arrays([h['cand_qi'],h['cand']]))
        den=pc.groupby(level=0).sum().clip(lower=1.)
        field=['sh_p','sh_pnew','s_wccn','s_cop','inl_max','sim']
        direct=pd.read_pickle(cache/table).set_index(['qi','cand'])[field]
        df=pd.DataFrame(dict(sp=test.species if live else ref['sp'],seed=-1 if live else ref['split']))
        for (sp,seed),rows in df.groupby(['sp','seed']).indices.items():
            if sp=='hyena' and seed==90131:
                continue
            gi,allowed=catalog_split(train,frame,sp,'test' if live else int(seed))
            qr=rows+len(train) if live else ref['qidx'][rows]
            assert set(qr)==set(allowed) and not np.intersect1d(gi,qr).size
            order=ranks[rows]
            geo,amp,context=evidence(sig,x,frame,gi,qr,order)
            keys=test.id.to_numpy()[rows] if live else ref['qi'][rows]
            unique=pd.MultiIndex.from_arrays([np.repeat(keys,5),order.ravel()])
            lookup=direct.reindex(unique).fillna(0).to_numpy().reshape(len(keys),5,-1)
            lookup[:,:,:2]=logit(lookup[:,:,:2].clip(.001,.999))
            lookup[:,:,4]=np.log1p(np.maximum(lookup[:,:,4],0))
            novel=pn.loc[keys].to_numpy()[:,None]
            mass=pc.reindex(unique).fillna(0).to_numpy().reshape(-1,5) * (1-novel)/den.loc[keys].to_numpy()[:,None]
            mass=np.where(order==NEW,novel,mass)
            cand=np.concatenate([np.log(mass[:,:,None]+1e-4),lookup,geo],axis=2)
            for left in range(4):
                right=left+1
                m=pd.DataFrame(dict(row=rows,seed=seed,sp=sp,qi=keys,pos=left,c1=order[:,left],c2=order[:,right],
                              p_either=np.clip(mass[:,left]+mass[:,right],.02,1.),
                              animal='' if live else ref['identity'][rows],
                              qid=test.id.to_numpy()[rows] if live else ref['qid'][rows],
                              truth='' if live else ref['truth'][rows]))
                controls=np.c_[cand[:,right]-cand[:,left],cand[:,left],cand[:,right],
                               order[:,left]==NEW,order[:,right]==NEW,np.repeat(left,len(rows)),
                               np.repeat(sp=='hyena',len(rows)),context]
                base.append(controls)
                plus.append(np.c_[amp[:,right]-amp[:,left],amp[:,right],amp[:,left]])
                meta.append(m)
            print('episode',sp,seed,len(rows),flush=True)
    return pd.concat(meta,ignore_index=True),np.vstack(base),np.vstack(plus),ref,sub


def predict(meta,controls,extra):
    seeds=meta.seed.to_numpy(); out=np.zeros((len(meta),2))
    folds=meta.animal.map(lambda n:zlib.crc32(n.encode())%5 if n else -1).to_numpy()
    usable=(meta.truth.eq(meta.c1)|meta.truth.eq(meta.c2)).to_numpy()
    y=meta.truth.eq(meta.c2).to_numpy()
    for (seed,fold),idx in meta.assign(outer=folds).groupby(['seed','outer']).indices.items():
        use=(folds!=fold)&~np.isin(seeds,[*STRESS,seed,-1])&usable
        # Equalize repeated sightings across source episodes, preserving natural
        # two-candidate comparisons at each rank.
        weights=1/meta[use].groupby(['qid','pos']).qid.transform('size').to_numpy()
        weights/=weights.mean()
        for j,data in enumerate((controls,np.column_stack([controls,extra]))):
            scaler=StandardScaler().fit(data[use],sample_weight=weights)
            X=scaler.transform(data[use]).clip(-6,6)
            U=scaler.transform(data[idx]).clip(-6,6)
            lin=LogisticRegression(C=.035,max_iter=240).fit(X,y[use],sample_weight=weights)
            tree=HistGradientBoostingClassifier(max_iter=50,max_leaf_nodes=7,min_samples_leaf=50,
                         l2_regularization=5,learning_rate=.07,early_stopping=False,random_state=1809)
            tree.fit(X,y[use],sample_weight=weights)
            out[idx,j]=.5*lin.predict_proba(U)[:,1]+.5*tree.predict_proba(U)[:,1]
    return out


def run(cache):
    meta,ctrl,x,ref,sub=prepare(cache)
    p0,p=predict(meta,ctrl,x).T
    delta_rr=1/(1+meta.pos)-1/(2+meta.pos)
    gain=(2*p-1)*meta.p_either*delta_rr
    eligible=(p>.62)&(p-p0>.06)&(gain>.001)
    best=meta[eligible].assign(gain=gain[eligible]).sort_values('gain',ascending=False).drop_duplicates('qi')
    output=ref['predictions'].copy(); test=np.asarray(sub.predictions.str.split().tolist())
    for mask,ranks in [(best.seed.ne(-1),output),(best.seed.eq(-1),test)]:
        row=best.loc[mask,'row'].to_numpy()
        a=best.loc[mask,'pos'].to_numpy()
        ranks[row,a],ranks[row,a+1]=ranks[row,a+1],ranks[row,a].copy()
    rep=paired(ref,output)
    np.savez_compressed(ROOT/'v8_amplitude_oof.npz',qi=ref['qi'],predictions=output)
    np.savez_compressed(ROOT/'v8_amplitude_test.npz',id=sub.id.to_numpy(str),predictions=test)
    np.savez_compressed(ROOT/'v8_amplitude_scores.npz',qi=meta.qi.to_numpy(str),pos=meta.pos,p0=p0,p=p,
                        gain=gain.to_numpy(),eligible=eligible.to_numpy())
    rep['official_changes']=int(best.seed.eq(-1).sum())
    rep['official_first_changes']=int((best.seed.eq(-1)&best.pos.eq(0)).sum())
    rep['official_file']=None
    if rep['pooled_test_weighted']['delta']>0 and all(s['delta']>=0 for s in rep['historical_checks'].values()) and rep['official_changes']:
        sub['predictions']=[' '.join(o) for o in test]
        path=ROOT/'v8_amplitude.csv'
        sub.to_csv(path,index=False)
        rep['official_audit']=check_official(path)
        rep['official_file']=path.name
    (ROOT/'v8_amplitude_results.json').write_text(json.dumps(rep,indent=2)+'\n')
    print(rep['pooled_test_weighted'],{k:v['delta'] for k,v in rep['historical_checks'].items()},rep['official_changes'],rep['official_first_changes'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',required=True,type=Path)
    run(parser.parse_args().cache)
