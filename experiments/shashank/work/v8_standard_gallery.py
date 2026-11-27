"""Estimate candidate confidence in reference panels with fixed identity and encounter counts."""
import argparse
import json
from pathlib import Path
import zlib

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.preprocessing import StandardScaler

from sift_query_links import catalog_split
from v8_critic_stability import NOVEL,STRESS,baseline_features
from v8_evaluation import SUBMITTED,check_official,paired,v7_reference
from wildlife import ROOT,load,normalize


def encounter_members(gallery, labels):
    names, owners=np.unique(labels,return_inverse=True)
    clusters=[]
    for k in range(len(names)):
        ix=np.flatnonzero(owners==k)
        n,cc=connected_components(csr_matrix(gallery[ix]@gallery[ix].T>.90),directed=False)
        clusters.append([ix[cc==j] for j in range(n)])
    return names,clusters


def resample_panel(x, gal, query, animals, named):
    # Uncentered cosine uses the same representation at both catalog sizes.
    g,q=normalize(x[gal]),normalize(x[query])
    sim=q@g.T
    names,galleries=encounter_members(g,animals)
    target=pd.Index(names).get_indexer(named)
    assert (target>=0).all() and len(names)>49
    full=np.stack([sim[:,np.concatenate(c)].max(1) for c in galleries],axis=1)
    ii=np.arange(len(query))
    value=full[ii,target].copy()
    full[ii,target]=-np.inf
    rival=full.max(1)
    blind=np.column_stack([value,rival,value-rival,np.log1p([len(galleries[k]) for k in target])])
    rng=np.random.default_rng(230191)
    n=len(names);take=48
    records=[]
    for _ in range(64):
        primary=[]; secondary=[]
        for groups in galleries:
            first=rng.integers(len(groups))
            if len(groups)>1:
                second=(first+rng.integers(1,len(groups)))%len(groups)
            else:
                second=first
            a=rng.choice(groups[first])
            primary.append(a)
            secondary.append(a if second==first else rng.choice(groups[second]))
        primary=np.asarray(primary);secondary=np.asarray(secondary)
        pool=rng.choice(n,size=take+1,replace=False)
        retain_last=(pool[:take,None]==target[None,:]).any(0)
        # Draw the same rival and candidate shots in both panel-size controls.
        s1=sim[:,primary[pool]]
        t1=sim[ii,primary[target]]
        s2=np.maximum(s1,sim[:,secondary[pool]])
        t2=np.maximum(t1,sim[ii,secondary[target]])
        views=[]
        for vals,t in [(s1,t1),(s2,t2)]:
            vals[pool[None,:]==target[:,None]]=-np.inf
            vals[~retain_last,-1]=-np.inf
            top=np.partition(vals,[-6,-2,-1],axis=1)
            peak=top[:,-1];d=t-peak
            # A density-normalized margin discounts photographs similar to many animals.
            z=np.clip(d/np.maximum(.015,top[:,-2]-top[:,-6]),-6.,6.)
            views.append(np.column_stack([t,peak,d,z,d>0,1/(1+(vals>t[:,None]).sum(1))]))
        records.append(np.column_stack(views))
    draws=np.stack(records)
    robust=np.column_stack([draws.mean(0),np.std(draws,axis=0),np.quantile(draws,.20,axis=0),np.quantile(draws,.8,axis=0)])
    return blind,robust


def build(cache):
    ref=v7_reference();tr,te,frame,x=load();sub=pd.read_csv(SUBMITTED)
    assert sub.id.equals(te.id)
    test=np.array(sub.predictions.str.split().tolist())
    controls=[]; plus=[]; tables=[]
    for live,ranking in [(False,ref['predictions']),(True,test)]:
        rows=pd.DataFrame(dict(sp=te.species.to_numpy() if live else ref['sp'],
                               seed=np.full(len(te),-1) if live else ref['split']))
        part=[]; blind=[]
        for (sp,seed),idx in rows.groupby(['sp','seed']).indices.items():
            if sp=='hyena' and seed==90131:continue
            take=idx[(ranking[idx,:2]==NOVEL).any(1)]
            g,available=catalog_split(tr,frame,sp,'test' if live else int(seed))
            q=take+len(tr) if live else ref['qidx'][take]
            assert np.isin(q,available).all() and not np.intersect1d(q,g).size
            first=(ranking[take,0]==NOVEL)
            known=ranking[take,first.astype(int)]
            raw,more=resample_panel(x,g,q,frame.identity.to_numpy()[g],known)
            part.append(pd.DataFrame(dict(qi=te.id.to_numpy()[take] if live else ref['qi'][take],
                          qid=te.id.to_numpy()[take] if live else ref['qid'][take],row=take,
                          seed=seed,sp=sp,named=known,newfirst=first,
                          target='' if live else ref['truth'][take],animal='' if live else ref['identity'][take])))
            blind.append(raw);plus.append(more)
            print(sp,seed,len(take),flush=True)
        data=pd.concat(part,ignore_index=True); tables.append(data)
        raw=baseline_features(cache,live,data.qi.to_numpy(),data.named.to_numpy())
        controls.append(np.column_stack([raw,np.vstack(blind),data.sp.eq('hyena'),data.newfirst]))
    return pd.concat(tables,ignore_index=True),np.vstack(controls),np.vstack(plus),ref,sub


def calibrate(t,X,Z):
    y=t.target.eq(t.named).to_numpy(float)
    eligible=(t.target.eq(t.named)|t.target.eq(NOVEL)).to_numpy()
    folds=t.animal.map(lambda a:zlib.crc32(a.encode())%5 if a else -1).to_numpy()
    offset=X[:,0].copy()
    # The incoming decision occasionally uses the V2 head or a consensus rule.
    # Give such cases a small incumbent preference if the standalone V3 odds disagree.
    old_known=t.newfirst.eq(False).to_numpy()
    inconsistent=(offset>0)!=old_known
    offset[inconsistent]=np.where(old_known[inconsistent],.30,-.30)
    p=np.zeros((len(t),2))
    for (seed,fold),idx in t.assign(fold=folds).groupby(['seed','fold']).indices.items():
        fit=eligible&(folds!=fold)&~t.seed.isin([*STRESS,seed,-1]).to_numpy()
        w=1/t[fit].groupby('qid').qid.transform('size').to_numpy()
        w/=w.mean()
        for j,prod in enumerate([X,np.column_stack([X,Z])]):
            scale=StandardScaler().fit(prod[fit],sample_weight=w)
            x=scale.transform(prod[fit]).clip(-6,6);q=scale.transform(prod[idx]).clip(-6,6)
            x=np.column_stack([np.ones(len(x)),x]);q=np.column_stack([np.ones(len(q)),q])
            def loss(b):
                f=offset[fit]+x@b
                v=np.dot(w,np.logaddexp(0.,f)-y[fit]*f)+12*(b@b)
                grad=x.T@(w*(expit(f)-y[fit]))+24*b
                return v,grad
            out=minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=140))
            if not np.isfinite(out.fun):raise ValueError('Failed logistic calibration')
            p[idx,j]=expit(offset[idx]+q@out.x)
    return p


def main(cache):
    rows,X,Z,ref,sub=build(cache);raw,aug=calibrate(rows,X,Z).T
    new=rows.newfirst.to_numpy()
    actions={'named_rescue':new&(aug>.62)&(aug-raw>.05),
             'novel_rescue':~new&(aug<.38)&(raw-aug>.05)}
    actions['joint']=actions['named_rescue']|actions['novel_rescue']
    result={}
    for name,edits in actions.items():
        val=ref['predictions'].copy();test=np.array(sub.predictions.str.split().tolist())
        for is_test,rankings in [(False,val),(True,test)]:
            ii=rows.row.to_numpy()[edits & (rows.seed.eq(-1).to_numpy()==is_test)]
            rankings[ii,:2]=rankings[ii,1::-1]
        rep=paired(ref,val); result[name]=rep
        rep['official_first_changes']=int((edits&rows.seed.eq(-1)).sum())
        np.savez_compressed(ROOT/f'v8_standard_gallery_{name}_oof.npz',qi=ref['qi'],predictions=val)
        np.savez_compressed(ROOT/f'v8_standard_gallery_{name}_test.npz',id=sub.id.to_numpy(str),predictions=test)
        rep['official_file']=None
        if rep['pooled_test_weighted']['delta']>0 and all(h['delta']>=0 for h in rep['historical_checks'].values()) and rep['official_first_changes']:
            path=ROOT/f'v8_standard_gallery_{name}.csv'
            file=sub.copy();file['predictions']=[' '.join(o) for o in test];file.to_csv(path,index=False)
            rep['official_audit']=check_official(path);rep['official_file']=path.name
        print(name,rep['pooled_test_weighted'],{k:v['delta'] for k,v in rep['historical_checks'].items()},rep['official_first_changes'],flush=True)
    (ROOT/'v8_standard_gallery_results.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,required=True)
    main(p.parse_args().cache)
