"""Validate a flank-random-effect retriever as an adjacent known-identity expert."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from sift_query_links import catalog_split
from v4_paired_evaluation import evaluate
from v5_model_evaluation import reference_archives, top1_counts, official_differences
from v8_latent_flank import pooled_model, get_heads, NEW, DEV, V7
from wildlife import ROOT, load
from identity_likelihood import viewpoint_groups


def collect():
    ref=reference_archives()['tail']
    with np.load(ROOT/'submission_v7_catalog_consensus_oof.npz') as f:
        assert np.array_equal(f['qi'],ref['qi'])
        ref['predictions']=f['predictions']
    official=pd.read_csv(V7)
    train,test,frame,x=load()
    assert official.id.equals(test.id)
    views=viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    labels=frame.identity.to_numpy()
    n=len(ref['qi'])
    hval=get_heads(ROOT/'v7_hyena_head_oof.npz')
    hoff=get_heads(ROOT/'v7_hyena_head_official.npz')
    orders=np.vstack([ref['predictions'],np.array(official.predictions.str.split().tolist())])
    truth=np.r_[ref['truth'],np.full(len(test),'')]
    groups=np.r_[ref['identity'],np.full(len(test),'')]
    spp=np.r_[ref['sp'],test.species]
    seed=np.r_[ref['split'],np.full(len(test),-1)]
    photos=np.r_[ref['qidx'],np.arange(len(test))+len(train)]
    qid=np.r_[ref['qid'],test.id]
    keys=np.r_[ref['qi'],test.id]
    gallery_recall={}
    feats=[]; records=[]
    for (sp,s),rows in pd.DataFrame(dict(sp=spp,seed=seed)).groupby(['sp','seed']).indices.items():
        if sp=='hyena' and s==90131:
            continue
        g,q=catalog_split(train,frame,sp,'test' if s==-1 else int(s))
        assert np.array_equal(np.sort(q),np.sort(photos[rows])) and not np.intersect1d(q,g).size
        names,mats,seen,size=pooled_model(x,g,photos[rows],labels,views)
        ids=pd.Index(names); query_keys=pd.Index(keys[rows])
        _pn,pc,denom = hoff if s==-1 else hval
        part=pc.loc[pc.index.get_level_values(0).isin(query_keys)]
        p=np.zeros((len(rows),len(names)))
        z=query_keys.get_indexer(part.index.get_level_values(0))
        ci=ids.get_indexer(part.index.get_level_values(1))
        assert np.all(ci>=0)
        p[z,ci]=part.to_numpy()
        rankers=[np.argsort(np.argsort(-m,axis=1,kind='stable'),axis=1,kind='stable')+1 for m in mats]
        rank_lat=2*rankers[3]+rankers[1]+rankers[2]
        latent=np.argsort(rank_lat,axis=1,kind='stable')[:,:6]
        direct=np.argsort(-p,axis=1,kind='stable')[:,:10]
        truthid=ids.get_indexer(truth[rows])
        actual=truthid>=0
        counts=np.zeros(6,int)
        for i,row in enumerate(rows):
            order=orders[row]
            before=[ids.get_loc(t) for t in order if t!=NEW]
            c=np.array(list(dict.fromkeys([*before,*direct[i,:4],*latent[i,:6]])))
            original=np.array([next((j for j,t in enumerate(order) if t==names[a]),5) for a in c])
            others=latent[i][~np.isin(latent[i],before)][:2]
            alternate=direct[i][~np.isin(direct[i],before)][:2]
            cross=actual[i] and seen[i,truthid[i]]==0
            if actual[i]:
                counts += [truthid[i] in before,truthid[i] in set(before)|set(others),
                           truthid[i] in set(before)|set(alternate),cross,
                           cross and truthid[i] in set(before)|set(others),
                           cross and truthid[i] in set(before)|set(alternate)]
            pr=p[i,c]
            base=[np.log(pr+.0002),np.sqrt(pr),1/(original+1),original==0,original==5,
                  np.log1p(size[c]),np.log1p(seen[i,c]),seen[i,c]==0]
            ext=[]
            for m,rnk in zip(mats,rankers):
                zscore=(m[i,c]-np.median(m[i]))/max(.01,np.std(m[i]))
                ext.extend([zscore,(m[i,c]-m[i].max())/max(.01,np.std(m[i])),
                            1/np.sqrt(rnk[i,c])])
            feat=np.stack(base+ext,axis=1)
            # Give cross-side and same-side contrasts separate coefficients.
            feat=np.c_[feat,feat[:,8:]*((seen[i,c]==0)[:,None])]
            feats.append(feat)
            records.append(pd.DataFrame(dict(row=row,animal=names[c],slot=original,unseen=seen[i,c]==0,
                                             positive=names[c]==truth[row],seed=s)))
        gallery_recall[f'{sp}_{s}']={'known':int(actual.sum()),'base':int(counts[0]),
                'new_plus_two':int(counts[1]),'head_plus_two':int(counts[2]),'cross_known':int(counts[3]),
                'cross_new_plus_two':int(counts[4]),'cross_head_plus_two':int(counts[5])}
        print('retrieved',sp,s,flush=True)
    X=np.vstack(feats)
    tab=pd.concat(records,ignore_index=True)
    meta=pd.DataFrame(dict(sp=spp,seed=seed,animal=groups,qid=qid))
    stats=ROOT/'v8_latent_known_candidates.json'
    stats.write_text(json.dumps(gallery_recall,indent=2)+'\n')
    return ref,official,orders,X,tab,meta


def run():
    ref,official,orders,X,tab,meta=collect()
    n=len(ref['qi'])
    scores=np.full((len(tab),2),np.nan)
    owners=tab.row.to_numpy()
    slots=tab.slot.to_numpy()
    group_rows=tab.groupby('row',sort=False).indices
    pairs=[]
    for row,pos in group_rows.items():
        positive=pos[tab.positive.to_numpy()[pos]]
        if len(positive):
            rivals=pos[pos!=positive[0]]
            pairs.extend((positive[0],other,row,len(rivals)) for other in rivals)
    a,b,row,_=np.asarray(pairs).T
    perm=np.unique(meta.animal[meta.animal.ne('')])
    np.random.default_rng(22557).shuffle(perm)
    fold=pd.Series(np.arange(len(perm))%5,index=perm).reindex(meta.animal).fillna(-1).to_numpy(int)
    dev=np.isin(meta.seed,list(DEV))
    for (sp,s,f),hold in meta.assign(fold=fold).groupby(['sp','seed','fold']).indices.items():
        use=np.isin(owners,hold)
        if not np.any(use):
            continue
        mask=(meta.sp.to_numpy()[row]==sp)&(meta.seed.to_numpy()[row]!=s)&dev[row]&(fold[row]!=f)
        photos=meta.qid.to_numpy()[row[mask]]
        weights=1/pd.Series(photos).map(pd.Series(photos).value_counts()).to_numpy()
        weights/=weights.mean()
        for k,cols in enumerate((slice(0,8),slice(None))):
            difference=(X[a[mask],cols]-X[b[mask],cols])
            fit=np.vstack([difference,-difference]);y=np.r_[np.ones(len(difference)),np.zeros(len(difference))]
            ww=np.r_[weights,weights]
            norm=StandardScaler(with_mean=False).fit(fit,sample_weight=ww)
            model=LogisticRegression(fit_intercept=False,C=.03,max_iter=180).fit(norm.transform(fit),y,sample_weight=ww)
            scores[use,k]=model.decision_function(norm.transform(X[use,cols]))
    assert np.isfinite(scores).all()
    head=orders.copy(); tail=orders.copy()
    from scipy.special import expit
    for row,pos in group_rows.items():
        rank=orders[row]
        allowed=pos[slots[pos]<5]
        choices=[]
        for incumbent in allowed:
            start=slots[incumbent]
            next_named=[j for j in range(start+1,5) if rank[j]!=NEW]
            if next_named:
                alternatives=pos[slots[pos]==next_named[0]]
            elif start==4:
                alternatives=pos[slots[pos]==5]
            else:
                continue
            for cand in alternatives:
                if not tab.unseen.iat[cand]:
                    continue
                p=expit(scores[cand]-scores[incumbent])
                if p[1] < (.72 if start==0 else .60) or p[1]-p[0]<(.10 if start==0 else .06):
                    continue
                end=slots[cand]
                impact=(p[1]-.5)*(1/(1+start)-(1/(end+1) if end<5 else 0))
                choices.append((impact,start,end,tab.animal.iat[cand]))
        for dest,minimum in ((head,0),(tail,1)):
            valid=[item for item in choices if item[1]>=minimum]
            if valid:
                _,left,right,name=max(valid)
                if right<5:
                    dest[row,[left,right]]=rank[[right,left]]
                else:
                    dest[row,left]=name
    reports={}
    for name,ranks in [('known',head),('tail',tail)]:
        rep=evaluate(ref,ranks[:n])
        top1_counts(rep,ref,ranks[:n])
        rep['official_changed']=int((orders[n:]!=ranks[n:]).any(1).sum())
        rep['official_first']=int((orders[n:,0]!=ranks[n:,0]).sum())
        np.savez_compressed(ROOT/f'v8_latent_flank_{name}_oof.npz',qi=ref['qi'],predictions=ranks[:n])
        np.savez_compressed(ROOT/f'v8_latent_flank_{name}_official.npz',id=official.id.to_numpy(str),predictions=ranks[n:])
        pooled=rep['pooled_test_weighted']
        print(name,pooled['delta'],pooled['correct'],pooled['worse'],rep['official_changed'],rep['official_first'], {k:v['delta'] for k,v in rep['historical_checks'].items()},flush=True)
        if pooled['delta']>0 and all(h['delta']>=0 for h in rep['historical_checks'].values()) and rep['official_changed']:
            path=ROOT/f'v8_latent_flank_{name}_candidate.csv'
            sub=official.copy()
            sub['predictions']=[' '.join(t) for t in ranks[n:]]
            sub.to_csv(path,index=False)
            official_differences(path)
        reports[name]=rep
    (ROOT/'v8_latent_known_results.json').write_text(json.dumps(reports,indent=2)+'\n')


if __name__=='__main__':
    run()
