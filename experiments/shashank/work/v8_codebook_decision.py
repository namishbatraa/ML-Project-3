"""Compare the V7 winner to a shortlist proposed by a dense code-prediction network."""
import argparse
import json
from pathlib import Path
import zlib

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from v8_evaluation import SUBMITTED, paired, v7_reference
from wildlife import ROOT

NEW='new_individual'
DEV={'6300','51901','44291'}
RAW=['sh_p','mlp_p','s_wccn','s_cop','sim','inl_max','vp_same','ngal']


def probabilities(scope,data):
    with np.load(ROOT/f'v7_hyena_head_{scope}.npz') as head:
        query = pd.DataFrame({'qi':head['qi'],'novelty':head['pn']}).set_index('qi')
        scores = pd.DataFrame({'qi':head['cand_qi'],'cand':head['cand'],'head':head['pc']})
    if scope=='oof':
        _,_,_,table=pd.read_pickle(data/'dec_oof2.pkl')
    else:
        table=pd.read_pickle(data/'dec_test.pkl')
    return query,scores.merge(table[['qi','cand',*RAW]],on=['qi','cand'],validate='one_to_one')


def build_rows(scope,ref,data):
    official = scope=='official'
    q,table=probabilities(scope,data)
    base=pd.read_csv(SUBMITTED) if official else None
    ranking=np.asarray(base.predictions.str.split().tolist()) if official else ref['predictions']
    ix=pd.Index(base.id if official else ref['qi'])
    grouped=table.groupby('qi',sort=False).indices
    name=table.cand.to_numpy()
    readings=table[['head',*RAW]].to_numpy(dtype=float)
    records=[]; matrix=[]; diagnostics={}
    for path in sorted((ROOT/'v8_codebook_cache').glob('*.npz')):
        sp,seed=path.stem.split('_')
        if (seed=='test')!=official:
            continue
        with np.load(path) as a:
            keys,labels,code=a['qi'],a['names'],a['features']
        loc=ix.get_indexer(keys)
        if (loc<0).any():
            raise ValueError('Lost episode keys')
        named=dict(zip(labels,range(len(labels))))
        rrs=[]; baseline_rr=[]; missed=0; new_hits=0
        for i,(key,row) in enumerate(zip(keys,loc)):
            order=list(ranking[row])
            before=order[0]
            actual=None if official else ref['truth'][row]
            ranks=np.argsort(-code[i,:,5],kind='stable')
            top=labels[ranks[0]]
            positions=grouped[key]; v={name[p]:readings[p] for p in positions}
            miss=np.full(readings.shape[1],np.nan)
            pn=q.at[key,'novelty']
            def raw(animal):
                if animal==NEW:
                    return np.r_[1,pn,pn,np.full(readings.shape[1]-1,np.nan)]
                f=v.get(animal,miss)
                return np.r_[0,f[0]*(1-pn),f]
            def extra(animal):
                if animal==NEW:
                    return np.zeros(8)
                t=code[i,named[animal]]
                return np.r_[t[:6],np.log(t[6]),code[i,ranks[0],5]-t[5]]
            # Same candidate pool for augmented and control. The direct global
            # classifier can nominate a known identity beyond the current list.
            candidates=list(dict.fromkeys([top,order[1],next((x for x in order if x!=before and x!=NEW),before),NEW]))
            if not official and actual!=NEW:
                correct=named[actual]
                rrs.append(1/code[i,correct,6] if code[i,correct,6]<=5 else 0.)
                direct_mlp=sorted(v,key=lambda n:np.nan_to_num(v[n][2]),reverse=True)
                baseline_rr.append(1/(1+direct_mlp.index(actual)) if actual in direct_mlp[:5] else 0.)
                if actual not in order:
                    missed+=1
                    new_hits+=int(top==actual)
            for rival in candidates:
                if rival==before:
                    continue
                l,r=raw(before),raw(rival)
                le,ri=extra(before),extra(rival)
                place=order.index(rival) if rival in order else 5
                raw_feat=np.r_[l,r,r-l,pn,place]
                extra_feat=np.r_[le,ri,ri-le,code[i,ranks[0],:6],code[i,ranks[0],5]-code[i,ranks[1],5]]
                matrix.append(np.r_[raw_feat,extra_feat])
                target=0 if actual==before else 1 if actual==rival else 2
                fold=-1 if official else zlib.crc32(str(ref['identity'][row]).encode())%5
                photo=key if official else ref['qid'][row]
                records.append((sp,seed,row,photo,fold,rival,place,target))
        if rrs:
            diagnostics[path.stem]=dict(n=len(rrs),code_known_map=float(np.mean(rrs)),
                      shortlist_mlp_known_map=float(np.mean(baseline_rr)),baseline_top5_misses=missed,
                      recovered_as_code_leader=new_hits)
    pairs=pd.DataFrame(records,columns=['sp','seed','row','photo','fold','rival','slot','target'])
    return pairs,np.asarray(matrix,dtype='float32'),len(raw_feat),ranking,diagnostics


def forecast(data,official_data):
    tr,x,nraw,base,diag=data
    te,z,_,official,_=official_data
    meta=pd.concat([tr,te],ignore_index=True)
    full=np.vstack([x,z])
    prob=np.zeros((len(full),2,3))
    for (sp,seed,fold),rows in meta.groupby(['sp','seed','fold']).indices.items():
        select=tr.sp.eq(sp)&tr.seed.isin(DEV-{seed})&tr.fold.ne(fold)
        fit=np.flatnonzero(select.to_numpy())
        count=tr.iloc[fit].groupby('photo').photo.transform('size').to_numpy()
        weight=1/count;weight/=weight.mean()
        for j,width in enumerate((nraw,full.shape[1])):
            model=HistGradientBoostingClassifier(learning_rate=.075,max_iter=72,max_leaf_nodes=9,
                          min_samples_leaf=36,l2_regularization=6,early_stopping=False,random_state=1593)
            model.fit(x[fit,:width],tr.target.to_numpy()[fit],sample_weight=weight)
            prob[rows,j]=model.predict_proba(full[rows,:width])
    out={}
    for method in ('raw','network','incremental'):
        mix=prob[:,0] if method=='raw' else .25*prob[:,0]+.75*prob[:,1]
        advantages=mix[:,1]-mix[:,0]
        take=(advantages>.12)&(mix[:,1]>.45)
        if method=='incremental':
            # Require added evidence beyond the raw-feature critic.
            take &= ((prob[:,1,1]-prob[:,1,0])-(prob[:,0,1]-prob[:,0,0]))>.10
        candidates=meta[take].assign(adv=advantages[take])
        val,sub=base.copy(),official.copy()
        for (_,seed,row),opts in candidates.groupby(['sp','seed','row']):
            win=opts.loc[opts.adv.idxmax()]
            case=sub if seed=='test' else val
            old=list(case[row])
            if win.slot<5:
                old[0],old[win.slot]=old[win.slot],old[0]
            else:
                old=[win.rival,*old[:4]]
            case[row]=old
        out[method]=val,sub
    return out


def main(data):
    ref=v7_reference()
    cv=build_rows('oof',ref,data)
    official=build_rows('official',ref,data)
    results=forecast(cv,official)
    summary={'retrieval':cv[-1]}
    template=pd.read_csv(SUBMITTED)
    for k,(val,test) in results.items():
        r=paired(ref,val)
        np.savez_compressed(ROOT/f'v8_codebook_{k}.npz',qi=ref['qi'],predictions=val)
        np.savez_compressed(ROOT/f'v8_codebook_{k}_test.npz',id=template.id.to_numpy(str),predictions=test)
        summary[k]=r
        print(k,r['pooled_test_weighted'],flush=True)
    (ROOT/'v8_codebook_results.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,required=True)
    main(parser.parse_args().cache)
