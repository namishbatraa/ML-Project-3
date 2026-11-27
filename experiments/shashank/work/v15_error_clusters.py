"""Group similar validation errors and route new sightings to a matching expert."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from v7_release import aligned
from v8_evaluation import check_official, paired, v7_reference
from wildlife import ROOT

NEW='new_individual'
DEV={6300,51901,44291}
EXPERTS={
    'flank':('v8_latent_flank_known_oof.npz','v8_latent_flank_known_official.npz'),
    'latent_mixture':('v8_latent_moe_gated_aggressive_oof.npz','v8_latent_moe_gated_aggressive_official.npz'),
    'gallery_stability':('v8_critic_mirror_oof.npz','v8_critic_mirror_test.npz'),
    'unseen_density':('v8_shadow_full_oof.npz','v8_shadow_full_test.csv'),
    'equal_gallery':('v8_standard_gallery_joint_oof.npz','v8_standard_gallery_joint_test.npz'),
    'descriptor_codes':('v8_codebook_incremental.npz','v8_codebook_incremental_test.npz'),
    'local_patterns':('v8_sift_cycles_oof.npz','v8_sift_cycles_test.csv'),
    'keypoint_geometry':('v8_capture_named_oof.npz','v8_capture_named_test.csv'),
}


def prepare(ref, sub):
    meta=[]
    for live in (False,True):
        scope='official' if live else 'oof'
        with np.load(ROOT/f'v7_hyena_head_{scope}.npz') as p:
            q=pd.DataFrame({'qi':p['qi'],'pn':p['pn']}).set_index('qi')
            c=pd.DataFrame({'qi':p['cand_qi'],'p':p['pc']})
        block=c.groupby('qi').p.agg(['max','sum','size'])
        runner=c.sort_values('p',ascending=False).groupby('qi').nth(1).set_index('qi').p
        block['runner']=runner
        keys=sub.id if live else ref['qi']
        meta.append(q.join(block).loc[keys])
    frame=pd.concat(meta)
    base=np.vstack([ref['predictions'],sub.predictions.str.split().tolist()])
    frame['novel_first']=base[:,0]==NEW
    frame['novel_second']=base[:,1]==NEW
    frame['margin']=frame['max']-frame.runner
    frame['known_likelihood']=frame['max']*(1-frame.pn)/frame['sum'].clip(lower=1)
    frame['log_odds']=np.log((frame.known_likelihood+.002)/(frame.pn+.002))
    shadow=pd.read_pickle(ROOT/'v8_shadow_features.pkl').set_index('key')
    frame=frame.join(shadow[['raw_gallery','count','left','right','ess','z0','z1','z2','z3']])
    with np.load(ROOT/'v8_latent_flank_features.npz') as f:
        frame[['flank_'+str(i) for i in range(f['extra'].shape[1])]]=f['extra']
    candidates=[]
    for a,b in EXPERTS.values():
        candidates.append(np.vstack([aligned(ROOT/a,ref['qi'],'qi'),aligned(ROOT/b,sub.id,'id')]))
    return frame.to_numpy(float),base,np.stack(candidates,axis=1)


def route(ref, sub, x, base, candidates):
    n=len(ref['qi'])
    seed=np.r_[ref['split'],np.full(len(sub),-1)]
    test=pd.read_csv(ROOT/'submission_v10_case_specialists.csv',dtype=str)
    from wildlife import DATA
    test_meta=pd.read_csv(DATA/'reid_student_data_main'/'test.csv',dtype=str)
    assert test_meta.id.equals(test.id)
    sp=np.r_[ref['sp'],test_meta.species.to_numpy()]
    truth=np.r_[ref['truth'],np.full(len(sub),'')]
    names=np.unique(ref['identity'])
    rng=np.random.default_rng(652);rng.shuffle(names)
    folds=pd.Index(names).get_indexer(ref['identity'])%5
    fold=np.r_[folds,np.full(len(sub),-1)]
    rr=1/np.arange(1.,6)
    original=(base==truth[:,None])@rr
    gains=(candidates==truth[:,None,None]).astype(float)@rr-original[:,None]
    recover=(gains>0).any(1)
    result={mode:base.copy() for mode in ('guarded','exploratory')}
    audit=[]
    routes=np.where(base[:,0]==NEW,'novel_first',
                   np.where(base[:,1]==NEW,'known_vs_novel','known_first'))
    group=pd.DataFrame(dict(sp=sp,seed=seed,fold=fold,route=routes))
    for (species,episode,outer,branch),rows in group.groupby(['sp','seed','fold','route']).indices.items():
        eligible=(sp==species)&(routes==branch)&np.isin(seed,list(DEV-{episode}))&(fold!=outer)
        for held in ([0,1,2,3,4] if episode==-1 else [(outer+1)%5,(outer+2)%5]):
            train=np.flatnonzero(eligible&(fold!=held))
            cal=np.flatnonzero(eligible&(fold==held))
            errors=train[recover[train]]
            if len(errors)<18 or len(cal)<12:
                continue
            impute=SimpleImputer(keep_empty_features=True,add_indicator=True).fit(x[train])
            scale=StandardScaler().fit(impute.transform(x[train]))
            def transform(indices):
                return scale.transform(impute.transform(x[indices])).clip(-4,4)
            model=KMeans(n_clusters=min(5,len(errors)//9),n_init=5,random_state=174).fit(transform(errors))
            cz=transform(cal)
            rz=transform(rows)
            cd=model.transform(cz);rd=model.transform(rz)
            cl=cd.argmin(1);rl=rd.argmin(1)
            td=model.transform(transform(errors)); tl=td.argmin(1)
            for k in range(model.n_clusters):
                member=tl==k
                if member.sum()<5:
                    continue
                radius=np.quantile(td[member,k],.80)
                e=errors[member]
                expert=int(np.argmax(np.maximum(gains[e],0).sum(0)))
                matched=cal[(cl==k)&(cd[:,k]<=radius)]
                wins=int((gains[matched,expert]>0).sum())
                losses=int((gains[matched,expert]<0).sum())
                use=rows[(rl==k)&(rd[:,k]<=radius)]
                if not len(use):
                    continue
                for label,passed in [('guarded',wins>=3 and losses==0),
                                     ('exploratory',wins>=3 and wins>=2*max(1,losses))]:
                    if passed:
                        # Never overwrite a correction by a different cluster.
                        new=candidates[use,expert]
                        left=(result[label][use]==base[use]).all(1)
                        result[label][use[left]]=new[left]
                        if episode==-1:
                            audit.append(dict(policy=label,species=species,route=branch,expert=list(EXPERTS)[expert],
                                              wins=wins,losses=losses,matched=len(use)))
    union_hit=(candidates==truth[:,None,None]).any((1,2))
    coverage={}
    for species in ['hyena','leopard']:
        mask=(np.arange(len(truth))<n)&(sp==species)
        missing=mask&(original==0)
        wrong=mask&(original<1)
        coverage[species]=dict(rows=int(mask.sum()),wrong_first=int(wrong.sum()),missing_top5=int(missing.sum()),
              missed_found_by_expert=int((missing&union_hit).sum()),
              winner_fix_available=int((wrong&(candidates[:,:,0]==truth[:,None]).any(1)).sum()))
    return result,coverage,audit


def main():
    ref=v7_reference()
    with np.load(ROOT/'v10_case_specialists_oof.npz') as a:
        assert np.array_equal(ref['qi'],a['qi'])
        ref['predictions']=a['predictions']
    sub=pd.read_csv(ROOT/'submission_v10_case_specialists.csv',dtype=str)
    x,base,candidates=prepare(ref,sub)
    results,coverage,audit=route(ref,sub,x,base,candidates)
    n=len(ref['qi'])
    reports={}
    print(coverage,flush=True)
    for name,out in results.items():
        r=paired(ref,out[:n])
        r['official_edits']=int((out[n:]!=base[n:]).any(1).sum())
        r['official_first']=int((out[n:,0]!=base[n:,0]).sum())
        print(name,r['pooled_test_weighted'],r['official_edits'],r['official_first'],
              [q['delta'] for q in r['historical_checks'].values()],flush=True)
        if r['official_edits'] and r['pooled_test_weighted']['delta']>0 and all(v['delta']>=0 for v in r['historical_checks'].values()):
            file=ROOT/f'submission_v15_clusters_{name}.csv'
            sub.predictions=[' '.join(row) for row in out[n:]]
            sub.to_csv(file,index=False)
            r['verified']=check_official(file)
            r['file']=file.name
        reports[name]=r
    (ROOT/'v15_error_clusters_results.json').write_text(json.dumps(dict(coverage=coverage,clusters=audit,policies=reports),indent=2)+'\n')


if __name__=='__main__':
    main()
