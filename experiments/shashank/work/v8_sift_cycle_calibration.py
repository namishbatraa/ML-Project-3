"""Calibrate incremental evidence in closed SIFT point tracks, conditional on the existing pair matches."""
import json
import zlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from sift_query_links import catalog_split
from v4_paired_evaluation import evaluate
from v5_model_evaluation import reference_archives, top1_counts, official_differences
from v8_sift_cycles import aligned, cached_inliers
from v8_sift_scenery import priors
from wildlife import ROOT, load

NEW='new_individual'
STRESS={73991,8881,69761}


def keyfold(animal):
    return zlib.crc32(animal.encode()) % 5


def main():
    train,test,frame,_=load()
    table=cached_inliers(len(frame))
    ref=reference_archives()['tail']
    base=aligned(ROOT/'submission_v7_catalog_consensus_oof.npz',ref['qi'])
    ref=dict(ref,predictions=base); out=base.copy()
    sub=pd.read_csv(ROOT/'submission_v7_catalog_consensus.csv')
    official=np.array(sub.predictions.str.split().tolist()); revised=official.copy()
    assert sub.id.equals(test.id)
    heads={scope:priors(scope) for scope in ('oof','official')}
    tracks=pd.read_csv(ROOT/'v8_sift_cycle_evidence.csv.gz')
    assert not tracks.duplicated(['key','animal']).any()
    tracks=tracks.set_index(['key','animal'])
    scene=pd.read_csv(ROOT/'v8_sift_scenery_evidence.csv').set_index('qi')
    cols=['is_new','logit_prior','pnew','pknown','first','second','gsz']
    extra=['cycle','spread','other','scene']
    tables=[]
    for species in ('hyena','leopard'):
        for seed in ['test',*np.unique(ref['split'][ref['sp']==species]).tolist()]:
            if species=='hyena' and seed==90131:
                continue
            gallery,q=catalog_split(train,frame,species,seed)
            glabel=frame.identity.to_numpy()[gallery]
            if seed=='test':
                pos=q-len(train); order=official[pos]; keys=sub.id.to_numpy()[pos]
                identity=np.full(len(pos),''); truths=np.full(len(pos),'')
            else:
                pos=np.flatnonzero((ref['sp']==species)&(ref['split']==seed))
                assert np.array_equal(np.sort(q),np.sort(ref['qidx'][pos]))
                q=ref['qidx'][pos]; order=base[pos]; keys=ref['qi'][pos]
                identity=ref['identity'][pos]; truths=ref['truth'][pos]
            eligible=np.flatnonzero((order[:,:2]==NEW).any(1))
            name=np.where(order[eligible,0]==NEW,order[eligible,1],order[eligible,0])
            exposed=keys[eligible]
            pn,pc=heads['official' if seed=='test' else 'oof']
            ix=pd.MultiIndex.from_arrays([exposed,name])
            p=pn.reindex(exposed).to_numpy(); v=pc.reindex(ix).fillna(0).to_numpy()
            dx=tracks.reindex(ix)
            strongest=dx.strongest.fillna(0).to_numpy()
            union=dx.union.fillna(0).to_numpy()
            other=np.array([max((tracks.strongest.get((key,label),0) for label in order[r] if
                                 label!=name[i] and label!=NEW),default=0)
                            for i,(key,r) in enumerate(zip(exposed,eligible))])
            sc=scene.max_track.reindex(exposed).fillna(0).to_numpy()
            pairs=table[q[eligible]][:,gallery].toarray()
            groups={a:np.flatnonzero(glabel==a) for a in np.unique(name)}
            e=np.array([np.sort(np.r_[pairs[i,groups[n]],0.,0.])[-2:] for i,n in enumerate(name)])
            size=np.array([len(groups[n]) for n in name])
            data=pd.DataFrame(dict(key=exposed,sp=species,seed=str(seed),pos=pos[eligible],
                                   true=truths[eligible],name=name,group=identity[eligible],
                                   is_new=(order[eligible,0]==NEW).astype(float),
                                   logit_prior=np.log((v+.005)/(p+.005)),
                                   pnew=p,pknown=v,first=np.log1p(e[:,1]),second=np.log1p(e[:,0]),
                                   gsz=np.log1p(size),cycle=np.log1p(strongest),spread=np.log1p(union),
                                   other=np.log1p(other),scene=np.log1p(sc)))
            tables.append(data)
    cases=pd.concat(tables,ignore_index=True)
    cases['fold']=cases.group.map(keyfold)
    cases.loc[cases.seed.eq('test'),'fold']=-1
    for (sp,seed,fold),xx in cases.groupby(['sp','seed','fold']):
        tr=(cases.sp==sp)&~cases.seed.isin(['test',seed]+list(map(str,STRESS)))&(cases.fold!=fold)
        tr&=(cases.true==NEW)|(cases.true==cases.name)
        sample=cases.loc[tr]
        # Repeated appearances receive one total observation per image identity and query.
        image=ref['qid'][sample.pos.to_numpy()]
        _,inv,counts=np.unique(image,return_inverse=True,return_counts=True)
        weights=1./counts[inv]
        y=(sample.true==sample.name).to_numpy(int)
        scores=[]
        for use in (cols,cols+extra):
            model=LogisticRegression(C=.5,solver='lbfgs',max_iter=150).fit(
                sample[use],y,sample_weight=weights)
            scores.append(model.predict_proba(xx[use])[:,1])
        control, full=scores
        promote=(xx.is_new.eq(1)&xx.cycle.gt(0)&(full>.62)&(full-control>.08))
        reject=(xx.is_new.eq(0)&xx.scene.gt(0)&(full<.38)&(control-full>.08))
        edits=xx.pos.to_numpy()[promote|reject]
        target=revised if seed=='test' else out
        target[edits,:2]=target[edits,:2][:,::-1]
    report=evaluate(ref,out); top1_counts(report,ref,out)
    report['official_changes']=int((official[:,0]!=revised[:,0]).sum())
    np.savez_compressed(ROOT/'v8_sift_cycle_calibrated_oof.npz',qi=ref['qi'],predictions=out)
    if report['official_changes']:
        file=ROOT/'v8_sift_cycle_calibrated_test.csv'
        sub.predictions=[' '.join(t) for t in revised];sub.to_csv(file,index=False);official_differences(file)
    (ROOT/'v8_sift_cycle_calibrated_results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['pooled_test_weighted'],report['official_changes'])


if __name__=='__main__':
    main()
