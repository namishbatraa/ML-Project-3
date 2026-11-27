"""Estimate local known-versus-unknown context density using unrelated, unlabeled cohort anchors."""
import json
import zlib

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler
from sklearn.utils.extmath import randomized_svd

from identity_likelihood import viewpoint_groups
from sift_query_links import catalog_split
from v8_evaluation import SUBMITTED, check_official, paired, v7_reference
from v8_sift_scenery import priors
from wildlife import ROOT, load, normalize

NEW='new_individual'
HARD={'73991','8881','69761'}
CONTROL=['first_novel','named_log_odds','pnew','pknown','raw_gallery','count','left','right']
N_DENSITY=4


def fold(name):
    return zlib.crc32(str(name).encode())%5


def spaces(features, gallery, query, labels):
    # The lowest between-identity variance directions emphasize context that varies
    # within a catalog animal, reducing direct recognition of the animal itself.
    g=normalize(features[gallery]); q=normalize(features[query]); center=g.mean(0)
    g=g-center; q=q-center
    _,s,axes=randomized_svd(g,n_components=min(104,min(g.shape)-1),n_iter=3,random_state=9102)
    transform=axes.T / np.maximum(s,np.median(s)/3)
    gr,qr=g@transform,q@transform
    _, codes, counts=np.unique(labels,return_inverse=True,return_counts=True)
    centers=np.zeros((len(counts),gr.shape[1]),np.float64)
    np.add.at(centers,codes,gr)
    centers/=np.sqrt(counts)[:,None]
    _,direction=np.linalg.eigh(centers.T@centers)
    nuisance=normalize(qr@direction[:,:min(40,len(s)//2)])
    plain=normalize(q)
    return (plain@plain.T).astype(np.float32),(nuisance@nuisance.T).astype(np.float32)


def matched_density(raw,nuisance,raw_unc,prox,view,guess,flags,component,rows,banks,rng):
    # Banks only contain rows whose source classifiers held out the same animal fold.
    anchors=banks[flags[banks]!=0]
    if len(anchors)<12:
        return np.zeros((len(rows),2*N_DENSITY)), np.zeros((len(rows),2))
    kind=flags[anchors].copy()
    size=np.bincount(component[anchors])
    base=1./size[component[anchors]]
    strata=view[anchors]*3+np.searchsorted(np.quantile(prox,[1/3,2/3]),prox[anchors])
    shuffled=kind.copy()
    for cell in np.unique(strata):
        members=np.flatnonzero(strata==cell)
        shuffled[members]=rng.permutation(kind[members])
    pair=np.ix_(rows,anchors)
    near=raw_unc[pair]
    top=np.partition(raw_unc[rows],-6,axis=1)[:,-6]
    keep=((component[rows,None]!=component[anchors]) & (guess[rows,None]!=guess[anchors]) &
          (near<np.minimum(top[:,None],.60)))
    viewweight=np.where(view[rows,None]==view[anchors],1.,.40)
    all_values=[]; eff=None
    for classes in (kind,shuffled):
        weights=[]
        for direction in (1,-1):
            own=classes==direction; rival=classes==-direction
            a=np.bincount(strata[own],weights=base[own],minlength=9)
            b=np.bincount(strata[rival],weights=base[rival],minlength=9)
            matched=np.minimum(a,b)/np.maximum(a,1e-6)
            weights.append(keep*viewweight*(base*own*matched[strata]))
        total=[w.sum(1) for w in weights]
        sizes=np.stack([t*t/np.maximum((w*w).sum(1),1e-12) for w,t in zip(weights,total)],axis=1)
        valid=sizes.min(1)>=4
        contrasts=[]
        for sim,temp in ((raw,.10),(raw,.22),(nuisance,.12),(nuisance,.25)):
            kernel=np.exp(np.clip(sim[pair]/temp,-15.,12.))
            density=[(w*kernel).sum(1)/np.maximum(t,1e-12) for w,t in zip(weights,total)]
            ratio=np.log(np.maximum(density[0],1e-9)/np.maximum(density[1],1e-9))
            contrasts.append(np.where(valid,ratio.clip(-4.,4.),0.))
        all_values.extend(contrasts)
        if eff is None:
            eff=sizes
    return np.column_stack(all_values),eff


def build():
    tr,te,frame,x=load(); ref=v7_reference(); scores=ref['predictions']
    official=pd.read_csv(SUBMITTED); test_rank=np.array(official.predictions.str.split().tolist())
    heads={k:priors(k) for k in ('oof','official')}
    original=np.load(ROOT/'cosine.npy',mmap_mode='r')
    cases=[]; stats={}
    for species in ('hyena','leopard'):
        for seed in ['test',*np.unique(ref['split'][ref['sp']==species]).tolist()]:
            if species=='hyena' and seed==90131:
                continue
            g,q=catalog_split(tr,frame,species,seed)
            if seed=='test':
                pos=q-len(tr); keys=te.id.to_numpy()[pos]; order=test_rank[pos]
                ids=np.full(len(pos),''); truth=np.full(len(pos),''); qids=keys
                f=np.array([fold(v) for v in keys])
            else:
                pos=np.flatnonzero((ref['sp']==species)&(ref['split']==seed))
                assert np.array_equal(np.sort(q),np.sort(ref['qidx'][pos]))
                q=ref['qidx'][pos];keys=ref['qi'][pos];order=scores[pos]
                ids=ref['identity'][pos];truth=ref['truth'][pos];qids=ref['qid'][pos]
                f=np.array([fold(v) for v in ids])
            labels=frame.identity.to_numpy()[g]
            side=viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy()[q])
            view=np.where(side=='left',1,np.where(side=='right',2,0))
            raw_unc=original[np.ix_(q,q)]
            nearest=original[np.ix_(q,g)].max(1)
            top=np.argpartition(-raw_unc,4,axis=1)[:,:5]
            graph=np.zeros_like(raw_unc,dtype=bool)
            np.put_along_axis(graph,top,True,axis=1)
            graph=((graph&graph.T)&(raw_unc>=.55))|(raw_unc>=.86)
            _,component=connected_components(csr_matrix(graph),directed=False)
            raw,nuisance=spaces(x,g,q,labels)
            named=np.where(order[:,0]==NEW,order[:,1],order[:,0])
            pn,pc=heads['official' if seed=='test' else 'oof']
            p=pn.reindex(keys).to_numpy(); v=pc.reindex(pd.MultiIndex.from_arrays([keys,named])).fillna(0).to_numpy()
            flags=np.zeros(len(q),int)
            flags[(p>=.80)&(order[:,0]==NEW)]=1
            flags[(p<=.12)&(v>=.62)&(order[:,0]!=NEW)]=-1
            is_open=(order[:,:2]==NEW).any(1)
            rng=np.random.default_rng(1451)
            values=np.zeros((len(q),2*N_DENSITY)); effs=np.zeros((len(q),2))
            for k in range(5):
                bank=np.flatnonzero(f==k)
                rows=np.flatnonzero(is_open) if seed=='test' else np.flatnonzero(is_open&(f==k))
                if not len(rows):
                    continue
                data,eff=matched_density(raw,nuisance,raw_unc,nearest,view,named,flags,component,rows,bank,rng)
                weight=.20 if seed=='test' else 1.
                values[rows]+=weight*data; effs[rows]+=weight*eff
            indexes=np.flatnonzero(is_open)
            freq=dict(zip(*np.unique(labels,return_counts=True)))
            df=pd.DataFrame(dict(key=keys,pos=pos,qid=qids,group=ids,seed=str(seed),sp=species,
                                 fold=f if seed!='test' else -1,truth=truth,named=named,
                                 first_novel=(order[:,0]==NEW).astype(float),
                                 named_log_odds=np.log((v+.005)/(p+.005)),pnew=p,pknown=v,
                                 raw_gallery=nearest,count=np.log1p([freq[name] for name in named]),
                                 left=(view==1).astype(float),right=(view==2).astype(float),
                                 ess=effs.min(1)))
            for n in range(values.shape[1]):
                df[f'z{n}']=values[:,n]
            cases.append(df.iloc[indexes])
            stats[f'{species}_{seed}']=dict(novel_bank=int((flags==1).sum()),known_bank=int((flags==-1).sum()),
                                            eligible=int(len(indexes)), with_density=int((np.abs(values[indexes,:4]).max(1)>0).sum()),
                                            median_effective_size=float(np.median(effs[indexes].min(1))))
            print(species,seed,stats[f'{species}_{seed}'],flush=True)
    return pd.concat(cases,ignore_index=True),stats,ref,official


def run():
    cases,stats,ref,sub=build()
    base=ref['predictions']; initial=np.array(sub.predictions.str.split().tolist())
    outputs={mode:(base.copy(),initial.copy()) for mode in ['full','control','shuffled']}
    forecasts={name:np.zeros(len(cases)) for name in outputs}
    real=[f'z{i}' for i in range(N_DENSITY)]
    shuffled=[f'z{i}' for i in range(N_DENSITY,2*N_DENSITY)]
    for (sp,seed,outfold),test in cases.groupby(['sp','seed','fold']):
        use=(cases.sp==sp)&~cases.seed.isin(HARD|{'test',seed})&(cases.fold!=outfold)
        use&=(cases.truth==NEW)|(cases.truth==cases.named)
        fitting=cases[use]
        _,inv,n=np.unique(fitting.qid,return_inverse=True,return_counts=True)
        weights=1./n[inv]
        for mode,cols in [('full',CONTROL+real),('control',CONTROL),('shuffled',CONTROL+shuffled)]:
            s=StandardScaler().fit(fitting[cols],sample_weight=weights)
            model=LogisticRegression(C=.18,max_iter=220).fit(s.transform(fitting[cols]).clip(-6,6),
                                                             fitting.truth.eq(NEW),sample_weight=weights)
            forecasts[mode][test.index]=model.predict_proba(s.transform(test[cols]).clip(-6,6))[:,1]
    already_novel=cases.first_novel.to_numpy().astype(bool)
    p0=forecasts['control']; pf=forecasts['full']; ps=forecasts['shuffled']
    # Require a probability advantage over both the ordinary and permuted controls.
    # A higher probability moves novelty up, and a lower probability moves the name up.
    valid=(cases[real].abs().max(1).to_numpy()>0)&(cases.ess.to_numpy()>=4)
    actions={
        'full':valid & (((~already_novel)&(pf>.62)&(pf-p0>.065)&(pf-ps>.04)) |
                        (already_novel&(pf<.38)&(p0-pf>.065)&(ps-pf>.04))),
        'shuffled':valid & (((~already_novel)&(ps>.62)&(ps-p0>.065)&(ps-pf>.04)) |
                            (already_novel&(ps<.38)&(p0-ps>.065)&(pf-ps>.04))),
        'control':((~already_novel)&(p0>.62)) | (already_novel&(p0<.38))}
    result={'episodes':stats}
    for mode,action in actions.items():
        val,official=outputs[mode]
        for is_test,target in [(False,val),(True,official)]:
            select=cases.loc[action & (cases.seed.eq('test').to_numpy()==is_test),'pos'].to_numpy()
            target[select,:2]=target[select,:2][:,::-1]
        report=paired(ref,val)
        path=ROOT/f'v8_shadow_{mode}_oof.npz'
        np.savez_compressed(path,qi=ref['qi'],predictions=val)
        report['official_changes']=int((official[:,0]!=initial[:,0]).sum())
        if mode=='full' and report['official_changes']:
            filename=ROOT/'v8_shadow_full_test.csv'
            sub.predictions=[' '.join(t) for t in official]
            sub.to_csv(filename,index=False);check_official(filename)
        check=cases.seed.ne('test')&((cases.truth==NEW)|(cases.truth==cases.named))
        report['binary_novelty_logloss']=float(log_loss(cases.truth[check].eq(NEW),forecasts[mode][check]))
        result[mode]=report
        print(mode,report['pooled_test_weighted'],report['official_changes'],report['binary_novelty_logloss'],flush=True)
    (ROOT/'v8_shadow_results.json').write_text(json.dumps(result,indent=2)+'\n')
    cases.to_pickle(ROOT/'v8_shadow_features.pkl')


if __name__=='__main__':
    run()
