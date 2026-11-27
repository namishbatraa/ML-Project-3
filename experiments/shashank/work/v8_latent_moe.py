"""Conditional-likelihood mixture of four learned animal-identity experts."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit, logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from cohort_mass_transport import build, estimate
from identity_likelihood import viewpoint_groups
from sift_query_links import catalog_split
from v4_paired_evaluation import evaluate
from v5_model_evaluation import top1_counts
from v7_hyena_ensemble import read_heads, head_joint
from v8_evaluation import v7_reference, check_official
from v8_latent_flank import pooled_model, V7, NEW, DEV
from wildlife import DATA, ROOT, load

CACHE=ROOT/'v8_latent_moe_cache'
BETA=np.geomspace(.28,8.,19)
BASE=np.array([.60,.40,0.,0.])
PRIOR=np.array([.54,.34,.06,.06])


def centered(z):
    return (z-z.mean(1,keepdims=True))/np.maximum(z.std(1,keepdims=True),.025)


def prepare():
    CACHE.mkdir(exist_ok=True)
    tr,test,frame,x=load()
    ref=v7_reference()
    old=pd.read_csv(V7)
    if not old.id.equals(test.id):
        raise ValueError('V7 and official test do not align')
    before=np.vstack([ref['predictions'],old.predictions.str.split().tolist()])
    seed=np.r_[ref['split'],np.full(len(test),-1)]
    species=np.r_[ref['sp'],test.species]
    keys=np.r_[ref['qi'],test.id]
    qr=np.r_[ref['qidx'],np.arange(len(test))+len(tr)]
    truth=np.r_[ref['truth'],np.full(len(test),'')]
    views=viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    heads=[read_heads(ROOT/f'v7_hyena_head_{s}.npz') for s in ('oof','official')]
    for (sp,s),rows in pd.DataFrame(dict(sp=species,s=seed)).groupby(['sp','s']).indices.items():
        if sp=='hyena' and s==90131:
            continue
        split='test' if s<0 else int(s)
        path=CACHE/f'{sp}_{split}.npz'
        if path.exists():
            continue
        gallery,q=catalog_split(tr,frame,sp,split)
        queries=qr[rows]
        assert not np.intersect1d(queries,gallery).size and np.array_equal(np.sort(q),np.sort(queries))
        bundle=build(tr,frame,x,sp,split)
        _,names,q2,mass,*_=bundle
        names=np.asarray(names,str)
        pos=pd.Index(q2).get_indexer(queries)
        if np.any(pos<0):
            raise ValueError('Mismatched legacy gallery')
        if sp=='hyena':
            model=estimate(bundle,'catalog',.22,confidence_weight=.25)
            transport=.25*mass+.75*model
            apply=(abs(transport-mass).max(1)>.04)&(mass.max(1)<.95)
            mass=np.where(apply[:,None],transport,mass)
        mass=mass[pos]
        boosted,_=head_joint(keys[rows],names,heads[int(s<0)],mass)
        p3=boosted[:,:-1]/np.maximum(1-boosted[:,-1:],1e-12)
        p2=mass[:,:-1]/np.maximum(1-mass[:,-1:],1e-12)
        latent_names,mats,count,size=pooled_model(x,gallery,queries,frame.identity.to_numpy(),views)
        if not np.array_equal(latent_names,names):
            raise ValueError('Flank expert gallery mismatch')
        with np.load(ROOT/'v8_codebook_cache'/f'{sp}_{split}.npz') as f:
            take=pd.Index(f['qi']).get_indexer(keys[rows])
            ix=pd.Index(f['names']).get_indexer(names)
            assert min(take)>=0 and min(ix)>=0 and len(ix)==len(f['names'])
            code=f['features'][take][:,ix,5]
        logits=np.stack([np.log(p3.clip(1e-12)),np.log(p2.clip(1e-12)),centered(mats[-1]),centered(code)],2).astype(np.float32)
        idx=np.arange(len(rows))
        leader=logits.argmax(axis=1)
        named=np.where(before[rows,0]==NEW,before[rows,1],before[rows,0])
        current=pd.Index(names).get_indexer(named)
        if np.any(current<0): raise ValueError('Anchor identity outside gallery')
        # Derive the gate covariates with no access to query truth.
        ordered=np.partition(logits,-2,axis=1)[:,-2:]
        gap=ordered[:,-1]-ordered[:,-2]
        gate=np.column_stack([gap, (leader[:,0]==leader[:,1]),(leader==current[:,None]).mean(1),
                              (leader[:,2]==leader[:,3]),np.log1p(size[current]),
                              np.log1p(count[idx,current]),np.minimum(mass[:,-1],boosted[:,-1]),
                              (before[rows,0]==NEW)]).astype('float32')
        target=pd.Index(names).get_indexer(truth[rows])
        known=target>=0
        truth_log=np.zeros((len(rows),4,len(BETA)),np.float32)
        for j in range(4):
            z=logits[known,:,j]
            correct=z[np.arange(len(z)),target[known]]
            for b,beta in enumerate(BETA):
                truth_log[known,j,b]=correct*beta-logsumexp(z*beta,axis=1)
        np.savez(path,rows=rows,keys=keys[rows].astype(str),names=names,logits=logits,gate=gate,
                 prior=np.stack([boosted[:,-1],mass[:,-1]],1),target=target,truth_log=truth_log)
        print(sp,split,len(rows),flush=True)


def fit_gate(features, likelihood, weight, learn):
    x=features if learn else features[:,:1]
    width=x.shape[1]
    penalty=np.full((width,4),.019)
    penalty[0]=.003
    weight=weight/weight.sum()
    def objective(raw):
        coef=raw.reshape(width,4)
        opinion=softmax(np.log(PRIOR)+x@coef,axis=1)
        w=.80*opinion+.20*BASE
        mixture=np.maximum((w*likelihood).sum(1),1e-20)
        loss=-(weight*np.log(mixture)).sum()+.5*np.sum(penalty*coef**2)
        direction=-.8*(weight/mixture)[:,None]*opinion*(likelihood-(likelihood*opinion).sum(1,keepdims=True))
        return loss,(x.T@direction+penalty*coef).ravel()
    res=minimize(objective,np.zeros(width*4),method='L-BFGS-B',jac=True,
                 options={'maxiter':100,'ftol':1e-9})
    if not res.success:
        raise RuntimeError(res.message)
    return res.x.reshape(width,4)


def predict_gate(x,coef):
    return .80*softmax(np.log(PRIOR)+x[:,:len(coef)]@coef,axis=1)+.20*BASE


def rankers(orders,names,known,novel,per_expert,old_probs):
    names=np.r_[names,np.array([NEW])]
    cat=pd.Index(names)
    unknown=len(names)-1
    b=cat.get_indexer(orders.ravel()).reshape(orders.shape)
    if np.any(b<0): raise ValueError('Invalid V7 candidate')
    joint=np.column_stack([known*(1-novel[:,None]),novel])
    row=np.arange(len(b))
    anchored=.92*joint
    anchored[row[:,None],b]+=.08*np.array([.64,.22,.08,.04,.02])
    aggressive=b.copy(); conservative=b.copy(); guarded=b.copy()
    rr=1/np.arange(1,6)
    top=np.argsort(-anchored,axis=1,kind='stable')[:,:5]
    gain=((np.take_along_axis(anchored,top,axis=1)-np.take_along_axis(anchored,b,axis=1))*rr).sum(1)
    active=gain>.025
    aggressive[active]=top[active]
    per_top=np.argmax(per_expert,axis=1)
    def tail(i,ranking):
        out=ranking.copy()
        free=np.flatnonzero((np.arange(5)>0)&(out!=unknown))
        if not len(free):
            return out
        p=known[i].copy()
        if out[0]!=unknown:
            p[out[0]]=0.
        p/=max(p.sum(),1.e-12)
        p*=.96
        slot=rr[free]/rr[free].sum()
        p[out[free]]+=.04*slot
        desired=np.argsort(-p,kind='stable')[:len(free)]
        if np.sum((p[desired]-p[out[free]])*rr[free])>.045*rr[free[0]]:
            out[free]=desired
        return out
    for i,original in enumerate(b):
        conservative[i]=tail(i,original)
        choice=int(top[i,0])
        proposal=original.copy()
        if choice!=original[0] and choice in original[:3] and anchored[i,choice]-anchored[i,original[0]]>.14:
            if choice==unknown:
                insist=np.all(old_probs[i]>0.50)
            else:
                insist=np.sum(per_top[i]==choice)>=2
            if insist:
                k=int(np.flatnonzero(original==choice)[0])
                proposal[[0,k]]=proposal[[k,0]]
        guarded[i]=tail(i,proposal)
    return {'aggressive':names[aggressive], 'known':names[conservative], 'guarded':names[guarded]}


def run():
    ref=v7_reference()
    v7=pd.read_csv(V7)
    n=len(ref['qi'])
    base=np.vstack([ref['predictions'],np.array(v7.predictions.str.split().tolist())])
    keys=np.r_[ref['qi'],v7.id]
    ids=np.r_[ref['qid'],v7.id]
    uid=np.r_[ref['identity'],np.full(len(v7),'')]
    test=pd.read_csv(DATA/'reid_student_data_main/test.csv')
    if not v7.id.equals(test.id): raise ValueError('Incorrect official test order')
    species=np.r_[ref['sp'],test.species.to_numpy()]
    seeds=np.r_[ref['split'],np.full(len(v7),-1)]
    animals=np.unique(ref['identity'])
    np.random.default_rng(45219).shuffle(animals)
    fold=pd.Series(np.arange(len(animals))%5,index=animals).reindex(uid).fillna(-1).to_numpy(int)
    parts={}
    for (sp,s),rows in pd.DataFrame(dict(sp=species,s=seeds)).groupby(['sp','s']).indices.items():
        if sp=='hyena' and s==90131:
            continue
        source=CACHE/f"{sp}_{'test' if s==-1 else s}.npz"
        with np.load(source) as z:
            parts[(sp,s)]={k:z[k] for k in z}
        assert np.array_equal(keys[rows],parts[(sp,s)]['keys'])
    ylog=np.zeros((len(ids),4,len(BETA)),np.float32)
    features=np.full((len(ids),next(iter(parts.values()))['gate'].shape[1]),np.nan)
    prior=np.full((len(ids),2),np.nan)
    target=np.full(len(ids),-2,int)
    for case in parts.values():
        r=case['rows']
        ylog[r]=case['truth_log']
        features[r]=case['gate']
        prior[r]=case['prior']
        target[r]=case['target']
    modes={'static':False,'gated':True}
    forecasts={f'{mode}_{action}':base.copy() for mode in modes for action in ('known','guarded','aggressive')}
    scores={k:[] for k in modes}
    all_fits=[]
    standard=np.log(np.array([1.,1.,2.5,2.5]))
    novelty_x=logit(np.clip(prior,.001,.999))
    novelty_x=np.c_[novelty_x,np.abs(novelty_x[:,0]-novelty_x[:,1]),base[:,0]==NEW]
    eligible=np.isin(seeds,list(DEV))&(target!=-2)
    for (sp,s),case in parts.items():
        idx=case['rows']
        for outer in np.unique(fold[idx]):
            pick=fold[idx]==outer
            ix=idx[pick]
            source=eligible&(species==sp)&(seeds!=s)&(fold!=outer)
            used=source&(target>=0)
            y_train=ylog[used]
            sid=ids[used]
            w=1/pd.Series(sid).map(pd.Series(sid).value_counts()).to_numpy()
            nll=-(y_train*w[:,None,None]).sum(0)/w.sum()
            best=np.argmin(nll+.004*(np.log(BETA)[None,:]-standard[:,None])**2,axis=1)
            beta=BETA[best]
            yfit=np.exp(y_train[:,np.arange(4),best].astype(float))
            standardizer=StandardScaler().fit(features[used],sample_weight=w)
            xx=np.c_[np.ones(used.sum()),standardizer.transform(features[used]).clip(-5,5)]
            xe=np.c_[np.ones(len(ix)),standardizer.transform(features[ix]).clip(-5,5)]
            sig=ids[source]
            wnov=1/pd.Series(sig).map(pd.Series(sig).value_counts()).to_numpy()
            novelty=LogisticRegression(C=.05,max_iter=140).fit(novelty_x[source].clip(-10,10),
                            target[source]<0,sample_weight=wnov/wnov.mean())
            pn=.65*novelty.predict_proba(novelty_x[ix].clip(-10,10))[:,1]+.35*prior[ix].mean(1)
            distributions=softmax(case['logits'][pick]*beta[None,None,:],axis=1)
            actual=target[ix]
            for mode,learn in modes.items():
                fitted=fit_gate(xx,yfit,w,learn)
                gate=predict_gate(xe,fitted)
                p=(distributions*gate[:,None,:]).sum(axis=2)
                if not np.allclose(p.sum(1),1): raise ValueError('Conditional mass mismatch')
                predictions=rankers(base[ix],case['names'],p,pn,distributions,prior[ix])
                for action,value in predictions.items():
                    forecasts[f'{mode}_{action}'][ix]=value
                if s>=0:
                    valid=actual>=0; yy=actual[valid]
                    val=p[np.flatnonzero(valid),yy]
                    if valid.any(): scores[mode].extend((-np.log(val.clip(1e-12))).tolist())
                all_fits.append(dict(species=sp,episode=int(s),fold=int(outer),model=mode,known_queries=int(used.sum()),
                                     beta=beta.tolist(),weights=gate.mean(0).tolist()))
        print('scored',sp,s,flush=True)
    reports={}
    for name,p in forecasts.items():
        rep=evaluate(ref,p[:n])
        top1_counts(rep,ref,p[:n])
        rep['official_first']=int((p[n:,0]!=base[n:,0]).sum())
        rep['official_changed']=int((p[n:]!=base[n:]).any(1).sum())
        np.savez_compressed(ROOT/f'v8_latent_moe_{name}_oof.npz',qi=ref['qi'],predictions=p[:n])
        np.savez_compressed(ROOT/f'v8_latent_moe_{name}_official.npz',id=v7.id.to_numpy(str),predictions=p[n:])
        z=rep['pooled_test_weighted']
        if z['delta']>0 and all(h['delta']>=0 for h in rep['historical_checks'].values()) and rep['official_changed']:
            path=ROOT/f'v8_latent_moe_{name}_candidate.csv'
            out=v7.copy()
            out['predictions']=[' '.join(row) for row in p[n:]]
            out.to_csv(path,index=False)
            rep['official_validation']=check_official(path)
        print(name,round(z['delta'],7),z['top1_wins'],z['top1_losses'],rep['official_changed'],rep['official_first'],
              {k:round(v['delta'],7) for k,v in rep['historical_checks'].items()},flush=True)
        reports[name]=rep
    results={'conditional_logloss':{k:float(np.mean(v)) for k,v in scores.items()},'fits':all_fits,'reports':reports}
    (ROOT/'v8_latent_moe_results.json').write_text(json.dumps(results,indent=2)+'\n')
    print('logloss',results['conditional_logloss'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['prepare','run','all'],default='all',nargs='?')
    arg=parser.parse_args()
    if arg.mode in ('all','prepare'):
        prepare()
    if arg.mode in ('all','run'):
        run()
