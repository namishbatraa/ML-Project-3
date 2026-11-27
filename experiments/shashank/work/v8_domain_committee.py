"""Combine gallery-specific signals for V7's first/second named-versus-new decisions."""
import json
from pathlib import Path
import zlib

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from v8_calibration import build as read_odds,DEV
from v8_evaluation import SUBMITTED,v7_reference,paired
from wildlife import ROOT

NEW='new_individual'


def arrays(cache):
    ref,test,odds=read_odds(cache)
    t=pd.read_pickle(ROOT/'v8_shadow_features.pkl')
    # The shadow gallery that supplied each row's density excluded its source head fold.
    t=t.merge(odds[['qi','v2','v3','inliers','numgal','mlprank']],left_on='key',right_on='qi',validate='one_to_one')
    t['hyena']=t.sp.eq('hyena').astype(float)
    t['outer']=[-1 if k=='test' else zlib.crc32(g.encode())%5 for k,g in zip(t.seed,t.group)]
    t['hit']=t.truth.eq(t.named)
    t['decisive']=t.hit|t.truth.eq(NEW)
    t['first_novel']=t.first_novel.astype(bool)
    allkeys=pd.Index(np.r_[ref['qi'],test.id.to_numpy(str)])
    ix=allkeys.get_indexer(t.key)
    assert (ix>=0).all() and t.key.is_unique
    with np.load(ROOT/'v8_critic_stability_evidence.npz') as a:
        ind=pd.Index(a['qi']).get_indexer(t.key)
        assert (ind>=0).all()
        raw=a['raw'][ind]; perturbed=a['perturbed'][ind]
    with np.load(ROOT/'v8_latent_flank_features.npz') as a:
        flank=a['extra'][ix]
    v2=t[['v2','v3','hyena','left','right']].to_numpy()
    base=np.c_[raw,v2]
    code=np.full((len(t),10),np.nan)
    for (sp,seed),rows in t.groupby(['sp','seed']).indices.items():
        with np.load(ROOT/'v8_codebook_cache'/f'{sp}_{seed}.npz') as a:
            j=pd.Index(a['qi']).get_indexer(t.key.iloc[rows]);c=pd.Index(a['names']).get_indexer(t.named.iloc[rows])
            assert (j>=0).all() and (c>=0).all()
            mat=a['features'][j]; own=mat[np.arange(len(rows)),c]
            code[rows]=np.c_[own[:,:6],np.log1p(own[:,6]),mat[:,:,5].max(1)-own[:,5],
                             mat[:,:,1].max(1)-own[:,1],mat[:,:,3].max(1)-own[:,3]]
    shadow=t[['z0','z1','z2','z3','ess']].to_numpy()
    signals=[code,perturbed,flank,shadow]
    # Only observable quality/margin features enter the domain discriminator.
    domain=t[['pnew','pknown','raw_gallery','inliers','numgal','left','right','first_novel','v2','v3']].to_numpy(float)
    domain[:,3:5]=np.log1p(domain[:,3:5])
    return ref,test,t,base,signals,domain


def clean(src):
    src=src.copy();src[~np.isfinite(src)]=np.nan
    return SimpleImputer(keep_empty_features=True).fit_transform(src)


def importance(x,idx,test,w):
    z=np.r_[idx,test];label=np.r_[np.zeros(len(idx)),np.ones(len(test))]
    weights=np.r_[w/w.sum(),np.full(len(test),1/len(test))]
    sc=StandardScaler().fit(x[z],sample_weight=weights)
    tr=sc.transform(x[z]).clip(-5,5)
    model=LogisticRegression(C=.045,max_iter=120).fit(tr,label,sample_weight=weights*len(z)*.5)
    return np.exp(model.decision_function(tr[:len(idx)]).clip(np.log(.40),np.log(2.50)))


def predict(t,base,signals,domain):
    raw=clean(base)
    feat=[raw,*[np.c_[raw,clean(f)] for f in signals]]
    domain=clean(domain)
    result=np.zeros(len(t)); gate=np.zeros(len(t),dtype=bool); votes=np.zeros(len(t)); control=np.zeros(len(t))
    goal=t.hit.to_numpy().astype(float)
    for (sp,seed,fold),rows in t.groupby(['sp','seed','outer']).indices.items():
        tr=np.flatnonzero(t.seed.isin(DEV-{seed})&t.outer.ne(fold)&t.decisive)
        # Pool species for the base relation, weighting the target species more.
        nfold=(fold+1)%5 if fold>=0 else 1
        fit=tr[t.outer.to_numpy()[tr]!=nfold]; cal=tr[t.outer.to_numpy()[tr]==nfold]
        assert not set(t.group.iloc[tr]) & set(t.group.iloc[rows]) if seed!='test' else True
        def weights(idx):
            weights=1/t.iloc[idx].groupby('qid').qid.transform('size').to_numpy(float)
            weights *= np.where(t.sp.to_numpy()[idx]==sp,1.,.4)
            weights *= importance(domain,idx,rows,weights)
            return weights/weights.mean()
        w=weights(fit);wc=weights(cal)
        # Keep calibration cases and held-out animals out of the four supervised learners.
        cols=[];query=np.r_[cal,rows]
        for x in feat:
            scale=StandardScaler().fit(x[fit],sample_weight=w)
            learner=LogisticRegression(C=.07,max_iter=240).fit(scale.transform(x[fit]).clip(-6,6),goal[fit],sample_weight=w)
            cols.append(learner.decision_function(scale.transform(x[query]).clip(-6,6)))
        logits=np.column_stack(cols)
        # Learn residual weights on fresh animals, penalizing strong departures
        # from equal contributions. A shared baseline is counted once.
        b=logits[:,0]; dx=logits[:,1:]-b[:,None]
        def loss(args):
            score=b[:len(cal)]+args[0]+dx[:len(cal)]@args[1:]
            p=expit(score)
            l=np.average(np.logaddexp(0.,score)-goal[cal]*score,weights=wc)
            resid=(p-goal[cal])*wc/wc.sum()
            pen=.06*args[0]**2+.05*((args[1:]-.25)**2).sum()
            return l+pen,np.r_[resid.sum()+.12*args[0],dx[:len(cal)].T@resid+.10*(args[1:]-.25)]
        opt=minimize(loss,[0.,.25,.25,.25,.25],jac=True,bounds=[(-.55,.55),*[(0.,1.)]*4],method='L-BFGS-B')
        p=expit(b+opt.x[0]+dx@opt.x[1:])
        dir1=t.first_novel.to_numpy()[query]
        support=np.where(dir1[:,None],logits[:,1:]>0,logits[:,1:]<0).sum(1)
        confidence=np.where(dir1,p,1-p)
        switch=(support>=3)&(confidence>=.60)
        result[rows]=p[len(cal):];votes[rows]=support[len(cal):];control[rows]=expit(b[len(cal):])
        # Conservative variant requires replicated animal-level wins in untouched
        # calibration animals in this direction. Abstain on weak support.
        for direction in (True,False):
            selected=np.flatnonzero(switch[:len(cal)]&(dir1[:len(cal)]==direction))
            local=cal[selected];win=(goal[local] if direction else 1-goal[local])-.5
            groups=pd.Series(win,index=t.group.iloc[local].to_numpy()).groupby(level=0).sum()
            wcount=(groups>0).sum();losses=(groups<0).sum()
            if wcount>=5 and wcount>=1.5*max(1,losses):
                gate[rows[dir1[len(cal):]==direction]]=True
    return result,votes,gate,control


def main(cache):
    ref,test,t,base,signals,domain=arrays(cache)
    p,votes,gate,control=predict(t,base,signals,domain)
    known=t.first_novel.to_numpy();conf=np.where(known,p,1-p)
    changed=(votes>=3)&(conf>=.60)
    report={}
    for title,m in [('direct',changed),('calibrated',changed&gate),('raw',np.where(known,control,1-control)>=.60)]:
        val=ref['predictions'].copy();out=np.array(test.predictions.str.split().tolist())
        for official,ranking in [(True,out),(False,val)]:
            loc=t.loc[m & (t.seed.eq('test').to_numpy()==official),'pos'].to_numpy()
            ranking[loc,:2]=ranking[loc,1::-1]
        r=paired(ref,val)
        r['official_first']=int((out[:,0]!=test.predictions.str.split().str[0]).sum())
        report[title]=r
        np.savez_compressed(ROOT/f'v8_committee_{title}_oof.npz',qi=ref['qi'],predictions=val)
        np.savez_compressed(ROOT/f'v8_committee_{title}_test.npz',id=test.id.to_numpy(str),predictions=out)
        a=r['pooled_test_weighted'];print(title,a['delta'],a['top1_wins'],a['top1_losses'],r['official_first'],flush=True)
    (ROOT/'v8_domain_committee_results.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--cache',required=True,type=Path)
    main(parser.parse_args().cache)
