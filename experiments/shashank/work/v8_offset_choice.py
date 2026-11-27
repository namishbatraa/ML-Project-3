"""Calibrate the complete submitted ranking with a conditional-logit residual and a learned animal code."""
import json
import zlib

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from cohort_mass_transport import build,estimate
from v7_hyena_ensemble import head_joint,read_heads,NEW
from v8_evaluation import SUBMITTED,paired,v7_reference
from wildlife import ROOT,load

DEV={'6300','51901','44291'}
WIDTH=27
OTHER='__offlist__'


def episode(train,frame,x,sp,seed,keys,qids,before,targets,heads):
    gallery=build(train,frame,x,sp,seed)
    _,names,queries,mass,*_=gallery
    if sp=='hyena':
        updated=.25*mass+.75*estimate(gallery,'catalog',.22,confidence_weight=.25)
        use=(np.abs(updated-mass).max(1)>.04)&(mass.max(1)<.95)
        mass=np.where(use[:,None],updated,mass)
    take=pd.Index(frame.id.to_numpy()[queries]).get_indexer(qids)
    if (take<0).any():
        raise ValueError('Query outside catalog')
    independent,joint=head_joint(keys,names,heads,mass[take])
    with np.load(ROOT/'v8_codebook_cache'/f'{sp}_{seed}.npz') as a:
        u=pd.Index(a['qi']).get_indexer(keys)
        assert (u>=0).all() and np.array_equal(a['names'],names)
        code=a['features'][u]
    labels=pd.Index([*names,NEW]); novel=len(names)
    idx=labels.get_indexer(before.ravel()).reshape(-1,5)
    raw_order=np.argsort(-joint,axis=1,kind='stable')
    code_order=np.argsort(-code[:,:,5],axis=1,kind='stable')
    top=code[np.arange(len(keys)),code_order[:,0]]
    # Absolute compatibility and gallery-relative ranks carry complementary information.
    expert=code[:,:,[1,3,4,5]]
    middle=np.median(expert,axis=1,keepdims=True)
    spread=np.maximum(np.quantile(expert,.80,axis=1,keepdims=True)-middle,.03)
    scaled=((expert-middle)/spread).clip(-3,10)/3.
    novel_features=np.column_stack([top[:,1],top[:,3],top[:,4],top[:,5]-code[np.arange(len(keys)),code_order[:,1],5]])
    matrices=[]; offsets=[]; truthslots=[]; listings=[]
    for i in range(len(keys)):
        ordered=list(dict.fromkeys([*idx[i],*raw_order[i]]))
        prob=np.empty(len(labels))
        prob[ordered]=joint[i,raw_order[i]]
        select=np.array(list(dict.fromkeys([*idx[i],novel,*raw_order[i,:8],*code_order[i,:10]])))
        omit=np.setdiff1d(np.arange(len(labels)),select)
        if len(select)+1>WIDTH:
            raise ValueError('Increase shortlist capacity')
        off=np.full(WIDTH,-45.,dtype=float)
        off[:len(select)]=np.log(prob[select].clip(1e-12))
        off[len(select)]=np.log(max(1e-12,prob[omit].sum()))
        feats=np.zeros((WIDTH,12),dtype='float32')
        for j,c in enumerate(select):
            feats[j,:5]=[off[j]/5,
                 np.clip(np.log(max(joint[i,c],1e-12))-off[j],-5,5),
                 np.clip(np.log(max(independent[i,c],1e-12)/max(joint[i,c],1e-12)),-5,5),
                 c==novel,c==idx[i,0]]
            if c==novel:
                feats[j,5:9]=novel_features[i]
                feats[j,9:]=[0,0,0]
            else:
                feats[j,5:9]=scaled[i,c]
                feats[j,9:]=[1/np.sqrt(code[i,c,6]), code[i,c,6]==1,
                             (code[i,c,5]-top[i,5]).clip(-1,0)]
        feats[len(select),:5]=[off[len(select)]/5,0,0,0,0]
        choices=labels.to_numpy(str)[select].tolist()+[OTHER]
        y=choices.index(targets[i]) if targets[i] in choices else len(select)
        listings.append(choices+['']*(WIDTH-len(choices)))
        matrices.append(feats);offsets.append(off);truthslots.append(y)
    return np.asarray(matrices),np.asarray(offsets),np.asarray(truthslots),np.asarray(listings)


def coefficient(x,l,y,w):
    n,p=l.shape[0],x.shape[-1]
    desired=np.sum(x[np.arange(n),y]*w[:,None],axis=0)
    def loss(b):
        logits=l+np.einsum('ijk,k->ij',x,b)
        norm=logsumexp(logits,axis=1)
        q=np.exp(logits-norm[:,None])*w[:,None]
        value=np.dot(w,norm-logits[np.arange(n),y])+.045*np.dot(b,b)
        grad=np.einsum('ij,ijk->k',q,x)-desired+.09*b
        return value,grad
    result=minimize(loss,np.zeros(p),jac=True,method='L-BFGS-B',bounds=[(-2.5,2.5)]*p,
                    options={'maxiter':60,'ftol':1e-9})
    if not np.isfinite(result.fun):
        raise ValueError('Nonfinite fitted conditional model')
    return result.x


def propose(before,names,logits):
    ranks=before.copy()
    reward=1/np.arange(1,6.)
    for i,order in enumerate(before):
        # The off-list state has no single identity and cannot be selected.
        probs=softmax(logits[i])
        allowed=np.flatnonzero((names[i]!='')&(names[i]!=OTHER))
        ranking=allowed[np.argsort(-probs[allowed],kind='stable')]
        original=np.array([np.flatnonzero(names[i]==n)[0] for n in order])
        if ranking[0]!=original[0] and probs[ranking[0]]-probs[original[0]]<.08:
            ranking=np.r_[original[0],ranking[ranking!=original[0]]]
        alt=ranking[:5]
        if (probs[alt]-probs[original]) @ reward>.010:
            ranks[i]=names[i,alt]
    return ranks


def main():
    tr,te,frame,x=load()
    ref=v7_reference()
    baseline=pd.read_csv(SUBMITTED)
    test=np.array(baseline.predictions.str.split().tolist())
    meta=[];collection=[]
    table=pd.DataFrame({k:ref[k] for k in ('sp','split','qi','qid','identity','truth')})
    table['row']=np.arange(len(table)); table['seed']=table.split.astype(str)
    folds=lambda ids: np.array([zlib.crc32(v.encode())%5 for v in ids])
    table['fold']=folds(table.identity)
    official=pd.DataFrame(dict(sp=te.species,seed='test',qi=te.id,qid=te.id,row=np.arange(len(te)),truth='',fold=-1))
    for source,data,orders in [('oof',table,ref['predictions']),('official',official,test)]:
        head=read_heads(ROOT/f'v7_hyena_head_{source}.npz')
        for (sp,seed),d in data.groupby(['sp','seed']):
            if sp=='hyena' and seed=='90131':
                continue
            s=seed if seed=='test' else int(seed)
            collection.append(episode(tr,frame,x,sp,s,d.qi.to_numpy(),d.qid.to_numpy(),
                                      orders[d.row],d.truth.to_numpy(),head))
            meta.append(d)
    m=pd.concat(meta,ignore_index=True)
    f,off,y,names=[np.concatenate(z) for z in zip(*collection)]
    raw=off.copy();aug=off.copy()
    for (sp,seed,fold),rows in m.groupby(['sp','seed','fold']).indices.items():
        sel=np.flatnonzero(m.sp.eq(sp)&m.seed.isin(DEV-{seed})&m.fold.ne(fold))
        w=1/m.iloc[sel].groupby('qid').qid.transform('size').to_numpy();w/=w.sum()
        for width,t in [(5,raw),(f.shape[-1],aug)]:
            b=coefficient(f[sel,:,:width],off[sel],y[sel],w)
            t[rows]+=np.einsum('ijk,k->ij',f[rows,:,:width],b)
    scored={}
    for mode,logits in [('control',raw),('learned',aug),('network_only',off+aug-raw)]:
        val,testout=ref['predictions'].copy(),test.copy()
        for is_test,d in m.groupby(m.seed.eq('test')):
            target=testout if is_test else val
            target[d.row]=propose(target[d.row],names[d.index],logits[d.index])
        scored[mode]=paired(ref,val)
        np.savez_compressed(ROOT/f'v8_offset_{mode}_oof.npz',qi=ref['qi'],predictions=val)
        np.savez_compressed(ROOT/f'v8_offset_{mode}_test.npz',id=te.id.to_numpy(str),predictions=testout)
        p=scored[mode]['pooled_test_weighted']
        print(mode,p['delta'],p['top1_wins'],p['top1_losses'],flush=True)
    (ROOT/'v8_offset_choice_results.json').write_text(json.dumps(scored,indent=2)+'\n')


if __name__=='__main__':
    main()
