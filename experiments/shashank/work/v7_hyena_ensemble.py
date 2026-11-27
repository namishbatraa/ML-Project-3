"""Combine the identity-conditioned V3 boosted head and the shipped hyena transport model."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cohort_mass_transport import build, estimate, revise
from v5_model_evaluation import SUBMISSIONS, compare_predictions, official_differences, reference_archives
from wildlife import ROOT, load

NEW = 'new_individual'
MODES = ('top1', 'tail', 'combined')


def read_heads(path):
    with np.load(path) as a:
        q = pd.DataFrame({k:a[k] for k in ('qi','qid','sp','pn')}).set_index('qi')
        v = pd.DataFrame({k:a[k] for k in ('cand_qi','cand','pc')})
    if not q.index.is_unique or v.duplicated(['cand_qi','cand']).any():
        raise ValueError('Duplicate boosted-head outputs')
    return q, v


def head_joint(query_keys, names, supplied, transport):
    q, v = supplied
    cat = pd.Index(names)
    keys = pd.Index(query_keys)
    raw = np.zeros((len(keys),len(names)))
    selected = v[v.cand_qi.isin(keys)]
    a, b = keys.get_indexer(selected.cand_qi), cat.get_indexer(selected.cand)
    if np.any(b < 0) or not np.array_equal(np.unique(a), np.arange(len(keys))):
        raise ValueError('Boosted head and transport gallery disagree')
    raw[a,b] = selected.pc.to_numpy()
    base_cond = transport[:,:-1] / np.maximum(1e-12,transport[:,:-1].sum(axis=1,keepdims=True))
    pn = q.loc[keys,'pn'].to_numpy()[:,None]
    # V3 caps the total conditional at 1. Any mass missing from its shortlisted
    # rows is allocated by the supplied full-catalog prior.
    boosted = raw / np.maximum(1., raw.sum(axis=1,keepdims=True))
    boosted += np.maximum(0.,1.-boosted.sum(axis=1,keepdims=True))*base_cond
    independent = np.column_stack([boosted*(1.-pn),pn])
    blended = .60*boosted + .40*base_cond
    fused_new = .50*pn + .50*transport[:,-1:]
    joint = np.column_stack([blended*(1.-fused_new),fused_new])
    assert np.allclose(joint.sum(axis=1),1.,atol=1e-6)
    return independent, joint


def policies(before, names, independent, joint):
    labels = pd.Index([*names,NEW])
    as_codes = labels.get_indexer(before.ravel()).reshape(before.shape)
    assert (as_codes>=0).all()
    top = as_codes.copy()
    idx = np.arange(len(top))
    winner = np.argmax(joint,axis=1)
    match = top == winner[:,None]
    old = top[:,0]
    eligible = ((winner != old) & match.any(axis=1) &
                (joint[idx,winner]-joint[idx,old] >= .12) &
                (independent[idx,winner]-independent[idx,old] >= .20) &
                (independent.argmax(axis=1) == winner))
    for i in np.flatnonzero(eligible):
        slot = int(np.argmax(match[i]))
        top[i,[0,slot]] = top[i,[slot,0]]

    def rerank(order):
        out = order.copy()
        for i, row in enumerate(order):
            free = np.flatnonzero((np.arange(5)>0)&(row!=len(names)))
            if not len(free):
                continue
            known = joint[i,:-1].copy()
            if row[0] != len(names):
                known[row[0]]=0.
            if known.sum() <= 0:
                continue
            known /= known.sum()
            chosen = np.argsort(-known,kind='stable')[:len(free)]
            gain = ((known[chosen] - known[row[free]]) / (free+1)).sum() * (free[0]+1)
            if gain > .05:
                out[i,free] = chosen
        return out
    return {k:labels.to_numpy(str)[codes] for k,codes in
            {'top1':top,'tail':rerank(as_codes),'combined':rerank(top)}.items()}


def predict_episode(train, frame, x, seed, qrows, before, heads):
    c = build(train,frame,x,'hyena',seed)
    _, names, query, mass, *_ = c
    estimated = estimate(c,'catalog',.22,confidence_weight=.25)
    official = revise(c,estimated,.75,.04,'joint')
    transport = .25*mass + .75*estimated
    use = (np.abs(transport-mass).max(axis=1)>.04)&(mass.max(axis=1)<.95)
    transport = np.where(use[:,None],transport,mass)
    pos = pd.Index(frame.iloc[query].id).get_indexer(qrows.qid)
    if np.any(pos<0) or not np.array_equal(official[pos],before):
        raise ValueError(f'Shipped hyena ranking replay mismatch in {seed}')
    independent, joint = head_joint(qrows.qi.to_numpy(),names,heads,transport[pos])
    return policies(before,names,independent,joint)


def run(mode):
    train,test,frame,x=load()
    if mode=='oof':
        ref=reference_archives()['tail']
        rows=pd.DataFrame({k:ref[k] for k in ('qi','qid','sp','split')})
        base=ref['predictions']
        heads=read_heads(ROOT/'v7_hyena_head_oof.npz')
        proposals={m:base.copy() for m in MODES}
        for split,qs in rows[rows.sp.eq('hyena')].groupby('split'):
            # V3's reconstructed feature gallery included 25 intentionally
            # withheld photos in this catalog. Omit all interventions there.
            if split==90131:
                continue
            outputs=predict_episode(train,frame,x,int(split),qs,base[qs.index],heads)
            for m in MODES:
                proposals[m][qs.index] = outputs[m]
        reports={}
        for m,o in proposals.items():
            path=ROOT/f'v7_hyena_{m}_oof.npz'
            np.savez_compressed(path,qi=ref['qi'],predictions=o)
            reports[m]=compare_predictions(path,anchor='tail')['comparisons']
            print(m,reports[m]['tail']['pooled_test_weighted'],flush=True)
        (ROOT/'v7_hyena_ensemble_results.json').write_text(json.dumps(reports,indent=2)+'\n')
    else:
        heads=read_heads(ROOT/'v7_hyena_head_official.npz')
        anchor=pd.read_csv(ROOT/SUBMISSIONS['tail'],dtype=str)
        assert anchor.id.equals(test.id)
        qs=test[test.species.eq('hyena')].copy()
        qs['qi']=qs.id
        qs['qid']=qs.id
        before=np.asarray([r.split() for r in anchor.loc[qs.index,'predictions']])
        output=predict_episode(train,frame,x,'test',qs,before,heads)
        edits={}
        for m in MODES:
            out=anchor.copy()
            out.loc[qs.index,'predictions']=[' '.join(r) for r in output[m]]
            path=ROOT/f'v7_hyena_{m}.csv'
            out.to_csv(path,index=False)
            edits[m]=official_differences(path)
        (ROOT/'v7_hyena_official_audit.json').write_text(json.dumps(edits,indent=2)+'\n')
        print(json.dumps({k:v['tail']['hyena'] for k,v in edits.items()}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('oof','official'))
    run(parser.parse_args().mode)
