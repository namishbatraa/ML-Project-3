"""Estimate the reliability of named-versus-unseen odds specifically on V7's disputed rankings."""
import argparse
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from v7_hyena_ensemble import read_heads
from v8_evaluation import SUBMITTED,paired,v7_reference
from wildlife import ROOT

NEW='new_individual'
DEV={'6300','51901','44291'}
FLOOR=1e-6


def build(cache):
    ref=v7_reference()
    test=pd.read_csv(SUBMITTED)
    frames=[]
    for src in ('oof','official'):
        if src=='oof':
            d=pd.DataFrame({k:ref[k] for k in ['qi','qid','sp','split','truth','identity']})
            order=ref['predictions']
            d['row']=np.arange(len(d))
            d=d[~(d.sp.eq('hyena')&d.split.eq(90131))].copy()
            order=order[d.row]
            d['seed']=d.split.astype(str)
            _,_,_,table=pd.read_pickle(cache/'dec_oof2.pkl')
        else:
            table=pd.read_pickle(cache/'dec_test.pkl')
            d=test[['id']].rename(columns={'id':'qi'}).copy()
            d['qid']=d.qi;d['row']=np.arange(len(d))
            d['sp']=d.qi.map(table.groupby('qi').sp.first())
            d['seed']='test';d['truth']='';d['identity']=''
            order=np.array(test.predictions.str.split().tolist())
        d['old']=order[:,0]
        d['named']=[next(k for k in r if k!=NEW) for r in order]
        d['scope']=src
        d['novpos']=np.where((order==NEW).any(1),(order==NEW).argmax(1),5)
        q,v=read_heads(ROOT/f'v7_hyena_head_{src}.npz')
        totals=v.groupby('cand_qi').pc.sum()
        look=pd.MultiIndex.from_arrays([d.qi,d.named])
        raw=v.set_index(['cand_qi','cand']).pc.reindex(look).fillna(0).to_numpy()
        pn=q.loc[d.qi,'pn'].to_numpy()
        named_v3=(1-pn)*raw/totals.loc[d.qi].to_numpy().clip(1)
        bounds=table.set_index(['qi','cand']).reindex(look)
        sh=bounds.sh_p.fillna(0).to_numpy()
        old_p=d.qi.map(table.groupby('qi').sh_pnew.first()).to_numpy()
        d['v2']=np.log((sh+FLOOR)/(old_p+FLOOR)).clip(-9,9)
        d['v3']=np.log((named_v3+FLOOR)/(pn+FLOOR)).clip(-9,9)
        d['inliers']=bounds.inl_max.fillna(0).to_numpy()
        d['numgal']=bounds.ngal.fillna(0).to_numpy()
        d['mlprank']=bounds.mlp_rank.fillna(99).to_numpy()
        d['direction']=np.where(d.old.eq(NEW),'recover','reject')
        d['fold']=[zlib.crc32(v.encode())%5 for v in d.identity]
        if src=='official':
            d['fold']=-1
        frames.append(d)
    cases=pd.concat(frames,ignore_index=True)
    return ref,test,cases


def audit_dev(d):
    for (s,direction),group in d[d.seed.isin(DEV | {'test'}) & d.novpos.le(1)].groupby(['sp','direction']):
        sign=1 if direction=='recover' else -1
        print(s,direction)
        score=sign*(.7*group.v3+.3*group.v2)
        for t in [-1.,0.,.5,1.,2.]:
            part=group[(score>=t)&group.seed.isin(DEV)]
            other=np.where(part.old.eq(NEW),part.named,NEW)
            print(t,len(part),int((part.truth==other).sum()),int((part.truth==part.old).sum()),int(((score>=t)&group.seed.eq('test')).sum()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);args=p.parse_args()
    ref,te,rows=build(args.cache);audit_dev(rows)
