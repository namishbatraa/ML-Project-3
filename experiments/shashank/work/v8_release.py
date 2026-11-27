"""Build one official CSV from model outputs and report its paired change from submitted V7."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from v7_distribution_check import audit,estimate_weights
from v7_release import aligned
from v8_evaluation import SUBMITTED,check_official,paired,v7_reference
from wildlife import ROOT


def combine(anchor,keys,key,source,adjust,fallback=None):
    candidate=aligned(source,keys,key).copy()
    if fallback:
        alternate=aligned(fallback,keys,key)
        untouched=(candidate==anchor).all(axis=1)
        candidate[untouched]=alternate[untouched]
    if adjust:
        correction=aligned(adjust,keys,key)
        changed=correction[:,0]!=anchor[:,0]
        if not np.array_equal(correction[changed,:2],anchor[changed,1::-1]):
            raise ValueError('A first-choice refinement must compare the original top two.')
        permitted=changed & (candidate[:,:2]==anchor[:,:2]).all(1)
        candidate[permitted,:2]=correction[permitted,:2]
    return candidate


def release(args):
    ref=v7_reference();template=pd.read_csv(SUBMITTED,dtype=str)
    base=np.array(template.predictions.str.split().tolist())
    val=combine(ref['predictions'],ref['qi'],'qi',args.oof,args.adjust_oof,args.fallback_oof)
    proposed=combine(base,template.id.to_numpy(),'id',args.test,args.adjust_test,args.fallback_test)
    if np.array_equal(base,proposed) or np.array_equal(ref['predictions'],val):
        raise ValueError('This candidate does not change both official and validation rankings.')
    stem=args.name
    if not stem.startswith('submission_v8') or Path(stem).name!=stem:
        raise ValueError('Select a new V8 submission name.')
    destination=ROOT/(stem+'.csv')
    archive=ROOT/(stem+'_oof.npz')
    template['predictions']=[' '.join(r) for r in proposed]
    stage=destination.with_suffix('.partial.csv')
    template.to_csv(stage,index=False)
    official=check_official(stage)
    report=paired(ref,val)
    np.savez_compressed(archive,qi=ref['qi'],predictions=val)
    weights,domain=estimate_weights(args.cache,ref)
    report.update(official=official,shift_weighted=audit(archive,ref,weights),domains=domain,
                  baseline_public_user_report=.86335,public_score=None,private_score=None,
                  sha256=hashlib.sha256(stage.read_bytes()).hexdigest(),
                  inputs={k:str(v) for k,v in vars(args).items()})
    report_path=ROOT/(stem+'_evaluation.json')
    report_path.write_text(json.dumps(report,indent=2)+'\n')
    stage.replace(destination)
    print(json.dumps({'overall':report['pooled_test_weighted'],'shift':report['shift_weighted'],
                      'checks':{k:v['candidate'] for k,v in report['historical_checks'].items()},
                      'official':report['official']},indent=2))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--name',required=True)
    for arg in ('oof','test','cache','adjust-oof','adjust-test','fallback-oof','fallback-test'):
        cli.add_argument('--'+arg,type=Path,required=arg in ('oof','test','cache'))
    args=cli.parse_args()
    if bool(args.adjust_oof)!=bool(args.adjust_test):
        cli.error('Both validation and test adjustments are required together.')
    if bool(args.fallback_oof)!=bool(args.fallback_test):
        cli.error('Both validation and test fallback rankings are required together.')
    release(args)
