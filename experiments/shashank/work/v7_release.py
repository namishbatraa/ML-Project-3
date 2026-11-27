"""Assemble, score and verify an official feature-only submission from keyed component outputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from v5_model_evaluation import SUBMISSIONS, compare_predictions, official_differences, reference_archives
from v7_distribution_check import audit, estimate_weights
from wildlife import DATA, ROOT


def aligned(path, keys, key):
    if path.suffix == '.csv':
        f = pd.read_csv(path, dtype=str)
        ix = pd.Index(f[key])
        ranks = np.array(f.predictions.str.split().tolist(),dtype=str)
    else:
        with np.load(path) as a:
            ix = pd.Index(a[key])
            ranks = a['predictions']
    order = ix.get_indexer(keys)
    if not ix.is_unique or np.any(order < 0):
        raise ValueError(f'Misaligned {key} in {path.name}')
    return ranks[order]


def combine(anchor, species, keys, key, overrides, crossview, consensus=None):
    proposed = anchor.copy()
    for name, path in overrides.items():
        if path is not None:
            take = species == name
            proposed[take] = aligned(path,keys[take],key)
    if crossview is not None:
        take = np.flatnonzero(species=='hyena')
        offered = aligned(crossview,keys[take],key)[:,4]
        # A separate fifth-place proposal applies only to an unedited fifth place.
        apply = (proposed[take,4]==anchor[take,4]) & ~(offered[:,None]==proposed[take]).any(1)
        proposed[take[apply],4] = offered[apply]
    if consensus is not None:
        votes = aligned(consensus, keys, key)
        switched = votes[:, 0] != anchor[:, 0]
        if not np.array_equal(votes[switched, :2], anchor[switched, 1::-1]):
            raise ValueError('Consensus actions must swap the first two original ranks.')
        # The vote compared these two leaders. Keep the blended order on rows
        # where the known-identity blend proposed a different runner-up.
        keep = switched & (proposed[:, :2] == anchor[:, :2]).all(axis=1)
        proposed[keep, :2] = votes[keep, :2]
    return proposed


def release(args):
    test = pd.read_csv(DATA/'reid_student_data_main/test.csv',dtype=str)
    template = pd.read_csv(DATA/'reid_student_data_main/sample_submission.csv',dtype=str)
    anchor = pd.read_csv(ROOT/SUBMISSIONS['tail'],dtype=str)
    if list(template)!=list(anchor) or set(template.id)!=set(test.id) or not anchor.id.equals(test.id):
        raise ValueError('Sample and test schema do not match the submitted baseline')
    reference = reference_archives()['tail']
    oofpaths={s:getattr(args,s+'_oof') for s in ('hyena','leopard')}
    testpaths={s:getattr(args,s+'_official') for s in oofpaths}
    if any((oofpaths[s] is None)!=(testpaths[s] is None) for s in oofpaths):
        raise ValueError('Provide both validation and official rankings for each enabled expert.')
    if (args.consensus_oof is None) != (args.consensus_official is None):
        raise ValueError('Provide matching validation and official consensus rankings.')
    val=combine(reference['predictions'],reference['sp'],reference['qi'],'qi',oofpaths,
                ROOT/'v4_crossview_full_hyena_predictions.npz' if args.crossview else None,
                args.consensus_oof)
    test_ranks=combine(np.asarray(anchor.predictions.str.split().tolist(),dtype=str),
                       test.species.to_numpy(),test.id.to_numpy(),'id',testpaths,args.crossview,
                       args.consensus_official)
    file=ROOT / (args.name+'.csv')
    if file in [ROOT/p for p in SUBMISSIONS.values()]:
        raise ValueError('Protected previously submitted file.')
    anchor['predictions']=[' '.join(row) for row in test_ranks]
    anchor.to_csv(file,index=False)
    differences=official_differences(file)
    valfile=ROOT/(args.name+'_oof.npz')
    np.savez_compressed(valfile,qi=reference['qi'],predictions=val)
    report=compare_predictions(valfile,anchor='tail')
    weight,shift=estimate_weights(args.cache,reference)
    report.update(official=differences, sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                  shift_diagnostic=shift, feature_reweighted=audit(valfile,reference,weight),
                  components={k:str(v) if v else None for k,v in vars(args).items()})
    (ROOT/(args.name+'_evaluation.json')).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(v4=report['comparisons']['tail']['pooled_test_weighted'],
                          checks=report['comparisons']['tail']['historical_checks'],
                          shift=report['feature_reweighted'],differences=differences),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for species in ('hyena','leopard','consensus'):
        for artifact in ('oof','official'):
            parser.add_argument('--'+species+'-'+artifact,type=Path)
    parser.add_argument('--crossview',type=Path,help='Official hyena rank-five recovery from v4_crossview_recovery.py')
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--name',default='submission_v7')
    release(parser.parse_args())
