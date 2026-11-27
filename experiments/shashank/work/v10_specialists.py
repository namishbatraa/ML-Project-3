"""Route difficult wildlife sightings to independently evaluated specialists."""
import json
from hashlib import sha256

import numpy as np
import pandas as pd

from v7_release import aligned
from v8_evaluation import SUBMITTED, check_official, paired, v7_reference
from v9_lnbnn import apply
from wildlife import DATA, ROOT


def adjacent_router(base, first, cohort, control, species, enabled):
    orders = base.copy()
    for sp, direction in enabled:
        rows = ((species == sp) & ((base[:,0] == 'new_individual') == direction)
                & (first[:,0] != base[:,0]) & (first[:,0] == cohort[:,0])
                & (control[:,0] == base[:,0]))
        orders[rows,:2] = base[rows,1::-1]
    return orders


def main():
    ref = v7_reference()
    baseline = pd.read_csv(SUBMITTED,dtype=str)
    test = pd.read_csv(DATA/'reid_student_data_main'/'test.csv',dtype=str)
    assert baseline.id.equals(test.id)
    official = np.array(baseline.predictions.str.split().tolist())
    before = ref['predictions']
    evidence = pd.read_csv(ROOT/'v9_lnbnn_evidence.csv')

    def ranks(filename, keys, key):
        return aligned(ROOT/filename,keys,key)

    # Freeze the admission test on development catalogs. Two different
    # expert families must nominate the same challenger.
    flank = ranks('v8_latent_flank_incremental_oof.npz',ref['qi'],'qi')
    cohort = ranks('v8_shadow_full_oof.npz',ref['qi'],'qi')
    control = ranks('v8_latent_flank_control_oof.npz',ref['qi'],'qi')
    dev = np.isin(ref['split'],[6300,51901,44291])
    cases = [(sp,direction) for sp in np.unique(ref['sp']) for direction in (True,False)]
    chosen = []
    diagnostic = []
    for sp,direction in cases:
        trial = adjacent_router(before,flank,cohort,control,ref['sp'],[(sp,direction)])
        use = dev & (trial[:,0] != before[:,0])
        benefit = (trial[use,0] == ref['truth'][use]).astype(int) - (before[use,0] == ref['truth'][use])
        animals = pd.Series(benefit,index=ref['identity'][use]).groupby(level=0).sum()
        wins,losses = int((animals>0).sum()),int((animals<0).sum())
        allowed = wins >= 5 and wins >= 2*max(1,losses)
        diagnostic.append(dict(species=sp,novel_first=direction,wins=wins,losses=losses,enabled=allowed))
        if allowed:
            chosen.append((sp,direction))

    outputs = []
    for key,keys,base,sp,live in [('qi',ref['qi'],before,ref['sp'],False),
                                  ('id',test.id,official,test.species.to_numpy(),True)]:
        kind = 'official' if live else 'oof'
        latent = ranks(f'v8_latent_flank_tail_{kind}.npz',keys,key)
        geometry = ranks('v8_capture_named_test.csv' if live else 'v8_capture_named_oof.npz',keys,key)
        local = apply(base,evidence[evidence.seed.eq('test')==live],'tail')
        result = np.where((latent==base).all(1)[:,None],geometry,latent)
        result = np.where((result==base).all(1)[:,None],local,result)
        if chosen:
            suffix = 'test' if live else 'oof'
            a = ranks(f'v8_latent_flank_incremental_{suffix}.npz',keys,key)
            b = ranks('v8_shadow_full_test.csv' if live else 'v8_shadow_full_oof.npz',keys,key)
            c = ranks(f'v8_latent_flank_control_{suffix}.npz',keys,key)
            top = adjacent_router(base,a,b,c,sp,chosen)
            use = (top[:,0]!=base[:,0]) & (result[:,:2]==base[:,:2]).all(1)
            result[use,:2] = top[use,:2]
        outputs.append(result)

    val,live = outputs
    report = paired(ref,val)
    previous = ranks('submission_v8_flank_geometry_oof.npz',ref['qi'],'qi')
    report['versus_v8'] = paired(dict(ref,predictions=previous),val)
    destination = ROOT/'submission_v10_case_specialists.csv'
    baseline['predictions'] = [' '.join(row) for row in live]
    baseline.to_csv(destination,index=False)
    report.update(official=check_official(destination),routes=diagnostic,
                  sha256=sha256(destination.read_bytes()).hexdigest())
    (ROOT/'v10_case_specialists_results.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(ROOT/'v10_case_specialists_oof.npz',qi=ref['qi'],predictions=val)
    print(report['pooled_test_weighted'],report['official'],diagnostic)
    print({k:(v['baseline'],v['candidate']) for k,v in report['historical_checks'].items()})


if __name__=='__main__':
    main()
