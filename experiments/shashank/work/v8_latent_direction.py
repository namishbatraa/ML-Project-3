"""Select direction of a novelty intervention using only historical development animals."""
import json
import numpy as np
import pandas as pd
from scipy.stats import norm

from v4_paired_evaluation import evaluate
from v5_model_evaluation import reference_archives, top1_counts, official_differences
from v8_latent_flank import NEW, DEV, V7
from wildlife import ROOT


def lower(w,n):
    if not n:
        return 0.
    z=norm.ppf(.9)
    p=w/n
    return (p+z*z/(2*n)-z*np.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)


def run():
    r=reference_archives()['tail']
    with np.load(ROOT/'submission_v7_catalog_consensus_oof.npz') as f:
        assert np.array_equal(r['qi'],f['qi'])
        r['predictions']=f['predictions']
    with np.load(ROOT/'v8_latent_flank_incremental_oof.npz') as f:
        assert np.array_equal(r['qi'],f['qi'])
        candidate=f['predictions']
    old=r['predictions']
    win=(candidate[:,0]==r['truth']).astype(int)-(old[:,0]==r['truth'])
    switches=old[:,0]!=candidate[:,0]
    report={}
    masks=[]
    passes=[]
    for species in np.unique(r['sp']):
        for new_incumbent in (False,True):
            mask=(r['sp']==species)&switches&((old[:,0]==NEW)==new_incumbent)
            take=mask&np.isin(r['split'],list(DEV))
            data=pd.DataFrame({'animal':r['identity'][take],'reward':win[take]})
            voting=data.groupby('animal').reward.sum()
            wins=int((voting>0).sum());losses=int((voting<0).sum())
            bound=float(lower(wins,wins+losses))
            pass_gate=(wins+losses>=6) and bound>.5
            report[f'{species}_{new_incumbent}']=dict(wins=wins,losses=losses,wilson_lower90=bound,eligible=bool(pass_gate))
            if pass_gate:
                masks.append(mask);passes.append((species,new_incumbent))
    if passes:
        mask=np.logical_or.reduce(masks)
        final=old.copy()
        final[mask]=candidate[mask]
        rep=evaluate(r,final)
        top1_counts(rep,r,final)
        report['selected_report']=rep
        np.savez_compressed(ROOT/'v8_latent_direction_oof.npz',qi=r['qi'],predictions=final)
        if rep['pooled_test_weighted']['delta']>0 and all(s['delta']>=0 for s in rep['historical_checks'].values()):
            official=pd.read_csv(V7);test=pd.read_csv(ROOT.parent.parent/'Downloads/projectwild3/reid_student_data_main/test.csv')
            assert official.id.equals(test.id)
            with np.load(ROOT/'v8_latent_flank_incremental_test.npz') as f:
                assert np.array_equal(f['id'],official.id)
                challenger=f['predictions']
            old=np.array(official.predictions.str.split().tolist())
            keep=np.logical_or.reduce([(test.species.to_numpy()==sp)&((old[:,0]==NEW)==isnew) for sp,isnew in passes])
            setrows=keep&(old[:,0]!=challenger[:,0])
            report['official_top1_changes']=int(setrows.sum())
            if setrows.any():
                old[setrows]=challenger[setrows]; official['predictions']=[' '.join(row) for row in old]
                path=ROOT/'v8_latent_direction_test.csv'
                official.to_csv(path,index=False)
                official_differences(path)
    print(report if not passes else {k:v for k,v in report.items() if k!='selected_report'},flush=True)
    (ROOT/'v8_latent_direction_results.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    run()
