"""Apply the audited leopard novelty agreement rule to V10."""
import json
import numpy as np
import pandas as pd
from v15_error_clusters import prepare, EXPERTS, NEW
from v8_evaluation import check_official, paired, v7_reference
from wildlife import ROOT, DATA

def main():
    ref=v7_reference()
    with np.load(ROOT/'v10_case_specialists_oof.npz') as old:
        assert np.array_equal(ref['qi'],old['qi'])
        ref['predictions']=old['predictions']
    sub=pd.read_csv(ROOT/'submission_v10_case_specialists.csv',dtype=str)
    test=pd.read_csv(DATA/'reid_student_data_main/test.csv',dtype=str)
    assert sub.id.equals(test.id)
    _,base,proposals=prepare(ref,sub)
    modes=list(EXPERTS)
    mask=(((proposals[:,modes.index('latent_mixture'),0]==NEW)
           &(proposals[:,modes.index('unseen_density'),0]==NEW))
          &(np.r_[ref['sp'],test.species]=='leopard')
          &(base[:,0]!=NEW))
    out=base.copy()
    for row in np.flatnonzero(mask):
        out[row]=[NEW,*[label for label in base[row] if label!=NEW][:4]]
    n=len(ref['qi'])
    report=paired(ref,out[:n])
    report['official_edits']=int(mask[n:].sum())
    if report['official_edits']:
        path=ROOT/'submission_v16_leopard_novelty.csv'
        sub.predictions=[' '.join(r) for r in out[n:]]
        sub.to_csv(path,index=False)
        report['official']=check_official(path)
        report['file']=path.name
    (ROOT/'v16_leopard_novelty_results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['pooled_test_weighted'],report['official_edits'])
    print({k:v['delta'] for k,v in report['historical_checks'].items()})

if __name__=='__main__':
    main()
