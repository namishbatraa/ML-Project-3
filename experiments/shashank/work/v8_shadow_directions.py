"""Choose directional application from development catalogs, excluding both historical stress checks."""
import json

import numpy as np
import pandas as pd
from scipy.stats import norm

from v8_evaluation import SUBMITTED, check_official, paired, v7_reference
from v8_shadow_density import HARD, NEW
from v8_sift_cycles import aligned
from wildlife import ROOT, DATA


def run():
    ref=v7_reference()
    base=ref['predictions']
    orig=aligned(ROOT/'v8_shadow_full_oof.npz',ref['qi'])
    out=base.copy()
    sub=pd.read_csv(SUBMITTED);test=pd.read_csv(DATA/'reid_student_data_main'/'test.csv')
    version=pd.read_csv(ROOT/'v8_shadow_full_test.csv')
    assert sub.id.equals(test.id) and sub.id.equals(version.id)
    official=np.array(sub.predictions.str.split().tolist())
    candidate=np.array(version.predictions.str.split().tolist())
    revised=official.copy()
    dev=~np.isin(ref['split'],list(map(int,HARD)))
    change=orig[:,0]!=base[:,0]
    truth=ref['truth']
    signed=(orig[:,0]==truth).astype(int)-(base[:,0]==truth)
    selected=[]
    audit={}
    for species in ['hyena','leopard']:
        for novel_first in [False,True]:
            active=(ref['sp']==species)&((base[:,0]==NEW)==novel_first)&change
            source=active&dev
            net=pd.Series(signed[source],index=ref['identity'][source]).groupby(level=0).sum().to_numpy()
            wins=int((net>0).sum()); losses=int((net<0).sum()); n=wins+losses
            p=wins/max(n,1); z=norm.ppf(.90)
            lower=float((p+z*z/(2*max(n,1))-z*np.sqrt((p*(1-p)+z*z/(4*max(n,1)))/max(1,n)))/(1+z*z/max(n,1)))
            deltas={str(k):int(signed[source&(ref['split']==k)].sum()) for k in np.unique(ref['split'][source])}
            gate=(n>=8 and lower>.50 and len(deltas)>=2 and min(deltas.values())>=0)
            label=species+('_new_to_known' if novel_first else '_known_to_new')
            audit[label]=dict(animals_won=wins,animals_lost=losses,lower90=lower,development_episode_net=deltas,active=gate)
            if gate:
                selected.append(label);out[active]=orig[active]
                choose=(test.species.to_numpy()==species)&((official[:,0]==NEW)==novel_first)
                revised[choose]=candidate[choose]
    report=paired(ref,out);report['development_selection']=audit;report['selected']=selected
    report['official_changes']=int((revised[:,0]!=official[:,0]).sum())
    if report['official_changes']:
        sub.predictions=[' '.join(a) for a in revised]
        target=ROOT/'v8_shadow_direction_test.csv';sub.to_csv(target,index=False);check_official(target)
    np.savez_compressed(ROOT/'v8_shadow_direction_oof.npz',qi=ref['qi'],predictions=out)
    (ROOT/'v8_shadow_direction_results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(audit,report['pooled_test_weighted'],report['official_changes'])


if __name__=='__main__':
    run()
