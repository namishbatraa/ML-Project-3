"""Audit the disjoint named-first decision with the frozen perturbation classifier."""
import json
import numpy as np
import pandas as pd

from v8_critic_stability import NOVEL,V7
from v8_evaluation import SUBMITTED, v7_reference, paired, check_official
from wildlife import ROOT

def main():
    ref=v7_reference()
    sub=pd.read_csv(SUBMITTED)
    official=np.asarray(sub.predictions.str.split().tolist())
    rows=np.concatenate([ref['predictions'],official])
    keys=pd.Index(np.r_[ref['qi'], sub.id.to_numpy()])
    assert keys.is_unique
    with np.load(ROOT/'v8_critic_stability_evidence.npz') as z:
        ix=keys.get_indexer(z['qi'])
        p=z['pred']
    assert (ix>=0).all() and len(set(ix))==len(ix)
    p0,p1=p.mean(2).T
    mask=(p1 < .36)&(p0-p1>.05)&(p[:,1].max(1)<.5)&(rows[ix,1]==NOVEL)
    out=rows.copy()
    selected=ix[mask]
    out[selected,:2]=out[selected,1::-1]
    split=len(ref['qi'])
    rep=paired(ref,out[:split])
    rep['official_changes']=int((selected>=split).sum())
    rep['official_file']=None
    if rep['pooled_test_weighted']['delta']>0 and min(h['delta'] for h in rep['historical_checks'].values())>=0 and rep['official_changes']:
        sub['predictions']=[' '.join(x) for x in out[split:]]
        path=ROOT/'v8_critic_mirror.csv'
        sub.to_csv(path,index=False)
        rep['official_audit']=check_official(path)
        rep['official_file']=path.name
    np.savez_compressed(ROOT/'v8_critic_mirror_oof.npz',qi=ref['qi'],predictions=out[:split])
    np.savez_compressed(ROOT/'v8_critic_mirror_test.npz',id=sub.id.to_numpy(str),predictions=out[split:])
    (ROOT/'v8_critic_mirror_results.json').write_text(json.dumps(rep,indent=2)+'\n')
    print(rep['pooled_test_weighted'],{k:d['delta'] for k,d in rep['historical_checks'].items()},rep['official_changes'])

if __name__=='__main__':
    main()
