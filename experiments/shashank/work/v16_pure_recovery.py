"""Find shortlist recovery triggers that displaced no correct labels in development."""
import json

import numpy as np
import pandas as pd

from v8_evaluation import check_official,paired,v7_reference
from wildlife import ROOT

NOVEL='new_individual'
DEV={6300,51901,44291}


def collect(ref,sub):
    base=np.vstack([ref['predictions'],sub.predictions.str.split().tolist()])
    keys=np.r_[ref['qi'],sub.id.to_numpy(str)]
    rows=[]
    for path in sorted((ROOT/'v8_latent_moe_cache').glob('*.npz')):
        sp,episode=path.stem.split('_')
        with np.load(path) as part:
            index=part['rows']
            assert np.array_equal(keys[index],part['keys'])
            names=pd.Index(part['names'])
            logits=part['logits']
        rank=np.argsort(np.argsort(-logits,axis=1,kind='stable'),axis=1,kind='stable')+1
        for i,j in enumerate(index):
            old=base[j]
            if old[-1]==NOVEL:
                continue
            allowed=~names.isin(old)
            ranks=rank[i]
            best=np.where(allowed,np.sum(1/np.sqrt(ranks),axis=1),-np.inf).argmax()
            incumbent=names.get_loc(old[-1])
            lead=np.sort(ranks[best])
            wins=int((ranks[best]<ranks[incumbent]).sum())
            strength=float((1/np.sqrt(ranks[best])-1/np.sqrt(ranks[incumbent])).sum())
            rows.append((sp,episode,j,names[best],lead[0],lead[1],lead[2],wins,strength))
    return base,pd.DataFrame(rows,columns=['species','episode','row','name','best','second','third','agreement','strength'])


def main():
    ref=v7_reference()
    with np.load(ROOT/'v10_case_specialists_oof.npz') as f:
        assert np.array_equal(f['qi'],ref['qi'])
        ref['predictions']=f['predictions']
    sub=pd.read_csv(ROOT/'submission_v10_case_specialists.csv',dtype=str)
    base,data=collect(ref,sub)
    n=len(ref['qi'])
    truth=np.r_[ref['truth'],np.full(len(sub),'')]
    animals=np.r_[ref['identity'],np.full(len(sub),'')]
    row=data.row.to_numpy()
    gains=truth[row]==data.name
    losses=truth[row]==base[row,-1]
    dev=data.episode.isin({str(s) for s in DEV})
    live=data.episode.eq('test')
    out=base.copy()
    details={}
    for s in ('hyena','leopard'):
        sp=data.species.eq(s)
        candidates=[]
        for ranks in [(2,6,14),(3,9,18),(5,12,24),(8,16,35)]:
            for agreement in [3,4]:
                for strength in [.05,.18,.35,.55]:
                    matched=sp&(data.best<=ranks[0])&(data.second<=ranks[1])&(data.third<=ranks[2])
                    matched &= (data.agreement>=agreement)&(data.strength>=strength)
                    selected=matched&dev
                    positive=int((selected&gains).sum())
                    negative=int((selected&losses).sum())
                    distinct=len(set(animals[row[selected&gains]]))
                    if negative==0 and distinct>=2:
                        candidates.append((distinct,positive,-int(selected.sum()),ranks,agreement,strength,matched))
        if not candidates:
            details[s]=dict(eligible_zero_loss_rules=0)
            continue
        unique,wins,_,rank,agree,margin,mask=max(candidates,key=lambda r:r[:3])
        stress=mask&~(dev|live)
        by_episode={}
        for key in sorted(data.episode[stress].unique()):
            m=stress&data.episode.eq(key)
            by_episode[key]=dict(wins=int((m&gains).sum()),losses=int((m&losses).sum()),triggers=int(m.sum()))
        protected=bool(sum(v['wins'] for v in by_episode.values())>=2 and sum(v['losses'] for v in by_episode.values())==0)
        details[s]=dict(eligible_zero_loss_rules=len(candidates),rank_bounds=rank,agreement=agree,margin=margin,
                        development_wins=wins,development_distinct_animals=unique,
                        stress=by_episode,official_triggers=int((mask&live).sum()),enabled=protected)
        if protected:
            out[row[mask],-1]=data.name[mask].to_numpy()
    report=paired(ref,out[:n])
    report['official_edits']=int((out[n:]!=base[n:]).any(1).sum())
    if report['official_edits']:
        destination=ROOT/'submission_v16_pure_recovery.csv'
        sub.predictions=[' '.join(a) for a in out[n:]]
        sub.to_csv(destination,index=False)
        report['verified']=check_official(destination)
        report['file']=destination.name
    (ROOT/'v16_pure_recovery_results.json').write_text(json.dumps(dict(rules=details,validation=report),indent=2)+'\n')
    print(json.dumps(details,indent=2))
    print(report['pooled_test_weighted'],report['official_edits'])


if __name__=='__main__':
    main()
