"""Select first-choice transition types only on the two usable development catalogs."""
import json
from statistics import NormalDist

import numpy as np
import pandas as pd

from v5_model_evaluation import ROOT, compare_predictions, official_differences, reference_archives

NOVEL = 'new_individual'
DEV = (6300,51901)
DIRECTIONS = ('known_to_known','novel_to_known','known_to_novel')


def direction(old, new):
    return np.where(old==new, 'no_change', np.where(old==NOVEL,'novel_to_known',
                                                    np.where(new==NOVEL,'known_to_novel','known_to_known')))


def lower90(wins, losses):
    n = wins+losses
    if not n:
        return None
    z = NormalDist().inv_cdf(.9)
    p = wins/n
    return float((p+z*z/(2*n)-z*np.sqrt((p*(1-p)+z*z/(4*n))/n))/(1+z*z/n))


def main():
    refs = reference_archives()
    a=refs['tail']
    with np.load(ROOT/'v7_hyena_top1_oof.npz') as h:
        assert np.array_equal(h['qi'],a['qi'])
        top = h['predictions'][:,0]
    base=a['predictions'][:,0]
    change=direction(base,top)
    development=(a['sp']=='hyena') & np.isin(a['split'],DEV)
    gain=(top==a['truth']).astype(int)-(base==a['truth']).astype(int)
    report={'development':list(DEV),'minimum_decisive_animals':6,'rules':{}}
    eligible=[]
    for name in DIRECTIONS:
        rows=development & (change==name)
        # Each animal casts one vote in this direction. Net ties abstain.
        by_animal=pd.Series(gain[rows]).groupby(a['identity'][rows]).sum().to_numpy()
        wins=int((by_animal>0).sum())
        losses=int((by_animal<0).sum())
        lower=lower90(wins,losses)
        accepted=wins+losses>=6 and lower is not None and lower>.5
        if accepted:
            eligible.append(name)
        report['rules'][name]={'moves':int(rows.sum()),'animals_won':wins,'animals_lost':losses,
                               'animals_tied_or_both_wrong':int((by_animal==0).sum()),'lower90':lower,
                               'accepted':accepted}
    report['eligible']=eligible
    path=ROOT/'v7_hyena_direction_gate.json'
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    if not eligible:
        return
    with np.load(ROOT/'v7_hyena_tail_oof.npz') as tail, np.load(ROOT/'v7_hyena_combined_oof.npz') as joint:
        use=(a['sp']=='hyena') & (a['split']!=90131) & np.isin(change,eligible)
        new=np.where(use[:,None],joint['predictions'],tail['predictions'])
        output=ROOT/'v7_hyena_direction_oof.npz'
        np.savez_compressed(output,qi=a['qi'],predictions=new)
    report['historical']=compare_predictions(output,anchor='tail')['comparisons']
    tail=pd.read_csv(ROOT/'v7_hyena_tail.csv',dtype=str)
    joint=pd.read_csv(ROOT/'v7_hyena_combined.csv',dtype=str)
    assert tail.id.equals(joint.id)
    transition=direction(tail.predictions.str.split().str[0],joint.predictions.str.split().str[0])
    use=np.isin(transition,eligible)
    tail.loc[use,'predictions']=joint.loc[use,'predictions']
    output=ROOT/'v7_hyena_direction.csv'
    tail.to_csv(output,index=False)
    report['official']=official_differences(output)
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(report['historical']['tail']['pooled_test_weighted'],report['official']['tail']['hyena'])


if __name__=='__main__':
    main()
