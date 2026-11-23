"""Validate interpretable similarity/SIFT combinations as a robust alternative."""
from combine import prepare
from wildlife import *
import argparse

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--submit',action='store_true');parser.add_argument('--audit',action='store_true');args=parser.parse_args()
    tr,te,f,x=load();records=[];predictions={}
    for species in ['hyena','leopard']:
        idx,inv,raw,white,graph,sift,_=prepare(species,f)
        inliers=np.maximum(sift[:,:,4],sift[:,:,5])
        local=np.log1p(np.maximum(inliers-5,0))
        if args.submit or args.audit:
            table=pd.read_csv(ROOT/'simple_validation.csv')
            candidates=table[table.species==species].groupby(['mix','weight'])['map'].mean()
            mix,weight=candidates.idxmax()
            threshold=float(table[(table.species==species)&(table.mix==mix)&(table.weight==weight)].threshold.median())
            configs=[(mix,weight)]
        else:configs=[(mix,w) for mix in [.2,.4,.6] for w in [0,.02,.05,.1,.2]]
        for mix,weight in configs:
            sim=white*(1-mix)+graph*mix+local*weight
            results=[]
            for seed in ([42] if args.submit else ([917] if args.audit else [42,2026,123])):
                if args.submit:g=np.arange(len(tr));q=np.arange(len(tr),len(f))
                else:g,q=split(tr,seed)
                g=g[f.iloc[g].species.to_numpy()==species];q=q[f.iloc[q].species.to_numpy()==species]
                identities,scores=identity_scores(sim[np.ix_(inv[q],inv[g])],g,f)
                if args.submit:
                    order=np.argsort(-scores,axis=1)[:,:5];names=identities[order];vals=np.take_along_axis(scores,order,axis=1)
                    pos=np.minimum((vals>threshold).sum(axis=1),4)
                    for row,ii in enumerate(q):
                        items=list(names[row]);items.insert(int(pos[row]),'new_individual');predictions[f.iloc[ii].id]=' '.join(items[:5])
                else:
                    thresholds=[threshold] if args.audit else np.arange(.05,1.251,.025)
                    result,stats=evaluate(scores,identities,f.iloc[q].identity.to_numpy(),thresholds)
                    records.append(dict(species=species,mix=mix,weight=weight,seed=seed,map=result[0],threshold=result[1],known=result[2],unknown=result[3],top1=stats[1],queries=len(q)))
                    results.append(result[0])
            if not args.submit:print(species,mix,weight,np.mean(results),flush=True)
        del sift,raw,white,graph
    if args.submit:
        out=te[['id']].copy();out['predictions']=out.id.map(predictions);out.to_csv(ROOT/'submission_simple.csv',index=False)
    else:pd.DataFrame(records).to_csv(ROOT/('simple_audit.csv' if args.audit else 'simple_validation.csv'),index=False)

if __name__=='__main__':main()
