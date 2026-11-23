from combine import prepare,train_predict
from wildlife import *
import argparse,json

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--audit',action='store_true');parser.add_argument('--submit',action='store_true');args=parser.parse_args()
    tr,te,f,x=load();records=[];predictions={}
    for species in ['hyena','leopard']:
        prepared=prepare(species,f);idx,inv,raw,white,graph,sift,_=prepared
        table=pd.read_csv(ROOT/'simple_validation.csv');tab=table[table.species==species]
        mix,weight=tab.groupby(['mix','weight'])['map'].mean().idxmax()
        base=white*(1-mix)+graph*mix+weight*np.log1p(np.maximum(np.maximum(sift[:,:,4],sift[:,:,5])-5,0))
        if args.audit or args.submit:
            chosen=json.loads((ROOT/'selected_model.json').read_text())[species]
            blends=[chosen['blend']];threshold=chosen['threshold']
        else:blends=[0,.01,.03,.06,.1]
        for seed in ([42] if args.submit else ([917] if args.audit else [42,2026,123])):
            if args.submit:g=np.arange(len(tr));q=np.arange(len(tr),len(f))
            else:g,q=split(tr,seed)
            g=g[f.iloc[g].species.to_numpy()==species];q=q[f.iloc[q].species.to_numpy()==species]
            identities,simple=identity_scores(base[np.ix_(inv[q],inv[g])],g,f)
            if args.submit or args.audit:
                if blends[0]:
                    pairs,_=train_predict(g,q,f,prepared,seed)
                    ids,learned=identity_scores(pairs,g,f)
                else:learned=np.full(simple.shape,.5)
            else:
                cache=np.load(ROOT/f'validation_scores_{species}_{seed}.npz');assert np.array_equal(cache['queries'],q);assert np.array_equal(cache['identities'],identities)
                learned=cache['scores']
            logit=np.log(np.clip(learned,1e-4,1-1e-4)/np.clip(1-learned,1e-4,1))
            for blend in blends:
                scores=simple+blend*logit
                if args.submit:
                    ranked=np.argsort(-scores,axis=1)[:,:5];names=identities[ranked];vals=np.take_along_axis(scores,ranked,axis=1);pos=np.minimum((vals>threshold).sum(axis=1),4)
                    for row,ii in enumerate(q):
                        items=list(names[row]);items.insert(int(pos[row]),'new_individual');predictions[f.iloc[ii].id]=' '.join(items[:5])
                    np.savez_compressed(ROOT/f'final_scores_{species}.npz',query_ids=f.iloc[q].id.to_numpy(dtype=str),identities=identities.astype(str),scores=scores)
                else:
                    thresholds=[threshold] if args.audit else np.arange(-.2,1.301,.01)
                    result,stats=evaluate(scores,identities,f.iloc[q].identity.to_numpy(),thresholds)
                    records.append(dict(species=species,seed=seed,blend=blend,mix=mix,sift_weight=weight,map=result[0],threshold=result[1],known=result[2],unknown=result[3],top1=stats[1],queries=len(q)))
                    print(records[-1],flush=True)
        del prepared,sift,base,white,graph,raw
    if args.submit:
        out=te[['id']].copy();out['predictions']=out.id.map(predictions)
        assert len(out)==len(te) and out.id.equals(te.id) and out.predictions.notna().all()
        spmap=tr.set_index('identity').species.to_dict()
        for row in out.itertuples():
            items=row.predictions.split();assert len(items)==5 and len(set(items))==5
            assert all(i=='new_individual' or spmap[i]==te.iloc[row.Index].species for i in items)
        out.to_csv(ROOT/'submission.csv',index=False);print('Verified and saved',len(out),'rows',flush=True)
    else:
        pd.DataFrame(records).to_csv(ROOT/('audit_validation.csv' if args.audit else 'ensemble_validation.csv'),index=False)
        if not args.audit:
            df=pd.DataFrame(records);selection={}
            for species in ['hyena','leopard']:
                part=df[df.species==species];blend=float(part.groupby('blend')['map'].mean().idxmax());chosen=part[part.blend==blend]
                selection[species]=dict(blend=blend,mix=float(chosen.mix.iloc[0]),sift_weight=float(chosen.sift_weight.iloc[0]),threshold=float(chosen.threshold.median()),development_map=float(chosen['map'].mean()))
            (ROOT/'selected_model.json').write_text(json.dumps(selection,indent=2)+'\n')

if __name__=='__main__':main()
