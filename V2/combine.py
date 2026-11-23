"""Train classical pair scorers with gallery-only labels, validate open-set MAP@5."""
from wildlife import *
from sklearn.ensemble import HistGradientBoostingClassifier
import argparse,json

def prepare(species,frame):
    idx=np.flatnonzero(frame.species.to_numpy()==species)
    inverse=np.full(len(frame),-1);inverse[idx]=np.arange(len(idx))
    raw=np.load(ROOT/'cosine.npy',mmap_mode='r')[np.ix_(idx,idx)]
    white=np.load(ROOT/f'sim_{species}_0.5.npy')
    graph=np.load(ROOT/f'jac_{species}_20_3.npy')
    sift=np.zeros((len(idx),len(idx),8),dtype=np.float32)
    for path in sorted((ROOT/'sift_cache').glob('*.npz')):
        chunk=np.load(path);p=chunk['pairs'];v=chunk['values']
        mask=(inverse[p[:,0]]>=0)&(inverse[p[:,1]]>=0)
        a,b=inverse[p[mask,0]],inverse[p[mask,1]]
        sift[a,b]=v[mask];sift[b,a]=v[mask]
    view=frame.iloc[idx].viewpoint.fillna('missing').to_numpy()
    def features(a,b):
        s=sift[a,b]
        return np.column_stack([raw[a,b],white[a,b],graph[a,b],
            np.log1p(s[:,:6]),s[:,6],np.log1p(s[:,7]),view[a]==view[b],
            s[:,4]/np.maximum(s[:,2],1),s[:,5]/np.maximum(s[:,2],1)]).astype(np.float32)
    return idx,inverse,raw,white,graph,sift,features

def train_predict(g,q,frame,prepared,seed=42):
    idx,inverse,raw,white,graph,sift,features=prepared
    gl=inverse[g];ql=inverse[q];labels=frame.identity.to_numpy()
    # Include the hard neighbouring pairs; do not train on validation labels.
    aa,bb=np.where(np.triu(sift[gl[:,None],gl[None,:],7]>0,k=1))
    a,b=gl[aa],gl[bb]
    xx=features(a,b);yy=labels[g[aa]]==labels[g[bb]]
    rng=np.random.default_rng(seed)
    # Missing local features are realistic for some low-keypoint images.
    drop=rng.random(len(xx))<.15;xx[drop,3:11]=0;xx[drop,12:14]=0
    model=HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=15,
        learning_rate=.07,l2_regularization=10,min_samples_leaf=80,random_state=seed)
    model.fit(xx,yy)
    out=np.zeros((len(q),len(g)),np.float32)
    for start in range(0,len(q),100):
        qi=ql[start:start+100]
        base=.6*white[np.ix_(qi,gl)]+.4*graph[np.ix_(qi,gl)]
        candidate=np.zeros(base.shape,dtype=bool)
        top=np.argpartition(-base,min(59,len(gl)-1),axis=1)[:,:min(60,len(gl))]
        np.put_along_axis(candidate,top,True,axis=1)
        candidate|=sift[qi[:,None],gl[None,:],7]>0
        r,c=np.where(candidate)
        out[start+r,c]=model.predict_proba(features(qi[r],gl[c]))[:,1]
    return out,model

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--submit',action='store_true');parser.add_argument('--audit',action='store_true');args=parser.parse_args()
    train,test,frame,x=load();records=[];predictions={}
    for species in ['hyena','leopard']:
        prepared=prepare(species,frame)
        for seed in ([917] if args.audit else ([42,2026,123] if not args.submit else [42])):
            if args.submit:g=np.arange(len(train));q=np.arange(len(train),len(frame))
            else:g,q=split(train,seed)
            g=g[frame.iloc[g].species.to_numpy()==species];q=q[frame.iloc[q].species.to_numpy()==species]
            sim,model=train_predict(g,q,frame,prepared,seed)
            identities,scores=identity_scores(sim,g,frame)
            if args.submit:
                val=pd.read_csv(ROOT/'combined_validation.csv');t=float(val[val.species==species].threshold.median())
                ranked=np.argsort(-scores,axis=1)[:,:5];names=identities[ranked];vals=np.take_along_axis(scores,ranked,axis=1)
                pos=np.minimum((vals>t).sum(axis=1),4)
                for row,ii in enumerate(q):
                    result=list(names[row]);result.insert(int(pos[row]),'new_individual');predictions[frame.iloc[ii].id]=' '.join(result[:5])
                np.savez_compressed(ROOT/f'final_scores_{species}.npz',query_ids=frame.iloc[q].id.to_numpy(dtype=str),identities=identities.astype(str),scores=scores)
                print('Final',species,'threshold',t,'queries',len(q),flush=True)
            else:
                thresholds=np.arange(.05,.951,.025)
                if args.audit:
                    val=pd.read_csv(ROOT/'combined_validation.csv')
                    thresholds=[float(val[val.species==species].threshold.median())]
                result,stats=evaluate(scores,identities,frame.iloc[q].identity.to_numpy(),thresholds)
                records.append(dict(seed=seed,species=species,map=result[0],threshold=result[1],known=result[2],unknown=result[3],top1=stats[1],queries=len(q)))
                print(records[-1],flush=True)
                np.savez_compressed(ROOT/f'validation_scores_{species}_{seed}.npz',queries=q,identities=identities.astype(str),scores=scores)
        del prepared
    if args.submit:
        submission=test[['id']].copy();submission['predictions']=submission.id.map(predictions)
        assert submission.predictions.notna().all()
        species_map=train.set_index('identity').species.to_dict()
        for row in submission.itertuples():
            items=row.predictions.split();assert len(items)==5 and len(set(items))==5
            sp=test.set_index('id').loc[row.id,'species']
            assert all(i=='new_individual' or species_map[i]==sp for i in items)
        submission.to_csv(ROOT/'submission.csv',index=False)
        print('Saved validated submission.csv:',len(submission),'rows',flush=True)
    else:pd.DataFrame(records).to_csv(ROOT/('audit_validation.csv' if args.audit else 'combined_validation.csv'),index=False)

if __name__=='__main__':main()
